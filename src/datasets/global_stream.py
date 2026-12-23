"""World-size-invariant sample stream (JEPA scaling v3, WP4d).

The stream is a pure function ``position -> dataset index`` of (seed, n, weights,
epoch_length). Step t of a run at global batch B consumes positions
[s, s+B), s = clips seen; rank r takes the contiguous slice [s + r*bs, s + (r+1)*bs).
So the concatenated global stream is identical at any world size, any B sequence, and
across any number of relaunches: nothing repeats or is skipped, because resume is
"seek to samples_seen" and no sampler state exists besides (seed, n, weights).

Epoch e is a deterministic sequence of ``epoch_length`` indices:
  * unweighted: a permutation of range(n)  (epoch_length == n),
  * weighted:   epoch_length i.i.d. draws with replacement from p = w / sum(w),
                same distribution as DistributedWeightedSampler but drawn ONCE
                globally from default_rng([seed, epoch]) instead of per-rank padding.
Positions past the end of epoch e continue into epoch e+1 (no drop_last).
"""

import hashlib
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np


def _digest(weights: Optional[np.ndarray]) -> Optional[str]:
    if weights is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(weights, dtype=np.float64).tobytes()).hexdigest()[:16]


class GlobalStream:
    def __init__(
        self,
        num_samples: int,
        seed: int = 0,
        weights: Optional[Sequence[float]] = None,
        epoch_length: Optional[int] = None,
    ):
        self.n = int(num_samples)
        self.seed = int(seed)
        self.weights = None
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)
            assert w.shape == (self.n,) and (w >= 0).all() and w.sum() > 0
            self.weights = w
            self._p = w / w.sum()
        self.epoch_length = int(epoch_length) if epoch_length else self.n
        assert self.epoch_length > 0
        self._wdigest = _digest(self.weights)
        self._cache: Dict[int, np.ndarray] = {}

    @classmethod
    def from_dataset(cls, dataset, seed: int = 0, epoch_length: Optional[int] = None):
        """Use ``dataset.sample_weights`` if present (mixture corpora), else a permutation."""
        w = getattr(dataset, "sample_weights", None)
        if w is not None and hasattr(w, "cpu"):
            w = w.cpu().numpy()
        return cls(len(dataset), seed=seed, weights=w, epoch_length=epoch_length)

    def epoch_indices(self, epoch: int) -> np.ndarray:
        if epoch not in self._cache:
            rng = np.random.default_rng([self.seed, int(epoch)])
            if self.weights is None:
                idx = rng.permutation(self.n)
            else:
                idx = rng.choice(self.n, size=self.epoch_length, p=self._p, replace=True)
            if len(self._cache) >= 2:
                self._cache.pop(min(self._cache))
            self._cache[epoch] = idx.astype(np.int64)
        return self._cache[epoch]

    def position(self, samples_seen: int) -> Tuple[int, int]:
        """(epoch, cursor-within-epoch) for a global position."""
        return divmod(int(samples_seen), self.epoch_length)

    def indices(self, start: int, count: int) -> np.ndarray:
        """Dataset indices for global positions [start, start+count)."""
        out: List[np.ndarray] = []
        epoch, cur = self.position(start)
        need = int(count)
        while need > 0:
            seg = self.epoch_indices(epoch)[cur : cur + need]
            out.append(seg)
            need -= len(seg)
            epoch, cur = epoch + 1, 0
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    def rank_batch(self, samples_seen: int, global_batch: int, rank: int, world_size: int) -> np.ndarray:
        """This rank's contiguous slice of the step starting at ``samples_seen``."""
        assert global_batch % world_size == 0, (global_batch, world_size)
        bs = global_batch // world_size
        return self.indices(samples_seen + rank * bs, bs)

    def state_dict(self, samples_seen: int) -> Dict:
        epoch, cursor = self.position(samples_seen)
        return dict(
            seed=self.seed,
            n=self.n,
            epoch_length=self.epoch_length,
            weights_digest=self._wdigest,
            samples_seen=int(samples_seen),
            epoch=epoch,
            cursor=cursor,
        )

    def check_state(self, state: Dict) -> int:
        """Assert a checkpointed state is compatible; return samples_seen to seek to."""
        for k in ("seed", "n", "epoch_length", "weights_digest"):
            mine = getattr(self, k if k != "weights_digest" else "_wdigest")
            assert state[k] == mine, f"stream mismatch on resume: {k}: ckpt={state[k]} now={mine}"
        return int(state["samples_seen"])


class GlobalStreamBatchSampler:
    """``batch_sampler`` for torch DataLoader: yields this rank's list of dataset indices
    per step, starting at ``start_samples``, at a FIXED global batch (never change B in a
    live process: relaunch). Stateless w.r.t. consumption -- the trainer owns
    ``samples_seen`` (the loader prefetches ahead, so a sampler-side cursor would lie).
    """

    def __init__(
        self,
        stream: GlobalStream,
        global_batch: int,
        rank: int,
        world_size: int,
        start_samples: int = 0,
        num_steps: Optional[int] = None,
    ):
        assert global_batch % world_size == 0, (global_batch, world_size)
        self.stream, self.B = stream, int(global_batch)
        self.rank, self.world = int(rank), int(world_size)
        self.start, self.num_steps = int(start_samples), num_steps

    def __len__(self) -> int:
        if self.num_steps is None:
            raise TypeError("unbounded stream")
        return self.num_steps

    def __iter__(self) -> Iterator[List[int]]:
        t = 0
        while self.num_steps is None or t < self.num_steps:
            yield self.stream.rank_batch(self.start + t * self.B, self.B, self.rank, self.world).tolist()
            t += 1
