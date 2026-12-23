"""Random access into existing WebDataset tar shards, with no extraction or copy (JEPA scaling v3, WP-TARINDEX).

``build_index`` scans tar HEADERS only (seek past every payload) and writes a compact ``.npz`` of
(shard id, member byte offset, size, sample key, ...). ``TarIndexedVideoDataset`` then serves
``dataset[i]`` with one ``pread`` per sample, decoded by the SAME ``VideoDecoder`` the WebDataset path uses.
Because it is a map-style dataset with ``__len__`` and ``sample_weights``, ``GlobalStream.from_dataset``
gives a world-size-invariant, seekable stream over the corpus (the resampled WDS path cannot).
"""

import json
import multiprocessing as mp
import os
import tarfile
import threading
from collections import OrderedDict
from logging import getLogger

import numpy as np
import torch

logger = getLogger()

VIDEO_EXTS = ("mp4", "avi", "mov", "webm", "mkv", "flv")
LABEL_EXTS = ("cls", "txt", "label")
INDEX_VERSION = 1
MAX_FAILED_SAMPLE_RETRIES = max(1, int(os.environ.get("VJEPA2_MAX_FAILED_SAMPLE_RETRIES", "32")))


# --------------------------------------------------------------------------- header-only scan
def _split_key(name):
    d, base = os.path.split(name)
    stem, _, ext = base.partition(".")
    return (os.path.join(d, stem) if d else stem), ext.lower()


def scan_tar(path, opener=None):
    """Header-only scan of one tar: seeks past every payload and never reads one.

    Returns dict of arrays for the samples that have a video member (WDS grouping: key = path up to the first
    dot of the basename). ``opener(path)`` must return an unbuffered binary file object (injectable for tests).
    """
    opener = opener or (lambda p: open(p, "rb", buffering=0))
    rows = {}  # key -> [v_off, v_size, ext, l_off, l_size]
    order = []
    n_members = 0
    with opener(path) as f, tarfile.open(fileobj=f, mode="r:") as tf:
        while True:
            ti = tf.next()
            if ti is None:
                break
            tf.members.clear()
            if not ti.isfile():
                continue
            n_members += 1
            key, ext = _split_key(ti.name)
            if ext in VIDEO_EXTS:
                r = rows.get(key)
                if r is None:
                    r = rows[key] = [-1, 0, "", -1, 0]
                    order.append(key)
                elif r[0] >= 0:
                    continue  # duplicate video member for one key: keep the first
                r[0], r[1], r[2] = ti.offset_data, ti.size, ext
            elif ext in LABEL_EXTS or ext == "label.txt":
                r = rows.get(key)
                if r is None:
                    r = rows[key] = [-1, 0, "", -1, 0]
                    order.append(key)
                r[3], r[4] = ti.offset_data, ti.size
    keys = [k for k in order if rows[k][0] >= 0]
    n_no_video = len(order) - len(keys)
    return dict(
        key=np.array([k.encode() for k in keys], dtype="S"),
        v_off=np.array([rows[k][0] for k in keys], dtype=np.int64),
        v_size=np.array([rows[k][1] for k in keys], dtype=np.int64),
        ext=np.array([rows[k][2].encode() for k in keys], dtype="S4"),
        l_off=np.array([rows[k][3] for k in keys], dtype=np.int64),
        l_size=np.array([rows[k][4] for k in keys], dtype=np.int32),
        n_members=n_members,
        n_no_video=n_no_video,
    )


def _scan_worker(path):
    try:
        return path, scan_tar(path), None
    except Exception as e:  # a bad shard is reported, never silently dropped
        return path, None, repr(e)


def list_shards(root):
    root = str(root)
    if os.path.isfile(root):
        return [root]
    out = []
    for dp, _, fns in os.walk(root):
        out += [os.path.join(dp, f) for f in fns if f.endswith(".tar")]
    return sorted(out)


def build_index(shards, out_path, workers=32, progress_every=100):
    """Parallel header-only scan of ``shards`` -> ``out_path`` (.npz). Returns a stats dict."""
    import time

    shards = [str(s) for s in shards]
    t0 = time.time()
    results, errors = {}, {}
    ctx = mp.get_context("fork")
    with ctx.Pool(max(1, min(workers, len(shards)))) as pool:
        for i, (p, r, err) in enumerate(pool.imap_unordered(_scan_worker, shards, chunksize=1), 1):
            if err:
                errors[p] = err
            else:
                results[p] = r
            if progress_every and i % progress_every == 0:
                logger.info("indexed %d/%d shards (%.0fs)", i, len(shards), time.time() - t0)
    ok = [s for s in shards if s in results]  # deterministic order = input order, independent of finish order
    cat = lambda k, dt: np.concatenate([results[s][k] for s in ok]) if ok else np.empty(0, dtype=dt)
    counts = [len(results[s]["key"]) for s in ok]
    arrays = dict(
        shard_paths=np.array(ok, dtype="U"),
        shard_id=np.repeat(np.arange(len(ok), dtype=np.int32), counts),
        key=cat("key", "S1"),
        v_off=cat("v_off", np.int64),
        v_size=cat("v_size", np.int64),
        ext=cat("ext", "S4"),
        l_off=cat("l_off", np.int64),
        l_size=cat("l_size", np.int32),
    )
    stats = dict(
        version=INDEX_VERSION,
        n_shards=len(ok),
        n_shards_failed=len(errors),
        failed_shards=errors,
        n_samples=int(sum(counts)),
        n_members=int(sum(results[s]["n_members"] for s in ok)),
        n_no_video=int(sum(results[s]["n_no_video"] for s in ok)),
        total_video_bytes=int(arrays["v_size"].sum()),
        scan_seconds=round(time.time() - t0, 1),
    )
    save_index(out_path, arrays, stats)
    return stats


def save_index(out_path, arrays, stats):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = f"{out_path}.tmp.{os.getpid()}.npz"
    np.savez(tmp, meta=np.array(json.dumps(stats)), **arrays)
    os.replace(tmp, out_path)


def load_index(path):
    z = np.load(path, allow_pickle=False)
    arrays = {k: z[k] for k in z.files if k != "meta"}
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return arrays, meta


def subset_index(src, dst, frac, seed=0):
    """Write a deterministic ``frac`` subset of ``src`` as its own index file (sorted indices; depends only on
    (n, frac, seed)). Used by the repetition control: same shards, 1/frac fewer unique clips."""
    arrays, meta = load_index(src)
    n = len(arrays["key"])
    k = max(1, int(round(n * frac)))
    sel = np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))
    per = {k_: (v[sel] if k_ != "shard_paths" else v) for k_, v in arrays.items()}
    meta = dict(meta, subset_of=os.path.abspath(src), subset_frac=frac, subset_seed=seed, n_samples=int(k))
    save_index(dst, per, meta)
    return meta


# --------------------------------------------------------------------------- dataset
class _FDCache:
    """Per-process LRU of open fds; reopened after fork so workers never share an fd offset (pread has none anyway)."""

    def __init__(self, size=64):
        self.size, self._pid, self._fds = size, None, OrderedDict()
        self._lock = threading.Lock()

    def __getstate__(self):
        return {"size": self.size}

    def __setstate__(self, state):
        self.__init__(state["size"])

    def get(self, path):
        with self._lock:
            if self._pid != os.getpid():
                self._fds, self._pid = OrderedDict(), os.getpid()
            fd = self._fds.pop(path, None)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                while len(self._fds) >= self.size:
                    os.close(self._fds.popitem(last=False)[1])
            self._fds[path] = fd
            return fd


def pread_exact(fd, size, offset):
    chunks, got = [], 0
    while got < size:
        b = os.pread(fd, size - got, offset + got)
        if not b:
            raise EOFError(f"short read: wanted {size} at {offset}, got {got}")
        chunks.append(b)
        got += len(b)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


class TarIndexedVideoDataset(torch.utils.data.Dataset):
    """Map-style dataset over tar shards via an index built by ``build_index``.

    ``index_paths`` is a list of .npz files (one per source, like ``datasets`` CSVs for VideoDataset);
    ``datasets_weights`` (optional, same length) gives ``sample_weights`` = w_d / n_d exactly as VideoDataset.
    Decoding goes through ``webdataset.VideoDecoder`` (same fps / frames-per-clip / crop / black-clip semantics).
    Undecodable clips fall back deterministically to the next index (i+1, i+2, ... mod n) and are COUNTED
    (``stats()``), never silently dropped; after MAX_FAILED_SAMPLE_RETRIES a RuntimeError is raised.
    """

    def __init__(
        self,
        index_paths,
        datasets_weights=None,
        frames_per_clip=16,
        dataset_fpcs=None,
        frame_step=None,
        duration=None,
        fps=None,
        num_clips=1,
        random_clip_sampling=True,
        allow_clip_overlap=False,
        filter_short_videos=False,
        filter_long_videos=int(1e9),
        transform=None,
        shared_transform=None,
        min_clip_std=None,
        fd_cache_size=64,
        decoder=None,
    ):
        if isinstance(index_paths, (str, os.PathLike)):
            index_paths = [index_paths]
        self.index_paths = [str(p) for p in index_paths]
        self.datasets_weights = datasets_weights
        if datasets_weights is not None and len(datasets_weights) != len(self.index_paths):
            raise ValueError("datasets_weights must match the number of index files")
        self.dataset_fpcs = list(dataset_fpcs) if dataset_fpcs else [frames_per_clip] * len(self.index_paths)
        if len(self.dataset_fpcs) == 1 and len(self.index_paths) > 1:
            self.dataset_fpcs = self.dataset_fpcs * len(self.index_paths)
        if len(self.dataset_fpcs) != len(self.index_paths):
            raise ValueError("dataset_fpcs must match the number of index files")

        cols = {k: [] for k in ("shard_id", "key", "v_off", "v_size", "ext", "l_off", "l_size", "dataset_idx")}
        shard_paths, self.num_samples_per_dataset, self.index_meta = [], [], []
        for d, p in enumerate(self.index_paths):
            arrays, meta = load_index(p)
            n = len(arrays["key"])
            cols["shard_id"].append(arrays["shard_id"] + len(shard_paths))
            for k in ("key", "v_off", "v_size", "ext", "l_off", "l_size"):
                cols[k].append(arrays[k])
            cols["dataset_idx"].append(np.full(n, d, dtype=np.int16))
            shard_paths += [str(s) for s in arrays["shard_paths"]]
            self.num_samples_per_dataset.append(n)
            self.index_meta.append(meta)
        for k, v in cols.items():
            setattr(self, f"_{k}", np.concatenate(v))
        self._shard_paths = shard_paths

        self.sample_weights = None
        if datasets_weights is not None:
            self.sample_weights = []
            for dw, ns in zip(datasets_weights, self.num_samples_per_dataset):
                self.sample_weights += [dw / ns] * ns

        if decoder is None:
            from src.datasets.webdataset import VideoDecoder

            kw = {} if min_clip_std is None else dict(min_clip_std=min_clip_std)
            # VideoDecoder demands exactly one of (fps, duration, frame_step).
            if fps is not None or duration is not None:
                frame_step = None
            elif frame_step is None:
                frame_step = 4
            decoder = VideoDecoder(
                frames_per_clip=max(self.dataset_fpcs),
                frame_step=frame_step,
                duration=duration,
                fps=fps,
                num_clips=num_clips,
                random_clip_sampling=random_clip_sampling,
                allow_clip_overlap=allow_clip_overlap,
                filter_short_videos=filter_short_videos,
                filter_long_videos=filter_long_videos,
                transform=transform,
                shared_transform=shared_transform,
                **kw,
            )
        self.decoder = decoder
        self._fds = _FDCache(fd_cache_size)
        self._counters = mp.Array("q", 3)  # ok, fallback, exhausted (shared across DataLoader workers)

    def __len__(self):
        return len(self._key)

    def stats(self):
        with self._counters.get_lock():
            ok, fb, ex = self._counters[:]
        return dict(ok=ok, fallback=fb, exhausted=ex)

    def read_sample(self, index):
        """The WebDataset-style sample dict for ``index`` (raw payload bytes via pread)."""
        i = int(index)
        fd = self._fds.get(self._shard_paths[self._shard_id[i]])
        ext = self._ext[i].decode()
        sample = {ext: pread_exact(fd, int(self._v_size[i]), int(self._v_off[i])), "__key__": self._key[i].decode()}
        if self._l_off[i] >= 0:
            sample["cls"] = pread_exact(fd, int(self._l_size[i]), int(self._l_off[i]))
        return sample

    def __getitem__(self, index):
        n = len(self)
        original = int(index)
        tried = []
        for attempt in range(MAX_FAILED_SAMPLE_RETRIES):
            i = (original + attempt) % n
            out = None
            try:
                sample = self.read_sample(i)
                d = int(self._dataset_idx[i])
                out = self.decoder.decode(sample, self.dataset_fpcs[d], source_name=os.path.basename(self.index_paths[d]))
            except Exception as e:
                logger.warning("tar-index read/decode error idx=%d: %r", i, e)
            if out is not None:
                with self._counters.get_lock():
                    self._counters[0] += 1
                    if attempt:
                        self._counters[1] += 1
                if attempt:
                    logger.warning(
                        "tar-index fallback: idx=%d undecodable, served idx=%d (attempt %d)", original, i, attempt
                    )
                return out
            tried.append(self._key[i].decode())
        with self._counters.get_lock():
            self._counters[2] += 1
        raise RuntimeError(
            f"Failed to load tar-indexed sample after {MAX_FAILED_SAMPLE_RETRIES} attempts "
            f"(original_index={original}, keys={tried[:4]}...)"
        )


def make_tarindexed_dataset(
    index_paths,
    batch_size,
    frames_per_clip=16,
    dataset_fpcs=None,
    frame_step=None,
    duration=None,
    fps=None,
    num_clips=1,
    random_clip_sampling=True,
    allow_clip_overlap=False,
    filter_short_videos=False,
    filter_long_videos=int(1e9),
    transform=None,
    shared_transform=None,
    datasets_weights=None,
    collator=None,
    num_workers=10,
    pin_mem=True,
    persistent_workers=True,
    world_size=1,
    rank=0,
    min_clip_std=None,
    global_stream_cfg=None,
):
    """Sample-mode loader only: returns ``(dataset, loader, stream)`` like VideoDataset's global_stream branch."""
    if global_stream_cfg is None:
        raise ValueError("TarIndexedDataset is sample-mode only (needs global_stream_cfg / opt.schedule: sample)")
    from src.datasets.global_stream import GlobalStream, GlobalStreamBatchSampler

    dataset = TarIndexedVideoDataset(
        index_paths=index_paths,
        datasets_weights=datasets_weights,
        frames_per_clip=frames_per_clip,
        dataset_fpcs=dataset_fpcs,
        frame_step=frame_step,
        duration=duration,
        fps=fps,
        num_clips=num_clips,
        random_clip_sampling=random_clip_sampling,
        allow_clip_overlap=allow_clip_overlap,
        filter_short_videos=filter_short_videos,
        filter_long_videos=filter_long_videos,
        transform=transform,
        shared_transform=shared_transform,
        min_clip_std=min_clip_std,
    )
    gcfg = dict(global_stream_cfg)
    stream = GlobalStream.from_dataset(dataset, seed=gcfg.get("seed", 0), epoch_length=gcfg.get("epoch_length"))
    batch_sampler = GlobalStreamBatchSampler(
        stream,
        gcfg["global_batch"],
        rank,
        world_size,
        start_samples=gcfg.get("start_samples", 0),
        num_steps=gcfg.get("num_steps"),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=collator,
        batch_sampler=batch_sampler,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0) and persistent_workers,
    )
    logger.info(
        "TarIndexedDataset: %d samples from %d index file(s), %d shards", len(dataset), len(dataset.index_paths),
        len(dataset._shard_paths),
    )
    return dataset, loader, stream
