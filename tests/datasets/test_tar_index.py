"""WP-TARINDEX: tar-header index + random-access dataset + GlobalStream invariance (synthetic tars, stub decoder)."""
import io
import os
import tarfile

import numpy as np
import pytest

from src.datasets import tar_index as ti
from src.datasets.global_stream import GlobalStream, GlobalStreamBatchSampler


def _make_tars(root, n_shards=3, per_shard=7, with_label=True):
    paths, payloads = [], {}
    for s in range(n_shards):
        p = os.path.join(root, f"shard_{s:03d}.tar")
        with tarfile.open(p, "w") as tf:
            for j in range(per_shard):
                key = f"s{s}_{j:03d}"
                body = (f"VIDEO-{key}-" * (50 + 13 * j)).encode()
                payloads[key] = body
                for ext, data in (("json", b'{"a": 1}'), ("mp4", body)) + ((("cls", str(j).encode()),) if with_label else ()):
                    info = tarfile.TarInfo(f"{key}.{ext}")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
        paths.append(p)
    return paths, payloads


class StubDecoder:
    """Stands in for VideoDecoder: returns the raw bytes so the test sees which member was read."""

    def __init__(self, bad=()):
        self.bad = set(bad)

    def decode(self, sample, fpc, source_name=None):
        if sample["__key__"] in self.bad:
            return None
        return sample["mp4"], int(sample["cls"]) if "cls" in sample else 0, fpc


@pytest.fixture()
def corpus(tmp_path):
    paths, payloads = _make_tars(str(tmp_path))
    idx = str(tmp_path / "idx.npz")
    stats = ti.build_index(paths, idx, workers=2, progress_every=0)
    return paths, payloads, idx, stats


def test_index_roundtrip(corpus):
    paths, payloads, idx, stats = corpus
    assert stats["n_samples"] == 21 and stats["n_shards"] == 3 and stats["n_shards_failed"] == 0
    arrays, meta = ti.load_index(idx)
    assert meta["n_samples"] == 21
    assert [str(s) for s in arrays["shard_paths"]] == paths  # input order, not finish order
    assert sorted(k.decode() for k in arrays["key"]) == sorted(payloads)
    assert arrays["v_off"].dtype == np.int64 and (arrays["v_off"] % 512 == 0).all()  # tar data is block aligned


def test_random_access_returns_the_right_member(corpus):
    paths, payloads, idx, _ = corpus
    ds = ti.TarIndexedVideoDataset([idx], dataset_fpcs=[4], fps=4, decoder=StubDecoder())
    assert len(ds) == 21
    rng = np.random.default_rng(0)
    for i in rng.permutation(len(ds)):
        body, label, fpc = ds[int(i)]
        key = ds._key[i].decode()
        assert body == payloads[key] and fpc == 4
        assert label == int(key.split("_")[1])  # label member read from the right offset


def test_label_free_shards_default_label(tmp_path):
    paths, payloads = _make_tars(str(tmp_path), n_shards=1, per_shard=3, with_label=False)
    idx = str(tmp_path / "i.npz")
    ti.build_index(paths, idx, workers=1, progress_every=0)
    ds = ti.TarIndexedVideoDataset([idx], dataset_fpcs=[2], fps=4, decoder=StubDecoder())
    assert [ds[i][1] for i in range(3)] == [0, 0, 0]


def test_header_scan_never_reads_payload(tmp_path):
    paths, _ = _make_tars(str(tmp_path), n_shards=1, per_shard=20)
    size = os.path.getsize(paths[0])
    read_bytes = []

    class Counting(io.FileIO):
        def readinto(self, b):
            n = super().readinto(b)
            read_bytes.append(n)
            return n

    r = ti.scan_tar(paths[0], opener=lambda p: Counting(p, "rb"))
    assert len(r["key"]) == 20
    payload_total = int(r["v_size"].sum())
    # headers are 512 B per member (60 members); payload bytes would add >= payload_total
    assert sum(read_bytes) < size - payload_total + 4096, (sum(read_bytes), size, payload_total)
    assert sum(read_bytes) <= 60 * 512 + 4096


def test_undecodable_clip_falls_back_deterministically_and_is_counted(corpus):
    _, payloads, idx, _ = corpus
    probe = ti.TarIndexedVideoDataset([idx], dataset_fpcs=[4], fps=4, decoder=StubDecoder())
    bad_key = probe._key[5].decode()
    ds = ti.TarIndexedVideoDataset([idx], dataset_fpcs=[4], fps=4, decoder=StubDecoder(bad=[bad_key]))
    a, b = ds[5], ds[5]
    assert a[0] == b[0] == payloads[probe._key[6].decode()]  # next valid index, same every call
    assert ds.stats() == dict(ok=2, fallback=2, exhausted=0)
    allbad = ti.TarIndexedVideoDataset([idx], dataset_fpcs=[4], fps=4,
                                       decoder=StubDecoder(bad=[k.decode() for k in probe._key]))
    with pytest.raises(RuntimeError):
        allbad[0]
    assert allbad.stats()["exhausted"] == 1


def test_weights_and_multi_index(corpus, tmp_path):
    _, _, idx, _ = corpus
    meta = ti.subset_index(idx, str(tmp_path / "q.npz"), 0.25, seed=0)
    assert meta["n_samples"] == round(21 * 0.25)
    ds = ti.TarIndexedVideoDataset([idx, str(tmp_path / "q.npz")], datasets_weights=[0.75, 0.25],
                                   dataset_fpcs=[4], fps=4, decoder=StubDecoder())
    assert len(ds) == 21 + 5 and len(ds.sample_weights) == len(ds)
    assert np.isclose(sum(ds.sample_weights), 1.0)
    # deterministic subset: same call, same indices
    ti.subset_index(idx, str(tmp_path / "q2.npz"), 0.25, seed=0)
    a, _ = ti.load_index(str(tmp_path / "q.npz"))
    b, _ = ti.load_index(str(tmp_path / "q2.npz"))
    assert (a["v_off"] == b["v_off"]).all()


@pytest.mark.parametrize("weighted", [False, True])
def test_global_stream_identical_across_world_sizes_and_relaunches(corpus, weighted):
    _, payloads, idx, _ = corpus
    ds = ti.TarIndexedVideoDataset([idx], datasets_weights=[1.0] if weighted else None,
                                   dataset_fpcs=[4], fps=4, decoder=StubDecoder())
    B, steps = 16, 9

    def run(world, start=0, nsteps=steps):
        stream = GlobalStream.from_dataset(ds, seed=3, epoch_length=ds.__len__())
        per_rank = [list(GlobalStreamBatchSampler(stream, B, r, world, start_samples=start, num_steps=nsteps))
                    for r in range(world)]
        out = []  # reassemble the global stream: step t = rank0 slice ++ rank1 slice ++ ...
        for t in range(nsteps):
            for r in range(world):
                out += [ds._key[i].decode() for i in per_rank[r][t]]
        return out

    ref = run(4)
    assert len(ref) == B * steps
    assert run(8) == ref and run(16) == ref
    # relaunch at a different world size mid-run: seek to samples_seen
    half = 4
    assert run(4, nsteps=half) + run(8, start=half * B, nsteps=steps - half) == ref
    assert run(16, start=half * B, nsteps=steps - half) == ref[half * B:]
    # and the content served for those indices is the right member
    i0 = GlobalStream.from_dataset(ds, seed=3, epoch_length=len(ds)).indices(0, 1)[0]
    assert ds[int(i0)][0] == payloads[ds._key[i0].decode()]


def test_dataset_survives_spawn_workers_after_use(corpus):
    import multiprocessing as mp

    import torch

    _, payloads, idx, _ = corpus
    prev = mp.get_start_method(allow_none=True)
    mp.set_start_method("spawn", force=True)  # the Aurora launcher's default; objects must be built under it
    try:
        ds = ti.TarIndexedVideoDataset([idx], dataset_fpcs=[4], fps=4, decoder=StubDecoder())
        ds[0]  # populates the fd cache (a lock + open fds), which must not be pickled into the worker
        dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=1, sampler=[3, 5])
        got = [b for b, _, _ in dl]
    finally:
        mp.set_start_method(prev, force=True)
    assert got == [payloads[ds._key[i].decode()] for i in (3, 5)]
