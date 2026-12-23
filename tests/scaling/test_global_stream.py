import numpy as np
import pytest

from src.datasets.global_stream import GlobalStream, GlobalStreamBatchSampler
from src.utils.sample_schedule import ScheduleConfig, state, thresholds

N = 10_000


def run_stream(stream, total, world, B, relaunch_every=None, start=0):
    """Emulate a run: per step every rank takes its slice; concatenate rank slices in
    rank order. Optionally 'relaunch' (rebuild samplers from samples_seen) every k clips."""
    out, s = [], start
    next_relaunch = start + relaunch_every if relaunch_every else None
    while s < total:
        out.append(np.concatenate([stream.rank_batch(s, B, r, world) for r in range(world)]))
        s += B
        if next_relaunch is not None and s >= next_relaunch:
            stream = GlobalStream(stream.n, seed=stream.seed, weights=stream.weights)  # fresh process
            next_relaunch += relaunch_every
    return np.concatenate(out)


def test_stream_identical_across_world_sizes_with_relaunches():
    # B=48 divides worlds 4/8/16; relaunch every ~1k samples
    ref = run_stream(GlobalStream(N, seed=3), 9600, 4, 48)
    for w in (8, 16):
        got = run_stream(GlobalStream(N, seed=3), 9600, w, 48, relaunch_every=1000)
        np.testing.assert_array_equal(ref, got)
    np.testing.assert_array_equal(ref, GlobalStream(N, seed=3).indices(0, len(ref)))


def test_no_repeats_no_skips_within_epoch():
    s = GlobalStream(N, seed=1)
    seen = run_stream(s, 9984, 16, 96, relaunch_every=1000)
    assert len(seen) == len(set(seen.tolist())) == 9984
    # finish the epoch with the remaining positions: every index exactly once
    full = s.indices(0, N)
    assert sorted(full.tolist()) == list(range(N))


def test_epoch_boundary_continues_into_next_epoch():
    s = GlobalStream(N, seed=2)
    a = s.indices(N - 10, 20)
    np.testing.assert_array_equal(a[:10], s.epoch_indices(0)[-10:])
    np.testing.assert_array_equal(a[10:], s.epoch_indices(1)[:10])
    assert not np.array_equal(s.epoch_indices(0), s.epoch_indices(1))
    assert not np.array_equal(GlobalStream(N, seed=2).epoch_indices(0), GlobalStream(N, seed=9).epoch_indices(0))


def test_batch_switches_with_relaunch_preserve_global_stream():
    """B follows the schedule (48->96->192->384) and the width follows B; the global
    stream must equal a single-B reference stream."""
    cfg = ScheduleConfig.from_dict({"thresholds": [1000, 3000, 6000]})
    thr = thresholds(cfg)
    stream = GlobalStream(N, seed=5)
    total, s, got = 12 * 384, 0, []
    while s < total:
        B = state(s, cfg)["B"]
        world = B // 12  # 12 tiles/node, bs=1 -> world == B on real HW; use B//12 ranks of bs=12
        seg_end = min([t for t in thr if t > s] + [total])
        steps = max(1, -(-(seg_end - s) // B))  # final segment may overshoot total
        for _ in range(steps):
            got.append(np.concatenate([stream.rank_batch(s, B, r, world) for r in range(world)]))
            s += B
        stream = GlobalStream(N, seed=5)  # relaunch
        assert s in thr or s >= total  # every mid-run switch lands exactly on a threshold
    got = np.concatenate(got)
    np.testing.assert_array_equal(got, GlobalStream(N, seed=5).indices(0, len(got)))


def test_resume_mid_epoch_via_state_dict():
    s = GlobalStream(N, seed=7)
    st = s.state_dict(4321)
    assert (st["epoch"], st["cursor"]) == (0, 4321)
    pos = GlobalStream(N, seed=7).check_state(st)
    np.testing.assert_array_equal(
        GlobalStream(N, seed=7).indices(pos, 100), s.indices(4321, 100)
    )
    with pytest.raises(AssertionError):
        GlobalStream(N, seed=8).check_state(st)
    with pytest.raises(AssertionError):
        GlobalStream(N, seed=7, weights=np.ones(N) + np.arange(N)).check_state(st)


def test_weighted_stream_world_invariant_and_proportional():
    w = np.ones(N)
    w[:100] = 50.0  # oversampled mixture component
    ref = run_stream(GlobalStream(N, seed=4, weights=w), 9600, 4, 48)
    got = run_stream(GlobalStream(N, seed=4, weights=w), 9600, 16, 48, relaunch_every=1000)
    np.testing.assert_array_equal(ref, got)
    frac_hot = (GlobalStream(N, seed=4, weights=w).indices(0, 200_000) < 100).mean()
    assert frac_hot == pytest.approx(w[:100].sum() / w.sum(), rel=0.03)


def test_batch_sampler_matches_stream_and_resumes():
    s = GlobalStream(N, seed=0)
    world, B = 8, 96
    samplers = [GlobalStreamBatchSampler(s, B, r, world, num_steps=5) for r in range(world)]
    assert len(samplers[0]) == 5
    steps = [list(zip(*[iter(sm) for sm in samplers]))]
    flat = np.concatenate([np.concatenate([np.asarray(b) for b in step]) for step in steps[0]])
    np.testing.assert_array_equal(flat, s.indices(0, 5 * B))
    resumed = GlobalStreamBatchSampler(s, B, 3, world, start_samples=2 * B)
    it = iter(resumed)
    np.testing.assert_array_equal(next(it), s.rank_batch(2 * B, B, 3, world))


def test_torch_dataloader_integration():
    torch = pytest.importorskip("torch")

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return N

        def __getitem__(self, i):
            return i

    s = GlobalStream.from_dataset(DS(), seed=1)
    dl = torch.utils.data.DataLoader(
        DS(), batch_sampler=GlobalStreamBatchSampler(s, 48, 1, 4, num_steps=3), num_workers=0
    )
    got = [b.tolist() for b in dl]
    assert got == [s.rank_batch(t * 48, 48, 1, 4).tolist() for t in range(3)]
