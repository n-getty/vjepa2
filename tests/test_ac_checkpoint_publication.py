"""WP5: AC checkpoint I/O -- resume source selection, single deserialize, single-pass publication.

Two layers:
  * trainer-level: the REAL app/vjepa_droid/train.py main() on CPU (same harness as
    tests/test_ac_instrumentation.py: tiny encoder/predictor, synthetic loader, world-size-1
    gloo), with a partial unfreeze + EMA + inverse-dynamics head so every piece of resumable
    state (model pair, predictor, optimizer, inv head, epoch, EMA position, unfreeze metadata)
    is exercised;
  * unit-level: app.vjepa_droid.utils.publish_checkpoint with injected save/link failures.

Indexing reminder (memory: csv-epoch-and-checkpoint-filename-use-opposite-indexing):
`e<N>.pt` is written from the 0-indexed loop var and CONTAINS epoch N+1.
"""

import csv
import os

import pytest
import torch
import torch.distributed as dist

import app.vjepa_droid.train as T
import app.vjepa_droid.utils as U
from tests.test_ac_instrumentation import A, BS, CROP, FRAMES, IPE, PATCH, _fake_init_data, _fake_init_video_model


@pytest.fixture(scope="module", autouse=True)
def _pg(tmp_path_factory):
    if not dist.is_initialized():
        f = tmp_path_factory.mktemp("pg") / "store"
        dist.init_process_group("gloo", init_method=f"file://{f}", rank=0, world_size=1)
    yield


def _args(folder, epochs=2, resume=None, save_every_freq=1):
    return {
        "folder": str(folder),
        "meta": {
            "dtype": "float32", "seed": 0, "pretrain_checkpoint": "unused.pt",
            "resume_checkpoint": resume, "save_every_freq": save_every_freq,
        },
        "model": {
            "model_name": "tiny", "pred_depth": 2, "pred_embed_dim": 48, "action_embed_dim": A,
            "unfreeze_last_n": 1,
        },
        "data": {
            "datasets": ["unused"], "dataset_fpcs": [FRAMES], "batch_size": BS, "tubelet_size": 2,
            "fps": 4, "crop_size": CROP, "patch_size": PATCH, "num_workers": 0,
        },
        "data_aug": {},
        "loss": {
            "loss_exp": 1.0, "normalize_reps": True, "auto_steps": 2,
            "inv_dyn_coeff": 0.1, "act_rank_coeff": 0.1, "act_rank_negatives": 1, "act_rank_coherent": True,
        },
        "optimization": {
            "ipe": IPE, "weight_decay": 0.04, "final_weight_decay": 0.04, "epochs": epochs, "anneal": 0,
            "warmup": 1, "start_lr": 1e-4, "lr": 1e-4, "final_lr": 1e-5, "clip_grad": 1.0,
            "enc_lr_scale": 0.1, "ema": [0.99, 0.999],
        },
    }


class _Spy:
    """Counts torch.load / torch.save of training checkpoints and load_pretrained calls."""

    def __init__(self, monkeypatch, save_fail=False):
        self.loads, self.saves, self.pretrained = [], [], 0
        real_load, real_save = torch.load, torch.save

        def _load(f, *a, **k):
            self.loads.append(os.path.basename(str(f)))
            return real_load(f, *a, **k)

        def _save(obj, f, *a, **k):
            if isinstance(obj, dict) and "encoder" in obj:
                self.saves.append(str(f))
                if save_fail:
                    raise OSError(28, "No space left on device")
            return real_save(obj, f, *a, **k)

        def _pretrained(r_path, encoder, predictor, target_encoder, **kw):
            self.pretrained += 1
            return encoder, predictor, target_encoder

        monkeypatch.setattr(torch, "load", _load)
        monkeypatch.setattr(torch, "save", _save)
        monkeypatch.setattr(T, "load_pretrained", _pretrained)


def _run(folder, monkeypatch, save_fail=False, **kw):
    for k in ("VJEPA_EXT_METRICS", "VJEPA_PHASE_TIMING", "VJEPA_AC_SHUFFLE_ACTIONS", "VJEPA_AC_BLIND_ACTIONS",
              "VJEPA_DIST_STRATEGY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(T, "init_video_model", _fake_init_video_model)
    monkeypatch.setattr(T, "init_data", _fake_init_data)
    monkeypatch.setattr(T, "init_ac_data", _fake_init_data)
    monkeypatch.setattr(T.mp, "set_start_method", lambda *a, **k: None)
    spy = _Spy(monkeypatch, save_fail=save_fail)
    os.makedirs(folder, exist_ok=True)
    T.main(_args(folder, **kw))
    monkeypatch.undo()  # restore torch.load/save for the assertions below
    return spy


def _ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _csv_epochs(folder):
    with open(os.path.join(folder, "log_r0.csv")) as f:
        rows = list(csv.reader(f))[1:]
    return [int(r[0]) for r in rows]


def _assert_same_state(a, b):
    for key in ("encoder", "target_encoder", "predictor", "inv_dyn_head"):
        assert a[key].keys() == b[key].keys(), key
        for k in a[key]:
            torch.testing.assert_close(a[key][k], b[key][k], rtol=1e-5, atol=1e-6, msg=f"{key}.{k}")
    for sa, sb in zip(a["opt"]["state"].values(), b["opt"]["state"].values()):
        for k in sa:
            torch.testing.assert_close(sa[k], sb[k], rtol=1e-5, atol=1e-6, msg=f"opt.{k}")
    assert (a["epoch"], a["ema_step"], a["unfreeze_last_n"]) == (b["epoch"], b["ema_step"], b["unfreeze_last_n"])


@pytest.fixture(scope="module")
def continuous(tmp_path_factory):
    """One uninterrupted 2-epoch run: e0.pt (epoch 1), e1.pt + latest.pt (epoch 2)."""
    mp = pytest.MonkeyPatch()
    folder = tmp_path_factory.mktemp("continuous")
    try:
        spy = _run(folder, mp)
    finally:
        mp.undo()
    return folder, spy


# ---------------------------------------------------------------------------
# Resume source selection + single deserialize
# ---------------------------------------------------------------------------


def test_continuous_run_saves_once_per_epoch_and_both_paths_load(continuous):
    folder, spy = continuous
    # One serialization per epoch even though latest and e<N> coincide every epoch.
    assert len(spy.saves) == 2, spy.saves
    latest, e1, e0 = _ck(folder / "latest.pt"), _ck(folder / "e1.pt"), _ck(folder / "e0.pt")
    assert (e0["epoch"], e1["epoch"], latest["epoch"]) == (1, 2, 2)  # e<N> contains epoch N+1
    _assert_same_state(latest, e1)
    assert e0["ema_step"] == IPE and latest["ema_step"] == 2 * IPE
    assert latest["unfreeze_last_n"] == 1 and latest["inv_dyn_head"] is not None
    assert latest["blind_actions"] is False and latest["shuffle_actions"] is False
    assert not [n for n in os.listdir(folder) if ".tmp" in n]


def test_explicit_resume_without_latest_loads_explicit_and_matches_continuous(continuous, tmp_path, monkeypatch):
    src, _ = continuous
    spy = _run(tmp_path, monkeypatch, resume=str(src / "e0.pt"))
    # Started at epoch 2 (the explicit checkpoint), not from the pretrained backbone at epoch 1.
    assert _csv_epochs(tmp_path) == [2] * IPE
    assert spy.loads.count("e0.pt") == 1  # exactly one training-checkpoint deserialize
    assert spy.pretrained == 0  # full restore proven -> pretrained init skipped
    _assert_same_state(_ck(tmp_path / "latest.pt"), _ck(src / "latest.pt"))


def test_auto_resume_from_latest_single_deserialize_matches_continuous(continuous, tmp_path, monkeypatch):
    src, _ = continuous
    import shutil

    shutil.copyfile(src / "e0.pt", tmp_path / "latest.pt")
    spy = _run(tmp_path, monkeypatch)
    assert _csv_epochs(tmp_path) == [2] * IPE
    assert spy.loads.count("latest.pt") == 1
    assert spy.pretrained == 0
    _assert_same_state(_ck(tmp_path / "latest.pt"), _ck(src / "latest.pt"))


def test_invalid_explicit_resume_with_valid_latest_fails_clearly(continuous, tmp_path, monkeypatch):
    src, _ = continuous
    import shutil

    shutil.copyfile(src / "e0.pt", tmp_path / "latest.pt")
    with pytest.raises(FileNotFoundError, match="resume_checkpoint"):
        _run(tmp_path, monkeypatch, resume="does_not_exist.pt")


def test_partial_legacy_checkpoint_keeps_pretrained_init(continuous, tmp_path, monkeypatch):
    src, _ = continuous
    ck = _ck(src / "e0.pt")
    # A legacy checkpoint missing a few predictor keys (still above the 0.9 coverage gate):
    # restore is NOT complete, so the pretrained initialization must still run first.
    drop = [k for k in ck["predictor"] if k.endswith("predictor_norm.bias")]
    assert drop
    for k in drop:
        del ck["predictor"][k]
    torch.save(ck, tmp_path / "latest.pt")
    spy = _run(tmp_path, monkeypatch)
    assert spy.pretrained == 1
    assert spy.loads.count("latest.pt") == 1
    assert _csv_epochs(tmp_path) == [2] * IPE


def test_save_failure_raises_and_keeps_previous_latest_world1(continuous, tmp_path, monkeypatch):
    src, _ = continuous
    import shutil

    shutil.copyfile(src / "e0.pt", tmp_path / "latest.pt")
    before = (tmp_path / "latest.pt").read_bytes()
    with pytest.raises(RuntimeError, match="checkpoint save failed"):
        _run(tmp_path, monkeypatch, save_fail=True)
    assert (tmp_path / "latest.pt").read_bytes() == before
    assert (tmp_path / ".save_failed").exists()
    assert not (tmp_path / "e1.pt").exists()


# ---------------------------------------------------------------------------
# publish_checkpoint unit tests
# ---------------------------------------------------------------------------


def _sd(epoch):
    return {"encoder": {"w": torch.full((4,), float(epoch))}, "epoch": epoch}


def test_publish_links_numbered_and_latest_with_one_serialization(tmp_path):
    calls = []

    def _save(obj, f):
        calls.append(f)
        torch.save(obj, f)

    info = U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"), save_fn=_save)
    assert len(calls) == 1
    assert info["numbered_mode"] == "link"
    assert os.path.samefile(tmp_path / "latest.pt", tmp_path / "e0.pt")
    assert _ck(tmp_path / "latest.pt")["epoch"] == 1 and _ck(tmp_path / "e0.pt")["epoch"] == 1


def test_next_epoch_replacement_never_changes_old_numbered_inode(tmp_path):
    U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"))
    # An external hard link to the old snapshot (frozen2r: final_e31.pt -> e31.pt).
    os.link(tmp_path / "e0.pt", tmp_path / "final_e0.pt")
    ino, data = os.stat(tmp_path / "e0.pt").st_ino, (tmp_path / "e0.pt").read_bytes()
    U.publish_checkpoint(_sd(2), str(tmp_path / "latest.pt"))
    assert os.stat(tmp_path / "e0.pt").st_ino == ino
    assert (tmp_path / "e0.pt").read_bytes() == data == (tmp_path / "final_e0.pt").read_bytes()
    assert _ck(tmp_path / "latest.pt")["epoch"] == 2 and _ck(tmp_path / "e0.pt")["epoch"] == 1


def test_link_failure_falls_back_to_verified_copy(tmp_path):
    def _nolink(a, b):
        raise OSError(95, "Operation not supported")

    info = U.publish_checkpoint(_sd(3), str(tmp_path / "latest.pt"), str(tmp_path / "e2.pt"), link_fn=_nolink)
    assert info["numbered_mode"] == "copy"
    assert not os.path.samefile(tmp_path / "latest.pt", tmp_path / "e2.pt")
    assert (tmp_path / "latest.pt").read_bytes() == (tmp_path / "e2.pt").read_bytes()
    assert not [n for n in os.listdir(tmp_path) if ".tmp" in n]


def test_conflicting_numbered_snapshot_is_preserved_not_overwritten(tmp_path):
    U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"))
    old_ino, old = os.stat(tmp_path / "e0.pt").st_ino, (tmp_path / "e0.pt").read_bytes()
    # Re-trained epoch (resumed from an earlier backup): a different e0.pt.
    info = U.publish_checkpoint(_sd(7), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"))
    assert _ck(tmp_path / "e0.pt")["epoch"] == 7
    kept = info["superseded"]
    assert kept and os.path.basename(kept).startswith("e0.pt.superseded.")
    assert os.stat(kept).st_ino == old_ino and open(kept, "rb").read() == old


def test_interrupted_serialization_keeps_previous_and_publishes_nothing(tmp_path):
    U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"))
    good = (tmp_path / "latest.pt").read_bytes()

    def _torn(obj, f):
        with open(f, "wb") as fh:
            fh.write(b"half")
        raise KeyboardInterrupt  # SIGTERM-like: not an Exception subclass

    with pytest.raises(KeyboardInterrupt):
        U.publish_checkpoint(_sd(2), str(tmp_path / "latest.pt"), str(tmp_path / "e1.pt"), save_fn=_torn)
    assert (tmp_path / "latest.pt").read_bytes() == good
    assert not (tmp_path / "e1.pt").exists()


def test_interrupted_between_numbered_and_latest_publication(tmp_path, monkeypatch):
    U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"))
    real_replace = os.replace

    def _die_on_latest(a, b):
        if os.path.basename(b) == "latest.pt":
            raise KeyboardInterrupt
        return real_replace(a, b)

    monkeypatch.setattr(os, "replace", _die_on_latest)
    with pytest.raises(KeyboardInterrupt):
        U.publish_checkpoint(_sd(2), str(tmp_path / "latest.pt"), str(tmp_path / "e1.pt"))
    monkeypatch.undo()
    # Numbered published first: e1 complete (epoch 2); latest still the previous good one.
    assert _ck(tmp_path / "e1.pt")["epoch"] == 2
    assert _ck(tmp_path / "latest.pt")["epoch"] == 1
    # The retry (after resuming from latest) cleans the stale temp and supersedes e1.
    info = U.publish_checkpoint(_sd(2), str(tmp_path / "latest.pt"), str(tmp_path / "e1.pt"))
    assert info["superseded"] is not None
    assert _ck(tmp_path / "latest.pt")["epoch"] == 2
    assert not [n for n in os.listdir(tmp_path) if ".tmp" in n]


def test_stale_temp_files_are_removed(tmp_path):
    for n in ("latest.pt.tmp.12345", "e4.pt.tmp.999", "latest.pt.tmp"):
        (tmp_path / n).write_bytes(b"stale")
    (tmp_path / "notes.tmp.txt").write_bytes(b"keep")
    U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"))
    assert sorted(os.listdir(tmp_path)) == ["latest.pt", "notes.tmp.txt"]


# ---------------------------------------------------------------------------
# Review round 1
# ---------------------------------------------------------------------------


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file modes")
@pytest.mark.parametrize("nolink", [False, True])
def test_published_files_are_read_only_so_inplace_writers_fail(tmp_path, nolink):
    def _nolink(a, b):
        raise OSError(95, "Operation not supported")

    U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"),
                         link_fn=_nolink if nolink else None)
    snap = (tmp_path / "e0.pt").read_bytes()
    for name in ("latest.pt", "e0.pt"):
        with pytest.raises(PermissionError):
            open(tmp_path / name, "r+b")
    # Operator rollback the wrong way (in place) fails loudly; e0.pt unchanged.
    (tmp_path / "other.pt").write_bytes(b"rollback")
    import shutil

    with pytest.raises(PermissionError):
        shutil.copyfile(tmp_path / "other.pt", tmp_path / "latest.pt")
    assert (tmp_path / "e0.pt").read_bytes() == snap
    # The next publication still replaces the read-only latest.pt.
    U.publish_checkpoint(_sd(2), str(tmp_path / "latest.pt"))
    assert _ck(tmp_path / "latest.pt")["epoch"] == 2 and (tmp_path / "e0.pt").read_bytes() == snap


def test_superseded_files_are_counted_not_deleted(tmp_path):
    U.publish_checkpoint(_sd(1), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"))
    info = U.publish_checkpoint(_sd(2), str(tmp_path / "latest.pt"), str(tmp_path / "e0.pt"))
    assert info["superseded_count"] == 1 and info["superseded_bytes"] > 0
    info = U.publish_checkpoint(_sd(3), str(tmp_path / "latest.pt"))
    assert info["superseded_count"] == 1  # still there, still reported


def test_explicit_resume_beside_a_different_latest_fails_closed(tmp_path):
    torch.save(_sd(1), tmp_path / "latest.pt")
    torch.save(_sd(2), tmp_path / "e5.pt")
    with pytest.raises(RuntimeError, match="resume_checkpoint: null"):
        U.resolve_resume_source(str(tmp_path), "e5.pt")
    # Same file under the explicit name is not a conflict.
    assert U.resolve_resume_source(str(tmp_path), "latest.pt") == (str(tmp_path / "latest.pt"), "explicit")
    assert U.resolve_resume_source(str(tmp_path), None) == (str(tmp_path / "latest.pt"), "latest")
    os.unlink(tmp_path / "latest.pt")
    assert U.resolve_resume_source(str(tmp_path), "e5.pt") == (str(tmp_path / "e5.pt"), "explicit")
    assert U.resolve_resume_source(str(tmp_path), None) == (None, "fresh")


def test_trainer_fails_closed_on_explicit_plus_different_latest(continuous, tmp_path, monkeypatch):
    src, _ = continuous
    import shutil

    shutil.copyfile(src / "e1.pt", tmp_path / "latest.pt")
    with pytest.raises(RuntimeError, match="resume_checkpoint"):
        _run(tmp_path, monkeypatch, resume=str(src / "e0.pt"))
    assert not (tmp_path / "log_r0.csv").exists() or _csv_epochs(tmp_path) == []


def test_save_dict_construction_error_reaches_the_vote(continuous, tmp_path, monkeypatch):
    src, _ = continuous
    import shutil

    shutil.copyfile(src / "e0.pt", tmp_path / "latest.pt")

    def _bad_state_dict(self):
        raise OSError("state_dict exploded")

    monkeypatch.setattr(torch.optim.AdamW, "state_dict", _bad_state_dict)
    with pytest.raises(RuntimeError, match="checkpoint save failed"):
        _run(tmp_path, monkeypatch)
    assert (tmp_path / ".save_failed").exists()


# -- HSDP optimizer shards tied to their main file by a generation id (logic level, world 1) --


def _opt():
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
    lin(torch.randn(4, 3)).sum().backward()
    opt.step()
    return lin, opt


def test_optshard_generation_roundtrip_and_mismatch_refused(tmp_path):
    _, opt = _opt()
    gen = U.new_generation(epoch=3, device=torch.device("cpu"))
    U.save_optim_shard(opt, str(tmp_path), gen, pinned=False)
    _, fresh = _opt()
    fresh.state.clear()
    U.load_optim_shard(fresh, str(tmp_path / "latest.pt"), gen, device=torch.device("cpu"))
    for a, b in zip(opt.state_dict()["state"].values(), fresh.state_dict()["state"].values()):
        assert torch.equal(a["exp_avg"], b["exp_avg"])
    with pytest.raises(RuntimeError, match="generation"):
        U.load_optim_shard(fresh, str(tmp_path / "latest.pt"), "3:deadbeef", device=torch.device("cpu"))


def test_optshard_prune_keeps_current_and_pinned_generations(tmp_path):
    _, opt = _opt()
    cpu = torch.device("cpu")
    g1, g2, g3 = (U.new_generation(epoch=e, device=cpu) for e in (1, 2, 3))
    U.save_optim_shard(opt, str(tmp_path), g1, pinned=True)  # numbered snapshot e0.pt references g1
    U.save_optim_shard(opt, str(tmp_path), g2, pinned=False)
    U.save_optim_shard(opt, str(tmp_path), g3, pinned=False)
    U.prune_optim_shard_generations(str(tmp_path), keep=g3)
    left = sorted(os.listdir(tmp_path / "optshards"))
    assert left == sorted([U.generation_dirname(g1), U.generation_dirname(g3)])
