"""HSDP partial unfreeze must shard ONLY the trainable tail.

Context: `evals/video_classification_frozen/eval.py` used to refuse
`VJEPA_DIST_STRATEGY=hsdp` whenever `encoder_unfreeze_last_n < total_blocks`,
falling back to DDP, because mixed frozen/trainable params inside one FSDP
flat-param unit pay a full-model gradient buffer for a partial-model reduce
(FSDP's own `_validate_frozen_params` warns about this). The fix hands the
frozen blocks to FSDP as `ignored_modules`.

The failure this guards against is silent: a mis-specified wrap still runs and
still produces a loss curve, it just trains the wrong parameter set or reduces
gradients that should not exist. So we assert on the trainable set and on where
gradients actually land, not merely that construction succeeded.

Requires a real accelerator: FSDP raises "needs a non-CPU accelerator device"
on CPU, so this cannot run on a login node.
"""

import pytest
import torch
import torch.nn as nn

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()) and not torch.cuda.is_available(),
    reason="FSDP requires a non-CPU accelerator; run on a compute node",
)

N_UNFROZEN = 4
N_BLOCKS = 12
DIM = 32


class _Blk(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, d)
        self.n = nn.LayerNorm(d)

    def forward(self, x):
        return x + self.fc(self.n(x))


class _Enc(nn.Module):
    """Minimal stand-in with the same shape eval.py's encoder_block_list sees."""

    def __init__(self, d=DIM, nb=N_BLOCKS):
        super().__init__()
        self.patch = nn.Linear(d, d)
        self.blocks = nn.ModuleList([_Blk(d) for _ in range(nb)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        x = self.patch(x)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


def _device():
    return "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cuda"


@pytest.fixture()
def dist_1rank():
    """A 1-rank PG whose backend matches the DEVICE the params live on.

    A gloo PG with XPU tensors raises "No backend type associated with device
    type xpu" the moment FSDP's post-backward hook all-reduces the flat param --
    which looks like a wrap failure but is purely a harness mistake. Use xccl on
    XPU / nccl on CUDA so the collective has a backend.
    """
    import os

    import torch.distributed as dist

    if dist.is_initialized():
        yield
        return

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29799")
    if _device() == "xpu":
        torch.xpu.set_device(0)
        backend = "xccl" if dist.is_xccl_available() else "ccl"
    else:
        torch.cuda.set_device(0)
        backend = "nccl"
    dist.init_process_group(backend=backend, rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def _freeze_all_but_tail(enc, n):
    for p in enc.parameters():
        p.requires_grad = False
    for b in enc.blocks[-n:]:
        for p in b.parameters():
            p.requires_grad = True


def _wrap(enc, ignored):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy

    mesh = init_device_mesh(_device(), (1, 1), mesh_dim_names=("replicate", "shard"))
    return FSDP(
        enc,
        sharding_strategy=ShardingStrategy._HYBRID_SHARD_ZERO2,
        device_mesh=mesh,
        use_orig_params=True,
        limit_all_gathers=True,
        ignored_modules=ignored,
    )


def test_ignored_modules_preserves_trainable_set(dist_1rank):
    """The wrap must not add or drop trainable parameters."""
    enc = _Enc().to(_device())
    _freeze_all_but_tail(enc, N_UNFROZEN)
    before = sum(p.numel() for p in enc.parameters() if p.requires_grad)

    wrapped = _wrap(enc, list(enc.blocks[:-N_UNFROZEN]))
    after = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)

    assert after == before, f"trainable param count changed: {before} -> {after}"
    # use_orig_params=True is what keeps .parameters() meaningful here; eval.py
    # builds its encoder optimizer param group from exactly this filter.
    assert after > 0


def test_only_tail_blocks_are_trainable(dist_1rank):
    enc = _Enc().to(_device())
    _freeze_all_but_tail(enc, N_UNFROZEN)
    _wrap(enc, list(enc.blocks[:-N_UNFROZEN]))

    tail = [b for b in enc.blocks[-N_UNFROZEN:] if any(p.requires_grad for p in b.parameters())]
    frozen = [b for b in enc.blocks[:-N_UNFROZEN] if any(p.requires_grad for p in b.parameters())]
    assert len(tail) == N_UNFROZEN
    assert len(frozen) == 0


def test_gradients_confined_to_tail(dist_1rank):
    """A backward must produce grads on the tail and NOWHERE else."""
    enc = _Enc().to(_device())
    _freeze_all_but_tail(enc, N_UNFROZEN)
    wrapped = _wrap(enc, list(enc.blocks[:-N_UNFROZEN]))

    wrapped(torch.randn(2, 8, DIM, device=_device())).sum().backward()

    with_grad_tail = sum(1 for b in enc.blocks[-N_UNFROZEN:] if b.fc.weight.grad is not None)
    with_grad_frozen = sum(1 for b in enc.blocks[:-N_UNFROZEN] if b.fc.weight.grad is not None)
    assert with_grad_tail == N_UNFROZEN
    assert with_grad_frozen == 0, "frozen blocks received gradients -- wrap is wrong"


def test_full_unfreeze_needs_no_ignored_modules(dist_1rank):
    """The pre-existing full-unfreeze path must keep working unchanged."""
    enc = _Enc().to(_device())
    before = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    wrapped = _wrap(enc, None)
    assert sum(p.numel() for p in wrapped.parameters() if p.requires_grad) == before


def test_mixed_head_and_encoder_optimizer_saves(dist_1rank, tmp_path):
    """REGRESSION: the probe optimizer owns head params AND FSDP-sharded params.

    This is the exact shape eval.py builds -- init_opt attaches the trainable
    encoder as a SECOND param group on the head's AdamW. The first fix attempt
    called FSDP.optim_state_dict(encoder, optim), which walks every param in
    the optimizer and looks it up in the encoder's param->FQN map, so the HEAD
    params raised `KeyError: Parameter containing: ...`. That killed all three
    seeds of a live campaign at their first best-checkpoint save (job 8791652).

    The earlier version of this test built an encoder-only optimizer and so
    passed while production crashed -- the point here is to reproduce the mixed
    param-group shape, not just "an optimizer".
    """
    from app.vjepa_2_1.hsdp import load_optim_shards, save_optim_shards

    enc = _Enc().to(_device())
    _freeze_all_but_tail(enc, N_UNFROZEN)
    wrapped = _wrap(enc, list(enc.blocks[:-N_UNFROZEN]))
    head = nn.Linear(DIM, 5).to(_device())      # plain, UNSHARDED -- like the probe head

    opt = torch.optim.AdamW(
        [{"params": list(head.parameters()), "lr": 1e-3},
         {"params": [p for p in wrapped.parameters() if p.requires_grad], "lr": 1e-5}]
    )
    assert len(opt.param_groups) == 2, "test must exercise the MIXED shape"

    for _ in range(4):
        head(wrapped(torch.randn(2, 8, DIM, device=_device()))).sum().backward()
        opt.step()
        opt.zero_grad()

    def _moments(o):
        return sorted(
            (float(st["exp_avg"].sum()), float(st["exp_avg_sq"].sum()))
            for st in o.state.values() if "exp_avg_sq" in st
        )

    before = _moments(opt)
    assert before and any(v != 0.0 for _, v in before)

    prefix = str(tmp_path / "ck.pt.opt0")
    save_optim_shards(opt, prefix)              # must NOT raise KeyError

    opt2 = torch.optim.AdamW(
        [{"params": list(head.parameters()), "lr": 1e-3},
         {"params": [p for p in wrapped.parameters() if p.requires_grad], "lr": 1e-5}]
    )
    assert not _moments(opt2), "fresh optimizer should be cold"
    assert load_optim_shards(opt2, prefix) is True
    assert _moments(opt2) == pytest.approx(before, rel=1e-5), (
        "Adam moments lost across the round-trip -- chain links would train cold"
    )


def test_missing_shard_reports_cold_not_silent(dist_1rank, tmp_path):
    """A missing sidecar must return False so the caller can say COLD."""
    from app.vjepa_2_1.hsdp import load_optim_shards

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2, device=_device()))], lr=1e-3)
    assert load_optim_shards(opt, str(tmp_path / "nope")) is False


def test_world_size_mismatch_refused(dist_1rank, tmp_path):
    """Per-rank moments must NOT be applied across a topology change.

    Silently loading them would look warm and be wrong; the loader reports
    False so the run starts honestly cold.
    """
    import torch as _t

    from app.vjepa_2_1.hsdp import load_optim_shards

    prefix = str(tmp_path / "ck.pt.opt0")
    _t.save({"format": "hsdp-optshard-v1", "world_size": 999, "rank": 0,
             "state": {"state": {}, "param_groups": []}}, f"{prefix}.optshard_0.pt")
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2, device=_device()))], lr=1e-3)
    assert load_optim_shards(opt, prefix) is False
