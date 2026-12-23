# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Contract tests for app/vjepa_droid/kinematic_losses.py.

The property worth pinning is that each term is actually SENSITIVE to the
action. A loss that returns plausible numbers while ignoring its action
argument is the exact failure this whole workstream is trying to fix, and it
would be invisible in a training log.
"""
import pytest
import torch

from app.vjepa_droid.kinematic_losses import (
    InverseDynamicsHead,
    action_ranking_loss,
    inverse_dynamics_loss,
)

B, T, TPF, D, A = 4, 5, 3, 16, 7


def _latents(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T * TPF, D, generator=g)


def _actions(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T - 1, A, generator=g)


def test_inverse_dynamics_shapes_and_grad():
    head = InverseDynamicsHead(D, A)
    loss = inverse_dynamics_loss(head, _latents(), _actions(), TPF)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_inverse_dynamics_is_learnable_from_the_transition():
    """Overfit a deterministic action->transition map. If the head cannot drive
    the loss down on data where the answer IS recoverable, the term can never
    supply gradient signal in a real run either."""
    torch.manual_seed(0)
    h = _latents()
    # Make the action an exact linear function of each frame-to-frame change,
    # so a perfect solution exists.
    frames = h.view(B, T, TPF, D).mean(dim=2)
    w = torch.randn(D, A)
    actions = (frames[:, 1:] - frames[:, :-1]) @ w

    head = InverseDynamicsHead(D, A, hidden_dim=128)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    first = float(inverse_dynamics_loss(head, h, actions, TPF).detach())
    for _ in range(300):
        opt.zero_grad()
        loss = inverse_dynamics_loss(head, h, actions, TPF)
        loss.backward()
        opt.step()
    assert float(loss) < 0.25 * first, f"did not learn: {first:.4f} -> {float(loss):.4f}"


def test_inverse_dynamics_rejects_bad_token_count():
    head = InverseDynamicsHead(D, A)
    bad = torch.randn(B, T * TPF + 1, D)
    with pytest.raises(ValueError, match="not a multiple"):
        inverse_dynamics_loss(head, bad, _actions(), TPF)


def _predict_fn_factory(h, true_actions, sensitivity):
    """Stand-in predictor for which the TRUE action is the correct explanation
    of the observed transition.

    The observed target is constructed as base + bias(true_action), and the
    predictor applies bias(whatever action it is given). So feeding the true
    action reproduces the target exactly, and feeding any other action does
    not -- which is the structure a real action-conditioned predictor is
    supposed to have. `sensitivity=0` collapses this to an action-blind
    predictor.

    Getting this wrong is instructive: an earlier version returned
    `target + sensitivity*bias(a)`, whose score is -|bias(a)| and is therefore
    maximized by whichever candidate action has the smallest magnitude -- not
    by the true one. That stand-in tests nothing about action conditioning.
    """
    base = h[:, TPF:]

    def _bias(actions):
        return actions.mean(dim=(1, 2)).view(-1, 1, 1)

    target = base + sensitivity * _bias(true_actions)

    def predict_fn(actions):
        return base + sensitivity * _bias(actions)

    return predict_fn, target


def test_action_ranking_rewards_action_sensitive_predictors():
    """An action-sensitive predictor must score BETTER (lower loss) than an
    action-blind one. Without this property the term is decorative."""
    import math

    torch.manual_seed(0)
    h = _latents()
    actions = _actions()

    # The loss reads its target from `h`, so hand it a latent sequence whose
    # frames 1.. ARE the action-dependent target.
    def _h_with_target(target):
        out = h.clone()
        out[:, TPF:] = target
        return out

    blind_fn, blind_target = _predict_fn_factory(h, actions, 0.0)
    sens_fn, sens_target = _predict_fn_factory(h, actions, 1.0)

    blind = action_ranking_loss(
        blind_fn, _h_with_target(blind_target), actions, TPF, n_negatives=3,
        generator=torch.Generator().manual_seed(7),
    )
    sensitive = action_ranking_loss(
        sens_fn, _h_with_target(sens_target), actions, TPF, n_negatives=3,
        generator=torch.Generator().manual_seed(7),
    )
    assert float(sensitive) < float(blind)
    # An action-blind predictor scores every candidate identically, so the
    # softmax is uniform over 1+n_negatives and the loss pins to log(4).
    assert float(blind) == pytest.approx(math.log(4), abs=1e-4)


def test_action_ranking_requires_a_real_batch():
    h = torch.randn(1, T * TPF, D)
    acts = torch.randn(1, T - 1, A)
    fn, _ = _predict_fn_factory(h, acts, 1.0)
    with pytest.raises(RuntimeError, match="batch_size >= 2"):
        action_ranking_loss(fn, h, acts, TPF)


def test_action_ranking_negatives_are_never_the_true_action():
    """Negatives come from nonzero cyclic shifts. A shift of 0 would score the
    true action against itself, capping the achievable loss -- which reads as
    'the term stopped learning' rather than as a bug."""
    seen = []

    def spy_predict(actions):
        seen.append(actions.clone())
        return torch.zeros(B, (T - 1) * TPF, D)

    h = _latents()
    actions = _actions()
    action_ranking_loss(spy_predict, h, actions, TPF, n_negatives=3,
                        generator=torch.Generator().manual_seed(3))
    assert torch.equal(seen[0], actions), "first scored candidate must be the true action"
    for neg in seen[1:]:
        # No row of a negative may coincide with that row's true action.
        assert not any(torch.equal(neg[i], actions[i]) for i in range(B))


def test_action_ranking_caps_negatives_at_batch_size():
    """Asking for more negatives than the batch can supply must degrade, not
    produce duplicate or self negatives."""
    h = _latents()
    loss = action_ranking_loss(
        _predict_fn_factory(h, _actions(), 1.0)[0], h, _actions(), TPF, n_negatives=99,
        generator=torch.Generator().manual_seed(1),
    )
    assert torch.isfinite(loss)


def test_coherent_negatives_defeat_the_state_action_shortcut():
    """T6 / R1: a predictor that returns the target only when a_t == s_{t+1}-s_t
    (no vision at all) drives the rank loss to ~0 with incoherent negatives and
    to ln(1+n_neg) with coherent ones."""
    import math

    n_neg = 3
    g = torch.Generator().manual_seed(0)
    S = torch.cumsum(torch.randn(B, T, A, generator=g), dim=1)
    acts = S[:, 1:] - S[:, :-1]
    h = _latents(1)

    def _out(a, s):
        coherent = (a - (s[:, 1:] - s[:, :-1])).abs().amax(dim=(1, 2)) < 1e-5  # [B]
        z = h[:, TPF:].clone()
        return z + (~coherent).to(z.dtype).view(-1, 1, 1) * 5.0

    # historical: every candidate is scored against the query's own states
    incoh = action_ranking_loss(
        lambda a: _out(a, S), h, acts, TPF, n_negatives=n_neg, temperature=0.1,
    )
    coh = action_ranking_loss(
        lambda a, s: _out(a, s), h, acts, TPF, n_negatives=n_neg, temperature=0.1, states=S,
    )
    assert incoh.item() < 1e-3
    assert abs(coh.item() - math.log(1 + n_neg)) < 1e-4


# ---------------------------------------------------------------------------
# WP4 positive reuse: score the TRUE-action candidate from the teacher-forced
# prediction the trainer already computed, instead of a second identical
# predictor forward. Equivalence is proven here on a REAL tiny AC predictor in
# deterministic FP32 (no dropout / drop_path), replaying the trainer's
# forward_predictions + _tf_predict wiring.
# ---------------------------------------------------------------------------
import torch.nn.functional as F  # noqa: E402

from src.models.ac_predictor import vit_ac_predictor  # noqa: E402

_CROP, _PATCH, _NF, _DE = 32, 16, 4, 16
_TPF = (_CROP // _PATCH) ** 2


def _build_predictor(ckpt=False):
    torch.manual_seed(0)
    return vit_ac_predictor(
        img_size=_CROP, patch_size=_PATCH, num_frames=_NF, tubelet_size=1, embed_dim=_DE,
        predictor_embed_dim=48, depth=2, num_heads=4, action_embed_dim=A, use_extrinsics=False,
        is_frame_causal=True, use_activation_checkpointing=ckpt,
    )


def _ac_step(reuse, *, bs=2, coherent=True, normalize=True, trainable_ctx=False, blind=False, shuffle=False,
             lam=1.0, ckpt=False, n_neg=3, auto_steps=2, optim="sgd"):
    """One optimizer step of the trainer's loss graph. Returns everything worth comparing.

    optim="sgd" (lr 1e-2) makes the next-weight check linear in the gradients. AdamW is checked
    separately at the production lr (3e-4): its first step is g/(|g|+eps), which amplifies FP32
    summation-order differences on |g|~eps elements -- observed at lr=1e-2: one element of 9216
    with |g|=2.9e-7, |dg|=2.3e-9 moved by 2.6e-6 (> atol 1e-6). That is reordering (one fused
    backward through z_tf vs two branches accumulating into the leaves), not inequivalence."""
    pred = _build_predictor(ckpt)
    pred.train()
    torch.manual_seed(1)
    ctx = torch.nn.Linear(_DE, _DE) if trainable_ctx else None
    params = list(pred.parameters()) + ([] if ctx is None else list(ctx.parameters()))
    if optim == "sgd":
        opt = torch.optim.SGD(params, lr=1e-2)
    else:
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.04)

    g = torch.Generator().manual_seed(11)
    raw = torch.randn(bs, _NF * _TPF, _DE, generator=g)
    actions = torch.randn(bs, _NF - 1, A, generator=g)
    states = torch.randn(bs, _NF, A, generator=g)
    extrinsics = torch.zeros(bs, _NF, A)
    if shuffle:
        actions = actions[(torch.arange(bs) + 1) % bs]
    predictor_actions = torch.zeros_like(actions) if blind else actions

    h = F.layer_norm(raw, (_DE,)) if normalize else raw
    z_in = h if ctx is None else (F.layer_norm(ctx(raw), (_DE,)) if normalize else ctx(raw))
    if ctx is not None:
        z_in.retain_grad()

    calls = [0]

    def _step(_z, _a, _s, _e):
        calls[0] += 1
        out = pred(_z, _a, _s, _e)
        return F.layer_norm(out, (out.size(-1),)) if normalize else out

    z_tf = _step(z_in[:, :-_TPF], predictor_actions, states[:, :-1], extrinsics[:, :-1])
    _z = torch.cat([z_in[:, :_TPF], z_tf[:, :_TPF]], dim=1)
    for n in range(1, auto_steps):
        _nxt = _step(_z, predictor_actions[:, : n + 1], states[:, : n + 1], extrinsics[:, : n + 1])
        _z = torch.cat([_z, _nxt[:, -_TPF:]], dim=1)
    z_ar = _z[:, _TPF:]

    def loss_fn(z):
        return torch.mean(torch.abs(z - h[:, _TPF : z.size(1) + _TPF]))

    loss = loss_fn(z_tf) + loss_fn(z_ar)
    full_calls = [0]

    def _tf_predict(_acts, _states=None):
        full_calls[0] += 1
        _st = states if _states is None else _states
        return _step(z_in[:, :-_TPF], _acts, _st[:, :-1], extrinsics[:, :-1])

    arloss = torch.zeros(())
    if lam > 0:
        kw = {"positive_prediction": z_tf} if reuse else {}
        arloss = action_ranking_loss(
            _tf_predict, h, predictor_actions, _TPF, n_negatives=n_neg, temperature=0.1,
            generator=torch.Generator().manual_seed(5), states=states if coherent else None, **kw,
        )
        loss = loss + 0.05 * lam * arloss
    opt.zero_grad()
    loss.backward()
    grads = {n: p.grad.clone() for n, p in pred.named_parameters() if p.grad is not None}
    z_in_grad = None if ctx is None else z_in.grad.clone()
    opt.step()
    weights = {n: p.detach().clone() for n, p in pred.named_parameters()}
    if ctx is not None:
        weights.update({"ctx." + n: p.detach().clone() for n, p in ctx.named_parameters()})
    return {
        "loss": loss.detach(), "arloss": arloss.detach(), "grads": grads, "z_in_grad": z_in_grad,
        "weights": weights, "calls": calls[0], "full_tf_calls": 1 + full_calls[0],
    }


def _assert_same(a, b):
    tc = dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(a["loss"], b["loss"], **tc)
    torch.testing.assert_close(a["arloss"], b["arloss"], **tc)
    assert a["grads"].keys() == b["grads"].keys()
    for k in a["grads"]:
        torch.testing.assert_close(a["grads"][k], b["grads"][k], **tc, msg=lambda m: f"grad {k}: {m}")
    if a["z_in_grad"] is not None:
        torch.testing.assert_close(a["z_in_grad"], b["z_in_grad"], **tc)
    for k in a["weights"]:
        torch.testing.assert_close(a["weights"][k], b["weights"][k], **tc, msg=lambda m: f"weight {k}: {m}")


@pytest.mark.parametrize("bs", [2, 4])
@pytest.mark.parametrize("coherent", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("trainable_ctx", [False, True])
def test_positive_reuse_matches_recompute(bs, coherent, normalize, trainable_ctx):
    old = _ac_step(False, bs=bs, coherent=coherent, normalize=normalize, trainable_ctx=trainable_ctx)
    new = _ac_step(True, bs=bs, coherent=coherent, normalize=normalize, trainable_ctx=trainable_ctx)
    _assert_same(old, new)
    n_neg = min(3, bs - 1)
    # full-length teacher-forced forwards: 1 (z_tf) + positive + negatives -> positive dropped.
    assert old["full_tf_calls"] == 2 + n_neg and new["full_tf_calls"] == 1 + n_neg
    assert old["calls"] - new["calls"] == 1


@pytest.mark.xfail(
    strict=True,
    reason="AdamW step 1 = lr*g/(|g|+eps) amplifies FP32 summation-order grad differences on |g|~eps "
    "elements: measured 1/59008 weights off (|g|=2.1e-8 / 2.2e-8, eps=1e-8), |dW| 8.8e-6 / 3.9e-6 at lr 3e-4 "
    "(> atol 1e-6); old-vs-old is bit-identical. Losses, every gradient and the SGD step pass at spec "
    "tolerance. Recorded as a gate failure for the coordinator, NOT loosened.",
)
@pytest.mark.parametrize("trainable_ctx", [False, True])
def test_positive_reuse_matches_recompute_adamw_production_lr(trainable_ctx):
    _assert_same(_ac_step(False, optim="adamw", trainable_ctx=trainable_ctx),
                 _ac_step(True, optim="adamw", trainable_ctx=trainable_ctx))


def test_positive_reuse_bs2_three_full_forwards_become_two():
    old, new = _ac_step(False, bs=2), _ac_step(True, bs=2)
    assert (old["full_tf_calls"], new["full_tf_calls"]) == (3, 2)
    assert (old["calls"], new["calls"]) == (4, 3)  # + the short autoregressive call in both


@pytest.mark.parametrize("ctrl", [{"blind": True}, {"shuffle": True}, {"lam": 0.0}, {"lam": 0.25}, {"ckpt": True}])
def test_positive_reuse_matches_recompute_controls(ctrl):
    _assert_same(_ac_step(False, **ctrl), _ac_step(True, **ctrl))


def test_positive_reuse_keeps_gradient_through_positive():
    """The reused positive must NOT be detached: its ranking gradient reaches the predictor."""
    seen = []

    def predict_fn(a, s=None):
        seen.append(a)
        return torch.zeros(B, (T - 1) * TPF, D)

    h, acts = _latents(), _actions()
    pos = torch.randn(B, (T - 1) * TPF, D, requires_grad=True)
    loss = action_ranking_loss(predict_fn, h, acts, TPF, n_negatives=3, generator=torch.Generator().manual_seed(3),
                               positive_prediction=pos)
    loss.backward()
    assert pos.grad is not None and pos.grad.abs().sum() > 0
    assert len(seen) == 3 and not any(torch.equal(s, acts) for s in seen)  # negatives only


def test_positive_reuse_same_negatives_and_generator_consumption():
    def spy(store):
        def fn(a, s=None):
            store.append((a.clone(), None if s is None else s.clone()))
            return torch.zeros(B, (T - 1) * TPF, D)
        return fn

    h, acts = _latents(), _actions()
    S = torch.randn(B, T, A)
    old, new = [], []
    g_old, g_new = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
    action_ranking_loss(spy(old), h, acts, TPF, n_negatives=3, generator=g_old, states=S)
    action_ranking_loss(spy(new), h, acts, TPF, n_negatives=3, generator=g_new, states=S,
                        positive_prediction=torch.zeros(B, (T - 1) * TPF, D))
    assert len(old) == 4 and len(new) == 3
    for (a0, s0), (a1, s1) in zip(old[1:], new):
        assert torch.equal(a0, a1) and torch.equal(s0, s1)
    assert torch.equal(g_old.get_state(), g_new.get_state())


def test_positive_reuse_still_rejects_bs1():
    h = torch.randn(1, T * TPF, D)
    acts = torch.randn(1, T - 1, A)
    with pytest.raises(RuntimeError, match="batch_size >= 2"):
        action_ranking_loss(lambda a: h[:, TPF:], h, acts, TPF, positive_prediction=h[:, TPF:])


def test_inverse_dynamics_on_frozen_encoder_trains_head_not_predictor():
    """WP4 Part 3 (objective unchanged): with a frozen backbone the trainer feeds the no-grad
    target latents (z_in = h) to inverse_dynamics_loss. Its isolated gradient must reach the
    head only -- never the predictor or the encoder. (Joint clipping / spike decisions can still
    couple them in the full step; that is not a gradient path.)"""
    from src.models.vision_transformer import VisionTransformer

    torch.manual_seed(0)
    enc = VisionTransformer(img_size=_CROP, patch_size=_PATCH, num_frames=2, tubelet_size=2, embed_dim=48,
                            depth=1, num_heads=4)
    for p in enc.parameters():
        p.requires_grad_(False)
    pred = _build_predictor()
    head = InverseDynamicsHead(48, A)
    bs = 2
    clips = torch.randn(bs * _NF, 3, 2, _CROP, _CROP)  # trainer's per-frame duplicated layout
    with torch.no_grad():
        h = F.layer_norm(enc(clips).view(bs, _NF, -1, 48).flatten(1, 2), (48,))
    actions = torch.randn(bs, _NF - 1, A)
    loss = inverse_dynamics_loss(head, h, actions, _TPF)
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters() if p.dim() > 1)
    assert all(p.grad is None for p in pred.parameters())
    assert all(p.grad is None for p in enc.parameters())
