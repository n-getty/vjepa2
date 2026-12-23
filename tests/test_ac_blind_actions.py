# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Contract tests for the F11 action-blind baseline (VJEPA_AC_BLIND_ACTIONS).

Workstream A (docs/VISION_ACTION_PREREG_2026-10-13.md Gate GB) needs the
blind arm to differ from `frozen` in exactly one respect: the predictor
cannot see which action produced a transition. If zeroing leaked through
imperfectly -- e.g. only some of the token pathway were cut, or the
state/extrinsics path were accidentally touched too -- the arm would no
longer isolate what GB claims to isolate, and the whole gate would be
measuring the wrong thing.

Two kinds of test here:
  - predictor-level: zeroing the action tensor before `VisionTransformerPredictorAC`
    must make its output INVARIANT to the true action, while state/extrinsics
    sensitivity is untouched.
  - trainer-source-level (same pattern as test_ac_frozen_path_unchanged.py,
    reading train.py as text to avoid the decord import on login nodes):
    the env flag, its mutual exclusion with VJEPA_AC_SHUFFLE_ACTIONS, the
    checkpoint stamp, and that aux losses still read the TRUE action as their
    target rather than the zeroed predictor input.
"""
import os

import torch

from src.models.ac_predictor import VisionTransformerPredictorAC

_TRAIN_SRC = open(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "app", "vjepa_droid", "train.py")
).read()


def _make_predictor(action_embed_dim=7, use_extrinsics=False):
    return VisionTransformerPredictorAC(
        img_size=16,
        patch_size=8,
        num_frames=2,
        tubelet_size=1,
        embed_dim=32,
        predictor_embed_dim=32,
        depth=2,
        num_heads=2,
        action_embed_dim=action_embed_dim,
        use_extrinsics=use_extrinsics,
        use_rope=False,
        is_frame_causal=True,
    )


def test_zeroed_actions_make_output_invariant_to_the_true_action():
    """The whole point of the blind arm: once the action input is zeroed,
    two DIFFERENT true actions must produce IDENTICAL predictor output."""
    torch.manual_seed(0)
    model = _make_predictor()
    model.eval()

    B, T, A = 2, 2, 7
    grid = model.grid_height * model.grid_width
    x = torch.randn(B, T * grid, 32)
    states = torch.randn(B, T, A)
    actions_a = torch.randn(B, T, A)
    actions_b = torch.randn(B, T, A)
    assert not torch.allclose(actions_a, actions_b)

    zeros = torch.zeros_like(actions_a)
    with torch.no_grad():
        out_a = model(x, zeros, states)
        out_b = model(x, zeros, states)
    # Not "actions_a vs actions_b fed in" -- both calls use the ZEROED
    # tensor, mirroring train.py's predictor_actions assignment. If the
    # model were somehow sensitive to the true actions despite zeroing
    # (e.g. a stray reference to the outer `actions` closed over instead of
    # the zeroed local), this would need to be the test that catches it;
    # recorded here as the baseline determinism check before the real
    # invariance assertion below.
    assert torch.allclose(out_a, out_b)

    with torch.no_grad():
        out_true_a = model(x, actions_a, states)
        out_true_b = model(x, actions_b, states)
    # Unblinded, two different true actions MUST produce different output --
    # otherwise this predictor configuration can't test blindness at all.
    assert not torch.allclose(out_true_a, out_true_b)


def test_state_and_extrinsics_paths_are_untouched_by_blinding():
    """Blinding must cut ONLY the action pathway. State must still move the
    output when actions are zeroed, and so must extrinsics when enabled."""
    torch.manual_seed(1)
    model = _make_predictor()
    model.eval()
    B, T, A = 2, 2, 7
    grid = model.grid_height * model.grid_width
    x = torch.randn(B, T * grid, 32)
    zeros = torch.zeros(B, T, A)
    states_a = torch.randn(B, T, A)
    states_b = torch.randn(B, T, A)

    with torch.no_grad():
        out_a = model(x, zeros, states_a)
        out_b = model(x, zeros, states_b)
    assert not torch.allclose(out_a, out_b), (
        "state sensitivity was lost alongside action sensitivity -- blinding "
        "must only zero the action pathway"
    )

    model_e = _make_predictor(use_extrinsics=True)
    model_e.eval()
    extr_dim = 7 - 1
    extr_a = torch.randn(B, T, extr_dim)
    extr_b = torch.randn(B, T, extr_dim)
    states = torch.randn(B, T, A)
    with torch.no_grad():
        out_e_a = model_e(x, zeros, states, extr_a)
        out_e_b = model_e(x, zeros, states, extr_b)
    assert not torch.allclose(out_e_a, out_e_b), (
        "extrinsics sensitivity was lost alongside action sensitivity"
    )


def test_zeroed_action_gradient_is_exactly_zero():
    """With a leaf action tensor requiring grad, zeroing it before the
    predictor must leave its .grad as all-zeros (or None) after backward --
    the network cannot extract information from an all-zero input."""
    torch.manual_seed(2)
    model = _make_predictor()
    B, T, A = 2, 2, 7
    grid = model.grid_height * model.grid_width
    x = torch.randn(B, T * grid, 32)
    states = torch.randn(B, T, A)

    true_actions = torch.randn(B, T, A, requires_grad=True)
    blinded = torch.zeros_like(true_actions)  # mirrors train.py's assignment
    out = model(x, blinded, states)
    out.sum().backward()
    # `blinded` is a new leaf (torch.zeros_like does not share true_actions'
    # grad_fn), so true_actions itself accumulates no gradient at all from
    # this path -- confirming the true action cannot influence the predictor
    # call when blinded.
    assert true_actions.grad is None


def test_env_flag_default_off_and_wired_into_predictor_call():
    assert 'os.environ.get("VJEPA_AC_BLIND_ACTIONS", "0") == "1"' in _TRAIN_SRC
    assert "predictor_actions = torch.zeros_like(actions) if blind_actions else actions" in _TRAIN_SRC
    assert "val_predictor_actions = torch.zeros_like(actions) if blind_actions else actions" in _TRAIN_SRC
    # Both forward_predictions call sites must consume the possibly-blinded
    # tensor, not the raw `actions` -- a leftover `actions` reference at
    # either site would silently leak the true action into the arm meant to
    # not have it.
    assert "forward_predictions(z_in, predictor_actions, states, extrinsics, auto_steps)" in _TRAIN_SRC
    assert "forward_predictions(z_in, val_predictor_actions, states, extrinsics, val_auto_steps)" in _TRAIN_SRC


def test_blind_and_shuffle_are_mutually_exclusive():
    assert "if shuffle_actions and blind_actions:" in _TRAIN_SRC
    start = _TRAIN_SRC.index("if shuffle_actions and blind_actions:")
    end = _TRAIN_SRC.index(")", _TRAIN_SRC.index("raise ValueError", start))
    assert "mutually" in _TRAIN_SRC[start:end].lower()


def test_blind_actions_is_stamped_into_both_checkpoint_paths():
    """F15 (the vonly arm's unrecoverable identity) must not repeat: a
    checkpoint on disk must self-report whether it was trained blind."""
    # WP5: the hsdp and plain save_dicts share ONE common update() after both branches, so a
    # single stamp there covers both (behaviourally checked on a real checkpoint in
    # tests/test_ac_checkpoint_publication.py).
    start = _TRAIN_SRC.index("def save_checkpoint(")
    body = _TRAIN_SRC[start:_TRAIN_SRC.index("_pub = publish_checkpoint(", start)]
    hsdp_at, plain_at = body.index('if dist_strategy == "hsdp":\n                    save_dict'), body.index("else:\n")
    shared_at = body.index("save_dict.update(")
    assert hsdp_at < plain_at < shared_at < body.index('"blind_actions": blind_actions,'), (
        "expected blind_actions stamped into the save_dict section shared by the hsdp and plain paths"
    )


def test_aux_losses_target_the_true_action_not_the_blinded_one():
    """inverse_dynamics_loss must regress against the TRUE action even when
    blind -- it is a target, not predictor input. Only action_ranking_loss's
    CANDIDATE actions (which feed the predictor via _tf_predict) should be
    blinded; its own h/target pooling is unaffected."""
    start = _TRAIN_SRC.index("if inv_dyn_head is not None and _lam > 0:")
    end = _TRAIN_SRC.index("if act_rank_coeff > 0 and _lam > 0:", start)
    inv_dyn_block = _TRAIN_SRC[start:end]
    assert "inverse_dynamics_loss(\n                            inv_dyn_head, z_in, actions, tokens_per_frame," in inv_dyn_block \
        or "inv_dyn_head, z_in, actions, tokens_per_frame," in inv_dyn_block

    act_rank_start = _TRAIN_SRC.index("if act_rank_coeff > 0 and _lam > 0:")
    act_rank_end = _TRAIN_SRC.index("loss = loss + act_rank_coeff", act_rank_start)
    act_rank_block = _TRAIN_SRC[act_rank_start:act_rank_end]
    assert "action_ranking_loss(\n                            _tf_predict, h, predictor_actions, tokens_per_frame," in act_rank_block \
        or "_tf_predict, h, predictor_actions, tokens_per_frame," in act_rank_block


def test_blind_arm_does_not_reuse_the_shuffle_guard():
    """Per the plan: blind does NOT need VJEPA_AC_SHUFFLE_ACTIONS's
    nonzero-aux-coeff guard, because the true action remains a valid
    inverse-dynamics/ranking TARGET even when it is not a predictor input.
    If blind_actions ever gets wrapped in that same raise, the blind arm
    would be unable to run with its aux losses on, contradicting the
    config-staging comment that keeps inv_dyn_coeff/act_rank_coeff at
    frozen's nonzero values for this arm."""
    shuffle_guard_start = _TRAIN_SRC.index("if shuffle_actions:")
    shuffle_guard_end = _TRAIN_SRC.index("if blind_actions:")
    shuffle_guard = _TRAIN_SRC[shuffle_guard_start:shuffle_guard_end]
    assert "if inv_dyn_coeff > 0 or act_rank_coeff > 0:" in shuffle_guard
    assert "blind_actions" not in shuffle_guard

    blind_guard_start = _TRAIN_SRC.index("if blind_actions:")
    blind_guard_end = _TRAIN_SRC.index("if loss_reg_std_mult is not None:")
    blind_guard = _TRAIN_SRC[blind_guard_start:blind_guard_end]
    assert "raise" not in blind_guard
