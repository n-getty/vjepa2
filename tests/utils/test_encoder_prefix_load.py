"""Regression tests for the silent-random-encoder load failure.

An FT (partial-unfreeze) probe saves its encoder by calling `.state_dict()`
on the ClipAggregation WRAPPER, so every key is prefixed `model.`. The eval
modelcustom loaders build a bare VisionTransformer and used to strip only
`module.`/`backbone.` before `load_state_dict(..., strict=False)` -- so NO
key matched, strict=False swallowed it, and the "fine-tuned" encoder was
randomly initialized. The run completed cleanly and produced a plausible,
meaningless feature cache (job 8928509, killed 2026-10-13).

These tests pin both halves of the fix: the prefix stripping, and the
refusal to load when overlap is near zero.
"""

import pytest
import torch

from src.utils.checkpoint_loader import load_encoder_state_dict, strip_encoder_prefixes


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.emb = torch.nn.Parameter(torch.zeros(4))


class _Wrapper(torch.nn.Module):
    """Stands in for ClipAggregation: owns the real model at `.model`."""

    def __init__(self, inner):
        super().__init__()
        self.model = inner


def test_strip_removes_model_prefix():
    sd = {"model.lin.weight": 1, "model.emb": 2}
    assert set(strip_encoder_prefixes(sd)) == {"lin.weight", "emb"}


def test_strip_is_leading_only_and_repeated():
    # DDP around the wrapper: both prefixes peel, in order.
    assert set(strip_encoder_prefixes({"module.model.lin.weight": 1})) == {"lin.weight"}
    # A legitimate inner name containing "model." must NOT be rewritten --
    # the old str.replace-based code corrupted keys like this one.
    assert set(strip_encoder_prefixes({"blocks.0.submodel.weight": 1})) == {"blocks.0.submodel.weight"}


def test_wrapper_saved_dict_loads_into_bare_model():
    """The exact FT-export case: wrapper-saved dict -> bare model."""
    inner = _Tiny()
    with torch.no_grad():
        inner.lin.weight.fill_(7.0)
    wrapper_sd = _Wrapper(inner).state_dict()
    assert all(k.startswith("model.") for k in wrapper_sd)

    fresh = _Tiny()
    assert not torch.allclose(fresh.lin.weight, torch.full_like(fresh.lin.weight, 7.0))
    load_encoder_state_dict(fresh, wrapper_sd, source="test")
    # The tuned weights actually landed -- this is what silently failed before.
    assert torch.allclose(fresh.lin.weight, torch.full_like(fresh.lin.weight, 7.0))


def test_wrapper_saved_dict_still_loads_into_wrapper():
    """eval.py's FT-resume path loads into the wrapper, where keys already
    match. Stripping must not break that direction."""
    inner = _Tiny()
    with torch.no_grad():
        inner.lin.weight.fill_(3.0)
    sd = _Wrapper(inner).state_dict()

    target = _Wrapper(_Tiny())
    load_encoder_state_dict(target, sd, source="test")
    assert torch.allclose(target.model.lin.weight, torch.full_like(target.model.lin.weight, 3.0))


def test_total_mismatch_raises_instead_of_loading_random_weights():
    class _Other(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.totally_different = torch.nn.Linear(4, 4)

    with pytest.raises(RuntimeError, match="does not match the model"):
        load_encoder_state_dict(_Tiny(), _Other().state_dict(), source="test")
