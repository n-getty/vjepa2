"""Gradient accumulation with deferred gradient sync (VJEPA_TRUE_ACCUM / VJEPA_GRAD_ACCUM).

The FORWARD and the backward of every non-final microbatch run inside no_sync() of
every wrapped module. The final microbatch runs outside it and synchronizes normally.

Why the forward has to be inside no_sync too:
  * DDP: the reducer is armed in forward. ``DistributedDataParallel.forward`` calls
    ``reducer.prepare_for_backward`` when ``require_backward_grad_sync`` is True at
    FORWARD time. If only the backward is inside no_sync, every microbatch is still
    all-reduced. tests/test_accumulation_sync.py measured 2x / 4x the bucket
    reductions at accum 2 / 4 before this fix.
  * FSDP1/HSDP: ``_sync_gradients`` is read in the post-backward hook, so wrapping
    the backward is what matters there. Wrapping the forward as well matches the
    documented FSDP usage and does no harm.

Each microbatch loss is divided by ``num_micro``, so the summed gradient is the mean
gradient over the whole batch. With a GradScaler (FP16) every backward is scaled.
The caller does exactly one ``scaler.unscale_`` and one optimizer step afterwards.
Data fetching (``get_microbatch``) happens OUTSIDE the no_sync context.
"""

import contextlib


def _can_defer(m):
    # DDP(static_graph=True) records its graph during its FIRST synchronized backward.
    # That backward enqueues a delayed all-reduce, which needs the reducer armed in
    # forward. A first iteration under no_sync hits the reducer INTERNAL ASSERT
    # "expect_autograd_hooks_" (measured: tests/test_accumulation_sync.py, torch 2.13).
    # Such a module syncs every microbatch of its first optimizer step (correct grads,
    # extra comm once) and defers from then on. The recorded-flag is private DDP state.
    # If a torch version lacks it, default to SYNC: that wastes some communication but
    # stays correct. Deferring an unrecorded static graph would crash instead.
    if not getattr(m, "static_graph", False):
        return True
    return bool(getattr(m, "_static_graph_delay_allreduce_enqueued", False))


def _no_sync_all(modules):
    es = contextlib.ExitStack()
    for m in modules:
        if _can_defer(m):
            es.enter_context(m.no_sync())
    return es


def accumulate_backward(num_micro, get_microbatch, forward_loss, sync_modules, scaler=None, on_backward_done=None):
    """Run ``num_micro`` forward+backward passes; return each microbatch's outputs.

    get_microbatch(j) -> mb; forward_loss(mb, j) -> (loss, *extras). The returned
    list holds ``(loss.detach(), *extras)``, where loss is NOT divided by num_micro.
    on_backward_done(j), if given, runs right after microbatch j's backward (inside its
    sync context); it must not launch collectives or change grads.
    """
    outs = []
    for j in range(num_micro):
        mb = get_microbatch(j)
        is_last = j == num_micro - 1
        with contextlib.nullcontext() if is_last else _no_sync_all(sync_modules):
            out = forward_loss(mb, j)
            l = out[0] / num_micro
            (scaler.scale(l) if scaler is not None else l).backward()
            if on_backward_done is not None:
                on_backward_done(j)  # instrumentation hook only (e.g. a device-event mark)
        outs.append((out[0].detach(),) + tuple(out[1:]))
    return outs
