"""Global-norm gradient clipping when some gradients are FSDP shards and some are replicated.

Under HSDP (shard intra-node, replicate across nodes) each rank's `.grad` for a wrapped module
is only ITS SHARD. `torch.nn.utils.clip_grad_norm_` has no collective, so it computes each
rank's LOCAL shard norm and clips by that -- a different scale per rank, and not the global
norm DDP would use. Measured on one node (frozen arm, step 0): the 12 per-rank norms were
0.61..1.15 while the true global norm was 2.568 (their root-sum-square), so with max_norm 0.5
every rank clipped by 0.43..0.82 instead of the uniform 0.195.

Correct global norm = sqrt( sum over the SHARD group of local sharded sq-norms
                            + sq-norm of replicated params, counted once ).
The replicate dimension must not be summed: after FSDP's reduce-scatter + inter-node
all-reduce every replica already holds identical shards. Replicated params here are the
inverse-dynamics head, whose grads are identical on all ranks after average_head_grads.
"""
import torch
import torch.distributed as dist


def _sq_norm(grads):
    total = None
    for g in grads:
        s = torch.linalg.vector_norm(g.double()) ** 2
        total = s if total is None else total + s
    return total


def clip_grad_norm_hsdp(sharded_params, replicated_params, max_norm, shard_group=None):
    """Clip by the TRUE global grad norm. Returns the pre-clip global norm (float).

    sharded_params:    params whose .grad is a per-rank shard (FSDP-managed modules).
    replicated_params: params whose .grad is identical on every rank (counted once).
    shard_group:       process group spanning the shard dimension (one node's tiles). None means
                       the default group, which is correct only when there is one replica.
    """
    sh = [p.grad for p in sharded_params if p.grad is not None]
    rp = [p.grad for p in replicated_params if p.grad is not None]
    if not sh and not rp:
        return 0.0
    ref = (sh or rp)[0]
    sq_sh = _sq_norm(sh) if sh else torch.zeros((), dtype=torch.float64, device=ref.device)
    if dist.is_available() and dist.is_initialized() and (shard_group is not None or dist.get_world_size() > 1):
        dist.all_reduce(sq_sh, op=dist.ReduceOp.SUM, group=shard_group)
    sq_rp = _sq_norm(rp) if rp else torch.zeros((), dtype=torch.float64, device=ref.device)
    total = torch.sqrt(sq_sh + sq_rp)
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in sh + rp:
        g.mul_(coef.to(g.dtype))
    return float(total)
