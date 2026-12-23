# V-JEPA 2.1 on ALCF Aurora

Additive port of the upstream trainer to Intel Data Center GPU Max (XPU), PBS and PALS.

## Setup

```bash
module load frameworks            # do not create a new environment
pip install --user webdataset decord braceexpand   # only if missing
```

## Train

Copy `configs/train_2_1/vitl16/pretrain-256px-16f-aurora.yaml`, set `folder` and
`data.datasets` (CSV files of video paths, or WebDataset directories with
`dataset_type: webdataset`), then submit from the repository root:

```bash
python -m app.main_dist_aurora --fname my_config.yaml --account <PBS_PROJECT> \
    --partition debug --time 60
```

`--dry_run` writes the PBS script without submitting it. `--nodes` overrides the
config; each node runs 12 ranks, one per GPU tile.

## Parallelism

| Setting | How | Notes |
|---|---|---|
| DDP (default) | nothing to set | |
| HSDP (FSDP2 shards within a node, DDP across) | `--extra_env VJEPA_DIST_STRATEGY=hsdp` | Uses less device memory |

The two strategies read each other's model weights. Optimizer state does not carry
across: resuming past epoch 0 without it stops with exit code 78. To continue with a
fresh optimizer, pass `--extra_env VJEPA_ALLOW_COLD_OPTIM=epoch:<resume epoch>`.

## Memory

With `use_activation_checkpointing: false` under DDP, the default XPU allocator
fragmented and steps slowed about tenfold after a few dozen iterations (ViT-L, 256px,
16 frames, batch 16). `PYTORCH_ALLOC_CONF=expandable_segments:True` avoided this at 12
ranks per node, and the launcher sets it there for DDP pretraining unless you set
`PYTORCH_ALLOC_CONF` yourself. At 4 ranks per node the same setting segfaulted during
DDP setup, so the launcher leaves it off for other rank counts: keep activation
checkpointing on for those. Larger models may also need checkpointing on.

The launcher is what sets it. If you write your own job script and call the trainer
with `--train_mode`, export it yourself before `mpiexec` (12 ranks per node, DDP,
checkpointing off):

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

Without it, a run can look hung: steps go from seconds to tens of seconds.

## Debugging

Core dumps are off by default. Submit with `VJEPA_CORE_LIMIT=unlimited` in your
environment to enable them.

## Your own domain repo

Keep configs, job scripts, evals and results in your own repository, and use this one
as a dependency rather than copying or forking it.

```bash
git clone --branch <release tag> https://github.com/n-getty/vjepa2 ~/vjepa2
cd ~/my-domain-repo
PYTHONPATH=~/vjepa2 python -m app.main_dist_aurora --fname configs/my_run.yaml --account <PBS_PROJECT>
```

- Name your packages anything except `app`, `src` or `evals` (for example `lab_apps`, `lab_evals`).
- A dotted name in a config is a full package path: `app: lab_apps.my_method` runs
  `lab_apps.my_method.train.main`, and `eval_name: lab_evals.my_probe` runs
  `lab_evals.my_probe.eval.main`. Names without a dot refer to the framework.
- The launcher copies your repository and the framework's three packages into the run
  folder, so a queued job keeps the code it was submitted with.
- The `expandable_segments` default above applies to `app: vjepa_2_1` only. If your app
  wraps that trainer with checkpointing off, pass
  `--extra_env PYTORCH_ALLOC_CONF=expandable_segments:True`.
