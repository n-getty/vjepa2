# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
import pathlib
import random
import warnings
from logging import getLogger

import numpy as np
import pandas as pd
import torch
import torchvision
from decord import cpu, VideoReader

from src.datasets.utils.dataloader import (
    ConcatIndices,
    MonitoredDataset,
    NondeterministicDataLoader,
)
from src.datasets.utils.weighted_sampler import DistributedWeightedSampler

_GLOBAL_SEED = 0
MAX_FAILED_SAMPLE_RETRIES = max(1, int(os.environ.get("VJEPA2_MAX_FAILED_SAMPLE_RETRIES", "32")))
logger = getLogger()


def seeded_subset_indices(n, frac, seed=0):
    """Deterministic sorted indices for a random ``frac`` subset of ``n`` items.

    Used for low-shot probing: given a dataset of ``n`` samples, return a sorted
    list of indices selecting ``round(n * frac)`` of them, chosen by a local RNG
    seeded only by ``seed``. The result depends solely on ``(n, seed)`` -- not on
    rank, world_size, or global RNG state -- so every distributed rank selects the
    IDENTICAL subset before its DistributedSampler shards it. Indices are sorted so
    downstream ordering is unaffected by the sampling.

    ``frac == 1.0`` returns ``None`` (the caller must treat this as "no subset",
    keeping the full-data path byte-identical to before this hook existed).
    """
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"train_frac must be in (0, 1], got {frac}")
    if frac == 1.0:
        return None
    k = max(1, round(n * frac))
    rng = random.Random(seed)
    return sorted(rng.sample(range(n), k))


def _stringify_label_token(value):
    """Normalize CSV label fields into a compact space-delimited string."""
    if pd.isna(value):
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def make_videodataset(
    data_paths,
    batch_size,
    frames_per_clip=8,
    dataset_fpcs=None,
    frame_step=4,
    duration=None,
    fps=None,
    num_clips=1,
    random_clip_sampling=True,
    allow_clip_overlap=False,
    filter_short_videos=False,
    filter_long_videos=int(10**9),
    transform=None,
    shared_transform=None,
    rank=0,
    world_size=1,
    datasets_weights=None,
    collator=None,
    drop_last=True,
    num_workers=10,
    pin_mem=True,
    persistent_workers=True,
    deterministic=True,
    log_dir=None,
    sequence_labels=False,
    return_sample_path=False,
    train_frac=1.0,
    subset_seed=0,
    shuffle=True,
    global_stream_cfg=None,
):
    dataset = VideoDataset(
        data_paths=data_paths,
        datasets_weights=datasets_weights,
        frames_per_clip=frames_per_clip,
        dataset_fpcs=dataset_fpcs,
        duration=duration,
        fps=fps,
        frame_step=frame_step,
        num_clips=num_clips,
        random_clip_sampling=random_clip_sampling,
        allow_clip_overlap=allow_clip_overlap,
        filter_short_videos=filter_short_videos,
        filter_long_videos=filter_long_videos,
        shared_transform=shared_transform,
        transform=transform,
        sequence_labels=sequence_labels,
        return_sample_path=return_sample_path,
        train_frac=train_frac,
        subset_seed=subset_seed,
    )

    base_dataset = dataset
    log_dir = pathlib.Path(log_dir) if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        # Worker ID will replace '%w'
        resource_log_filename = log_dir / f"resource_file_{rank}_%w.csv"
        dataset = MonitoredDataset(
            dataset=dataset,
            log_filename=str(resource_log_filename),
            log_interval=10.0,
            monitor_interval=5.0,
        )

    logger.info("VideoDataset dataset created")

    if global_stream_cfg is not None:
        # Opt-in (JEPA scaling v3): world-size-invariant sample stream consumed through a
        # batch_sampler. The trainer owns samples_seen and passes start_samples on
        # (re)launch; B is fixed for the life of the process. The third return value is
        # the GlobalStream (it has no set_epoch -- callers in this mode don't use one).
        from src.datasets.global_stream import GlobalStream, GlobalStreamBatchSampler

        gcfg = dict(global_stream_cfg)
        stream = GlobalStream.from_dataset(
            base_dataset, seed=gcfg.get("seed", 0), epoch_length=gcfg.get("epoch_length")
        )
        batch_sampler = GlobalStreamBatchSampler(
            stream,
            gcfg["global_batch"],
            rank,
            world_size,
            start_samples=gcfg.get("start_samples", 0),
            num_steps=gcfg.get("num_steps"),
        )
        data_loader = torch.utils.data.DataLoader(
            dataset,
            collate_fn=collator,
            batch_sampler=batch_sampler,
            pin_memory=pin_mem,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0) and persistent_workers,
        )
        logger.info(
            f"VideoDataset global-stream loader: global_batch={gcfg['global_batch']} "
            f"start_samples={gcfg.get('start_samples', 0)} n={stream.n} "
            f"epoch_length={stream.epoch_length} weighted={stream.weights is not None}"
        )
        return dataset, data_loader, stream

    # seed= was previously omitted, so DistributedSampler used its torch default
    # of 0 and every "seed" of a probe sweep saw the SAME sample order -- only
    # head init varied. Deriving it from the probe seed makes a seed sweep vary
    # data order too.
    # shuffle=False is REQUIRED by the feature-cache exporter: it makes
    # row_index equal enumeration order, so caches built by different seeds (or
    # different world sizes) index the same clip at the same row. Seed
    # ensembling and cache-vs-cache comparison both depend on that. The
    # exporter's docstring already claimed "no shuffle" -- until this parameter
    # existed, that claim was false, since the sampler was hardcoded to shuffle.
    from src.utils.probe_seed import probe_seed

    _seed = probe_seed()
    if datasets_weights is not None:
        dist_sampler = DistributedWeightedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=shuffle
        )
    else:
        dist_sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=shuffle, seed=_seed
        )

    if deterministic:
        data_loader = torch.utils.data.DataLoader(
            dataset,
            collate_fn=collator,
            sampler=dist_sampler,
            batch_size=batch_size,
            drop_last=drop_last,
            pin_memory=pin_mem,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0) and persistent_workers,
        )
    else:
        data_loader = NondeterministicDataLoader(
            dataset,
            collate_fn=collator,
            sampler=dist_sampler,
            batch_size=batch_size,
            drop_last=drop_last,
            pin_memory=pin_mem,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0) and persistent_workers,
        )
    logger.info("VideoDataset unsupervised data loader created")

    return dataset, data_loader, dist_sampler


class VideoDataset(torch.utils.data.Dataset):
    """Video classification dataset."""

    def __init__(
        self,
        data_paths,
        datasets_weights=None,
        frames_per_clip=16,
        fps=None,
        dataset_fpcs=None,
        frame_step=4,
        num_clips=1,
        transform=None,
        shared_transform=None,
        random_clip_sampling=True,
        allow_clip_overlap=False,
        filter_short_videos=False,
        filter_long_videos=int(10**9),
        duration=None,  # duration in seconds
        sequence_labels=False,
        return_sample_path=False,
        train_frac=1.0,
        subset_seed=0,
    ):
        self.data_paths = data_paths
        self.datasets_weights = datasets_weights
        self.frame_step = frame_step
        self.num_clips = num_clips
        self.transform = transform
        self.shared_transform = shared_transform
        self.random_clip_sampling = random_clip_sampling
        self.allow_clip_overlap = allow_clip_overlap
        self.filter_short_videos = filter_short_videos
        self.filter_long_videos = filter_long_videos
        self.duration = duration
        self.fps = fps
        # When True, __getitem__ returns (buffer, label, clip_indices, sample_path)
        # instead of the default (buffer, label, clip_indices). The sample_path is
        # the absolute video path used by *MultiLabel* wrappers in
        # multilabel dataset wrappers to join
        # annotations from a sidecar CSV.
        self.return_sample_path = return_sample_path
        # When True, multi-token labels (e.g. "3 3 5 5 7 7 7 7" for an
        # 8-step frame-wise sequence) are decoded into LongTensor([T]) on
        # __getitem__. Single-int labels are unaffected.
        self.sequence_labels = sequence_labels

        if sum([v is not None for v in (fps, duration, frame_step)]) != 1:
            raise ValueError(
                f"Must specify exactly one of either {fps=}, {duration=}, or {frame_step=}."
            )

        if isinstance(data_paths, str):
            data_paths = [data_paths]

        if dataset_fpcs is None:
            self.dataset_fpcs = [frames_per_clip for _ in data_paths]
        else:
            if len(dataset_fpcs) != len(data_paths):
                raise ValueError(
                    "Frames per clip not properly specified for NFS data paths"
                )
            self.dataset_fpcs = dataset_fpcs

        if VideoReader is None:
            raise ImportError(
                'Unable to import "decord" which is required to read videos.'
            )

        # Load video paths and labels
        samples, labels = [], []
        self.num_samples_per_dataset = []
        for data_path in self.data_paths:

            if data_path[-4:] == ".csv":
                try:
                    data = pd.read_csv(data_path, header=None, delimiter=" ")
                except pd.errors.ParserError:
                    # In image captioning datasets where we have space, we use :: as delimiter.
                    data = pd.read_csv(data_path, header=None, delimiter="::")

                # A trailing delimiter yields an all-empty column; drop it with blank rows.
                data = data.dropna(how="all").dropna(axis=1, how="all")
                if data.empty:
                    logger.warning(f"No usable rows found in CSV dataset: {data_path}")
                    self.num_samples_per_dataset.append(0)
                    continue

                if data.shape[1] < 2:
                    raise ValueError(f"Expected at least 2 columns in dataset CSV, got {data.shape[1]}: {data_path}")

                label_frame = data.iloc[:, 1:]
                valid_mask = data.iloc[:, 0].notna()
                if label_frame.shape[1] == 1:
                    valid_mask &= label_frame.iloc[:, 0].notna()
                else:
                    # Multi-task rows must provide every task label; malformed rows are skipped.
                    valid_mask &= label_frame.notna().all(axis=1)

                dropped_rows = int((~valid_mask).sum())
                if dropped_rows:
                    logger.warning(f"Dropping {dropped_rows} malformed rows from dataset CSV: {data_path}")

                data = data.loc[valid_mask].reset_index(drop=True)
                samples += list(data.iloc[:, 0])
                if label_frame.shape[1] == 1:
                    labels += list(data.iloc[:, 1])
                else:
                    labels += [
                        " ".join(_stringify_label_token(value) for value in row)
                        for row in data.iloc[:, 1:].itertuples(index=False, name=None)
                    ]
                num_samples = len(data)
                self.num_samples_per_dataset.append(num_samples)

            elif data_path[-4:] == ".npy":
                data = np.load(data_path, allow_pickle=True)
                data = list(map(lambda x: repr(x)[1:-1], data))
                samples += data
                labels += [0] * len(data)
                num_samples = len(data)
                self.num_samples_per_dataset.append(len(data))

        self.per_dataset_indices = ConcatIndices(self.num_samples_per_dataset)

        # [Optional] Weights for each sample to be used by downstream
        # weighted video sampler
        self.sample_weights = None
        if self.datasets_weights is not None:
            self.sample_weights = []
            for dw, ns in zip(self.datasets_weights, self.num_samples_per_dataset):
                self.sample_weights += [dw / ns] * ns

        self.samples = samples
        self.labels = labels

        # Low-shot subsetting (opt-in via train_frac < 1.0). Deterministically keep a
        # random `train_frac` fraction of samples, identical across all ranks. Applied
        # AFTER the full CSV load so the choice is over the real corpus. Restricted to
        # the single-CSV, unweighted case (every probe eval) -- multi-dataset weighted
        # mixing (pretraining) never subsets, so we hard-guard rather than silently
        # corrupt per_dataset_indices / sample_weights.
        full_n = len(self.samples)
        subset = seeded_subset_indices(full_n, train_frac, subset_seed)
        if subset is not None:
            if self.datasets_weights is not None or len(self.num_samples_per_dataset) > 1:
                raise ValueError(
                    "train_frac subsetting is only supported for a single unweighted "
                    "dataset CSV (probe evals); got "
                    f"{len(self.num_samples_per_dataset)} datasets / "
                    f"weights={self.datasets_weights}."
                )
            self.samples = [self.samples[i] for i in subset]
            self.labels = [self.labels[i] for i in subset]
            self.num_samples_per_dataset = [len(self.samples)]
            self.per_dataset_indices = ConcatIndices(self.num_samples_per_dataset)
            logger.info(
                f"Low-shot subset: kept {len(self.samples)} / {full_n} samples "
                f"(train_frac={train_frac}, subset_seed={subset_seed})"
            )

        self.max_failed_sample_retries = MAX_FAILED_SAMPLE_RETRIES

    def _maybe_decode_sequence_label(self, label):
        """Decode a space-delimited integer-list label into LongTensor([T]).

        Multi-token labels are stored as strings like "3 3 5 5 7 7 7 7" by
        `_stringify_label_token`. When `sequence_labels=True`, the trainer
        (per-frame path) expects a 1-D integer tensor per sample; the default
        collate then stacks across the batch to [B, T].

        Pass-through when:
          - sequence_labels is False (default), or
          - the label is already an integer (single-task pooled-clip CSVs).
        """
        if not self.sequence_labels:
            return label
        if isinstance(label, (int, np.integer)):
            return torch.tensor([int(label)], dtype=torch.long)
        if isinstance(label, str):
            tokens = label.split()
            if not tokens:
                return torch.zeros(0, dtype=torch.long)
            return torch.tensor([int(t) for t in tokens], dtype=torch.long)
        return label

    def __getitem__(self, index):
        original_index = int(index)
        attempted_samples = []
        # Bound retries so a bad sample raises instead of silently stalling distributed work.
        for attempt in range(self.max_failed_sample_retries):
            sample = self.samples[index]
            if not isinstance(sample, str):
                logger.warning(f"Invalid sample at index {index}: {sample!r}")
                loaded_sample = None
            else:
                if sample.split(".")[-1].lower() in ("jpg", "png", "jpeg"):
                    loaded_sample = self.get_item_image(index)
                else:
                    loaded_sample = self.get_item_video(index)

            if loaded_sample:
                if attempt > 0:
                    logger.warning(
                        "Recovered dataset sample after %d retries "
                        "(original_index=%d, final_index=%d, sample=%s)",
                        attempt,
                        original_index,
                        index,
                        sample,
                    )
                return loaded_sample

            attempted_samples.append(sample if isinstance(sample, str) else repr(sample))
            index = int(np.random.randint(self.__len__()))

        attempted_preview = ", ".join(repr(path) for path in attempted_samples[:4])
        if len(attempted_samples) > 4:
            attempted_preview += ", ..."
        raise RuntimeError(
            "Failed to load dataset sample after "
            f"{self.max_failed_sample_retries} attempts "
            f"(original_index={original_index}, attempted_samples=[{attempted_preview}])"
        )

    def get_item_video(self, index):
        sample = self.samples[index]
        dataset_idx, _ = self.per_dataset_indices[index]
        frames_per_clip = self.dataset_fpcs[dataset_idx]

        buffer, clip_indices = self.loadvideo_decord(
            sample, frames_per_clip
        )  # [T H W 3]
        loaded_video = len(buffer) > 0
        if not loaded_video:
            return

        # Label/annotations for video
        label = self._maybe_decode_sequence_label(self.labels[index])

        def split_into_clips(video):
            """Split video into a list of clips"""
            fpc = frames_per_clip
            nc = self.num_clips
            return [video[i * fpc : (i + 1) * fpc] for i in range(nc)]

        # Parse video into frames & apply data augmentations
        if self.shared_transform is not None:
            buffer = self.shared_transform(buffer)
        buffer = split_into_clips(buffer)
        if self.transform is not None:
            buffer = [self.transform(clip) for clip in buffer]

        if self.return_sample_path:
            return buffer, label, clip_indices, sample
        return buffer, label, clip_indices

    def get_item_image(self, index):
        sample = self.samples[index]
        dataset_idx, _ = self.per_dataset_indices[index]
        fpc = self.dataset_fpcs[dataset_idx]

        try:
            image_tensor = torchvision.io.read_image(
                path=sample, mode=torchvision.io.ImageReadMode.RGB
            )
        except Exception as exc:
            logger.warning(f"failed to read image {sample}: {exc}")
            return
        label = self._maybe_decode_sequence_label(self.labels[index])
        clip_indices = [np.arange(start=0, stop=fpc, dtype=np.int32)]

        # Expanding the input image [3, H, W] ==> [T, 3, H, W]
        buffer = image_tensor.unsqueeze(dim=0).repeat((fpc, 1, 1, 1))
        buffer = buffer.permute((0, 2, 3, 1))  # [T, 3, H, W] ==> [T H W 3]

        if self.shared_transform is not None:
            # Technically we can have only transform, doing this just for the sake of consistency with videos.
            buffer = self.shared_transform(buffer)

        if self.transform is not None:
            buffer = [self.transform(buffer)]

        if self.return_sample_path:
            return buffer, label, clip_indices, sample
        return buffer, label, clip_indices

    def loadvideo_decord(self, sample, fpc):
        """Load video content using Decord"""

        fname = sample
        if not os.path.exists(fname):
            warnings.warn(f"video path not found {fname=}")
            return [], None

        _fsize = os.path.getsize(fname)
        if _fsize > self.filter_long_videos:
            warnings.warn(f"skipping long video of size {_fsize=} (bytes)")
            return [], None

        try:
            # num_threads=1: under 4-rank DDP on Polaris, num_threads=-1 (all CPUs)
            # blows past pthread limits and triggers `can't start new thread`.
            vr = VideoReader(fname, num_threads=1, ctx=cpu(0))
        except Exception as exc:
            logger.warning(f"failed to open video {fname}: {exc}")
            return [], None

        fstp = self.frame_step
        if self.duration is not None or self.fps is not None:
            video_fps = None
            try:
                video_fps = math.ceil(vr.get_avg_fps())
            except Exception as e:
                logger.warning(e)

            if self.duration is not None:
                assert self.fps is None
                if video_fps is None:
                    logger.warning(f"failed to infer video fps for {fname}; skipping sample")
                    return [], None
                fstp = int(self.duration * video_fps / fpc)
            else:
                assert self.duration is None
                if video_fps is None:
                    logger.warning(f"failed to infer video fps for {fname}; skipping sample")
                    return [], None
                if self.fps <= 0:
                    logger.warning(f"invalid target fps={self.fps} for {fname}; skipping sample")
                    return [], None
                if video_fps < self.fps:
                    logger.warning(
                        "video fps (%s) is lower than requested fps (%s) for %s; "
                        "clamping frame step to 1",
                        video_fps,
                        self.fps,
                        fname,
                    )
                    fstp = 1
                else:
                    fstp = video_fps // self.fps

        if fstp is None or fstp <= 0:
            logger.warning(f"computed invalid frame step {fstp} for {fname}; clamping to 1")
            fstp = 1
        clip_len = int(fpc * fstp)

        if self.filter_short_videos and len(vr) < clip_len:
            warnings.warn(f"skipping video of length {len(vr)}")
            return [], None

        vr.seek(0)  # Go to start of video before sampling frames

        # Partition video into equal sized segments and sample each clip
        # from a different segment
        partition_len = len(vr) // self.num_clips

        all_indices, clip_indices = [], []
        for i in range(self.num_clips):

            if partition_len >= clip_len:
                # If partition_len >= clip len, sample a contiguous window of
                # clip_len frames within the segment. Previously `>` (strict)
                # sent exact-fit clips (e.g. 48 == 3*16 or 64 == 4*16) into the `else` branch below, where `sample_len =
                # clip_len - 1 = 15` dropped frame 15/31/47/63 and duplicated
                # frame 14/30/46/62! Also use exact step indexing instead of
                # `np.linspace(start, end, fpc)` so step size is exact `fstp`.
                end_indx = clip_len
                if self.random_clip_sampling and partition_len > clip_len:
                    end_indx = np.random.randint(clip_len, partition_len)
                start_indx = end_indx - clip_len
                indices = start_indx + np.arange(fpc, dtype=np.int64) * fstp
                indices = np.clip(indices, start_indx, end_indx - 1).astype(np.int64)
                # --
                indices = indices + i * partition_len
            else:
                # If partition overlap not allowed and partition_len < clip_len
                # then repeatedly append the last frame in the segment until
                # we reach the desired clip length
                if not self.allow_clip_overlap:
                    indices = np.linspace(0, partition_len, num=partition_len // fstp)
                    indices = np.concatenate(
                        (
                            indices,
                            np.ones(fpc - partition_len // fstp) * partition_len,
                        )
                    )
                    indices = np.clip(indices, 0, partition_len - 1).astype(np.int64)
                    # --
                    indices = indices + i * partition_len

                # If partition overlap is allowed and partition_len < clip_len
                # then start_indx of segment i+1 will lie within segment i
                else:
                    sample_len = min(clip_len, len(vr)) - 1
                    indices = np.linspace(0, sample_len, num=sample_len // fstp)
                    indices = np.concatenate(
                        (
                            indices,
                            np.ones(fpc - sample_len // fstp) * sample_len,
                        )
                    )
                    indices = np.clip(indices, 0, sample_len - 1).astype(np.int64)
                    # --
                    clip_step = 0
                    if len(vr) > clip_len:
                        clip_step = (len(vr) - clip_len) // (self.num_clips - 1)
                    indices = indices + i * clip_step

            clip_indices.append(indices)
            all_indices.extend(list(indices))

        try:
            buffer = vr.get_batch(all_indices).asnumpy()
        except Exception as exc:
            logger.warning(f"failed to decode video {fname}: {exc}")
            return [], None
        return buffer, clip_indices

    def __len__(self):
        return len(self.samples)
