# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from logging import getLogger

_GLOBAL_SEED = 0
logger = getLogger()


def init_data(
    batch_size,
    transform=None,
    shared_transform=None,
    data="ImageNet",
    collator=None,
    pin_mem=True,
    num_workers=8,
    world_size=1,
    rank=0,
    root_path=None,
    training=True,
    drop_last=True,
    subset_file=None,
    clip_len=None,
    dataset_fpcs=None,
    frame_sample_rate=None,
    duration=None,
    fps=None,
    num_clips=1,
    random_clip_sampling=True,
    allow_clip_overlap=False,
    filter_short_videos=False,
    filter_long_videos=int(1e9),
    datasets_weights=None,
    sampling_temperature=0.5,
    min_clip_std=None,
    persistent_workers=False,
    deterministic=True,
    log_dir=None,
    sequence_labels=False,
    return_sample_path=False,
    train_frac=1.0,
    subset_seed=0,
    ipe=None,
    total_budget_samples=None,
    num_epochs=None,
    global_stream_cfg=None,
):
    if global_stream_cfg is not None and data.lower() not in ("videodataset", "tarindexeddataset"):
        raise ValueError(
            f"global_stream_cfg is only supported for data=VideoDataset or TarIndexedDataset, got {data!r}"
        )
    if data.lower() == "imagenet":
        from src.datasets.imagenet1k import make_imagenet1k

        dataset, data_loader, dist_sampler = make_imagenet1k(
            transform=transform,
            batch_size=batch_size,
            collator=collator,
            pin_mem=pin_mem,
            training=training,
            num_workers=num_workers,
            world_size=world_size,
            rank=rank,
            root_path=root_path,
            persistent_workers=persistent_workers,
            drop_last=drop_last,
            subset_file=subset_file,
        )

    elif data.lower() == "videodataset":
        from src.datasets.video_dataset import make_videodataset

        dataset, data_loader, dist_sampler = make_videodataset(
            data_paths=root_path,
            batch_size=batch_size,
            frames_per_clip=clip_len,
            dataset_fpcs=dataset_fpcs,
            frame_step=frame_sample_rate,
            duration=duration,
            fps=fps,
            num_clips=num_clips,
            random_clip_sampling=random_clip_sampling,
            allow_clip_overlap=allow_clip_overlap,
            filter_short_videos=filter_short_videos,
            filter_long_videos=filter_long_videos,
            shared_transform=shared_transform,
            transform=transform,
            datasets_weights=datasets_weights,
            collator=collator,
            num_workers=num_workers,
            pin_mem=pin_mem,
            persistent_workers=persistent_workers,
            world_size=world_size,
            rank=rank,
            deterministic=deterministic,
            log_dir=log_dir,
            sequence_labels=sequence_labels,
            return_sample_path=return_sample_path,
            train_frac=train_frac,
            subset_seed=subset_seed,
            global_stream_cfg=global_stream_cfg,
        )

    elif data.lower() == "tarindexeddataset":
        from src.datasets.tar_index import make_tarindexed_dataset

        dataset, data_loader, dist_sampler = make_tarindexed_dataset(
            index_paths=root_path,
            batch_size=batch_size,
            frames_per_clip=clip_len or (dataset_fpcs[0] if dataset_fpcs else 16),
            dataset_fpcs=dataset_fpcs,
            frame_step=frame_sample_rate,
            duration=duration,
            fps=fps,
            num_clips=num_clips,
            random_clip_sampling=random_clip_sampling,
            allow_clip_overlap=allow_clip_overlap,
            filter_short_videos=filter_short_videos,
            filter_long_videos=filter_long_videos,
            shared_transform=shared_transform,
            transform=transform,
            datasets_weights=datasets_weights,
            collator=collator,
            num_workers=num_workers,
            pin_mem=pin_mem,
            persistent_workers=persistent_workers,
            world_size=world_size,
            rank=rank,
            min_clip_std=min_clip_std,
            global_stream_cfg=global_stream_cfg,
        )

    elif data.lower() == "webdataset":
        from src.datasets.webdataset import make_webdataset

        dataset, data_loader, dist_sampler = make_webdataset(
            data_paths=root_path,
            batch_size=batch_size,
            frames_per_clip=clip_len,
            dataset_fpcs=dataset_fpcs,
            frame_step=frame_sample_rate,
            duration=duration,
            fps=fps,
            num_clips=num_clips,
            random_clip_sampling=random_clip_sampling,
            allow_clip_overlap=allow_clip_overlap,
            filter_short_videos=filter_short_videos,
            filter_long_videos=filter_long_videos,
            shared_transform=shared_transform,
            transform=transform,
            datasets_weights=datasets_weights,
            sampling_temperature=sampling_temperature,
            collator=collator,
            num_workers=num_workers,
            pin_mem=pin_mem,
            persistent_workers=persistent_workers,
            world_size=world_size,
            rank=rank,
            deterministic=deterministic,
            log_dir=log_dir,
            ipe=ipe,
            total_budget_samples=total_budget_samples,
            num_epochs=num_epochs,
            **({} if min_clip_std is None else {"min_clip_std": min_clip_std}),
        )

    return (data_loader, dist_sampler)
