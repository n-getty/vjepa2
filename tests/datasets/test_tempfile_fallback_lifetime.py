# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Regression test for the tempfile-fallback race in loadvideo_decord.

A clip that fails decord's zero-copy BytesIO open falls back to writing the
bytes to a NamedTemporaryFile and reopening VideoReader(tmp_name). Decord
decodes frames lazily (get_avg_fps/seek/get_batch), so removing tmp_name
right after VideoReader() opens -- as the code used to -- deletes the file
out from under decord's later reads. This is exactly the crash that took
down job 8758240 (a corrupted-GOP clip forced extra re-seeks, one landed
after the unlink, and decord's C++ demuxer thread raised std::system_error,
uncatchable from Python, which terminated the whole DataLoader worker and
hung a 3072-rank collective).

These tests stub decord's VideoReader so no real mp4 bytes are needed; they
assert the temp file is still on disk at every decord call site and is
cleaned up exactly once, after the last read.
"""
import os

import numpy as np
import pytest

from src.datasets import webdataset as wds_mod
from src.datasets.webdataset import VideoDecoder


class _FakeVideoReader:
    """Stands in for decord.VideoReader. Fails on the BytesIO path (forcing
    the tempfile fallback) and records whether the backing file existed at
    each call, so tests can assert cleanup happens only after get_batch()."""

    def __init__(self, path_or_bytesio, num_threads=1, ctx=None):
        if not isinstance(path_or_bytesio, str):
            raise RuntimeError("simulated decord failure on BytesIO open")
        self.path = path_or_bytesio
        self._n = 8
        self.exists_at_open = os.path.exists(self.path)

    def get_avg_fps(self):
        assert os.path.exists(self.path), "tmp file removed before get_avg_fps()"
        return 30.0

    def __len__(self):
        return self._n

    def seek(self, i):
        assert os.path.exists(self.path), "tmp file removed before seek()"

    def get_batch(self, indices):
        assert os.path.exists(self.path), "tmp file removed before get_batch()"

        class _Batch:
            def asnumpy(_self):
                return np.zeros((len(indices), 4, 4, 3), dtype=np.uint8)

        return _Batch()


def _make_decoder(**kwargs):
    defaults = dict(
        frames_per_clip=4,
        frame_step=1,
        num_clips=1,
        transform=None,
        shared_transform=None,
        min_clip_std=0.0,
    )
    defaults.update(kwargs)
    return VideoDecoder(**defaults)


def test_tempfile_survives_until_get_batch(monkeypatch):
    monkeypatch.setattr(wds_mod, "VideoReader", _FakeVideoReader)
    decoder = _make_decoder()
    buffer, clip_indices = decoder.loadvideo_decord(b"not a real mp4", fpc=4)
    assert buffer.shape[0] == 4


def test_tempfile_removed_after_success(monkeypatch, tmp_path):
    created = {}

    real_named_tempfile = wds_mod.tempfile.NamedTemporaryFile

    def _tracking_tempfile(*args, **kwargs):
        f = real_named_tempfile(*args, **kwargs)
        created["path"] = f.name
        return f

    monkeypatch.setattr(wds_mod.tempfile, "NamedTemporaryFile", _tracking_tempfile)
    monkeypatch.setattr(wds_mod, "VideoReader", _FakeVideoReader)

    decoder = _make_decoder()
    decoder.loadvideo_decord(b"not a real mp4", fpc=4)

    assert "path" in created
    assert not os.path.exists(created["path"]), "temp file leaked after decode"


def test_tempfile_removed_even_on_short_video_reject(monkeypatch):
    # filter_short_videos triggers an early `return [], None` mid-function --
    # cleanup must still fire via the function-wide finally.
    monkeypatch.setattr(wds_mod, "VideoReader", _FakeVideoReader)
    created = {}
    real_named_tempfile = wds_mod.tempfile.NamedTemporaryFile

    def _tracking_tempfile(*args, **kwargs):
        f = real_named_tempfile(*args, **kwargs)
        created["path"] = f.name
        return f

    monkeypatch.setattr(wds_mod.tempfile, "NamedTemporaryFile", _tracking_tempfile)

    decoder = _make_decoder(filter_short_videos=True, frame_step=1)
    # _FakeVideoReader reports len()==8; force clip_len far above that.
    decoder.frames_per_clip = 100
    out = decoder.loadvideo_decord(b"not a real mp4", fpc=100)

    assert out == ([], None)
    assert "path" in created
    assert not os.path.exists(created["path"]), "temp file leaked on early reject"
