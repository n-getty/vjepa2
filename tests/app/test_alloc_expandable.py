"""expandable_segments is set only where it was measured to work."""

import pytest

from app.main_dist_aurora import _wants_expandable_segments


def _params(ckpt=False, **extra):
    return {"app": "vjepa_2_1", "model": {"use_activation_checkpointing": ckpt}, **extra}


@pytest.mark.parametrize(
    "params,tasks,expected",
    [
        (_params(), 12, True),
        (_params(), 4, False),
        (_params(ckpt=True), 12, False),
        (_params(eval_name="video_classification_frozen"), 12, False),
        ({"app": "vjepa_droid", "model": {}}, 12, False),
    ],
)
def test_wants_expandable_segments(params, tasks, expected):
    assert _wants_expandable_segments(params, tasks) is expected
