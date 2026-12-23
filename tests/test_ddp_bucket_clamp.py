from src.utils.distributed import clamp_encoder_bucket_mb

MB = 2**20


def test_tiny_encoder_clamps_below_empty_bucket_threshold():
    # vit_tiny encoder grads 22.1 MB: caps <= 10 train on XPU, >= 11 abort with "Empty bucket specified".
    assert clamp_encoder_bucket_mb(25, int(22.1 * MB)) == 8
    assert clamp_encoder_bucket_mb(25, int(22.1 * MB)) <= 10


def test_larger_encoders_keep_default():
    assert clamp_encoder_bucket_mb(25, 300 * MB) == 25
    assert clamp_encoder_bucket_mb(25, 100 * MB) == 25


def test_explicit_smaller_cap_is_respected_and_floor_is_one():
    assert clamp_encoder_bucket_mb(4, 300 * MB) == 4
    assert clamp_encoder_bucket_mb(25, 1 * MB) == 1
