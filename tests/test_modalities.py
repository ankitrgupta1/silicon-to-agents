import pytest

from s2a.modalities import (audio_chunks, diffusion_seconds, image_tokens, latent_compression,
                            realtime_factor, video_tokens)


def test_image_tokens():
    assert image_tokens(336, 336, patch=14) == 576          # LLaVA-1.5 style
    assert image_tokens(224, 224, patch=16) == 196          # ViT-B/16
    assert image_tokens(448, 448, patch=14, merge=2) == 256


def test_video_tokens():
    assert video_tokens(60, 2, 256) == 30_720               # a minute at 2 fps


def test_audio():
    assert audio_chunks(3600) == 120
    assert audio_chunks(31) == 2
    assert realtime_factor(0.1, 0.2) == 0.5


def test_latent_and_diffusion():
    assert latent_compression(512, 512) == 48
    assert diffusion_seconds(30, 0.1) == pytest.approx(3.0)
    assert diffusion_seconds(4, 0.1) == pytest.approx(0.4)


def test_bad_inputs():
    with pytest.raises(ValueError):
        image_tokens(0, 10)
    with pytest.raises(ValueError):
        realtime_factor(1, 0)
