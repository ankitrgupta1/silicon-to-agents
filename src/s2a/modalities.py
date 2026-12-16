"""Sizing arithmetic for models beyond text: vision, video, speech and image generation.

The same inference ideas apply to every modality; what changes is how many
tokens (or steps) the input or output turns into. These helpers make that
count concrete so you can see where the cost comes from.
"""

from __future__ import annotations

import math


def image_tokens(height: int, width: int, patch: int = 14, merge: int = 1) -> int:
    """Tokens a vision encoder produces for one image.

    The image is cut into ``patch`` x ``patch`` squares, one token each. Some
    models then merge each ``merge`` x ``merge`` group of neighbours into one
    token to cut the count.
    """
    if min(height, width, patch, merge) <= 0:
        raise ValueError("sizes must be positive")
    return (height // patch) * (width // patch) // (merge * merge)


def video_tokens(seconds: float, frames_per_second: float, tokens_per_frame: int) -> int:
    """Tokens for a video, sampling only ``frames_per_second`` frames."""
    if seconds < 0 or frames_per_second <= 0 or tokens_per_frame <= 0:
        raise ValueError("bad inputs")
    return math.ceil(seconds * frames_per_second) * tokens_per_frame


def audio_chunks(seconds: float, chunk_seconds: float = 30.0) -> int:
    """Number of fixed-length chunks (Whisper uses 30 s) needed to cover the audio."""
    if seconds < 0 or chunk_seconds <= 0:
        raise ValueError("bad inputs")
    return math.ceil(seconds / chunk_seconds)


def realtime_factor(compute_seconds: float, audio_seconds: float) -> float:
    """Time to produce (or process) audio divided by its length. Below 1 keeps up with playback."""
    if audio_seconds <= 0 or compute_seconds < 0:
        raise ValueError("bad inputs")
    return compute_seconds / audio_seconds


def latent_compression(height: int, width: int, factor: int = 8,
                       channels: int = 3, latent_channels: int = 4) -> float:
    """How many times fewer numbers a latent-diffusion model works on than the full image."""
    if min(height, width, factor, channels, latent_channels) <= 0:
        raise ValueError("bad inputs")
    full = height * width * channels
    latent = (height // factor) * (width // factor) * latent_channels
    return full / latent


def diffusion_seconds(steps: int, seconds_per_step: float, frames: int = 1) -> float:
    """Rough generation time: every step is a full pass over every frame."""
    if steps <= 0 or seconds_per_step < 0 or frames <= 0:
        raise ValueError("bad inputs")
    return steps * seconds_per_step * frames
