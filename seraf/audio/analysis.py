from dataclasses import dataclass

import numpy as np
import soundfile as sf

from .io import read_frames


@dataclass(frozen=True)
class AudioAnalysis:
    peak: float
    rms: float
    dc_offset: tuple[float, ...]
    silence_fraction: float
    clipping_samples: int


def analyze(source: sf.SoundFile, silence_threshold: float) -> AudioAnalysis:
    """Analyze native decoded samples using bounded blocks and float64 aggregates."""
    peak = 0.0
    squares = 0.0
    channel_sums = np.zeros(source.channels, dtype=np.float64)
    silent_frames = clipped_samples = 0
    for first in range(0, source.frames, 65536):
        audio = read_frames(source, first, min(65536, source.frames - first))
        magnitude = np.abs(audio)
        peak = max(peak, float(magnitude.max()))
        squares += float(np.square(audio, dtype=np.float64).sum())
        channel_sums += audio.sum(axis=1, dtype=np.float64)
        silent_frames += int(np.count_nonzero(np.all(magnitude <= silence_threshold, axis=0)))
        clipped_samples += int(np.count_nonzero(magnitude >= 1))
    return AudioAnalysis(
        peak, (squares / (source.frames * source.channels)) ** 0.5,
        tuple(float(channel) / source.frames for channel in channel_sums),
        silent_frames / source.frames, clipped_samples,
    )
