from math import gcd

import numpy as np
from scipy.signal import firwin, resample_poly
import soundfile as sf

from .io import AudioError, read_frames, validate_samples


def rate_factors(source_rate: int, target_rate: int) -> tuple[int, int]:
    if source_rate <= 0 or target_rate <= 0:
        raise AudioError("Sample rates must be positive")
    divisor = gcd(source_rate, target_rate)
    up, down = target_rate // divisor, source_rate // divisor
    if max(up, down) > 1024 or source_rate > 384000:
        raise AudioError("Unsupported source sample rate for bounded polyphase resampling")
    return up, down


def output_frames(frames: int, source_rate: int, target_rate: int) -> int:
    up, down = rate_factors(source_rate, target_rate)
    return (frames * up + down - 1) // down


def read_stereo(source: sf.SoundFile, start: int, count: int,
                target_rate: int, channel_policy: str) -> np.ndarray:
    """Read CPU float32 [2, count] on the target-rate sample grid."""
    up, down = rate_factors(source.samplerate, target_rate)
    total = output_frames(source.frames, source.samplerate, target_rate)
    if start < 0 or count <= 0 or start + count > total:
        raise AudioError("Requested target sample interval is outside the recording")
    if source.channels != 2 and (source.channels != 1 or channel_policy != "duplicate_mono"):
        raise AudioError("Channel policy requires a stereo WAV")
    if up == down:
        audio = read_frames(source, start, count)
    else:
        # Align the read origin to a full phase cycle. Add both halves of
        # The centered FIR's support plus guard samples before taking the slice.
        max_rate = max(up, down)
        half_taps = 10 * max_rate
        context = (half_taps + up - 1) // up + 2
        first = max(0, (start * down // up - context) // down * down)
        last = min(source.frames, ((start + count) * down + up - 1) // up + context)
        native = read_frames(source, first, last - first)
        taps = firwin(2 * half_taps + 1, 1 / max_rate, window=("kaiser", 8.6)).astype(np.float32)
        filtered = resample_poly(native, up, down, axis=1, window=taps, padtype="constant")
        offset = start - first * up // down
        audio = filtered[:, offset:offset + count]
    if source.channels == 1:
        audio = np.repeat(audio, 2, axis=0)
    audio = np.ascontiguousarray(audio)
    if audio.shape != (2, count):
        raise AudioError("Resampling produced an incomplete window")
    validate_samples(audio)
    return audio
