from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf


BITS = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}


class AudioError(ValueError):
    """Invalid or unsupported audio."""


@dataclass(frozen=True)
class AudioInfo:
    sample_rate: int
    channels: int
    frames: int
    audio_subtype: str

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.sample_rate


def validate_samples(audio: np.ndarray) -> None:
    """Require finite CPU NumPy float32 samples in [channels, samples] order."""
    if audio.dtype != np.float32 or audio.ndim != 2 or not audio.shape[0] or not audio.shape[1]:
        raise AudioError("Expected nonempty float32 [channels, samples]")
    if not np.isfinite(audio).all():
        raise AudioError("Audio contains NaN or Inf")


def _check_container(path: Path, info: AudioInfo) -> None:
    # Decoders may shorten a truncated RIFF to the physically available frames.
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        header = stream.read(12)
        endian = "little" if header[:4] == b"RIFF" else "big"
        end = int.from_bytes(header[4:8], endian) + 8
        if header[:4] not in {b"RIFF", b"RIFX"} or header[8:12] != b"WAVE" or not 12 <= end <= size:
            raise AudioError("Invalid or truncated RIFF/RIFX WAV header")
        found_data = False
        while stream.tell() < end:
            chunk = stream.read(8)
            length = int.from_bytes(chunk[4:8], endian)
            next_chunk = stream.tell() + length + length % 2
            if len(chunk) != 8 or next_chunk > end:
                raise AudioError("Truncated WAV chunk")
            if chunk[:4] == b"data":
                expected = info.frames * info.channels * (BITS[info.audio_subtype] // 8)
                if found_data or length != expected:
                    raise AudioError("WAV data chunk disagrees with decoded frame count or storage width")
                found_data = True
            stream.seek(next_chunk)
        if not found_data:
            raise AudioError("WAV data chunk missing")


@contextmanager
def open_wav(path: Path, *, check_container: bool = False) -> Iterator[tuple[sf.SoundFile, AudioInfo]]:
    try:
        with sf.SoundFile(path, mode="r") as source:
            info = AudioInfo(source.samplerate, source.channels, source.frames, source.subtype)
            if source.format not in {"WAV", "WAVEX"} or info.audio_subtype not in BITS:
                raise AudioError("Expected RIFF/RIFX WAV PCM 16/24/32 or IEEE float")
            if info.channels not in {1, 2} or info.frames <= 0 or info.sample_rate <= 0:
                raise AudioError("Expected nonempty mono or stereo WAV")
            if check_container:
                _check_container(path, info)
            yield source, info
    except sf.SoundFileError as exc:
        raise AudioError(f"WAV backend error: {getattr(exc, 'error_string', None) or type(exc).__name__}") from exc


def read_frames(source: sf.SoundFile, start: int, count: int) -> np.ndarray:
    """Read a bounded CPU float32 [channels, samples] block at native rate."""
    if start < 0 or count <= 0 or start + count > source.frames:
        raise AudioError(f"Invalid source frame interval [{start}, {start + count})")
    source.seek(start)
    decoded = source.read(count, dtype="float32", always_2d=True)
    if decoded.shape != (count, source.channels):
        raise AudioError(f"Incomplete WAV decode at frame {start}")
    audio = np.ascontiguousarray(decoded.T)
    validate_samples(audio)
    return audio


def export_wav(path: Path, audio: np.ndarray, sample_rate: int, *,
               raw_root: Path, output_root: Path, subtype: str) -> None:
    """Exclusively create a WAV from CPU float32 [channels, samples]."""
    validate_samples(audio)
    raw_root, output_root, path = raw_root.resolve(), output_root.resolve(), path.resolve()
    if (not path.is_relative_to(output_root) or path.is_relative_to(raw_root)
            or output_root.is_relative_to(raw_root) or raw_root.is_relative_to(output_root)):
        raise AudioError("Export requires an output root disjoint from the source root")
    if path.suffix.lower() != ".wav" or sample_rate != 48000 or audio.shape[0] != 2 or subtype not in {"FLOAT", "PCM_24"}:
        raise AudioError("Export requires 48 kHz stereo WAV with subtype FLOAT or PCM_24")
    if subtype == "PCM_24" and (float(audio.min()) < -1 or float(audio.max()) > 1 - 2**-23):
        raise AudioError("Audio exceeds PCM24 range. Use explicit FLOAT export to preserve amplitudes")

    if not path.parent.is_dir():
        raise AudioError("Export parent directory must already exist")
    with path.open("xb") as stream:
        try:
            with sf.SoundFile(stream, mode="w", samplerate=sample_rate, channels=2,
                              format="WAV", subtype=subtype) as target:
                target.write(audio.T)
        except (OSError, sf.SoundFileError, ValueError):
            stream.close()
            path.unlink()
            raise
