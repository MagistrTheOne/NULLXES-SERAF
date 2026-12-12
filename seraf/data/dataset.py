from bisect import bisect_right
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from ..audio.io import AudioError, open_wav
from ..audio.resample import output_frames, read_stereo
from ..config import CodecConfig, DatasetConfig, resolve_inside
from ..context import context_interval
from .manifest import SHA256_PATTERN, Track, hash_file, load_approvals, parse_json, read_manifest
from .split import available_windows, plan_split, split_generation
from .validator import validate_inventory
from .windows import window_at, window_count


class AudioWindow(TypedDict):
    audio: torch.Tensor
    mask: torch.Tensor
    track_id: str
    composition_id: str
    offset_samples: int
    valid_samples: int


class ContextWindow(AudioWindow):
    context_audio: torch.Tensor
    context_offset: int
    center_offset: int
    total_samples: int


class AudioBatch(TypedDict):
    audio: torch.Tensor
    mask: torch.Tensor
    track_id: list[str]
    composition_id: list[str]
    offset_samples: torch.Tensor
    valid_samples: torch.Tensor


def _signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def published_tracks(config: DatasetConfig, name: str) -> tuple[str, list[Track]]:
    if name not in {"train", "validation"}:
        raise ValueError("Expected train or validation")
    root = resolve_inside(config.manifest_dir, "split")
    pointer = parse_json(resolve_inside(root, "current.json").read_text(encoding="utf-8"))
    generation = pointer.get("generation") if isinstance(pointer, dict) else None
    if not isinstance(generation, str) or not SHA256_PATTERN.fullmatch(generation):
        raise ValueError("Invalid current split generation")
    folder = resolve_inside(root, generation)
    metadata = parse_json(resolve_inside(folder, "split.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("sha256"), dict):
        raise ValueError("Invalid split metadata")
    # Replaying decisions for all hashes also covers revoked, previously discarded copies.
    expected, identity = plan_split(config, validate_inventory(config))
    if (generation != split_generation(identity)
            or {key: value for key, value in metadata.items() if key != "sha256"} != identity):
        raise ValueError("Split is stale or incompatible. Repeat data scan and data split")
    available_windows(config, expected)
    partitions = {}
    for part in ("train", "validation"):
        filename = f"{part}.jsonl"
        manifest = resolve_inside(folder, filename)
        signature = _signature(manifest)
        if hash_file(manifest) != metadata["sha256"].get(filename):
            raise ValueError(f"Invalid checksum for split manifest: {filename}")
        partitions[part] = read_manifest(manifest)
        if partitions[part] != expected[part]:
            raise ValueError(f"Split content does not match current composition groups: {filename}")
        if _signature(manifest) != signature:
            raise ValueError(f"Split manifest changed while being read: {filename}")
    for field in ("composition_id", "content_hash"):
        if {getattr(track, field) for track in partitions["train"]} & {
            getattr(track, field) for track in partitions["validation"]
        }:
            raise ValueError(f"Split leakage through {field}")
    return generation, partitions[name]


class AudioWindowDataset(Dataset[AudioWindow]):
    """Lazy WAV samples. Build one dataset per epoch before spawning workers."""

    def __init__(self, config: DatasetConfig, split: Literal["train", "validation"], *, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.config = config
        self.epoch = epoch
        self.tracks: list[tuple[Track, tuple[int, int, int, int], int]] = []
        self.ends: list[int] = []
        hashes = set()
        approvals = load_approvals(config)
        self.generation, tracks = published_tracks(config, split)
        for track in tracks:
            if (track.validation_status != "valid" or not track.training_approved
                    or not track.composition_id or track.frames is None or track.sample_rate is None
                    or track.content_hash in hashes):
                raise ValueError(f"Invalid or duplicated split track {track.track_id}")
            approval = approvals.get(track.relative_path)
            if (approval is None or not approval["training_approved"]
                    or approval["content_hash"] != track.content_hash
                    or approval["composition_id"] != track.composition_id
                    or approval["approval_source"] != track.approval_source
                    or approval["optional_metadata"] != track.optional_metadata):
                raise ValueError(f"Approval changed since split publication: {track.track_id}")
            hashes.add(track.content_hash)
            path = resolve_inside(config.raw_root, track.relative_path)
            signature = _signature(path)
            if hash_file(path) != track.content_hash or _signature(path) != signature:
                raise ValueError(f"Source changed since split publication: {track.track_id}")
            total = output_frames(track.frames, track.sample_rate, config.sample_rate)
            count = window_count(total, config)
            if count:
                self.tracks.append((track, signature, total))
                self.ends.append((self.ends[-1] if self.ends else 0) + count)
        if not self.ends:
            raise ValueError(f"No windows in {split} under the configured duration and tail policy")

    def __len__(self) -> int:
        return self.ends[-1]

    def __getitem__(self, index: int) -> AudioWindow:
        return self._read_window(index, None)

    def _read_window(self, index: int, codec: CodecConfig | None) -> AudioWindow | ContextWindow:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("Audio window index out of range")
        slot = bisect_right(self.ends, index)
        first = self.ends[slot - 1] if slot else 0
        track, signature, total = self.tracks[slot]
        window = window_at(total, index - first, self.config, track.track_id, self.epoch)
        interval = (context_interval(total, window.offset_samples, window.valid_samples,
                                     codec, reconstruction=True) if codec is not None else None)
        path = resolve_inside(self.config.raw_root, track.relative_path)
        try:
            if _signature(path) != signature:
                raise AudioError("Source changed after dataset construction")
            with open_wav(path) as (source, info):
                if (info.sample_rate, info.channels, info.frames, info.audio_subtype) != (
                    track.sample_rate, track.channels, track.frames, track.audio_subtype
                ):
                    raise AudioError("WAV header differs from split metadata")
                if interval is None:
                    audio = read_stereo(source, window.offset_samples, window.valid_samples,
                                        self.config.sample_rate, self.config.channel_policy)
                else:
                    context_audio = read_stereo(source, interval.start, interval.stop - interval.start,
                                                self.config.sample_rate, self.config.channel_policy)
                    center = window.offset_samples - interval.start
                    audio = np.ascontiguousarray(context_audio[:, center:center + window.valid_samples])
            if _signature(path) != signature:
                raise AudioError("Source changed during window read")
        except AudioError as exc:
            raise AudioError(f"Track {track.track_id}, offset {window.offset_samples}: {exc}") from exc

        padding = self.config.window_samples - window.valid_samples
        if padding:
            audio = np.pad(audio, ((0, 0), (0, padding)))
        composition = track.composition_id
        if composition is None:
            raise AudioError("Missing composition ID")
        item: AudioWindow = {
            "audio": torch.from_numpy(audio),
            "mask": torch.arange(self.config.window_samples) < window.valid_samples,
            "track_id": track.track_id,
            "composition_id": composition,
            "offset_samples": window.offset_samples,
            "valid_samples": window.valid_samples,
        }
        if interval is not None:
            return ContextWindow(**item, context_audio=torch.from_numpy(context_audio),
                                 context_offset=interval.start, center_offset=center,
                                 total_samples=total)
        return item


class CodecWindowDataset(AudioWindowDataset):
    """Same approved split; each useful window includes real neighbouring audio."""

    def __init__(self, config: DatasetConfig, split: Literal["train", "validation"], *,
                 epoch: int, codec: CodecConfig) -> None:
        super().__init__(config, split, epoch=epoch)
        self.codec = codec

    def __getitem__(self, index: int) -> ContextWindow:
        item = self._read_window(index, self.codec)
        return item


def collate_audio(items: list[AudioWindow]) -> AudioBatch:
    """Stack CPU float32 audio [B,2,T], bool masks [B,T] and int64 sample offsets [B]."""
    if not items:
        raise ValueError("Cannot collate an empty batch")
    return {
        "audio": torch.stack([item["audio"] for item in items]),
        "mask": torch.stack([item["mask"] for item in items]),
        "track_id": [item["track_id"] for item in items],
        "composition_id": [item["composition_id"] for item in items],
        "offset_samples": torch.tensor([item["offset_samples"] for item in items], dtype=torch.int64),
        "valid_samples": torch.tensor([item["valid_samples"] for item in items], dtype=torch.int64),
    }
