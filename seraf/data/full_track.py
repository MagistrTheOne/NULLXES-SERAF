"""Approved complete tracks; CPU latent cache, no synthetic text annotations."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import torch
from torch import Tensor
from torch.utils.data import Dataset
from safetensors.torch import load_file, save_file

from ..audio.io import open_wav
from ..audio.resample import output_frames, read_stereo
from ..config import ProjectConfig, resolve_inside
from ..context import encode_track
from ..frozen_codec import FrozenCodec, codec_digest
from .dataset import published_tracks
from .manifest import hash_file, load_approvals, json_text


class FullTrackDataset(Dataset):
    def __init__(self, config: ProjectConfig, frozen: FrozenCodec, split: str,
                 *, cache: Path, chunk_frames: int = 400):
        self.config, self.frozen, self.split = config, frozen, split
        self.cache, self.chunk_frames = cache.resolve(), chunk_frames
        for root in (config.dataset.raw_root, config.dataset.manifest_dir):
            if self.cache.is_relative_to(root) or root.is_relative_to(self.cache):
                raise ValueError("Cache must be disjoint from source and manifest directories")
        self.identity = codec_digest(frozen.codec)
        frozen.validate(self.identity)
        self.generation, tracks = published_tracks(config.dataset, split)
        self.tracks = [t for t in tracks if t.optional_metadata.get("description")]
        if not self.tracks:
            raise ValueError("No approved tracks with descriptions in split")
        self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.tracks)

    @torch.no_grad()
    def __getitem__(self, index: int) -> dict:
        track = self.tracks[index]
        cfg = self.config.dataset
        approval = load_approvals(cfg).get(track.relative_path)
        if (not approval or not approval["training_approved"]
                or approval["content_hash"] != track.content_hash
                or approval["composition_id"] != track.composition_id
                or approval["approval_source"] != track.approval_source
                or approval["optional_metadata"] != track.optional_metadata):
            raise ValueError("Track approval changed; republish split")
        source_path = resolve_inside(cfg.raw_root, track.relative_path)
        if hash_file(source_path) != track.content_hash:
            raise ValueError("Source changed")
        total = output_frames(track.frames, track.sample_rate, cfg.sample_rate)
        if total > self.config.generator.max_seconds * cfg.sample_rate:
            raise ValueError(f"Track {track.track_id} exceeds configured duration; no truncation")
        hop = self.config.codec.hop_samples
        frames = (total + hop - 1) // hop
        identity = sha256(json_text({"version": 1, "wav": track.content_hash,
            "codec": self.identity, "sample_rate": cfg.sample_rate,
            "channel_policy": cfg.channel_policy, "chunk_frames": self.chunk_frames,
            "representation": "fp32-posterior-mean", "resampler": "kaiser-polyphase-v1"}).encode()).hexdigest()
        path = self.cache / (identity + ".safetensors")
        if path.is_symlink():
            raise ValueError("Cache symlink forbidden")
        if path.exists():
            values = load_file(path, device="cpu")
            if set(values) != {"latent"}:
                raise ValueError("Invalid cache fields")
            z = values["latent"]
        else:
            with open_wav(source_path, check_container=True) as (source, info):
                if (info.frames, info.sample_rate, info.channels) != (track.frames, track.sample_rate, track.channels):
                    raise ValueError("Source header changed")
                with torch.autocast(next(self.frozen.codec.parameters()).device.type, enabled=False):
                    z = encode_track(self.frozen.codec, lambda start, count: torch.from_numpy(
                        read_stereo(source, start, count, cfg.sample_rate, cfg.channel_policy)),
                        total, chunk_frames=self.chunk_frames)
            if hash_file(source_path) != track.content_hash:
                raise ValueError("Source changed during encoding")
            with NamedTemporaryFile(dir=self.cache, delete=False) as tmp:
                staging = Path(tmp.name)
            try:
                save_file({"latent": z.contiguous()}, staging)
                os.replace(staging, path)
            finally:
                staging.unlink(missing_ok=True)
        if z.shape != (self.config.codec.latent_channels, frames) or z.dtype != torch.float32 or not bool(torch.isfinite(z).all()):
            raise ValueError("Invalid cached latent shape or values")
        weight = (total - torch.arange(frames) * hop).clamp(0, hop).float() / hop
        return {"latent": z, "weight": weight, "samples": total,
                "description": track.optional_metadata["description"],
                "lyrics": track.optional_metadata.get("lyrics"), "track_id": track.track_id}


def collate_tracks(items: list[dict]) -> dict:
    if not items:
        raise ValueError("Empty track batch")
    frames = max(x["latent"].shape[-1] for x in items)
    return {"latent": torch.stack([torch.nn.functional.pad(x["latent"],
                (0, frames - x["latent"].shape[-1])) for x in items]),
            "weight": torch.stack([torch.nn.functional.pad(x["weight"],
                (0, frames - x["weight"].numel())) for x in items]),
            "samples": torch.tensor([x["samples"] for x in items], dtype=torch.int64),
            "description": [x["description"] for x in items],
            "lyrics": [x["lyrics"] for x in items]}
