"""Stage A reconstruction and immutable codec/statistics freeze."""
from hashlib import sha256
from pathlib import Path
import json

import torch
from torch import Tensor, nn

from .audio.io import export_wav, open_wav
from .audio.resample import output_frames, read_stereo
from .checkpoint.serialization import checkpoint_descriptor, load_weights, save_frozen_codec
from .codec import StereoVAE
from .config import ProjectConfig, resolve_inside
from .context import encode_track, decode_track
from .data.dataset import published_tracks
from .data.manifest import hash_file
from .runtime import Runtime


def codec_digest(codec: StereoVAE) -> str:
    """Canonical little-endian FP32 CPU bytes with explicit names and shapes."""
    digest = sha256()
    for name, value in sorted(codec.state_dict().items()):
        if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError(f"Invalid codec parameter {name}")
        header = json.dumps([name, list(value.shape), "float32-le"], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(value.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


class FrozenCodec(nn.Module):
    def __init__(self, config: ProjectConfig):
        super().__init__()
        self.codec = StereoVAE(config.codec).eval().requires_grad_(False)
        self.register_buffer("latent_mean", torch.zeros(config.codec.latent_channels))
        self.register_buffer("latent_std", torch.ones(config.codec.latent_channels))

    def validate(self, expected_hash: str) -> None:
        if codec_digest(self.codec) != expected_hash:
            raise ValueError("Frozen codec digest differs from statistics provenance")
        if not bool(torch.isfinite(self.latent_mean).all() and torch.isfinite(self.latent_std).all()
                    and (self.latent_std > 0).all()):
            raise ValueError("Invalid frozen latent statistics")


def _source_codec(config: ProjectConfig, checkpoint: Path) -> tuple[StereoVAE, dict]:
    meta = checkpoint_descriptor(checkpoint)
    codec = StereoVAE(config.codec).eval().requires_grad_(False)
    if meta["stage"] == "codec":
        position = load_weights(checkpoint, {"ema.codec": codec},
                                model_config=config.model_contract(), stage="codec")
        if position.updates.get("codec", 0) <= 0:
            raise ValueError("Checkpoint has no successful codec updates")
    elif meta["stage"] == "codec_frozen":
        frozen = FrozenCodec(config)
        load_weights(checkpoint, {"model": frozen}, model_config=config.model_contract(),
                     stage="codec_frozen")
        frozen.validate(meta["training_config"]["codec_sha256"])
        codec = frozen.codec
    else:
        raise ValueError("Expected Stage A codec checkpoint")
    return codec, meta


@torch.no_grad()
def freeze_codec(config: ProjectConfig, runtime: Runtime, checkpoint: Path, target: Path,
                 *, chunk_frames: int) -> str:
    codec, meta = _source_codec(config, checkpoint)
    if meta["stage"] != "codec":
        raise ValueError("Freeze requires a resumable Stage A checkpoint")
    generation, tracks = published_tracks(config.dataset, "train")
    if meta["training_config"].get("split") != generation:
        raise ValueError("Freeze split differs from training split")
    if meta["training_config"].get("data") != config.data_contract():
        raise ValueError("Freeze data contract differs from training")
    frozen = FrozenCodec(config)
    frozen.codec.load_state_dict(codec.state_dict())
    identity = codec_digest(frozen.codec)
    codec.to(runtime.device)
    total_weight = 0.0
    mean = torch.zeros(config.codec.latent_channels, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    hop = config.codec.hop_samples
    for track in tracks:
        path = resolve_inside(config.dataset.raw_root, track.relative_path)
        if hash_file(path) != track.content_hash:
            raise ValueError(f"Changed source {track.track_id}")
        with open_wav(path, check_container=True) as (source, info):
            total = output_frames(info.frames, info.sample_rate, config.dataset.sample_rate)
            # FP32 encoding fixes the statistics representation across AMP modes.
            z = encode_track(codec, lambda start, count: torch.from_numpy(read_stereo(
                source, start, count, config.dataset.sample_rate, config.dataset.channel_policy)),
                total, chunk_frames=chunk_frames).double()
        if hash_file(path) != track.content_hash:
            raise ValueError(f"Changed source during encoding {track.track_id}")
        weights = (total - torch.arange(z.shape[-1], dtype=torch.int64) * hop).clamp(0, hop).double() / hop
        count = float(weights.sum())
        batch_mean = (z * weights).sum(dim=-1) / count
        batch_m2 = ((z - batch_mean[:, None]).square() * weights).sum(dim=-1)
        delta = batch_mean - mean
        combined = total_weight + count
        m2 = m2 + batch_m2 + delta.square() * total_weight * count / combined
        mean = mean + delta * count / combined
        total_weight = combined
    if total_weight <= 0:
        raise ValueError("No valid training latent frames")
    std = (m2 / total_weight).sqrt()
    frozen.latent_mean.copy_(mean.float())
    frozen.latent_std.copy_(std.float())
    frozen.validate(identity)
    from .checkpoint.serialization import TrainingPosition
    save_frozen_codec(target, frozen, model_config=config.model_contract(),
                      position=TrainingPosition(**meta["position"]), provenance={
                          "codec_sha256": identity, "split": generation,
                          "data": config.data_contract(), "weighted_frames": total_weight,
                          "statistics": "posterior_mean_fp32_weighted_population_v1"})
    return identity


@torch.no_grad()
def reconstruct(config: ProjectConfig, runtime: Runtime, checkpoint: Path, source_path: Path,
                output_path: Path, *, output_root: Path, chunk_frames: int, subtype: str) -> None:
    codec, _ = _source_codec(config, checkpoint)
    codec.to(runtime.device)
    source_path = source_path.resolve()
    if source_path == output_path.resolve():
        raise ValueError("Reconstruction cannot overwrite its source")
    with open_wav(source_path, check_container=True) as (source, info):
        total = output_frames(info.frames, info.sample_rate, config.dataset.sample_rate)
        with runtime.autocast():
            latent = encode_track(codec, lambda start, count: torch.from_numpy(read_stereo(
                source, start, count, config.dataset.sample_rate, config.dataset.channel_policy)),
                total, chunk_frames=chunk_frames)
            audio = decode_track(codec, latent, total, chunk_frames=chunk_frames)
    export_wav(output_path, audio.numpy(), config.dataset.sample_rate,
               raw_root=config.dataset.raw_root, output_root=output_root, subtype=subtype)
