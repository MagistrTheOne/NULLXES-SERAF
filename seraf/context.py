"""Grid-aligned bounded context for the native stereo codec."""
from dataclasses import dataclass
from typing import Callable, Iterator

import torch
from torch import Tensor

from .codec import StereoVAE
from .config import CodecConfig


@dataclass(frozen=True)
class Interval:
    start: int
    stop: int


def context_frames(config: CodecConfig) -> int:
    """Conservative radius for one encoder or decoder pass, in latent frames."""
    scales = [1]
    for stride in config.strides:
        scales.append(scales[-1] * stride)
    radius = 3 * (1 + 3 + 9) * sum(scales) + 2 * sum(scales[1:]) + 7
    return (radius + config.hop_samples - 1) // config.hop_samples


def context_interval(total: int, start: int, count: int, config: CodecConfig,
                     *, reconstruction: bool = False) -> Interval:
    if any(type(n) is not int for n in (total, start, count)) or not 0 <= start < start + count <= total:
        raise ValueError("Invalid central sample interval")
    hop = config.hop_samples
    radius = context_frames(config) * hop * (2 if reconstruction else 1)
    left = max(0, (start // hop) * hop - radius)
    right = min(total, ((start + count + hop - 1) // hop) * hop + radius)
    return Interval(left, right)


def _chunks(total: int, size: int) -> Iterator[tuple[int, int]]:
    if type(total) is not int or type(size) is not int or total <= 0 or size <= 0:
        raise ValueError("Positive integer chunk size and length required")
    for start in range(0, total, size):
        yield start, min(total, start + size)


@torch.no_grad()
def encode_track(codec: StereoVAE, read: Callable[[int, int], Tensor], total: int,
                 *, chunk_frames: int) -> Tensor:
    """Read actual [2,T] source slices; return CPU float32 [64,F] posterior means."""
    if codec.training:
        raise ValueError("Track encoding requires eval mode")
    hop = codec.hop_samples
    device = next(codec.parameters()).device
    chunks = []
    for first, last in _chunks((total + hop - 1) // hop, chunk_frames):
        start, stop = first * hop, min(total, last * hop)
        interval = context_interval(total, start, stop - start, codec.config)
        count = interval.stop - interval.start
        audio = read(interval.start, count)
        if audio.shape != (2, count) or audio.dtype != torch.float32:
            raise ValueError("Track reader must return float32 [2,count]")
        posterior = codec.encode(audio.unsqueeze(0).to(device),
                                 torch.tensor([count], dtype=torch.int64, device=device))
        offset = first - interval.start // hop
        chunks.append(posterior.mean[0, :, offset:offset + last - first].cpu())
    return torch.cat(chunks, dim=-1)


@torch.no_grad()
def decode_track(codec: StereoVAE, latent: Tensor, total: int, *, chunk_frames: int) -> Tensor:
    """Decode CPU/GPU [64,F] to CPU float32 [2,T], cropping only true end."""
    if codec.training:
        raise ValueError("Track decoding requires eval mode")
    hop = codec.hop_samples
    frames = (total + hop - 1) // hop
    if total <= 0 or latent.shape != (codec.config.latent_channels, frames):
        raise ValueError("Latent shape disagrees with total sample length")
    device = next(codec.parameters()).device
    radius = context_frames(codec.config)
    chunks = []
    for first, last in _chunks(frames, chunk_frames):
        left, right = max(0, first - radius), min(frames, last + radius)
        count = min(total, right * hop) - left * hop
        audio = codec.decode(latent[:, left:right].unsqueeze(0).to(device),
                             torch.tensor([count], dtype=torch.int64, device=device))
        offset = (first - left) * hop
        valid = min(total, last * hop) - first * hop
        chunks.append(audio[0, :, offset:offset + valid].cpu())
    return torch.cat(chunks, dim=-1)
