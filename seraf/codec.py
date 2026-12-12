"""Native stereo VAE. Audio [B,2,T], posterior [B,64,F], lengths in samples."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from seraf.config import CodecConfig


def _finite(value: Tensor, label: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"Non-finite {label}")


def _lengths(value: Tensor, lengths: Tensor, channels: int, label: str) -> list[int]:
    if value.ndim != 3 or value.shape[1] != channels or min(value.shape) <= 0:
        raise ValueError(f"{label}: expected nonempty [B,{channels},T]")
    if not value.is_floating_point():
        raise ValueError(f"{label}: expected floating point tensor")
    if lengths.shape != (value.shape[0],) or lengths.dtype != torch.int64:
        raise ValueError(f"{label}: lengths must be int64 [B]")
    result = lengths.detach().cpu().tolist()
    if any(n <= 0 for n in result):
        raise ValueError(f"{label}: lengths must be positive")
    _finite(value, label)
    return result


class Residual(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels // 2, 7,
                              padding=3 * dilation, dilation=dilation)
        self.proj = nn.Conv1d(channels // 2, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.proj(F.silu(self.conv(F.silu(x))))


def _blocks(channels: int) -> nn.Sequential:
    return nn.Sequential(*(Residual(channels, dilation) for dilation in (1, 3, 9)))


class Down(nn.Module):
    def __init__(self, source: int, target: int, stride: int):
        super().__init__()
        self.left = stride // 2
        self.right = stride - self.left
        self.conv = nn.Conv1d(source, target, 2 * stride, stride=stride)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(F.silu(x), (self.left, self.right)))


class Up(nn.Module):
    def __init__(self, source: int, target: int, stride: int):
        super().__init__()
        self.left = stride // 2
        self.right = stride - self.left
        self.conv = nn.ConvTranspose1d(source, target, 2 * stride, stride=stride)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.silu(x))[..., self.left:-self.right]


@dataclass(frozen=True)
class Posterior:
    mean: Tensor
    logvar: Tensor
    frame_weight: Tensor  # [B,1,F], fraction of valid samples in each frame
    sample_lengths: Tensor

    def latent(self, *, sample: bool, generator: torch.Generator | None = None) -> Tensor:
        with torch.autocast(self.mean.device.type, enabled=False):
            z = self.mean.float()
            if sample:
                noise = torch.randn(z.shape, device=z.device, dtype=torch.float32,
                                    generator=generator)
                z = z + torch.exp(0.5 * self.logvar.float()) * noise
            z = z.masked_fill(self.frame_weight == 0, 0)
        _finite(z, "latent")
        return z


@dataclass(frozen=True)
class Reconstruction:
    waveform: Tensor  # [B,2,T], padded positions are zero
    sample_mask: Tensor  # [B,1,T], True for actual samples
    posterior: Posterior
    latent: Tensor


class StereoVAE(nn.Module):
    def __init__(self, config: CodecConfig):
        super().__init__()
        if (config.widths != (48, 96, 192, 384, 576, 768)
                or config.strides != (4, 4, 4, 3, 5) or config.latent_channels != 64):
            raise ValueError("Unsupported stereo_vae_v1 geometry")
        self.config = config
        self.recompute = False
        widths, strides = config.widths, config.strides
        self.encoder_in = nn.Conv1d(2, widths[0], 7, padding=3)
        self.encoder_blocks = nn.ModuleList(_blocks(c) for c in widths)
        self.down = nn.ModuleList(Down(a, b, s) for a, b, s in
                                  zip(widths[:-1], widths[1:], strides))
        self.mean = nn.Conv1d(widths[-1], config.latent_channels, 1)
        self.logvar = nn.Conv1d(widths[-1], config.latent_channels, 1)
        self.decoder_in = nn.Conv1d(config.latent_channels, widths[-1], 1)
        self.decoder_blocks = nn.ModuleList(_blocks(c) for c in reversed(widths))
        self.up = nn.ModuleList(Up(b, a, s) for a, b, s in
                                reversed(list(zip(widths[:-1], widths[1:], strides))))
        self.decoder_out = nn.Conv1d(widths[0], 2, 7, padding=3)

    @property
    def hop_samples(self) -> int:
        return self.config.hop_samples

    def _apply_block(self, block: nn.Module, x: Tensor) -> Tensor:
        if self.training and self.recompute and torch.is_grad_enabled():
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def _encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.encoder_in(x)
        for index, block in enumerate(self.encoder_blocks):
            x = self._apply_block(block, x)
            if index < len(self.down):
                x = self._apply_block(self.down[index], x)
        # The posterior projection and distribution arithmetic remain FP32.
        with torch.autocast(x.device.type, enabled=False):
            mean = self.mean(x.float())
            logvar = self.logvar(x.float())
            _finite(mean, "posterior mean")
            _finite(logvar, "posterior log variance")
            return mean, logvar.clamp(-30, 20)

    def encode(self, waveform: Tensor, lengths: Tensor) -> Posterior:
        """Encode each true boundary independently; right-pad only to the codec grid."""
        sizes = _lengths(waveform, lengths, 2, "waveform")
        if max(sizes) > waveform.shape[-1]:
            raise ValueError("waveform length exceeds its sample axis")
        hop = self.hop_samples
        frames = (max(sizes) + hop - 1) // hop
        means, logvars = [], []
        for index, size in enumerate(sizes):
            count = (size + hop - 1) // hop
            x = F.pad(waveform[index:index + 1, :, :size], (0, count * hop - size))
            mean, logvar = self._encode(x)
            means.append(F.pad(mean, (0, frames - count)))
            logvars.append(F.pad(logvar, (0, frames - count)))
        lengths = lengths.to(waveform.device)
        offsets = torch.arange(frames, device=waveform.device) * hop
        weights = (lengths[:, None, None] - offsets).clamp(0, hop).float() / hop
        return Posterior(torch.cat(means), torch.cat(logvars), weights, lengths)

    def _decode(self, z: Tensor) -> Tensor:
        x = self.decoder_in(z)
        for index, block in enumerate(self.decoder_blocks):
            x = self._apply_block(block, x)
            if index < len(self.up):
                x = self._apply_block(self.up[index], x)
        # No tanh, normalization, or clipping: preserve the waveform scale.
        return self.decoder_out(F.silu(x)).float()

    def decode(self, latent: Tensor, lengths: Tensor, *, output_samples: int | None = None) -> Tensor:
        """Decode each actual latent extent, then crop to exact sample lengths."""
        sizes = _lengths(latent, lengths, self.config.latent_channels, "latent")
        hop = self.hop_samples
        if max(sizes) > latent.shape[-1] * hop:
            raise ValueError("sample length exceeds latent coverage")
        total = max(sizes) if output_samples is None else output_samples
        if type(total) is not int or total < max(sizes):
            raise ValueError("output_samples must cover every sample length")
        waves = []
        for index, size in enumerate(sizes):
            count = (size + hop - 1) // hop
            wave = self._decode(latent[index:index + 1, :, :count])
            if wave.shape[-1] != count * hop:
                raise RuntimeError("Decoder violated codec grid")
            _finite(wave, "decoded waveform")
            waves.append(F.pad(wave[..., :size], (0, total - size)))
        return torch.cat(waves)

    def forward(self, waveform: Tensor, lengths: Tensor, *,
                generator: torch.Generator | None = None) -> Reconstruction:
        posterior = self.encode(waveform, lengths)
        z = posterior.latent(sample=self.training, generator=generator)
        reconstruction = self.decode(z, posterior.sample_lengths,
                                     output_samples=waveform.shape[-1])
        mask = (torch.arange(waveform.shape[-1], device=waveform.device)
                < posterior.sample_lengths[:, None, None])
        return Reconstruction(reconstruction, mask, posterior, z)
