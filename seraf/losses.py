"""FP32 stereo reconstruction, KL and native multiresolution discriminator."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import LossConfig


def _check(real: Tensor, fake: Tensor) -> None:
    if real.shape != fake.shape or real.ndim != 3 or real.shape[1] != 2 or real.shape[-1] == 0:
        raise ValueError("Expected matching nonempty stereo [B,2,T]")
    if not bool(torch.isfinite(real).all() and torch.isfinite(fake).all()):
        raise FloatingPointError("Nonfinite stereo signal")


def _stft(x: Tensor, size: int) -> Tensor:
    # Explicit zero extension is used only for short physical inputs.
    x = F.pad(x, (0, max(0, size - x.shape[-1])))
    window = torch.hann_window(size, device=x.device, dtype=torch.float32)
    return torch.stft(x.flatten(0, 1).float(), size, hop_length=size // 4,
                      window=window, center=False, return_complex=True).unflatten(0, x.shape[:2])


def _channels(x: Tensor) -> Tensor:
    left, right = x[:, :1], x[:, 1:]
    return torch.cat((left, right, (left + right) * 0.5, (left - right) * 0.5), dim=1)


@dataclass(frozen=True)
class ReconstructionLoss:
    waveform: Tensor
    spectral: Tensor
    phase: Tensor
    kl: Tensor

    def total(self, config: LossConfig, updates: int) -> Tensor:
        ramp = min(1.0, (updates + 1) / max(1, config.kl_warmup))
        return (config.waveform * self.waveform + config.spectral * self.spectral
                + config.phase * self.phase + config.kl * ramp * self.kl)


def reconstruction_loss(real: Tensor, fake: Tensor, mean: Tensor, logvar: Tensor,
                        frame_weight: Tensor) -> ReconstructionLoss:
    """Inputs contain only valid central samples; weights are fractional central frame coverage."""
    _check(real, fake)
    if (mean.ndim != 3 or mean.shape != logvar.shape or mean.shape[0] != real.shape[0]
            or frame_weight.shape != (mean.shape[0], 1, mean.shape[-1])):
        raise ValueError("Invalid posterior shapes")
    if not bool(torch.isfinite(mean).all() and torch.isfinite(logvar).all()
                and torch.isfinite(frame_weight).all() and (frame_weight >= 0).all()
                and (frame_weight <= 1).all() and (frame_weight.sum(dim=-1) > 0).all()):
        raise ValueError("Invalid posterior or frame coverage")
    with torch.autocast(real.device.type, enabled=False):
        real, fake = real.float(), fake.float()
        waveform = (real - fake).abs().mean()
        a, b = _channels(real), _channels(fake)
        spectral, phase = [], []
        for size in (256, 512, 1024, 2048, 4096, 8192):
            # Skip scales without a fully supported analysis window. The
            # waveform term still covers every sample, including very short tails.
            if real.shape[-1] < size:
                continue
            x, y = _stft(a, size), _stft(b, size)
            xm, ym = x.abs(), y.abs()
            spectral.append((xm - ym).abs().mean() +
                            (torch.log1p(xm) - torch.log1p(ym)).abs().mean())
            phase.append((x - y).abs().mean() / (xm.mean().detach() + 1e-4))
        zero = waveform.new_zeros(())
        kl = 0.5 * (mean.float().square() + logvar.float().exp() - 1 - logvar.float())
        kl = ((kl * frame_weight.float()).sum(dim=(1, 2)) /
              (frame_weight.sum(dim=(1, 2)) * mean.shape[1])).mean()
        result = ReconstructionLoss(waveform, torch.stack(spectral).mean() if spectral else zero,
                                    torch.stack(phase).mean() if phase else zero, kl)
        if not all(bool(torch.isfinite(v)) for v in vars(result).values()):
            raise FloatingPointError("Nonfinite reconstruction loss")
        return result


class SpectralBranch(nn.Module):
    def __init__(self, fft_size: int):
        super().__init__()
        self.fft_size = fft_size
        widths = (4, 32, 64, 128, 256)
        self.layers = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1)
                                    for a, b in zip(widths[:-1], widths[1:]))
        self.output = nn.Conv2d(256, 1, 3, padding=1)

    def forward(self, audio: Tensor) -> tuple[Tensor, list[Tensor]]:
        with torch.autocast(audio.device.type, enabled=False):
            spectrum = _stft(audio, self.fft_size)
            x = torch.cat((spectrum.real, spectrum.imag), dim=1)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.2)
            features.append(x)
        return self.output(x), features


class SpectralDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(SpectralBranch(n) for n in (512, 1024, 2048))

    def forward(self, audio: Tensor) -> list[tuple[Tensor, list[Tensor]]]:
        if audio.ndim != 3 or audio.shape[1] != 2 or audio.shape[-1] <= 0:
            raise ValueError("Discriminator expects stereo [B,2,T]")
        return [branch(audio) for branch in self.branches if audio.shape[-1] >= branch.fft_size]


def discriminator_loss(model: SpectralDiscriminator, real: Tensor, fake: Tensor) -> Tensor:
    _check(real, fake)
    a, b = model(real.detach()), model(fake.detach())
    if not a:
        raise ValueError("Adversarial update requires at least 512 valid samples")
    return torch.stack([(F.relu(1 - x.float()).mean() + F.relu(1 + y.float()).mean())
                        for (x, _), (y, _) in zip(a, b)]).mean()


def generator_adversarial(model: SpectralDiscriminator, real: Tensor,
                          fake: Tensor) -> tuple[Tensor, Tensor]:
    _check(real, fake)
    # Caller freezes discriminator parameters for this pass; gradients to fake remain.
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze discriminator parameters for generator pass")
    with torch.no_grad():
        targets = model(real)
    predictions = model(fake)
    if not predictions:
        raise ValueError("Adversarial update requires at least 512 valid samples")
    adv = torch.stack([-score.float().mean() for score, _ in predictions]).mean()
    feature = torch.stack([(x.float() - y.float()).abs().mean()
                           for (_, xs), (_, ys) in zip(targets, predictions)
                           for x, y in zip(xs, ys)]).mean()
    return adv, feature
