"""Single-device stage A training; immutable checkpoints at logical batch boundaries."""
from copy import deepcopy
import math
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from .checkpoint.serialization import TrainingPosition, load_checkpoint, save_checkpoint
from .codec import StereoVAE
from .config import ProjectConfig
from .data.dataset import CodecWindowDataset, ContextWindow
from .losses import SpectralDiscriminator, discriminator_loss, generator_adversarial, reconstruction_loss
from .runtime import Runtime, seed_runtime


class CodecStage(nn.Module):
    def __init__(self, config: ProjectConfig):
        super().__init__()
        self.codec = StereoVAE(config.codec)
        self.discriminator = SpectralDiscriminator()


class CodecEMA(nn.Module):
    def __init__(self, codec: StereoVAE):
        super().__init__()
        self.codec = deepcopy(codec).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, codec: StereoVAE, decay: float) -> None:
        for target, source in zip(self.codec.parameters(), codec.parameters()):
            target.lerp_(source.detach(), 1 - decay)


def _optimizer(module: nn.Module, lr: float) -> torch.optim.AdamW:
    return torch.optim.AdamW(module.parameters(), lr=lr, betas=(0.9, 0.95),
                             eps=1e-8, weight_decay=0.01, foreach=False, fused=False)


def _schedule(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


class CodecTrainer:
    def __init__(self, config: ProjectConfig, runtime: Runtime):
        if runtime.device.type != "cuda" and config.runtime.device != "cpu":
            raise ValueError("Training requires CUDA or explicit CPU selection")
        self.config, self.runtime = config, runtime
        seed_runtime(config.runtime.seed, runtime.device)
        self.model = CodecStage(config).to(runtime.device)
        self.model.codec.recompute = config.training.recompute
        self.ema = CodecEMA(self.model.codec).to(runtime.device)
        t = config.training
        self.optimizers = {"codec": _optimizer(self.model.codec, t.codec_lr),
                           "discriminator": _optimizer(self.model.discriminator, t.discriminator_lr)}
        self.schedulers = {name: torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: _schedule(step, t.warmup_updates, t.total_updates))
            for name, opt in self.optimizers.items()}
        self.scaler = runtime.grad_scaler()
        self.position = TrainingPosition(0, 0, 0, {"codec": 0, "discriminator": 0})

    def contract(self, generation: str) -> dict:
        return {"data": self.config.data_contract(), "split": generation,
                "losses": self.config.losses.contract(), "training": self.config.training.contract()}

    def restore(self, path: Path, generation: str) -> None:
        self.position = load_checkpoint(path, self.model, self.optimizers,
            model_config=self.config.model_contract(),
            ema=self.ema, scheduler=self.schedulers, scaler=self.scaler,
            stage="codec", training_config=self.contract(generation), device=self.runtime.device)

    def save(self, path: Path, generation: str) -> None:
        save_checkpoint(path, self.model, self.optimizers, model_config=self.config.model_contract(),
                        position=self.position, ema=self.ema, scheduler=self.schedulers,
                        scaler=self.scaler, stage="codec", training_config=self.contract(generation),
                        device=self.runtime.device)

    def _backward(self, loss: Tensor) -> None:
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite training loss")
        (self.scaler.scale(loss) if self.scaler is not None else loss).backward()

    def _step(self, name: str) -> bool:
        opt = self.optimizers[name]
        if self.scaler is not None:
            self.scaler.unscale_(opt)
        params = [p for group in opt.param_groups for p in group["params"] if p.grad is not None]
        if not params:
            raise RuntimeError(f"No gradients for {name}")
        finite = all(bool(torch.isfinite(p.grad).all()) for p in params)
        if finite:
            torch.nn.utils.clip_grad_norm_(params, self.config.training.grad_clip, error_if_nonfinite=True)
        if self.scaler is None:
            if not finite:
                raise FloatingPointError(f"Nonfinite {name} gradients")
            opt.step()
        else:
            self.scaler.step(opt)
        opt.zero_grad(set_to_none=True)
        if finite:
            self.schedulers[name].step()
            if name == "codec":
                self.ema.update(self.model.codec, self.config.training.ema_decay)
        return finite

    def _example(self, item: ContextWindow) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        audio = item["context_audio"].unsqueeze(0).to(self.runtime.device)
        count = audio.shape[-1]
        lengths = torch.tensor([count], dtype=torch.int64, device=audio.device)
        result = self.model.codec(audio, lengths)
        start, size = item["center_offset"], item["valid_samples"]
        real = audio[..., start:start + size]
        fake = result.waveform[..., start:start + size]
        hop = self.model.codec.hop_samples
        offsets = torch.arange(result.posterior.mean.shape[-1], device=audio.device) * hop
        coverage = (torch.minimum(offsets + hop, offsets.new_tensor(start + size)) -
                    torch.maximum(offsets, offsets.new_tensor(start))).clamp(0, hop).float() / hop
        return real, fake, result.posterior.mean, result.posterior.logvar, coverage[None, None, :]

    def batch(self, items: list[ContextWindow]) -> dict[str, float]:
        if not items or len(items) > self.config.training.logical_batch:
            raise ValueError("Invalid logical batch")
        self.model.train()
        losses = self.config.losses
        updates = dict(self.position.updates)
        adversarial = losses.adversarial > 0 and updates["codec"] >= losses.adversarial_start
        d_count = sum(item["valid_samples"] >= 512 for item in items) if adversarial else 0
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=True)
        metrics = {"codec_loss": 0.0, "discriminator_loss": 0.0}
        # Accumulate one example at a time (bounded activation memory); the
        # logical batch normalization is independent of grouping on the host.
        for item in items:
            with self.runtime.autocast():
                real, fake, mean, logvar, coverage = self._example(item)
                objective = reconstruction_loss(real, fake, mean, logvar, coverage).total(losses, updates["codec"])
            use_adv = adversarial and item["valid_samples"] >= 512
            if use_adv:
                with self.runtime.autocast():
                    d = discriminator_loss(self.model.discriminator, real, fake)
                self._backward(d / d_count)
                metrics["discriminator_loss"] += float(d.detach()) / d_count
                self.model.discriminator.requires_grad_(False)
            try:
                if use_adv:
                    with self.runtime.autocast():
                        adv, feature = generator_adversarial(self.model.discriminator, real, fake)
                    objective = objective + losses.adversarial * adv + losses.feature * feature
                self._backward(objective / len(items))
                metrics["codec_loss"] += float(objective.detach()) / len(items)
            finally:
                self.model.discriminator.requires_grad_(True)
        if d_count and self._step("discriminator"):
            updates["discriminator"] += 1
        if self._step("codec"):
            updates["codec"] += 1
        if self.scaler is not None:
            self.scaler.update()
        self.position = TrainingPosition(self.position.global_step + 1, self.position.epoch,
                                         self.position.next_batch + 1, updates)
        metrics["codec_updates"] = float(updates["codec"])
        metrics["discriminator_updates"] = float(updates["discriminator"])
        return metrics

    def fit(self, checkpoint_root: Path, *, batches: int, resume: Path | None = None,
            report: Callable[[dict], None] = print) -> Path:
        if type(batches) is not int or batches <= 0:
            raise ValueError("batches must be positive")
        def dataset(epoch: int) -> CodecWindowDataset:
            return CodecWindowDataset(self.config.dataset, "train", epoch=epoch, codec=self.config.codec)
        data = dataset(0)
        generation = data.generation
        if resume is not None:
            self.restore(resume, generation)
            data = dataset(self.position.epoch)
        if data.generation != generation:
            raise ValueError("Split changed before training")
        target = self.position.global_step + batches
        size = self.config.training.logical_batch
        while self.position.global_step < target and self.position.updates["codec"] < self.config.training.total_updates:
            epoch = self.position.epoch
            rng = torch.Generator(device="cpu").manual_seed((self.config.runtime.seed + epoch) % 2**63)
            order = torch.randperm(len(data), generator=rng).tolist()
            count = (len(order) + size - 1) // size
            if not 0 <= self.position.next_batch <= count:
                raise ValueError("Checkpoint cursor outside current epoch")
            if self.position.next_batch == count:
                self.position = TrainingPosition(self.position.global_step, epoch + 1, 0,
                                                 dict(self.position.updates))
                data = dataset(epoch + 1)
                if data.generation != generation:
                    raise ValueError("Split changed between epochs")
                continue
            start = self.position.next_batch * size
            report(self.batch([data[i] for i in order[start:start + size]]))
        path = checkpoint_root / f"codec-{self.position.global_step:012d}"
        self.save(path, generation)
        return path
