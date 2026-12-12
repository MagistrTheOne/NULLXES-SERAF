"""Single-device full-track rectified flow training, with frozen codec and joint EMA."""
from copy import deepcopy
from pathlib import Path
from typing import Callable
import hashlib

import torch
from torch import Tensor, nn

from .checkpoint.serialization import TrainingPosition, checkpoint_descriptor, load_checkpoint, load_weights, save_checkpoint
from .config import ProjectConfig
from .data.full_track import FullTrackDataset
from .dit import FlowDiT
from .frozen_codec import FrozenCodec
from .runtime import Runtime, seed_runtime
from .text import TextEncoder, tokenize
from .train_codec import _optimizer, _schedule


class Generator(nn.Module):
    def __init__(self, config: ProjectConfig):
        super().__init__()
        self.text = TextEncoder()
        self.dit = FlowDiT(query_chunk=config.generator.query_chunk, recompute=config.training.recompute)

    def forward(self, z: Tensor, weight: Tensor, samples: Tensor, t: Tensor,
                ids: Tensor, mask: Tensor) -> Tensor:
        return self.dit(z, weight, samples, t, self.text(ids, mask), mask)


class GeneratorStage(nn.Module):
    def __init__(self, config: ProjectConfig):
        super().__init__()
        self.frozen = FrozenCodec(config)
        self.generator = Generator(config)


def statistics_digest(frozen: FrozenCodec) -> str:
    h = hashlib.sha256()
    for value in (frozen.latent_mean, frozen.latent_std):
        h.update(value.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return h.hexdigest()


class GeneratorTrainer:
    def __init__(self, config: ProjectConfig, runtime: Runtime, checkpoint: Path):
        if runtime.device.type != "cuda" and config.runtime.device != "cpu":
            raise ValueError("Explicit CPU or compatible CUDA required")
        self.config, self.runtime = config, runtime
        seed_runtime(config.runtime.seed, runtime.device)
        self.model = GeneratorStage(config)
        self.meta = checkpoint_descriptor(checkpoint)
        stage = self.meta["stage"]
        if stage == "codec_frozen":
            load_weights(checkpoint, {"model": self.model.frozen},
                         model_config=config.model_contract(), stage=stage)
            self.provenance = self.meta["training_config"]
        elif stage == "generator":
            load_weights(checkpoint, {"model.frozen": self.model.frozen},
                         model_config=config.generator_contract(), stage=stage)
            self.provenance = self.meta["training_config"]["frozen"]
        else:
            raise ValueError("Expected frozen codec or Stage B checkpoint")
        self.model.frozen.validate(self.provenance["codec_sha256"])
        self.statistics_sha = statistics_digest(self.model.frozen)
        self.model.to(runtime.device)
        self.model.frozen.eval().requires_grad_(False)
        self.ema = deepcopy(self.model.generator).eval().requires_grad_(False)
        self.opt = _optimizer(self.model.generator, config.generator.lr)
        tr = config.training
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.opt,
            lambda step: _schedule(step, tr.warmup_updates, tr.total_updates))
        self.scaler = runtime.grad_scaler()
        self.position = TrainingPosition(0, 0, 0, {"main": 0})
        self.resume = checkpoint if stage == "generator" else None

    def contract(self, generation: str) -> dict:
        return {"frozen": self.provenance, "statistics_sha256": self.statistics_sha,
                "split": generation, "data": self.config.data_contract(),
                "training": self.config.training.contract(), "lr": self.config.generator.lr,
                "condition_dropout": self.config.generator.condition_dropout,
                "chunk_frames": self.config.generator.chunk_frames,
                "flow": "linear_noise_to_data_v1"}

    def _loss(self, item: dict) -> Tensor:
        dev = self.runtime.device
        z = item["latent"].to(dev).float().unsqueeze(0)
        weight = item["weight"].to(dev).float().unsqueeze(0)
        z = (z - self.model.frozen.latent_mean[None,:,None]) / self.model.frozen.latent_std[None,:,None]
        noise = torch.randn_like(z)
        t = torch.rand((1,), device=dev)
        xt = noise + t[:,None,None] * (z-noise)
        target = z-noise
        dropped = bool(torch.rand((),device=dev) < self.config.generator.condition_dropout)
        ids, mask = tokenize([item["description"]], device=dev, dropped=[dropped])
        samples = torch.tensor([item["samples"]], device=dev, dtype=torch.int64)
        with self.runtime.autocast(), self.runtime.attention_context():
            prediction = self.model.generator(xt,weight,samples,t,ids,mask)
        loss = ((prediction.float()-target).square()*weight[:,None,:]).sum()/(weight.sum()*64)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite flow loss")
        return loss

    def batch(self, items: list[dict]) -> dict:
        if not 0 < len(items) <= self.config.training.logical_batch:
            raise ValueError("Invalid logical batch")
        self.model.generator.train()
        self.opt.zero_grad(set_to_none=True)
        metric = 0.0
        for item in items:
            loss = self._loss(item)/len(items)
            (self.scaler.scale(loss) if self.scaler is not None else loss).backward()
            metric += float(loss.detach())
        if self.scaler is not None:
            self.scaler.unscale_(self.opt)
        params = [p for p in self.model.generator.parameters() if p.grad is not None]
        if not params:
            raise RuntimeError("No generator gradients")
        finite = all(bool(torch.isfinite(p.grad).all()) for p in params)
        if finite:
            torch.nn.utils.clip_grad_norm_(params,self.config.training.grad_clip,error_if_nonfinite=True)
        if self.scaler is None:
            if not finite:
                raise FloatingPointError("Nonfinite generator gradients")
            self.opt.step()
        else:
            self.scaler.step(self.opt)
            self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        updates = self.position.updates["main"]
        if finite:
            self.scheduler.step()
            with torch.no_grad():
                for dst, src in zip(self.ema.parameters(),self.model.generator.parameters()):
                    dst.lerp_(src.detach(),1-self.config.training.ema_decay)
            updates += 1
        self.position = TrainingPosition(self.position.global_step+1,self.position.epoch,
                                         self.position.next_batch+1,{"main":updates})
        return {"flow_loss":metric,"updates":updates,"overflow":not finite}

    def fit(self, checkpoint_root: Path, *, cache: Path, batches: int,
            report: Callable[[dict],None] = print) -> Path:
        if type(batches) is not int or batches <= 0:
            raise ValueError("Positive batch count required")
        for root in (self.config.dataset.raw_root,self.config.dataset.manifest_dir,cache.resolve()):
            path = checkpoint_root.resolve()
            if path.is_relative_to(root) or root.is_relative_to(path):
                raise ValueError("Checkpoint root must be disjoint from source, manifest and cache")
        def dataset() -> FullTrackDataset:
            return FullTrackDataset(self.config,self.model.frozen,"train",cache=cache,
                                    chunk_frames=self.config.generator.chunk_frames)
        data = dataset()
        generation = data.generation
        if self.provenance.get("data") != self.config.data_contract():
            raise ValueError("Frozen codec data contract differs")
        if self.provenance.get("split") != generation:
            raise ValueError("Frozen statistics require the current train split; repeat codec freeze")
        contract = self.contract(generation)
        if self.resume is not None:
            self.position = load_checkpoint(self.resume,self.model,self.opt,
                model_config=self.config.generator_contract(),ema=self.ema,scheduler=self.scheduler,
                scaler=self.scaler,stage="generator",training_config=contract,device=self.runtime.device)
            self.model.frozen.validate(self.provenance["codec_sha256"])
            if statistics_digest(self.model.frozen) != self.statistics_sha:
                raise ValueError("Frozen statistics changed")
        target = self.position.global_step+batches
        size = self.config.training.logical_batch
        while self.position.global_step < target and self.position.updates["main"] < self.config.training.total_updates:
            epoch = self.position.epoch
            rng = torch.Generator(device="cpu").manual_seed((self.config.runtime.seed+epoch)%2**63)
            order = torch.randperm(len(data),generator=rng).tolist()
            count = (len(order)+size-1)//size
            if not 0 <= self.position.next_batch <= count:
                raise ValueError("Invalid training cursor")
            if self.position.next_batch == count:
                self.position = TrainingPosition(self.position.global_step,epoch+1,0,dict(self.position.updates))
                data = dataset()
                if data.generation != generation:
                    raise ValueError("Split changed during training")
                continue
            start = self.position.next_batch*size
            report(self.batch([data[i] for i in order[start:start+size]]))
        path = checkpoint_root/f"generator-{self.position.global_step:012d}"
        save_checkpoint(path,self.model,self.opt,model_config=self.config.generator_contract(),
            position=self.position,ema=self.ema,scheduler=self.scheduler,scaler=self.scaler,
            stage="generator",training_config=contract,device=self.runtime.device)
        return path
