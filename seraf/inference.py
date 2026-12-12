"""Native Stage B inference, without CLI or external model dependencies."""
from decimal import Decimal, InvalidOperation
from pathlib import Path
import math

import torch
from torch import Tensor

from .checkpoint.serialization import checkpoint_descriptor, load_weights
from .config import ProjectConfig
from .frozen_codec import FrozenCodec
from .runtime import Runtime
from .text import tokenize
from .train_generator import Generator, statistics_digest


class MusicInference:
    def __init__(self, config: ProjectConfig, runtime: Runtime, checkpoint: Path):
        self.config, self.runtime = config, runtime
        meta = checkpoint_descriptor(checkpoint)
        if meta["stage"] != "generator" or meta["position"]["updates"].get("main", 0) <= 0:
            raise ValueError("Text-to-music requires a trained Stage B checkpoint")
        self.frozen = FrozenCodec(config)
        self.generator = Generator(config)
        load_weights(checkpoint, {"model.frozen": self.frozen, "ema": self.generator},
                     model_config=config.generator_contract(), stage="generator")
        contract = meta["training_config"]
        self.frozen.validate(contract["frozen"]["codec_sha256"])
        if statistics_digest(self.frozen) != contract["statistics_sha256"]:
            raise ValueError("Frozen statistics identity mismatch")
        self.frozen.eval().requires_grad_(False)
        self.generator.to(runtime.device).eval().requires_grad_(False)

    @torch.no_grad()
    def latents(self, description: str, duration: float, seed: int, *,
                steps: int | None = None, guidance: float | None = None) -> tuple[Tensor, int]:
        cfg = self.config.generator
        if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= cfg.max_seconds:
            raise ValueError("Duration outside configured model range")
        try:
            exact = Decimal(str(duration)) * self.config.dataset.sample_rate
        except InvalidOperation as exc:
            raise ValueError("Invalid duration") from exc
        if exact != exact.to_integral_value():
            raise ValueError("Duration must correspond to an integer sample count")
        samples = int(exact)
        if samples <= 0 or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Invalid sample count or seed")
        steps = cfg.steps if steps is None else steps
        guidance = cfg.guidance if guidance is None else guidance
        if type(steps) is not int or not 1 <= steps <= 1000:
            raise ValueError("Steps must be an integer in [1,1000]")
        if type(guidance) not in (int,float) or not math.isfinite(guidance) or not 0 <= guidance <= 20:
            raise ValueError("Guidance must be finite in [0,20]")
        device = self.runtime.device
        hop = self.config.codec.hop_samples
        frames = (samples + hop - 1) // hop
        weight = (samples - torch.arange(frames, device=device)*hop).clamp(0,hop).float()[None,:]/hop
        length = torch.tensor([samples], dtype=torch.int64, device=device)
        rng = torch.Generator(device=device).manual_seed(seed)
        z = torch.randn((1,64,frames),device=device,dtype=torch.float32,generator=rng)
        ids, mask = tokenize([description],device=device)
        null_ids, null_mask = tokenize([description],device=device,dropped=[True])
        with self.runtime.autocast(), self.runtime.attention_context():
            text = self.generator.text(ids,mask)
            null_text = self.generator.text(null_ids,null_mask)
        for i in range(steps):
            t = torch.full((1,),i/steps,device=device,dtype=torch.float32)
            with self.runtime.autocast(), self.runtime.attention_context():
                conditional = self.generator.dit(z,weight,length,t,text,mask)
                unconditional = self.generator.dit(z,weight,length,t,null_text,null_mask)
            velocity = unconditional.float() + guidance*(conditional.float()-unconditional.float())
            z = z + velocity/steps
            if not bool(torch.isfinite(z).all()):
                raise FloatingPointError(f"Nonfinite latent at integration step {i+1}")
        return z[0].cpu(), samples
