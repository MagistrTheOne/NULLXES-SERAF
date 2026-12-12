from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal
import math
import re

import yaml


class ConfigError(ValueError):
    """Invalid SERAF configuration."""


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ConfigError(f"Expected a unique string YAML key, got {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    precision: Literal["auto", "fp32", "fp16", "bf16"]
    seed: int
    sdpa: Literal["auto", "math"]


@dataclass(frozen=True)
class DatasetConfig:
    raw_root: Path
    manifest_dir: Path
    approvals: Path
    sample_rate: int
    channel_policy: Literal["duplicate_mono", "stereo_only"]
    silence_threshold: float
    clipping_policy: Literal["report", "reject"]
    train_ratio: float
    seed: int
    window_samples: int
    hop_samples: int
    crop: Literal["deterministic", "random"]
    tail: Literal["drop", "pad"]


def resolve_inside(root: Path, relative: str) -> Path:
    """Resolve a portable relative path without escaping its assigned root."""
    if type(relative) is not str or not relative or any(c in relative for c in "\\:\x00"):
        raise ConfigError(f"Invalid relative path: {relative!r}")
    if any(not part or part.endswith((".", " ")) for part in relative.split("/")):
        raise ConfigError(f"Invalid relative path: {relative!r}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ConfigError(f"Path escapes its assigned root: {relative!r}")
    return path


@dataclass(frozen=True)
class CodecConfig:
    widths: tuple[int, ...]
    strides: tuple[int, ...]
    latent_channels: int

    @property
    def hop_samples(self) -> int:
        return math.prod(self.strides)

    def contract(self) -> dict[str, Any]:
        return {"architecture": "stereo_vae_v1", "widths": list(self.widths),
                "strides": list(self.strides), "latent_channels": self.latent_channels,
                "hop_samples": self.hop_samples, "residual_kernel": 7,
                "residual_dilations": [1, 3, 9], "posterior_logvar_bounds": [-30, 20]}


def _codec(values: dict) -> CodecConfig:
    widths, strides = values["widths"], values["strides"]
    if (type(widths) is not list or any(type(v) is not int for v in widths)
            or widths != [48, 96, 192, 384, 576, 768]):
        raise ConfigError("codec.widths: expected [48, 96, 192, 384, 576, 768]")
    if (type(strides) is not list or any(type(v) is not int for v in strides)
            or strides != [4, 4, 4, 3, 5]):
        raise ConfigError("codec.strides: expected [4, 4, 4, 3, 5]")
    if type(values["latent_channels"]) is not int or values["latent_channels"] != 64:
        raise ConfigError("codec.latent_channels: expected 64")
    return CodecConfig(tuple(widths), tuple(strides), values["latent_channels"])


@dataclass(frozen=True)
class LossConfig:
    waveform: float
    spectral: float
    phase: float
    kl: float
    adversarial: float
    feature: float
    kl_warmup: int
    adversarial_start: int

    def contract(self) -> dict[str, Any]:
        return {**vars(self), "fft_sizes": [256, 512, 1024, 2048, 4096, 8192],
                "discriminator_fft": [512, 1024, 2048], "spectral_version": 1}


@dataclass(frozen=True)
class TrainingConfig:
    logical_batch: int
    microbatch: int
    codec_lr: float
    discriminator_lr: float
    ema_decay: float
    grad_clip: float
    warmup_updates: int
    total_updates: int
    recompute: bool

    def contract(self) -> dict[str, Any]:
        return {key: value for key, value in vars(self).items()
                if key not in {"microbatch", "recompute"}} | {
                    "optimizer": "AdamW", "betas": [0.9, 0.95],
                    "weight_decay": 0.01, "eps": 1e-8}


@dataclass(frozen=True)
class GeneratorConfig:
    lr: float
    condition_dropout: float
    query_chunk: int
    chunk_frames: int
    max_seconds: int
    steps: int
    guidance: float

    def contract(self) -> dict[str, Any]:
        return {"architecture": "flow_dit_v1", "text": [6, 384, 6, 1024, 512, 260],
                "dit": [16, 768, 12, 2048], "patch": 4, "window": 128,
                "global_every": 4, "time": "noise_to_data", "max_seconds": self.max_seconds}


@dataclass(frozen=True)
class ProjectConfig:
    runtime: RuntimeConfig
    dataset: DatasetConfig
    codec: CodecConfig
    losses: LossConfig
    training: TrainingConfig
    generator: GeneratorConfig

    def model_contract(self) -> dict[str, Any]:
        return {"sample_rate": self.dataset.sample_rate, "channels": 2, "codec": self.codec.contract()}

    def generator_contract(self) -> dict[str, Any]:
        return {**self.model_contract(), "generator": self.generator.contract()}

    def data_contract(self) -> dict[str, Any]:
        # Relocating data or changing GPU must not invalidate training state.
        return {key: value for key, value in vars(self.dataset).items() if not isinstance(value, Path)}


def _keys(values: Any, keys: set[str], label: str) -> None:
    if not isinstance(values, dict):
        raise ConfigError(f"{label}: expected a YAML mapping")
    if set(values) != keys:
        raise ConfigError(f"{label}: missing {sorted(keys - set(values))}, unknown {sorted(set(values) - keys)}")


def _mapping(path: Path, overrides: list[str]) -> dict[str, Any]:
    sections = {
        "runtime": set(RuntimeConfig.__dataclass_fields__) - {"seed"},
        "codec": set(CodecConfig.__dataclass_fields__),
        "losses": set(LossConfig.__dataclass_fields__),
        "training": set(TrainingConfig.__dataclass_fields__),
        "generator": set(GeneratorConfig.__dataclass_fields__),
        "dataset": (set(DatasetConfig.__dataclass_fields__) - {"seed", "window_samples", "hop_samples"})
                   | {"window_seconds", "hop_seconds"},
    }
    try:
        values = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
        _keys(values, {"seed", *sections}, "config")
        for section, fields in sections.items():
            _keys(values[section], fields, section)
        seen = set()
        for override in overrides:
            name, separator, value = override.partition("=")
            if name == "seed":
                target, key, canonical = values, name, name
            else:
                section, _, key = name.rpartition(".")
                matches = [s for s, fields in sections.items() if key in fields and section in {"", s}]
                if len(matches) != 1 or name.startswith("."):
                    raise ConfigError(f"Unknown or ambiguous field: {name!r}")
                target, canonical = values[matches[0]], f"{matches[0]}.{key}"
            if not separator or canonical in seen:
                raise ConfigError(f"Invalid or repeated override: {name!r}")
            target[key] = yaml.load(value, Loader=UniqueLoader)
            seen.add(canonical)
        return values
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path.name}: {exc}") from exc


def _choice(values: dict, key: str, *allowed: str) -> Any:
    value = values[key]
    if value not in allowed:
        raise ConfigError(f"{key}: expected one of {allowed}, got {value!r}")
    return value


def _number(values: dict, key: str, low: float, high: float) -> float:
    value = values[key]
    if type(value) not in {int, float} or not low <= value <= high or not math.isfinite(value):
        raise ConfigError(f"{key}: expected a finite number in [{low}, {high}]")
    return float(value)


def _losses(values: dict) -> LossConfig:
    weights = [_number(values, key, 0, 1000) for key in
               ("waveform", "spectral", "phase", "kl", "adversarial", "feature")]
    schedule = [values[key] for key in ("kl_warmup", "adversarial_start")]
    if any(type(n) is not int or n < 0 for n in schedule):
        raise ConfigError("Loss schedule requires nonnegative integer update counts")
    if sum(weights[:3]) <= 0 or weights[3] <= 0:
        raise ConfigError("Positive reconstruction and KL weights required")
    if (weights[4] == 0) != (weights[5] == 0):
        raise ConfigError("Enable adversarial and feature matching together")
    return LossConfig(*weights, *schedule)


def _training(values: dict) -> TrainingConfig:
    for key in ("logical_batch", "microbatch", "warmup_updates", "total_updates"):
        if type(values[key]) is not int or values[key] <= 0:
            raise ConfigError(f"training.{key}: expected positive integer")
    if values["microbatch"] != 1:
        raise ConfigError("Stage A currently requires microbatch=1")
    if values["warmup_updates"] >= values["total_updates"]:
        raise ConfigError("warmup_updates must be less than total_updates")
    if type(values["recompute"]) is not bool:
        raise ConfigError("training.recompute must be boolean")
    for key in ("codec_lr", "discriminator_lr", "grad_clip"):
        _number(values, key, 1e-12, 100)
    _number(values, "ema_decay", 0, 0.9999999)
    return TrainingConfig(**values)


def _generator(values: dict) -> GeneratorConfig:
    _number(values, "lr", 1e-12, 1)
    _number(values, "condition_dropout", 0.000001, 0.999999)
    _number(values, "guidance", 0, 20)
    for key, maximum in (("query_chunk", 8192), ("chunk_frames", 10000),
                         ("max_seconds", 600), ("steps", 1000)):
        if type(values[key]) is not int or not 1 <= values[key] <= maximum:
            raise ConfigError(f"generator.{key}: expected integer in [1,{maximum}]")
    return GeneratorConfig(**values)


def _seed(values: dict) -> int:
    value = values["seed"]
    if type(value) is not int or not 0 <= value < 2**32:
        raise ConfigError("seed: expected an integer in [0, 4294967295]")
    return value


def _samples(values: dict, key: str, rate: int) -> int:
    _number(values, key, 1 / rate, 600)
    try:
        samples = Decimal(str(values[key])) * rate
    except InvalidOperation as exc:
        raise ConfigError(f"{key}: invalid duration in seconds") from exc
    if samples != samples.to_integral_value():
        raise ConfigError(f"{key}: duration must correspond to an integer number of samples at {rate} Hz")
    return int(samples)


def _runtime(values: dict, seed: int) -> RuntimeConfig:
    device = values["device"]
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", device):
        raise ConfigError("device: expected auto, cpu, cuda or cuda:N")
    precision = _choice(values, "precision", "auto", "fp32", "fp16", "bf16")
    if device == "cpu" and precision in {"fp16", "bf16"}:
        raise ConfigError(f"SERAF CPU runtime requires fp32, got {precision}")
    return RuntimeConfig(device, precision, seed, _choice(values, "sdpa", "auto", "math"))


def _dataset(values: dict, seed: int, workspace: Path, require_raw: bool) -> DatasetConfig:
    raw = resolve_inside(workspace, values["raw_root"])
    manifests = resolve_inside(workspace, values["manifest_dir"])
    approvals = resolve_inside(workspace, values["approvals"])
    if ((require_raw or raw.exists()) and not raw.is_dir()) or (manifests.exists() and not manifests.is_dir()):
        raise ConfigError("raw_root must be an existing directory and manifest_dir must be a directory")
    if raw.is_relative_to(manifests) or manifests.is_relative_to(raw):
        raise ConfigError("raw_root and manifest_dir must be disjoint")
    reserved = {manifests / name for name in ("inventory.jsonl", "inventory-report.json", "split")}
    if approvals.parent != manifests or approvals.suffix != ".json" or approvals in reserved:
        raise ConfigError("approvals must be a separate JSON file directly inside manifest_dir")
    if approvals.exists() and not approvals.is_file():
        raise ConfigError("approvals must be a regular file")

    rate = values["sample_rate"]
    if type(rate) is not int or rate != 48000:
        raise ConfigError("sample_rate must be 48000 for the SERAF audio contract")
    ratio = _number(values, "train_ratio", 0, 1)
    if not 0 < ratio < 1:
        raise ConfigError("train_ratio must be strictly between 0 and 1")
    window = _samples(values, "window_seconds", rate)
    hop = _samples(values, "hop_seconds", rate)
    if hop > window:
        raise ConfigError("hop_seconds must not exceed window_seconds")
    return DatasetConfig(
        raw, manifests, approvals, rate,
        _choice(values, "channel_policy", "duplicate_mono", "stereo_only"),
        _number(values, "silence_threshold", 0, 1),
        _choice(values, "clipping_policy", "report", "reject"),
        ratio, seed, window, hop,
        _choice(values, "crop", "deterministic", "random"),
        _choice(values, "tail", "drop", "pad"),
    )


def load_config(path: Path, overrides: list[str], workspace: Path, *, require_raw: bool) -> ProjectConfig:
    values = _mapping(path, overrides)
    seed = _seed(values)
    return ProjectConfig(_runtime(values["runtime"], seed),
                         _dataset(values["dataset"], seed, workspace, require_raw),
                         _codec(values["codec"]), _losses(values["losses"]),
                         _training(values["training"]), _generator(values["generator"]))


def load_runtime(path: Path, overrides: list[str]) -> RuntimeConfig:
    return load_config(path, overrides, Path.cwd(), require_raw=False).runtime


def load_dataset(path: Path, overrides: list[str], workspace: Path) -> DatasetConfig:
    return load_config(path, overrides, workspace, require_raw=True).dataset
