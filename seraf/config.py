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


def _mapping(path: Path, overrides: list[str], keys: set[str]) -> dict[str, Any]:
    try:
        values = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
        if not isinstance(values, dict):
            raise ConfigError("Expected a YAML mapping")
        if set(values) != keys:
            raise ConfigError(f"Missing keys {sorted(keys - set(values))}, unknown keys {sorted(set(values) - keys)}")
        seen = set()
        for override in overrides:
            key, separator, value = override.partition("=")
            if not separator or key not in keys or key in seen:
                raise ConfigError(f"Invalid or repeated override: {override!r}")
            values[key] = yaml.load(value, Loader=UniqueLoader)
            seen.add(key)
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


def load_runtime(path: Path, overrides: list[str]) -> RuntimeConfig:
    values = _mapping(path, overrides, set(RuntimeConfig.__dataclass_fields__))
    device = values["device"]
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", device):
        raise ConfigError("device: expected auto, cpu, cuda or cuda:N")
    precision = _choice(values, "precision", "auto", "fp32", "fp16", "bf16")
    if device == "cpu" and precision in {"fp16", "bf16"}:
        raise ConfigError(f"SERAF CPU runtime requires fp32, got {precision}")
    return RuntimeConfig(device, precision, _seed(values), _choice(values, "sdpa", "auto", "math"))


def load_dataset(path: Path, overrides: list[str], workspace: Path) -> DatasetConfig:
    keys = set(DatasetConfig.__dataclass_fields__) - {"window_samples", "hop_samples"}
    values = _mapping(path, overrides, keys | {"window_seconds", "hop_seconds"})
    raw = resolve_inside(workspace, values["raw_root"])
    manifests = resolve_inside(workspace, values["manifest_dir"])
    approvals = resolve_inside(workspace, values["approvals"])
    if not raw.is_dir() or (manifests.exists() and not manifests.is_dir()):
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
        ratio, _seed(values), window, hop,
        _choice(values, "crop", "deterministic", "random"),
        _choice(values, "tail", "drop", "pad"),
    )
