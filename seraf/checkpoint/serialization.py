from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import json
import math
import os
import random

import numpy as np
from safetensors.torch import load_file, save_file
import torch


FORMAT_VERSION = 1


@dataclass(frozen=True)
class TrainingPosition:
    global_step: int
    epoch: int


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(_json(value))
        stream.flush()
        os.fsync(stream.fileno())


def _pack(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_quantized or value.device.type == "meta":
            raise ValueError("Checkpoint requires dense, non-quantized, materialized tensors")
        key = f"tensor_{len(tensors)}"
        tensors[key] = value.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        return ["tensor", key]
    if type(value) is float and not math.isfinite(value):
        # Plateau schedulers use infinity before their first observed metric.
        if math.isnan(value):
            raise ValueError("Checkpoint scalar state contains NaN")
        return ["infinity", 1 if value > 0 else -1]
    if value is None or type(value) in {bool, int, float, str}:
        return value
    if isinstance(value, dict):
        if any(type(key) not in {str, int} for key in value):
            raise ValueError("Checkpoint mappings require string or integer keys")
        return ["dict", [[key, _pack(item, tensors)] for key, item in value.items()]]
    if type(value) in {list, tuple}:
        return [type(value).__name__, [_pack(item, tensors) for item in value]]
    raise ValueError(f"Unsupported checkpoint state type: {type(value).__name__}")


def _unpack(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if value is None or type(value) in {bool, int, float, str}:
        return value
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Malformed checkpoint state encoding")
    tag, payload = value
    if tag == "infinity" and type(payload) is int and payload in {-1, 1}:
        return math.copysign(math.inf, payload)
    if tag == "tensor":
        if not isinstance(payload, str) or payload not in tensors:
            raise ValueError("Missing or repeated checkpoint tensor reference")
        return tensors.pop(payload)
    if tag in {"list", "tuple"} and isinstance(payload, list):
        decoded = [_unpack(item, tensors) for item in payload]
        return tuple(decoded) if tag == "tuple" else decoded
    if tag == "dict" and isinstance(payload, list):
        mapping = {}
        for pair in payload:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("Malformed checkpoint mapping")
            key, item = pair
            if type(key) not in {str, int} or key in mapping:
                raise ValueError("Invalid or duplicate checkpoint key")
            mapping[key] = _unpack(item, tensors)
        return mapping
    raise ValueError(f"Unknown checkpoint state tag: {tag!r}")


def _type_name(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _component(value: Any) -> Any:
    return None if value is None else {"type": _type_name(value), "state": value.state_dict()}


def _module_state(module: torch.nn.Module) -> dict[str, Any]:
    state = module.state_dict()
    return {"values": dict(state), "metadata": getattr(state, "_metadata", {})}


def _check_module(module: torch.nn.Module, saved: dict[str, Any], label: str) -> None:
    current = module.state_dict()
    values = saved["values"]
    if values.keys() != current.keys():
        raise ValueError(f"{label} state keys differ from checkpoint")
    for key, value in current.items():
        incoming = values[key]
        if isinstance(value, torch.Tensor):
            if not isinstance(incoming, torch.Tensor) or (incoming.shape, incoming.dtype) != (value.shape, value.dtype):
                raise ValueError(f"{label} tensor shape or dtype differs for {key}")
        elif isinstance(incoming, torch.Tensor):
            raise ValueError(f"{label} state type differs for {key}")


def _load_module(module: torch.nn.Module, saved: dict[str, Any]) -> None:
    from collections import OrderedDict

    state = OrderedDict(saved["values"])
    state._metadata = saved["metadata"]
    module.load_state_dict(state, strict=True)


def _optimizer_names(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> list[list[str]]:
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    used = set()
    for group in optimizer.param_groups:
        group_names = []
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None or name in used:
                raise ValueError("Each optimizer parameter must map uniquely to a named model parameter")
            used.add(name)
            group_names.append(name)
        groups.append(group_names)
    return groups


def _optimizer_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    names = _optimizer_names(model, optimizer)
    state = optimizer.state_dict()
    named_groups = []
    id_to_name = {}
    for group, group_names in zip(state["param_groups"], names, strict=True):
        id_to_name.update(zip(group["params"], group_names, strict=True))
        named_groups.append({**group, "params": group_names})
    if state["state"].keys() - id_to_name.keys():
        raise ValueError("Optimizer state contains unbound parameter IDs")
    return {"type": _type_name(optimizer), "groups": named_groups,
            "by_name": {id_to_name[key]: value for key, value in state["state"].items()}}


def _restore_optimizer_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                             saved: dict[str, Any]) -> dict[str, Any]:
    if saved["type"] != _type_name(optimizer):
        raise ValueError("Optimizer type differs from checkpoint")
    names = _optimizer_names(model, optimizer)
    current_groups = optimizer.state_dict()["param_groups"]
    restored_groups = []
    id_by_name = {}
    for group_names, current, incoming in zip(names, current_groups, saved["groups"], strict=True):
        incoming_names = incoming["params"]
        if len(incoming_names) != len(group_names) or set(group_names) != set(incoming_names):
            raise ValueError("Optimizer parameter group membership or group order differs from checkpoint")
        id_by_name.update(zip(group_names, current["params"], strict=True))
        restored = {**incoming, "params": current["params"]}
        if "param_names" in restored:
            restored["param_names"] = group_names
        restored_groups.append(restored)
    if saved["by_name"].keys() - id_by_name.keys():
        raise ValueError("Optimizer contains unknown parameter names")
    return {"param_groups": restored_groups,
            "state": {id_by_name[name]: state for name, state in saved["by_name"].items()}}


def _rng_state() -> dict[str, Any]:
    algorithm, keys, position, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, torch.from_numpy(keys.astype(np.int64)), position, gaussian, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def _restore_rng(state: dict[str, Any]) -> None:
    algorithm, keys, position, gaussian, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((algorithm, keys.numpy().astype(np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _check_position(position: TrainingPosition) -> None:
    if any(type(value) is not int or value < 0 for value in (position.global_step, position.epoch)):
        raise ValueError("global_step and epoch must be nonnegative integers")


def _config_json(value: Any) -> str:
    def check(item: Any) -> None:
        if isinstance(item, dict) and all(type(key) is str for key in item):
            for element in item.values():
                check(element)
        elif type(item) is list:
            for element in item:
                check(element)
        elif item is not None and type(item) not in {str, bool, int, float}:
            raise ValueError("Model configuration must contain JSON objects, arrays and scalars")

    if not isinstance(value, dict):
        raise ValueError("Model configuration must be a JSON object")
    check(value)
    return _json(value)


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, *,
                    model_config: dict[str, Any], position: TrainingPosition,
                    ema: torch.nn.Module | None = None,
                    scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
                    scaler: torch.amp.GradScaler | None = None) -> None:
    """Write a complete single-process checkpoint. Pause updates before calling."""
    _check_position(position)
    _config_json(model_config)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Checkpoint already exists: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    state = _pack({
        "model": _module_state(model),
        "ema": _module_state(ema) if ema is not None else None,
        "optimizer": _optimizer_state(model, optimizer),
        "scheduler": _component(scheduler),
        "scaler": _component(scaler),
        "rng": _rng_state(),
    }, tensors)
    with TemporaryDirectory(dir=path.parent, prefix=".seraf-checkpoint-") as directory:
        staging = Path(directory)
        tensor_path = staging / "state.safetensors"
        save_file(tensors, tensor_path)
        with tensor_path.open("r+b") as stream:
            os.fsync(stream.fileno())
        metadata = {
            "format_version": FORMAT_VERSION,
            "model_config": model_config,
            "global_step": position.global_step,
            "epoch": position.epoch,
            "state": state,
        }
        _write(staging / "state.json", metadata)
        _write(staging / "complete.json", {
            "format_version": FORMAT_VERSION,
            "sha256": {name: _digest(staging / name) for name in ("state.json", "state.safetensors")},
        })
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Checkpoint already exists: {path.name}")
        staging.rename(path)


def _read_checkpoint(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = {"state.json", "state.safetensors"}
    for name in expected | {"complete.json"}:
        file = path / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Incomplete checkpoint, missing regular file {name}")
    marker = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    if (not isinstance(marker, dict) or marker.get("format_version") != FORMAT_VERSION
            or not isinstance(marker.get("sha256"), dict) or marker["sha256"].keys() != expected):
        raise ValueError("Invalid checkpoint completion marker or format version")
    for name, digest in marker["sha256"].items():
        if _digest(path / name) != digest:
            raise ValueError(f"Checkpoint checksum mismatch for {name}")
    metadata = json.loads((path / "state.json").read_text(encoding="utf-8"))
    if (not isinstance(metadata, dict) or metadata.keys() != {
        "format_version", "model_config", "global_step", "epoch", "state"
    } or metadata["format_version"] != FORMAT_VERSION):
        raise ValueError("Unsupported checkpoint metadata")
    tensors = load_file(path / "state.safetensors", device="cpu")
    state = _unpack(metadata["state"], tensors)
    if tensors or not isinstance(state, dict) or state.keys() != {"model", "ema", "optimizer", "scheduler", "scaler", "rng"}:
        raise ValueError("Incomplete or unexpected checkpoint state")
    return metadata, state


def _check_component(label: str, component: Any, saved: Any) -> None:
    if (component is None) != (saved is None) or (
        component is not None and (not isinstance(saved, dict) or saved.keys() != {"type", "state"}
                                   or saved["type"] != _type_name(component))
    ):
        raise ValueError(f"{label} presence or type differs from checkpoint")


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, *,
                    model_config: dict[str, Any], ema: torch.nn.Module | None = None,
                    scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
                    scaler: torch.amp.GradScaler | None = None,
                    restore_rng: bool = True) -> TrainingPosition:
    """Restore to a compatible single-process training state using caller-owned objects."""
    metadata, state = _read_checkpoint(path)
    position = TrainingPosition(metadata["global_step"], metadata["epoch"])
    _check_position(position)
    if _config_json(metadata["model_config"]) != _config_json(model_config):
        raise ValueError("Model configuration differs from checkpoint")

    _check_module(model, state["model"], "Model")
    if (ema is None) != (state["ema"] is None):
        raise ValueError("EMA presence differs from checkpoint")
    if ema is not None:
        _check_module(ema, state["ema"], "EMA")
    optimizer_state = _restore_optimizer_state(model, optimizer, state["optimizer"])
    _check_component("Scheduler", scheduler, state["scheduler"])
    _check_component("GradScaler", scaler, state["scaler"])
    if scaler is not None and scaler.is_enabled() != bool(state["scaler"]["state"]):
        raise ValueError("GradScaler enabled mode differs from checkpoint")
    if restore_rng and state["rng"]["cuda"] and len(state["rng"]["cuda"]) != torch.cuda.device_count():
        raise ValueError("CUDA RNG restoration requires the same visible device count and order")

    # State dictionaries contain references, so snapshot values for rollback.
    previous_model = deepcopy(_module_state(model))
    previous_ema = deepcopy(_module_state(ema)) if ema is not None else None
    previous_optimizer = deepcopy(optimizer.state_dict())
    previous_scheduler = deepcopy(scheduler.state_dict()) if scheduler is not None else None
    previous_scaler = deepcopy(scaler.state_dict()) if scaler is not None else None
    if restore_rng and state["rng"]["cuda"] and not torch.cuda.is_initialized():
        torch.cuda.init()
    previous_rng = _rng_state() if restore_rng else None
    try:
        _load_module(model, state["model"])
        if ema is not None:
            _load_module(ema, state["ema"])
        optimizer.load_state_dict(optimizer_state)
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"]["state"])
        if scaler is not None:
            scaler.load_state_dict(state["scaler"]["state"])
        if restore_rng:
            _restore_rng(state["rng"])
    except Exception as exc:
        try:
            _load_module(model, previous_model)
            if ema is not None:
                _load_module(ema, previous_ema)
            optimizer.load_state_dict(previous_optimizer)
            if scheduler is not None:
                scheduler.load_state_dict(previous_scheduler)
            if scaler is not None:
                scaler.load_state_dict(previous_scaler)
            if previous_rng is not None:
                _restore_rng(previous_rng)
        except Exception as rollback_error:
            raise RuntimeError(f"Checkpoint restore failed ({exc}); rollback also failed") from rollback_error
        raise
    return position
