from dataclasses import asdict, dataclass, field
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import json
import math
import os
import random
import warnings

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch


FORMAT_VERSION = 2
OptimizerSet = torch.optim.Optimizer | dict[str, torch.optim.Optimizer]
Scheduler = torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau
SchedulerSet = Scheduler | dict[str, Scheduler] | None


@dataclass(frozen=True)
class TrainingPosition:
    global_step: int
    epoch: int
    next_batch: int = 0
    updates: dict[str, int] = field(default_factory=dict)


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


def _finite_tensor(value: torch.Tensor, label: str) -> None:
    if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
        raise ValueError(f"Nonfinite checkpoint tensor: {label}")


def _pack(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_quantized or value.device.type == "meta":
            raise ValueError("Checkpoint requires dense, non-quantized, materialized tensors")
        key = f"tensor_{len(tensors)}"
        tensors[key] = value.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        _finite_tensor(tensors[key], key)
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
        tensor = tensors.pop(payload)
        _finite_tensor(tensor, payload)
        return tensor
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
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        params = dict(model.named_parameters())
        for group in saved["groups"]:
            for name in group["params"]:
                # Parameters without a gradient have no optimizer state yet.
                if name not in saved["by_name"]:
                    continue
                slots = saved["by_name"][name]
                required = {"exp_avg", "exp_avg_sq"}
                if group.get("amsgrad"):
                    required.add("max_exp_avg_sq")
                if not isinstance(slots, dict) or not required.issubset(slots) or "step" not in slots:
                    raise ValueError(f"Missing Adam state for {name}")
                for key in required:
                    tensor = slots[key]
                    if (not isinstance(tensor, torch.Tensor) or tensor.shape != params[name].shape
                            or tensor.dtype != params[name].dtype):
                        raise ValueError(f"Invalid Adam moment {name}.{key}")
    return {"param_groups": restored_groups,
            "state": {id_by_name[name]: state for name, state in saved["by_name"].items()}}


def _rng_state(device: torch.device | None = None) -> dict[str, Any]:
    algorithm, keys, position, gaussian, cached = np.random.get_state()
    if device is None:
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    else:
        cuda = [torch.cuda.get_rng_state(device)] if device.type == "cuda" else []
    return {
        "python": random.getstate(),
        "numpy": (algorithm, torch.from_numpy(keys.astype(np.int64)), position, gaussian, cached),
        "cpu": torch.get_rng_state(),
        "cuda": cuda,
        "single_device": device is not None,
    }


def _restore_rng(state: dict[str, Any], device: torch.device | None) -> None:
    algorithm, keys, position, gaussian, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((algorithm, keys.numpy().astype(np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        if state.get("single_device"):
            if device is None or device.type != "cuda" or len(state["cuda"]) != 1:
                raise ValueError("Selected CUDA RNG requires one destination GPU")
            torch.cuda.set_rng_state(state["cuda"][0], device)
        else:
            torch.cuda.set_rng_state_all(state["cuda"])


def _check_rng(state: dict[str, Any], device: torch.device | None) -> None:
    if not isinstance(state, dict) or not {"python", "numpy", "cpu", "cuda"} <= state.keys():
        raise ValueError("Incomplete checkpoint RNG")
    cuda = state["cuda"]
    if not isinstance(cuda, list) or any(
        not isinstance(t, torch.Tensor) or t.dtype != torch.uint8 or t.ndim != 1
        for t in (state["cpu"], *cuda)
    ):
        raise ValueError("Invalid torch RNG tensors")
    if state.get("single_device"):
        if device is None or len(cuda) != int(device.type == "cuda"):
            raise ValueError("RNG topology changed. Supply the target device or explicitly disable RNG restore")
    elif cuda and (device is not None or len(cuda) != torch.cuda.device_count()):
        raise ValueError("All-device CUDA RNG requires the original topology and device order")


def _snapshot(state: Any) -> Any:
    # CPU storage is independent of live CUDA parameters, even with tied weights.
    tensors: dict[str, torch.Tensor] = {}
    packed = _pack(state, tensors)
    return _unpack(packed, tensors)


def _scaler_resume(scaler: torch.amp.GradScaler | None, saved: Any) -> dict | None:
    enabled = scaler is not None and scaler.is_enabled()
    incoming = None
    if saved is not None:
        if (not isinstance(saved, dict) or saved.keys() != {"type", "state"}
                or not isinstance(saved["state"], dict)):
            raise ValueError("Malformed GradScaler checkpoint")
        incoming = saved["state"]
        if incoming:
            if incoming.keys() != {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}:
                raise ValueError("Incomplete FP16 scaler state")
            if (any(type(v) not in {int, float} or not math.isfinite(v) for v in incoming.values())
                    or incoming["scale"] <= 0 or incoming["growth_factor"] <= 1
                    or not 0 < incoming["backoff_factor"] < 1
                    or type(incoming["growth_interval"]) is not int or incoming["growth_interval"] < 1
                    or type(incoming["_growth_tracker"]) is not int or incoming["_growth_tracker"] < 0):
                raise ValueError("Invalid FP16 scaler parameters")
    if incoming and enabled:
        _check_component("GradScaler", scaler, saved)
        return incoming
    if incoming:
        warnings.warn("Resuming without FP16 scaling. The saved scaler is inactive.", RuntimeWarning)
    if enabled:
        warnings.warn("Entering FP16 with a fresh CUDA GradScaler.", RuntimeWarning)
        return torch.amp.GradScaler("cuda").state_dict()
    return None


def _check_position(position: TrainingPosition) -> None:
    if not isinstance(position.updates, dict) or any(type(k) is not str or not k for k in position.updates):
        raise ValueError("Invalid optimizer update counters")
    counters = (position.global_step, position.epoch, position.next_batch, *position.updates.values())
    if any(type(value) is not int or value < 0 for value in counters):
        raise ValueError("Training counters must be nonnegative integers")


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


def _named(components: Any) -> dict[str, Any]:
    if components is None:
        return {}
    result = components if isinstance(components, dict) else {"main": components}
    if any(type(k) is not str or not k or item is None for k, item in result.items()):
        raise ValueError("Training components require nonempty names and instances")
    return result


def _packed_module(module: torch.nn.Module, tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    state = _module_state(module)
    return {"values": {key: _pack(value, tensors) for key, value in state["values"].items()},
            "metadata": _pack(state["metadata"], tensors)}


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: OptimizerSet, *,
                    model_config: dict[str, Any], position: TrainingPosition,
                    ema: torch.nn.Module | None = None, scheduler: SchedulerSet = None,
                    scaler: torch.amp.GradScaler | None = None, stage: str = "model",
                    training_config: dict[str, Any] | None = None,
                    device: torch.device | None = None) -> None:
    """Publish a single-process snapshot under a new, immutable directory name."""
    _check_position(position)
    if stage != "model" and any(p.grad is not None for p in model.parameters()):
        raise ValueError("Save at a batch boundary after zero_grad(set_to_none=True)")
    training_config = {} if training_config is None else training_config
    _config_json(training_config)
    contract_hash = sha256(_config_json(model_config).encode()).hexdigest()
    optimizers, schedulers = _named(optimizer), _named(scheduler)
    if not optimizers or schedulers.keys() - optimizers.keys() or not isinstance(stage, str) or not stage:
        raise ValueError("Invalid stage or training components")
    if position.updates and position.updates.keys() != optimizers.keys():
        raise ValueError("Counters must identify each optimizer")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Checkpoint already exists: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    modules = {"model": _packed_module(model, tensors)}
    if ema is not None:
        modules["ema"] = _packed_module(ema, tensors)
    state = _pack({
        "optimizers": {name: _optimizer_state(model, opt) for name, opt in optimizers.items()},
        "schedulers": {name: _component(item) for name, item in schedulers.items()},
        "scaler": _component(scaler),
        "rng": _rng_state(device),
        "fp16_scaling": bool(scaler is not None and scaler.is_enabled()),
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
            "model_sha256": contract_hash,
            "stage": stage,
            "training_config": training_config,
            "position": asdict(position),
            "modules": modules,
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


def _metadata(path: Path) -> dict[str, Any]:
    expected = {"state.json", "state.safetensors"}
    for name in expected | {"complete.json"}:
        file = path / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Incomplete checkpoint, missing regular file {name}")
    marker = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    if (not isinstance(marker, dict) or type(marker.get("format_version")) is not int
            or marker["format_version"] not in {1, FORMAT_VERSION}
            or not isinstance(marker.get("sha256"), dict) or marker["sha256"].keys() != expected):
        raise ValueError("Invalid checkpoint completion marker or format version")
    for name, digest in marker["sha256"].items():
        if _digest(path / name) != digest:
            raise ValueError(f"Checkpoint checksum mismatch for {name}")
    metadata = json.loads((path / "state.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("format_version") != marker["format_version"]:
        raise ValueError("Checkpoint metadata and completion marker disagree")
    if marker["format_version"] == 1:
        if metadata.keys() != {"format_version", "model_config", "global_step", "epoch", "state"}:
            raise ValueError("Invalid legacy checkpoint")
        metadata.update(stage="model", training_config={}, position={
            "global_step": metadata["global_step"], "epoch": metadata["epoch"]})
    else:
        if metadata.keys() != {"format_version", "model_config", "model_sha256", "stage", "training_config",
                               "position", "modules", "state"}:
            raise ValueError("Invalid checkpoint metadata fields")
        if sha256(_config_json(metadata["model_config"]).encode()).hexdigest() != metadata["model_sha256"]:
            raise ValueError("Invalid model contract hash")
        if not isinstance(metadata["modules"], dict) or set(metadata["modules"]) not in (
            {"model"}, {"model", "ema"}
        ):
            raise ValueError("Invalid checkpoint module index")
        _config_json(metadata["training_config"])
    if not isinstance(metadata["position"], dict) or not isinstance(metadata["stage"], str):
        raise ValueError("Invalid checkpoint position or stage")
    try:
        _check_position(TrainingPosition(**metadata["position"]))
    except TypeError as exc:
        raise ValueError("Incomplete checkpoint position") from exc
    return metadata


def _decode_module(encoded: dict, tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    if (not isinstance(encoded, dict) or encoded.keys() != {"values", "metadata"}
            or not isinstance(encoded["values"], dict)):
        raise ValueError("Invalid module state index")
    return {"values": {key: _unpack(item, tensors) for key, item in encoded["values"].items()},
            "metadata": _unpack(encoded["metadata"], tensors)}


def _read_checkpoint(path: Path, metadata: dict) -> dict[str, Any]:
    tensors = load_file(path / "state.safetensors", device="cpu")
    state = _unpack(metadata["state"], tensors)
    if not isinstance(state, dict):
        raise ValueError("Invalid training state")
    if metadata["format_version"] == 1:
        if state.keys() != {"model", "ema", "optimizer", "scheduler", "scaler", "rng"}:
            raise ValueError("Incomplete legacy training state")
        state["optimizers"] = {"main": state.pop("optimizer")}
        legacy_scheduler = state.pop("scheduler")
        state["schedulers"] = {} if legacy_scheduler is None else {"main": legacy_scheduler}
    else:
        if state.keys() not in ({"optimizers", "schedulers", "scaler", "rng"},
                                {"optimizers", "schedulers", "scaler", "rng", "fp16_scaling"}):
            raise ValueError("Incomplete training state")
        for name, encoded in metadata["modules"].items():
            state[name] = _decode_module(encoded, tensors)
        state.setdefault("ema", None)
    if tensors:
        raise ValueError("Unexpected checkpoint tensors")
    return state


def _check_contract(metadata: dict, stage: str, config: dict[str, Any]) -> None:
    if metadata["stage"] != stage or _config_json(metadata["model_config"]) != _config_json(config):
        raise ValueError(f"Checkpoint stage or model contract differs from requested {stage}")


def load_weights(path: Path, targets: dict[str, torch.nn.Module], *, model_config: dict[str, Any],
                 stage: str) -> TrainingPosition:
    """Read selected dense module trees, e.g. ema.codec or model.codec.decoder, on CPU."""
    metadata = _metadata(path)
    _check_contract(metadata, stage, model_config)
    if metadata["format_version"] != FORMAT_VERSION or not targets:
        raise ValueError("Selective loading requires v2 and at least one named module")
    pending = []
    with safe_open(str(path / "state.safetensors"), framework="pt", device="cpu") as archive:
        keys = set(archive.keys())
        for selector, module in targets.items():
            source, _, subtree = selector.partition(".")
            encoded = metadata["modules"].get(source)
            if not isinstance(encoded, dict) or not isinstance(encoded.get("values"), dict):
                raise ValueError(f"Missing weights for {selector}")
            prefix = subtree + "." if subtree else ""
            values = {}
            for key, item in encoded["values"].items():
                if not key.startswith(prefix):
                    continue
                if (not isinstance(item, list) or len(item) != 2 or item[0] != "tensor"
                        or not isinstance(item[1], str) or item[1] not in keys):
                    raise ValueError(f"Invalid tensor reference for {selector}.{key}")
                tensor = archive.get_tensor(item[1])
                _finite_tensor(tensor, key)
                values[key[len(prefix):]] = tensor
            if not values:
                raise ValueError(f"No weights for {selector}")
            versions = _unpack(encoded["metadata"], {})
            saved = {"values": values, "metadata": {
                k[len(prefix):]: v for k, v in versions.items() if k == subtree or k.startswith(prefix)
            }}
            _check_module(module, saved, selector)
            pending.append((module, saved))
    for module, saved in pending:
        _load_module(module, saved)
    return TrainingPosition(**metadata["position"])


def _check_component(label: str, component: Any, saved: Any) -> None:
    if (component is None) != (saved is None) or (
        component is not None and (not isinstance(saved, dict) or saved.keys() != {"type", "state"}
                                   or saved["type"] != _type_name(component))
    ):
        raise ValueError(f"{label} presence or type differs from checkpoint")


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: OptimizerSet, *,
                    model_config: dict[str, Any], ema: torch.nn.Module | None = None,
                    scheduler: SchedulerSet = None, scaler: torch.amp.GradScaler | None = None,
                    restore_rng: bool = True, stage: str = "model",
                    training_config: dict[str, Any] | None = None,
                    device: torch.device | None = None) -> TrainingPosition:
    """Restore a compatible single-process training state using caller-owned objects."""
    metadata = _metadata(path)
    _check_contract(metadata, stage, model_config)
    if _config_json(metadata["training_config"]) != _config_json({} if training_config is None else training_config):
        raise ValueError("Training contract differs from checkpoint")
    state = _read_checkpoint(path, metadata)
    position = TrainingPosition(**metadata["position"])
    optimizers, schedulers = _named(optimizer), _named(scheduler)
    if (not isinstance(state["optimizers"], dict) or not isinstance(state["schedulers"], dict)
            or state["optimizers"].keys() != optimizers.keys() or state["schedulers"].keys() != schedulers.keys()):
        raise ValueError("Optimizer or scheduler names differ from checkpoint")
    if position.updates and position.updates.keys() != optimizers.keys():
        raise ValueError("Inconsistent optimizer counters")
    _check_module(model, state["model"], "Model")
    if (ema is None) != (state["ema"] is None):
        raise ValueError("EMA presence differs from checkpoint")
    if ema is not None:
        _check_module(ema, state["ema"], "EMA")
    optimizer_state = {key: _restore_optimizer_state(model, opt, state["optimizers"][key])
                       for key, opt in optimizers.items()}
    for key, item in schedulers.items():
        _check_component(key, item, state["schedulers"][key])
    if "fp16_scaling" in state and state["fp16_scaling"] is not bool(
        isinstance(state["scaler"], dict) and state["scaler"].get("state")
    ):
        raise ValueError("FP16 scaling metadata disagrees with saved scaler")
    scaler_state = _scaler_resume(scaler, state["scaler"])
    if restore_rng:
        _check_rng(state["rng"], device)
        if state["rng"]["cuda"] and not torch.cuda.is_initialized():
            torch.cuda.init()
    previous_model = _snapshot(_module_state(model))
    previous_ema = _snapshot(_module_state(ema)) if ema is not None else None
    previous_optimizer = {key: _snapshot(opt.state_dict()) for key, opt in optimizers.items()}
    previous_scheduler = {key: _snapshot(item.state_dict()) for key, item in schedulers.items()}
    previous_scaler = _snapshot(scaler.state_dict()) if scaler is not None else None
    previous_rng = _rng_state(device) if restore_rng else None
    try:
        _load_module(model, state["model"])
        if ema is not None:
            _load_module(ema, state["ema"])
        for key, opt in optimizers.items():
            opt.load_state_dict(optimizer_state[key])
        for key, item in schedulers.items():
            item.load_state_dict(state["schedulers"][key]["state"])
        if scaler is not None and scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        if restore_rng:
            _restore_rng(state["rng"], device)
    except Exception as exc:
        try:
            _load_module(model, previous_model)
            if ema is not None:
                _load_module(ema, previous_ema)
            for key, opt in optimizers.items():
                opt.load_state_dict(previous_optimizer[key])
            for key, item in schedulers.items():
                item.load_state_dict(previous_scheduler[key])
            if scaler is not None:
                scaler.load_state_dict(previous_scaler)
            if previous_rng is not None:
                _restore_rng(previous_rng, device)
        except Exception as rollback_error:
            raise RuntimeError(f"Checkpoint restore failed ({exc}); rollback also failed") from rollback_error
        raise
    return position


def save_frozen_codec(path: Path, model: torch.nn.Module, *, model_config: dict[str, Any],
                      position: TrainingPosition, provenance: dict[str, Any]) -> None:
    """Publish frozen codec and statistics in the same v2 checkpoint envelope."""
    _check_position(position)
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Frozen codec must not have trainable parameters or gradients")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Checkpoint already exists: {path.name}")
    _config_json(provenance)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    modules = {"model": _packed_module(model, tensors)}
    state = _pack({"optimizers": {}, "schedulers": {}, "scaler": None,
                   "rng": _rng_state(torch.device("cpu")), "fp16_scaling": False}, tensors)
    with TemporaryDirectory(dir=path.parent, prefix=".seraf-checkpoint-") as directory:
        staging = Path(directory)
        tensor_path = staging / "state.safetensors"
        save_file(tensors, tensor_path)
        with tensor_path.open("r+b") as stream:
            os.fsync(stream.fileno())
        _write(staging / "state.json", {
            "format_version": FORMAT_VERSION, "model_config": model_config,
            "model_sha256": sha256(_config_json(model_config).encode()).hexdigest(),
            "stage": "codec_frozen", "training_config": provenance,
            "position": asdict(position), "modules": modules, "state": state,
        })
        _write(staging / "complete.json", {
            "format_version": FORMAT_VERSION,
            "sha256": {name: _digest(staging / name) for name in ("state.json", "state.safetensors")},
        })
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Checkpoint already exists: {path.name}")
        staging.rename(path)


def checkpoint_descriptor(path: Path) -> dict[str, Any]:
    """Validated stage, contract and provenance without materializing weight tensors."""
    meta = _metadata(path)
    return {key: meta[key] for key in ("stage", "model_config", "training_config", "position")}
