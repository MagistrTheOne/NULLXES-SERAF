from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
import os
import platform
import random
import re
from typing import Any

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import RuntimeConfig


@dataclass(frozen=True)
class CUDADevice:
    index: int
    name: str
    capability: tuple[int, int]
    free_bytes: int
    total_bytes: int
    wheel_compatible: bool
    fp16: bool
    bf16: bool


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    precision: str
    sdpa: str

    @property
    def dtype(self) -> torch.dtype:
        return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[self.precision]

    def autocast(self) -> AbstractContextManager:
        if self.precision == "fp32":
            return nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    def grad_scaler(self) -> torch.amp.GradScaler | None:
        return torch.amp.GradScaler("cuda") if self.precision == "fp16" else None

    def attention_context(self) -> AbstractContextManager:
        return sdpa_kernel(SDPBackend.MATH) if self.sdpa == "math" else nullcontext()


def _has_native_target(capability: tuple[int, int], targets: list[str]) -> bool:
    for target in targets:
        match = re.fullmatch(r"sm_(\d+)(\d)", target)
        if match and int(match[1]) == capability[0] and int(match[2]) <= capability[1]:
            return True
    return False


def cuda_devices() -> list[CUDADevice]:
    if torch.version.cuda is None or not torch.cuda.is_available():
        return []
    targets = torch.cuda.get_arch_list()
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        capability = (props.major, props.minor)
        compatible = _has_native_target(capability, targets)
        free, total = torch.cuda.mem_get_info(index)
        with torch.cuda.device(index):
            bf16 = compatible and torch.cuda.is_bf16_supported(including_emulation=False)
        devices.append(CUDADevice(index, props.name, capability, free, total, compatible,
                                  compatible and capability >= (5, 3), bf16))
    return devices


def select_runtime(config: RuntimeConfig, devices: list[CUDADevice]) -> Runtime:
    selected = None
    if config.device == "auto" and devices:
        selected = next((gpu for gpu in devices if gpu.wheel_compatible and (
            config.precision in {"auto", "fp32"} or
            (config.precision == "fp16" and gpu.fp16) or
            (config.precision == "bf16" and gpu.bf16)
        )), None)
        if selected is None:
            raise ValueError(f"No visible CUDA device supports requested precision {config.precision} with this wheel")
    elif config.device.startswith("cuda"):
        index = int(config.device.partition(":")[2] or "0")
        if index >= len(devices):
            raise ValueError(f"CUDA device {index} unavailable. Check the NVIDIA driver, CUDA wheel and device visibility")
        selected = devices[index]
        if not selected.wheel_compatible:
            raise ValueError(f"CUDA device {index} ({selected.capability}) has no compatible native SM in {torch.cuda.get_arch_list()}")

    supported = {"fp32"}
    if selected and selected.fp16:
        supported.add("fp16")
    if selected and selected.bf16:
        supported.add("bf16")
    device = torch.device("cpu" if selected is None else f"cuda:{selected.index}")
    precision = config.precision
    if precision == "auto":
        precision = next(name for name in ("bf16", "fp16", "fp32") if name in supported)
    if precision not in supported:
        raise ValueError(f"{device} does not support SERAF precision {precision}, supported: {sorted(supported)}")
    return Runtime(device, precision, config.sdpa)


def seed_runtime(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def runtime_info(config: RuntimeConfig) -> dict[str, Any]:
    devices = cuda_devices()
    runtime = select_runtime(config, devices)
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": {"name": platform.processor() or platform.machine(), "logical_cores": os.cpu_count()},
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cuda_targets": torch.cuda.get_arch_list() if devices else [],
        "cuda_devices": [asdict(device) for device in devices],
        "selected_device": str(runtime.device),
        "requires_grad_scaler": runtime.precision == "fp16",
        "precision": runtime.precision,
        "sdpa": runtime.sdpa,
        "seed": config.seed,
    }
