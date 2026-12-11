from dataclasses import dataclass
from hashlib import sha256

from ..config import DatasetConfig


@dataclass(frozen=True)
class Window:
    offset_samples: int
    valid_samples: int


def window_count(total: int, config: DatasetConfig) -> int:
    size, hop = config.window_samples, config.hop_samples
    if total <= 0:
        return 0
    if total < size:
        return int(config.tail == "pad")
    full = (total - size) // hop + 1
    return full + int(config.tail == "pad" and (total - size) % hop != 0)


def window_at(total: int, index: int, config: DatasetConfig, track_id: str, epoch: int) -> Window:
    """Return an offset and unpadded length on the 48 kHz grid."""
    if not 0 <= index < window_count(total, config) or epoch < 0:
        raise IndexError("Window index or epoch is out of range")
    size, hop = config.window_samples, config.hop_samples
    offset = index * hop
    if config.crop == "random" and offset + size <= total:
        last = min(offset + hop - 1, total - size)
        entropy = sha256(f"{config.seed}:{epoch}:{track_id}:{index}".encode()).digest()
        offset += int.from_bytes(entropy, "big") % (last - offset + 1)
    return Window(offset, min(size, total - offset))
