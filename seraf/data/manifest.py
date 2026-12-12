from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, TextIO
import json
import os
import re

from ..audio.analysis import analyze
from ..audio.io import AudioError, BITS, open_wav
from ..audio.resample import rate_factors
from ..config import DatasetConfig, resolve_inside


SCHEMA_VERSION = 2
METADATA_FIELDS = ("bpm", "key", "genre", "section", "description", "lyrics", "stems", "midi", "source")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Track:
    schema_version: int
    track_id: str
    relative_path: str
    content_hash: str | None
    size_bytes: int | None
    sample_rate: int | None
    channels: int | None
    frames: int | None
    duration_seconds: float | None
    audio_subtype: str | None
    bit_depth: int | None
    peak: float | None
    rms: float | None
    dc_offset: tuple[float, ...] | None
    silence_fraction: float | None
    clipping_samples: int | None
    validation_status: str
    validation_error: str | None
    training_approved: bool
    approval_source: str | None
    composition_id: str | None
    source_type: str
    optional_metadata: dict[str, Any]


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant {value}")


def parse_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def atomic_text(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                  dir=path.parent, delete=False)
    staging = Path(temporary.name)
    try:
        stream: TextIO = temporary
        with stream:
            for line in lines:
                stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def write_manifest(path: Path, tracks: Iterable[Track]) -> None:
    atomic_text(path, (json_text(asdict(track)) for track in tracks))


def write_json(path: Path, value: Any) -> None:
    atomic_text(path, [json_text(value)])


def track_id(relative: str) -> str:
    return sha256(relative.encode("utf-8")).hexdigest()


def _metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) - set(METADATA_FIELDS):
        raise ValueError("Unknown optional metadata fields")
    for key, item in value.items():
        if item is None:
            continue
        if key == "bpm":
            if type(item) not in {int, float} or not 0 < item < float("inf"):
                raise ValueError("bpm must be positive and finite")
        elif not isinstance(item, str) or not item.strip():
            raise ValueError(f"optional_metadata.{key} must be a nonempty string or null")
    if any(item is not None for key, item in value.items() if key != "source") and not value.get("source"):
        raise ValueError("Supplied annotations require optional_metadata.source")
    return {key: value.get(key) for key in METADATA_FIELDS}


def load_approvals(config: DatasetConfig) -> dict[str, dict[str, Any]]:
    if not config.approvals.exists():
        return {}
    value = parse_json(config.approvals.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Approvals must be a JSON object keyed by relative WAV path")
    for relative, approval in value.items():
        resolve_inside(config.raw_root, relative)
        if not isinstance(approval, dict) or set(approval) != {
            "content_hash", "training_approved", "composition_id", "approval_source", "optional_metadata"
        }:
            raise ValueError(f"{relative}: invalid approval keys")
        digest = approval["content_hash"]
        composition = approval["composition_id"]
        source = approval["approval_source"]
        if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
            raise ValueError(f"{relative}: approval requires the exact SHA-256")
        if type(approval["training_approved"]) is not bool or not isinstance(source, str) or not source.strip():
            raise ValueError(f"{relative}: approval requires a boolean decision and a source")
        if composition is not None and (not isinstance(composition, str) or not composition or composition.strip() != composition):
            raise ValueError(f"{relative}: composition_id must be a nonempty trimmed string or null")
        approval["optional_metadata"] = _metadata(approval["optional_metadata"])
    return value


def _raise_walk_error(error: OSError) -> None:
    raise error


def _wav_paths(root: Path) -> Iterable[Path]:
    for folder, directories, files in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        base = Path(folder)
        # Junctions and symlink directories are excluded even on Python 3.11 Windows.
        directories[:] = sorted(
            name for name in directories if (base / name).resolve() == base / name
            and not (base / name).is_symlink()
        )
        for name in sorted(files):
            path = base / name
            if path.suffix.lower() == ".wav" and not path.is_symlink() and path.is_file():
                yield path


def inspect_track(config: DatasetConfig, relative: str, approval: dict[str, Any] | None) -> Track:
    path = resolve_inside(config.raw_root, relative)
    digest = size = None
    facts: dict[str, Any] = dict.fromkeys((
        "sample_rate", "channels", "frames", "duration_seconds", "audio_subtype", "bit_depth",
        "peak", "rms", "dc_offset", "silence_fraction", "clipping_samples"
    ))
    status, error = "valid", None
    try:
        before = path.stat()
        size = before.st_size
        digest = hash_file(path)
        with open_wav(path, check_container=True) as (source, info):
            facts.update(asdict(info), duration_seconds=info.duration_seconds, bit_depth=BITS[info.audio_subtype])
            rate_factors(info.sample_rate, config.sample_rate)
            if info.channels == 1 and config.channel_policy == "stereo_only":
                raise AudioError("Channel policy requires stereo")
            metrics = analyze(source, config.silence_threshold)
            facts.update(asdict(metrics))
            if metrics.clipping_samples and config.clipping_policy == "reject":
                raise AudioError("Decoded samples reached or exceeded full scale")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise AudioError("Source changed during inspection")
    except AudioError as exc:
        status, error = "invalid", str(exc)
    except OSError as exc:
        status, error = "invalid", f"File access failed (errno {exc.errno})"

    if approval and approval["content_hash"] != digest:
        approval = None
        status, error = "invalid", "Approval SHA-256 does not match the file"
    return Track(
        schema_version=SCHEMA_VERSION, track_id=track_id(relative), relative_path=relative,
        content_hash=digest, size_bytes=size, validation_status=status, validation_error=error,
        training_approved=bool(approval and approval["training_approved"]),
        approval_source=approval["approval_source"] if approval else None,
        composition_id=approval["composition_id"] if approval else None, source_type="mix",
        optional_metadata=approval["optional_metadata"] if approval else _metadata({}),
        **facts,
    )


def inspect_inventory(config: DatasetConfig) -> list[Track]:
    approvals = load_approvals(config)
    paths = sorted(path.relative_to(config.raw_root).as_posix() for path in _wav_paths(config.raw_root))
    missing = sorted(approvals.keys() - set(paths))
    if missing:
        raise ValueError(f"Approval refers to {len(missing)} missing or excluded WAV file(s), first: {missing[0]}")
    return [inspect_track(config, path, approvals.get(path)) for path in paths]


def _validate_track(track: Track) -> None:
    relative = track.relative_path
    if (type(relative) is not str or not relative or any(c in relative for c in "\\:\x00")
            or any(not part or part.endswith((".", " ")) for part in relative.split("/"))
            or PurePosixPath(relative).suffix.lower() != ".wav" or track.track_id != track_id(relative)):
        raise ValueError("Invalid relative WAV path or track_id")
    if (type(track.schema_version) is not int or track.schema_version != SCHEMA_VERSION
            or track.validation_status not in {"valid", "invalid"} or track.source_type != "mix"
            or type(track.training_approved) is not bool):
        raise ValueError("Invalid schema version, validation status, source type or approval")
    if track.content_hash is not None and (
        not isinstance(track.content_hash, str) or not SHA256_PATTERN.fullmatch(track.content_hash)
    ):
        raise ValueError("Invalid content hash")
    if track.composition_id is not None and (
        not isinstance(track.composition_id, str) or not track.composition_id
        or track.composition_id.strip() != track.composition_id
    ):
        raise ValueError("Invalid composition_id")
    if track.approval_source is not None and (
        not isinstance(track.approval_source, str) or not track.approval_source.strip()
    ):
        raise ValueError("Invalid approval_source")
    if track.training_approved and track.approval_source is None:
        raise ValueError("Approved track requires an approval source")
    if _metadata(track.optional_metadata) != track.optional_metadata:
        raise ValueError("Manifest must explicitly declare every optional metadata field")
    if track.validation_status == "invalid":
        if not isinstance(track.validation_error, str) or not track.validation_error:
            raise ValueError("Invalid track must include a reason")
        return
    if (track.validation_error is not None or track.content_hash is None
            or type(track.size_bytes) is not int or track.size_bytes <= 0
            or type(track.channels) is not int or track.channels not in {1, 2}
            or type(track.frames) is not int or track.frames <= 0
            or type(track.sample_rate) is not int or track.sample_rate <= 0
            or track.audio_subtype not in BITS or track.bit_depth != BITS[track.audio_subtype]
            or track.duration_seconds != track.frames / track.sample_rate
            or type(track.clipping_samples) is not int
            or not 0 <= track.clipping_samples <= track.frames * track.channels
            or not isinstance(track.dc_offset, tuple) or len(track.dc_offset) != track.channels):
        raise ValueError("Invalid WAV facts for a valid track")
    metrics = (track.peak, track.rms, track.silence_fraction, *track.dc_offset)
    if (any(type(value) not in {float, int} or not -float("inf") < value < float("inf") for value in metrics)
            or not 0 <= track.rms <= track.peak + 1e-12 or not 0 <= track.silence_fraction <= 1):
        raise ValueError("Invalid analysis metrics")


def read_manifest(path: Path) -> list[Track]:
    tracks = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = parse_json(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
                if isinstance(row.get("dc_offset"), list):
                    row["dc_offset"] = tuple(row["dc_offset"])
                track = Track(**row)
                _validate_track(track)
                if track.track_id in seen:
                    raise ValueError("Duplicate track ID")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}, line {number}: {exc}") from exc
            seen.add(track.track_id)
            tracks.append(track)
    return tracks


def statistics(tracks: list[Track]) -> dict[str, Any]:
    valid = [track for track in tracks if track.validation_status == "valid"]
    hashes = Counter(track.content_hash for track in tracks if track.content_hash is not None)
    unique_valid = {track.content_hash: track for track in valid}
    return {
        "files": len(tracks),
        "valid_files": len(valid),
        "unique_files_with_hash": len(hashes),
        "exact_duplicate_copies": sum(count - 1 for count in hashes.values()),
        "hours_valid": sum(track.duration_seconds or 0 for track in valid) / 3600,
        "hours_valid_unique": sum(track.duration_seconds or 0 for track in unique_valid.values()) / 3600,
        "sample_rate_counts": dict(Counter(track.sample_rate for track in valid)),
        "clipping_files": sum(bool(track.clipping_samples) for track in valid),
        "errors": [{"track_id": track.track_id, "reason": track.validation_error}
                   for track in tracks if track.validation_status == "invalid"],
    }
