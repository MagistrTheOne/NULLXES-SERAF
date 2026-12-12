from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import errno
import math

from ..audio.resample import output_frames
from ..config import DatasetConfig, resolve_inside
from .manifest import SCHEMA_VERSION, Track, hash_file, json_text, parse_json, write_json, write_manifest
from .validator import training_candidates
from .windows import window_count


def validation_policy(config: DatasetConfig) -> dict[str, Any]:
    return {
        "sample_rate": config.sample_rate,
        "channel_policy": config.channel_policy,
        "silence_threshold": config.silence_threshold,
        "clipping_policy": config.clipping_policy,
    }


def inventory_digest(inventory: list[Track]) -> str:
    identity = sha256()
    for track in inventory:
        identity.update((json_text(asdict(track)) + "\n").encode())
    return identity.hexdigest()


def available_windows(config: DatasetConfig, partitions: dict[str, list[Track]]) -> dict[str, int]:
    counts = {}
    for name, tracks in partitions.items():
        count = 0
        for track in tracks:
            if track.frames is None or track.sample_rate is None:
                raise ValueError(f"Missing frame geometry for {track.track_id}")
            total = output_frames(track.frames, track.sample_rate, config.sample_rate)
            count += window_count(total, config)
        if not count:
            raise ValueError(f"No usable windows in {name} with window_samples={config.window_samples}, "
                             f"hop_samples={config.hop_samples}, tail={config.tail}")
        counts[name] = count
    return counts


def plan_split(config: DatasetConfig, inventory: list[Track]) -> tuple[dict[str, list[Track]], dict[str, Any]]:
    """Derive the same partitions and identity at publication and consumption."""
    candidates, excluded = training_candidates(inventory)
    groups: dict[str, list[Track]] = defaultdict(list)
    for track in candidates:
        if track.composition_id is None:
            raise ValueError("Split requires a confirmed composition ID")
        groups[track.composition_id].append(track)
    if len(groups) < 2:
        raise ValueError(f"Split requires at least two independently approved compositions, found {len(groups)}")

    # Hash ranking is independent of input row order and Python random internals.
    ordered = sorted(groups, key=lambda key: (sha256(json_text([config.seed, key]).encode()).digest(), key))
    count = min(len(ordered) - 1, max(1, math.floor(len(ordered) * config.train_ratio + 0.5)))
    train_ids = set(ordered[:count])
    train = sorted((track for key in train_ids for track in groups[key]), key=lambda item: item.relative_path)
    validation = sorted((track for key in groups.keys() - train_ids for track in groups[key]),
                        key=lambda item: item.relative_path)
    metadata = {
        "manifest_schema_version": SCHEMA_VERSION,
        "algorithm": "sha256-seed-composition-v1",
        "inventory_content_digest": inventory_digest(inventory),
        "seed": config.seed,
        "train_ratio": config.train_ratio,
        "validation_policy": validation_policy(config),
        "train_compositions": len(train_ids),
        "validation_compositions": len(groups) - len(train_ids),
        "train_files": len(train),
        "validation_files": len(validation),
        "excluded": excluded,
    }
    return {"train": train, "validation": validation}, metadata


def split_generation(metadata: dict[str, Any]) -> str:
    return sha256(json_text(metadata).encode()).hexdigest()


def publish_split(config: DatasetConfig, inventory: list[Track]) -> dict[str, Any]:
    partitions, metadata = plan_split(config, inventory)
    counts = available_windows(config, partitions)
    generation = split_generation(metadata)
    split_root = resolve_inside(config.manifest_dir, "split")
    target = resolve_inside(split_root, generation)
    split_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=split_root) as temporary:
        stage = Path(temporary)
        for name, tracks in partitions.items():
            write_manifest(stage / f"{name}.jsonl", tracks)
        metadata["sha256"] = {name: hash_file(stage / name) for name in ("train.jsonl", "validation.jsonl")}
        write_json(stage / "split.json", metadata)
        try:
            stage.rename(target)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY, errno.EACCES} or not target.is_dir():
                raise
            if parse_json(resolve_inside(target, "split.json").read_text(encoding="utf-8")) != metadata:
                raise ValueError("Existing split generation has inconsistent metadata") from exc
            for name, digest in metadata["sha256"].items():
                if hash_file(resolve_inside(target, name)) != digest:
                    raise ValueError("Existing split generation is damaged") from exc
    write_json(split_root / "current.json", {"generation": generation})
    return {"generation": generation, "available_windows": counts, **metadata}
