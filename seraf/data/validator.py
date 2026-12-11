from collections import defaultdict

from ..config import DatasetConfig, resolve_inside
from .manifest import Track, inspect_inventory, read_manifest


def training_candidates(tracks: list[Track]) -> tuple[list[Track], dict[str, str]]:
    by_hash: dict[str, list[Track]] = defaultdict(list)
    excluded = {}
    for track in tracks:
        if track.content_hash is None:
            excluded[track.track_id] = track.validation_error or "Missing SHA-256"
        else:
            by_hash[track.content_hash].append(track)

    candidates = []
    for group in by_hash.values():
        decisions = {(track.training_approved, track.composition_id) for track in group}
        if len(decisions) != 1:
            for track in group:
                excluded[track.track_id] = "Conflicting approval or composition ID for exact duplicates"
            continue
        representative = None
        for track in sorted(group, key=lambda item: item.relative_path):
            if track.validation_status != "valid":
                reason = track.validation_error or "Invalid WAV"
            elif not track.training_approved:
                reason = "Training approval missing"
            elif not track.composition_id:
                reason = "Confirmed composition ID missing"
            elif representative is not None:
                reason = "Exact duplicate of a selected file"
            else:
                representative = track
                candidates.append(track)
                continue
            excluded[track.track_id] = reason
    return candidates, excluded


def validate_inventory(config: DatasetConfig) -> list[Track]:
    inventory = read_manifest(resolve_inside(config.manifest_dir, "inventory.jsonl"))
    current = inspect_inventory(config)
    if inventory != current:
        raise ValueError("Inventory differs from current WAV files, approvals or validation config. Run data scan")
    return inventory
