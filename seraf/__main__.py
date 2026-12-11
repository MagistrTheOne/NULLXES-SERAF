import argparse
from pathlib import Path

from .config import load_dataset, load_runtime, resolve_inside
from .logging import configure_logging


def _options(parser: argparse.ArgumentParser, default: str | None = None) -> None:
    parser.add_argument("--config", type=Path, default=default, required=default is None)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a required YAML field explicitly. Repeat for different keys.")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m seraf")
    groups = parser.add_subparsers(dest="command", required=True)
    _options(groups.add_parser("info", help="Report CPU, CUDA and selected runtime"), "configs/runtime.yaml")
    data = groups.add_parser("data", help="Manage the approved WAV inventory")
    commands = data.add_subparsers(dest="action", required=True)
    for name, help_text in {
        "scan": "Scan and analyze source WAV files",
        "validate": "Revalidate WAV files, approvals and their manifest",
        "split": "Publish independent train and validation partitions",
        "stats": "Report statistics from the saved manifest",
    }.items():
        _options(commands.add_parser(name, help=help_text))
    args = parser.parse_args()
    logger = configure_logging()
    try:
        if args.command == "info":
            import json
            from .runtime import runtime_info

            print(json.dumps(runtime_info(load_runtime(args.config, args.overrides)), ensure_ascii=False))
            return 0

        from .data.manifest import inspect_inventory, json_text, read_manifest, statistics, write_json, write_manifest
        from .data.split import publish_split
        from .data.validator import training_candidates, validate_inventory

        config = load_dataset(args.config, args.overrides, Path.cwd())
        inventory_path = config.manifest_dir / "inventory.jsonl"
        if args.action == "scan":
            tracks = inspect_inventory(config)
            write_manifest(inventory_path, tracks)
        elif args.action == "stats":
            tracks = read_manifest(resolve_inside(config.manifest_dir, "inventory.jsonl"))
        else:
            tracks = validate_inventory(config)
        if args.action == "split":
            print(json_text(publish_split(config, tracks)))
            return 0
        candidates, excluded = training_candidates(tracks)
        report = {**statistics(tracks), "eligible_files": len(candidates), "excluded": excluded}
        if args.action in {"scan", "validate"}:
            write_json(config.manifest_dir / "inventory-report.json", report)
        print(json_text(report))
        if args.action == "validate" and not candidates:
            logger.error("No valid approved WAV files with a confirmed composition ID")
            return 2
        return 0
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
