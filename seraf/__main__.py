import argparse
from pathlib import Path

from .config import load_dataset, load_runtime, resolve_inside
from .logging import configure_logging


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default="configs/seraf.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a required YAML field explicitly. Repeat for different keys.")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m seraf")
    groups = parser.add_subparsers(dest="command", required=True)
    _options(groups.add_parser("info", help="Report CPU, CUDA and selected runtime"))
    data = groups.add_parser("data", help="Manage the approved WAV inventory")
    commands = data.add_subparsers(dest="action", required=True)
    for name, help_text in {
        "scan": "Scan and analyze source WAV files",
        "validate": "Revalidate WAV files, approvals and their manifest",
        "split": "Publish independent train and validation partitions",
        "stats": "Report statistics from the saved manifest",
    }.items():
        _options(commands.add_parser(name, help=help_text))
    codec = groups.add_parser("codec", help="Train, reconstruct or freeze Stage A")
    codec_commands = codec.add_subparsers(dest="action", required=True)
    train = codec_commands.add_parser("train")
    _options(train)
    train.add_argument("--batches", required=True, type=int)
    train.add_argument("--checkpoint-root", required=True)
    train.add_argument("--resume")
    reconstruct = codec_commands.add_parser("reconstruct")
    _options(reconstruct)
    reconstruct.add_argument("--checkpoint", required=True)
    reconstruct.add_argument("--source", required=True)
    reconstruct.add_argument("--output-root", required=True)
    reconstruct.add_argument("--output", required=True)
    reconstruct.add_argument("--chunk-frames", type=int, default=400)
    reconstruct.add_argument("--subtype", choices=("FLOAT", "PCM_24"), default="FLOAT")
    freeze = codec_commands.add_parser("freeze")
    _options(freeze)
    freeze.add_argument("--checkpoint", required=True)
    freeze.add_argument("--output", required=True)
    freeze.add_argument("--chunk-frames", type=int, default=400)
    generate = groups.add_parser("generate", help="Stage B required; not available with codec-only weights")
    _options(generate)
    args = parser.parse_args()
    logger = configure_logging()
    try:
        if args.command == "info":
            import json
            from .runtime import runtime_info

            print(json.dumps(runtime_info(load_runtime(args.config, args.overrides)), ensure_ascii=False))
            return 0

        if args.command == "generate":
            raise ValueError("Text-to-music requires trained Stage B; Stage A cannot generate music from text")
        if args.command == "codec":
            from .config import load_config
            from .runtime import cuda_devices, select_runtime
            workspace = Path.cwd()
            project = load_config(args.config, args.overrides, workspace,
                                  require_raw=args.action in {"train", "freeze"})
            runtime = select_runtime(project.runtime, cuda_devices())
            def local(value: str, *, writable: bool = False) -> Path:
                path = resolve_inside(workspace, value)
                if writable and any(path.is_relative_to(root) or root.is_relative_to(path)
                                    for root in (project.dataset.raw_root, project.dataset.manifest_dir)):
                    raise ValueError("Output must be disjoint from source and manifest directories")
                return path
            if args.action == "train":
                from .train_codec import CodecTrainer
                trainer = CodecTrainer(project, runtime)
                result = trainer.fit(local(args.checkpoint_root, writable=True), batches=args.batches,
                                     resume=local(args.resume) if args.resume else None)
                print(result.name)
            elif args.action == "freeze":
                from .frozen_codec import freeze_codec
                print(freeze_codec(project, runtime, local(args.checkpoint),
                                   local(args.output, writable=True), chunk_frames=args.chunk_frames))
            else:
                from .frozen_codec import reconstruct
                reconstruct(project, runtime, local(args.checkpoint), local(args.source),
                            local(args.output, writable=True),
                            output_root=local(args.output_root, writable=True),
                            chunk_frames=args.chunk_frames, subtype=args.subtype)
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
    except (ImportError, OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
