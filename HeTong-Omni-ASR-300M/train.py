#!/usr/bin/env python3
"""Minimal launcher for the *original* HeTong fine-tuning recipe.

Runs Meta Omnilingual-ASR's fairseq2 training entry point rather than
reimplementing the model. The paths and GPU count are supplied at runtime.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--omni-repo", type=Path, required=True,
                   help="Clone of facebookresearch/omnilingual-asr")
    p.add_argument("--dataset-dir", type=Path, required=True,
                   help="Prepared mixture-Parquet dataset directory (e.g. version=0)")
    p.add_argument("--dataset-summary", type=Path, required=True,
                   help="Existing language_distribution_0.tsv")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--nproc-per-node", type=int, default=2)
    p.add_argument("--dry-run", action="store_true",
                   help="Validate input paths and show command; do not launch training")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    omni = args.omni_repo.expanduser().resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    summary = args.dataset_summary.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if not (omni / "src" / "omnilingual_asr").is_dir() or not (omni / "workflows").is_dir():
        raise SystemExit(f"Not an Omnilingual-ASR source checkout: {omni}")
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset directory not found: {dataset_dir}")
    if not summary.is_file():
        raise SystemExit(f"Dataset summary not found: {summary}")
    if args.nproc_per_node < 1:
        raise SystemExit("--nproc-per-node must be >= 1")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output directory is not empty; refusing to overwrite: {output}")

    # Keep the original experiment hyperparameters while supplying only paths.
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("Install PyYAML: python -m pip install pyyaml") from exc
    config_file = Path(__file__).resolve().parent / "configs" / "train.yaml"
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if cfg["dataset"]["name"] != "tri_bo_tts50b":
        raise SystemExit("Unexpected dataset name in public training configuration")
    cfg["dataset"]["mixture_parquet_storage_config"]["dataset_summary_path"] = str(summary)
    runtime_config = output.parent / f".{output.name}.hetong-train-runtime.yaml"

    command = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nnodes=1", "--nproc-per-node", str(args.nproc_per_node),
        "--module", "workflows.recipes.wav2vec2.asr",
        str(output), "--config-file", str(runtime_config),
    ]
    print("Model asset: omniASR_LLM_300M (must be available in fairseq2 assets)")
    print("Tokenizer asset: omniASR_tokenizer_v1 (must be available in fairseq2 assets)")
    print("Training directory:", str(output))
    print("Command:", " ".join(command))
    if args.dry_run:
        print("Dry run: no files were written and no training started.")
        return

    # fairseq2 discovers custom asset cards from its per-user assets directory.
    asset_dir = Path.home() / ".config" / "fairseq2" / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    card_path = asset_dir / "tri_bo_tts50b.yaml"
    card = {
        "name": "tri_bo_tts50b",
        "dataset_family": "mixture_parquet_asr_dataset",
        "dataset_config": {"data": str(dataset_dir)},
        "tokenizer_ref": "omniASR_tokenizer_v1",
    }
    new_card = yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
    if card_path.exists() and card_path.read_text(encoding="utf-8") != new_card:
        raise SystemExit(
            f"Asset card already exists with different content: {card_path}. "
            "Move/back up the existing card and retry to avoid overwriting another experiment."
        )
    card_path.write_text(new_card, encoding="utf-8")
    runtime_config.parent.mkdir(parents=True, exist_ok=True)
    if runtime_config.exists():
        raise SystemExit(f"Runtime config already exists; refusing overwrite: {runtime_config}")
    runtime_config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    env = os.environ.copy()
    roots = [str(omni / "src"), str(omni)]
    if env.get("PYTHONPATH"):
        roots.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(roots)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    subprocess.run(command, cwd=omni, env=env, check=True)


if __name__ == "__main__":
    main()
