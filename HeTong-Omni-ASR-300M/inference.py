#!/usr/bin/env python3
"""Transcribe an audio file using the HeTong checkpoint and Meta Omnilingual ASR.

Requires the upstream Omnilingual ASR package and a compatible fairseq2 version.
The checkpoint and tokenizer are downloaded from Hugging Face when not specified.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODEL_REPO = "MUC-HeTong/HeTong-Omni-ASR-300M"
MODEL_CARD = "hetong_omni_asr_300m"
TOKENIZER_CARD = "hetong_omni_tokenizer_v1"


def get_asset(explicit: Path | None, filename: str) -> Path:
    if explicit is not None:
        result = explicit.expanduser().resolve()
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise SystemExit("Please install huggingface_hub") from exc
        result = Path(hf_hub_download(repo_id=MODEL_REPO, filename=filename)).resolve()
    if not result.is_file():
        raise SystemExit(f"File does not exist: {result}")
    return result


def register_card(name: str, content: str) -> None:
    """Register a fairseq2 asset card without clobbering unrelated user cards."""
    card_dir = Path.home() / ".config" / "fairseq2" / "assets"
    card_dir.mkdir(parents=True, exist_ok=True)
    card_path = card_dir / f"{name}.yaml"
    if card_path.exists() and card_path.read_text(encoding="utf-8") != content:
        raise RuntimeError(
            f"Existing fairseq2 asset card differs: {card_path}. "
            "Inspect/remove the old HeTong card before retrying."
        )
    if not card_path.exists():
        card_path.write_text(content, encoding="utf-8")


def create_pipeline(omni_repo: Path, checkpoint: Path | None, tokenizer: Path | None,
                    device: str):
    omni_repo = omni_repo.expanduser().resolve()
    if not (omni_repo / "src" / "omnilingual_asr").is_dir():
        raise SystemExit(f"Expected a Meta omnilingual-asr source checkout: {omni_repo}")
    ckpt = get_asset(checkpoint, "model_consolidated.pt")
    tok = get_asset(tokenizer, "omniASR_tokenizer.model")
    register_card(TOKENIZER_CARD,
                  f"name: {TOKENIZER_CARD}\ntokenizer_family: char_tokenizer\n"
                  f"tokenizer: {tok.as_uri()}\n")
    register_card(MODEL_CARD,
                  f"name: {MODEL_CARD}\nmodel_family: wav2vec2_llama\n"
                  f"model_arch: 300m\ncheckpoint: {ckpt.as_uri()}\n"
                  f"tokenizer_ref: {TOKENIZER_CARD}\n")
    for path in (omni_repo / "src", omni_repo):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import torch
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA selected but unavailable")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    return ASRInferencePipeline(model_card=MODEL_CARD, device=device, dtype=dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omni-repo", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lang", default=None, help="e.g. bod_Tibt or uig_Arab")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    audio = args.audio.expanduser().resolve()
    if not audio.is_file():
        raise SystemExit(f"Audio file not found: {audio}")
    pipe = create_pipeline(args.omni_repo, args.checkpoint, args.tokenizer, args.device)
    outputs = pipe.transcribe([str(audio)], lang=[args.lang] if args.lang else None, batch_size=1)
    if len(outputs) != 1:
        raise RuntimeError(f"Expected one transcription, got {len(outputs)}")
    print(outputs[0])


if __name__ == "__main__":
    main()
