# HeTong-Omni-ASR-300M

HeTong-Omni-ASR-300M is an automatic speech recognition (ASR) checkpoint released as part of the [HeTong model family](https://github.com/MUC-HeTong/HeTong). The model uses a Wav2Vec2 speech encoder and a Llama-style decoder, following the [Meta Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) implementation.

**[Model weights and configurations (Hugging Face)](https://huggingface.co/MUC-HeTong/HeTong-Omni-ASR-300M)** · **[HeTong project (GitHub)](https://github.com/MUC-HeTong/HeTong)**

## Overview

| Item | Description |
| --- | --- |
| Task | Automatic speech recognition (ASR) |
| Architecture | Wav2Vec2–Llama (`wav2vec2_llama`) |
| Checkpoint | Fine-tuning step 33,000 |
| Training data identifier | `tri_bo_tts50b` |
| Input audio | 16 kHz in the model configuration |
| Model format | Consolidated PyTorch checkpoint (`model_consolidated.pt`) |

The `300M` suffix follows the upstream model naming convention; it is not a measurement of the complete encoder–decoder parameter count.

## Repository structure

```text
HeTong-Omni-ASR-300M/
├── train.py                 # Training launcher
├── inference.py             # Single-file transcription
├── evaluate.py              # Batch transcription and evaluation
├── score_asr.py             # WER/CER scoring
├── configs/
│   ├── train.yaml           # Training-recipe configuration
│   └── dataset.yaml         # Example dataset asset card
└── tests/                   # Scoring and manifest tests
```

The scripts use Meta's Omnilingual ASR training recipe and inference pipeline. The model checkpoint, tokenizer, and expanded training configuration are distributed separately on [Hugging Face](https://huggingface.co/MUC-HeTong/HeTong-Omni-ASR-300M).

## Installation

Install the [Meta Omnilingual ASR repository](https://github.com/facebookresearch/omnilingual-asr) and its compatible PyTorch/fairseq2 dependencies according to the upstream instructions:

```bash
git clone https://github.com/facebookresearch/omnilingual-asr.git
```

Install the additional utilities used by these scripts in the same Python environment:

```bash
python -m pip install pyyaml huggingface_hub soundfile
```

Use an upstream revision and dependency versions compatible with the released checkpoint. For evaluation of audio formats not supported by `soundfile`, install `ffprobe` (FFmpeg).

## Inference

Transcribe a local audio file with the checkpoint hosted on Hugging Face:

```bash
python inference.py \
  --omni-repo /path/to/omnilingual-asr \
  --audio /path/to/sample.wav \
  --lang bod_Tibt \
  --device cuda:0
```

By default, `inference.py` downloads `model_consolidated.pt` and `omniASR_tokenizer.model` from the [HeTong model repository](https://huggingface.co/MUC-HeTong/HeTong-Omni-ASR-300M). To use files already downloaded to the machine:

```bash
python inference.py \
  --omni-repo /path/to/omnilingual-asr \
  --checkpoint /path/to/model_consolidated.pt \
  --tokenizer /path/to/omniASR_tokenizer.model \
  --audio /path/to/sample.wav \
  --lang bod_Tibt
```

`--lang` supplies a language identifier to the upstream pipeline. Examples in the experiment code include `bod_Tibt` and `uig_Arab`; consult the upstream language inventory and validate the identifier for the checkpoint being used.

## Evaluation

The evaluator reads a UTF-8 JSONL manifest with audio paths and reference transcriptions. Each line contains one sample:

```json
{"audio": "audio/sample.wav", "text": "REFERENCE_TRANSCRIPTION", "split": "test"}
```

Run batch inference and calculate corpus-level WER and CER:

```bash
python evaluate.py \
  --omni-repo /path/to/omnilingual-asr \
  --manifest /path/to/test.jsonl \
  --split test \
  --lang bod_Tibt \
  --output-dir /path/to/results \
  --device cuda:0
```

Outputs include `predictions.jsonl`, `references.txt`, `hypotheses.txt`, and `metrics.json`. The default duration filter is **0.3–20 seconds**; the CLI supports `--min-seconds`, `--max-seconds`, and `--batch-size`.

If a manifest contains audio paths rooted in a different directory, `--audio-root` and `--old-audio-root` can remap those paths without changing the manifest.

WER and CER are calculated after Unicode NFC normalization, punctuation-to-space conversion, and whitespace normalization. WER uses whitespace-delimited tokens; CER uses Unicode characters after removing spaces. Metrics are aggregated over the full evaluation set.

You can also score text predictions independently:

```bash
python score_asr.py \
  --ref /path/to/references.txt \
  --hyp /path/to/hypotheses.txt \
  --json /path/to/metrics.json
```

Run the scoring and manifest unit tests without a GPU:

```bash
python -m unittest discover -s tests -v
```

## Training

`train.py` launches the upstream `workflows.recipes.wav2vec2.asr` recipe using `configs/train.yaml`. The published experiment is configured for 33,000 steps. Prepare a dataset in the upstream mixture-Parquet format, including the language distribution summary file, before running training:

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py \
  --omni-repo /path/to/omnilingual-asr \
  --dataset-dir /path/to/dataset/version=0 \
  --dataset-summary /path/to/dataset/language_distribution_0.tsv \
  --output-dir /path/to/training-output \
  --nproc-per-node 2
```

To inspect the assembled training command without launching a run, append `--dry-run`.

The training data is not distributed in this repository. The dataset asset names and the tokenizer must be registered in the fairseq2 environment as required by the upstream recipe. `configs/dataset.yaml` documents the expected dataset asset-card structure.

## Notes

- The published model is a PyTorch checkpoint used with the Omnilingual ASR pipeline, rather than a Transformers `AutoModel` export.
- The precise upstream dependency revision and original training environment lockfile are not included. End-to-end execution should be checked against the model checkpoint on the target environment.
- Evaluation results and the associated evaluation sets are not included in this code release.

## Attribution

This implementation is based on [Meta Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr). The base model and tokenizer are available at [facebook/omniASR-LLM-300M](https://huggingface.co/facebook/omniASR-LLM-300M). Use and redistribution of the upstream code, model weights, and additional data remain subject to their respective license terms.
