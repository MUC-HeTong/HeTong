#!/usr/bin/env python3
"""Evaluate the published HeTong LLM-ASR checkpoint on an authorized JSONL manifest.

This reuses Meta's official ASRInferencePipeline and the experiment's
identical LLM/CTC WER/CER normalization, as implemented in score_asr.py.
Supports explicit old->new audio-root remapping after server migration.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from inference import create_pipeline
from score_asr import calculate

SPLIT_RE = re.compile(r"(?:^|_)asr_(train|validation|dev|test)(?:_|\.|$)", re.I)


def one_line(value: Any) -> str:
    """Flatten newlines without applying WER/CER normalization to displayed text."""
    return " ".join(str(value or "").replace("\ufeff", "").replace("\ufffd", "").split())


def reference_of(record: dict) -> str:
    for key in ("output", "text", "transcript", "transcription", "reference", "ref"):
        if key not in record:
            continue
        value = str(record[key] or "").replace("\ufeff", "")
        if "<asr_text>" in value:
            value = value.split("<asr_text>", 1)[1]
        if value.strip():
            return one_line(value)
    raise ValueError("No reference transcription in JSONL record")


def raw_audio_of(record: dict) -> str:
    for key in ("audio", "audio_path", "audio_filepath", "path"):
        if isinstance(record.get(key), str) and record[key].strip():
            return record[key]
    raise ValueError("No valid audio file path in JSONL record")


def split_of(record: dict, audio_raw: str) -> str | None:
    # Historical experiment infers split from file name first.
    match = SPLIT_RE.search(Path(audio_raw).name)
    value = match.group(1).lower() if match else str(record.get("split") or "").strip().lower()
    return {"validation": "dev", "val": "dev"}.get(value, value or None)


def resolve_audio(audio_raw: str, manifest_dir: Path,
                  audio_root: Path | None, old_audio_root: Path | None) -> Path:
    """Resolve relocated audio without hard-coding any research-server path.

    If a manifest contains old absolute paths, specify BOTH --old-audio-root
    and --audio-root so the relative path is preserved during migration.
    """
    raw = Path(audio_raw).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        if old_audio_root and audio_root:
            try:
                candidates.append(audio_root / raw.relative_to(old_audio_root))
            except ValueError:
                pass
        candidates.append(raw)
    else:
        if audio_root:
            candidates.append(audio_root / raw)
        candidates.extend([manifest_dir / raw, manifest_dir / "audio" / raw.name])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Audio file not found: {audio_raw!r}. "
        "For relocated absolute paths, pass --old-audio-root and --audio-root."
    )


def duration_seconds(audio: Path) -> float:
    """Read audio duration using soundfile and ffprobe fallback (as in source eval)."""
    try:
        import soundfile as sf
        info = sf.info(str(audio))
        if info.frames > 0 and info.samplerate > 0:
            return info.frames / info.samplerate
    except (ImportError, RuntimeError, ValueError, OSError):
        pass
    process = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(audio)],
        text=True, capture_output=True, timeout=60, check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(f"Cannot determine duration of {audio}: {process.stderr.strip()}")
    return float(process.stdout.strip())


def read_manifest(path: Path, split: str | None, min_s: float, max_s: float,
                  max_n: int, audio_root: Path | None, old_audio_root: Path | None):
    rows: list[dict] = []
    skipped = {"other_split": 0, "below_min": 0, "above_max": 0}
    with path.open("r", encoding="utf-8-sig") as stream:
        for source_line, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {source_line} is not a JSON object")
            raw = raw_audio_of(record)
            if split is not None and split_of(record, raw) != split:
                skipped["other_split"] += 1
                continue
            audio = resolve_audio(raw, path.parent, audio_root, old_audio_root)
            duration = duration_seconds(audio) if min_s > 0 or max_s > 0 else None
            if duration is not None and min_s > 0 and duration < min_s - 1e-9:
                skipped["below_min"] += 1
                continue
            if duration is not None and max_s > 0 and duration > max_s + 1e-9:
                skipped["above_max"] += 1
                continue
            rows.append({
                "audio": audio, "original_audio": raw,
                "reference": reference_of(record), "duration": duration,
                "lang": str(record.get("lang") or "").strip() or None,
                "source_line": source_line,
            })
            if max_n and len(rows) >= max_n:
                break
    if not rows:
        raise ValueError("No samples remain after applying split/duration filters")
    return rows, skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--omni-repo", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", choices=("train", "dev", "test"), default="test")
    p.add_argument("--lang", default=None,
                   help="LLM language ID, e.g. bod_Tibt. Overrides per-row lang.")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min-seconds", type=float, default=0.3)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--audio-root", type=Path,
                   help="New audio root for relative paths or relocation")
    p.add_argument("--old-audio-root", type=Path,
                   help="Old absolute audio root in migrated manifests")
    args = p.parse_args()
    if args.batch_size < 1 or args.max_samples < 0:
        p.error("--batch-size must be >=1; --max-samples must be >=0")
    if args.min_seconds < 0 or args.max_seconds < 0:
        p.error("duration filter values must be nonnegative (0 disables that bound)")
    if args.max_seconds > 0 and args.min_seconds > args.max_seconds:
        p.error("--min-seconds must not exceed --max-seconds")
    if args.old_audio_root and not args.audio_root:
        p.error("--old-audio-root also requires --audio-root")
    manifest = args.manifest.expanduser().resolve()
    if not manifest.is_file():
        p.error(f"Manifest not found: {manifest}")
    audio_root = args.audio_root.expanduser().resolve() if args.audio_root else None
    old_audio_root = args.old_audio_root.expanduser() if args.old_audio_root else None
    rows, skipped = read_manifest(manifest, args.split, args.min_seconds,
                                  args.max_seconds, args.max_samples,
                                  audio_root, old_audio_root)
    # For LLM-ASR language IDs are significant. Never silently mix missing
    # and supplied language IDs within a batch.
    langs = [args.lang or r["lang"] for r in rows]
    if any(lang is None for lang in langs) and any(lang is not None for lang in langs):
        p.error("Some rows lack lang: supply --lang or make all rows have 'lang'")
    output = args.output_dir.expanduser().resolve()
    for fname in ("references.txt", "hypotheses.txt", "metrics.json", "predictions.jsonl"):
        if (output / fname).exists():
            p.error(f"Output already exists: {output / fname}; choose a fresh --output-dir")
    pipe = create_pipeline(args.omni_repo, args.checkpoint, args.tokenizer, args.device)
    refs: list[str] = []
    hyps: list[str] = []
    predictions: list[dict] = []
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start:start + args.batch_size]
        files = [str(row["audio"]) for row in chunk]
        language_ids = langs[start:start + len(chunk)] if all(langs) else None
        result = pipe.transcribe(files, lang=language_ids, batch_size=len(chunk))
        if len(result) != len(chunk):
            raise RuntimeError(f"Expected {len(chunk)} predictions, got {len(result)}")
        for row, predicted, language_id in zip(chunk, result, langs[start:start + len(chunk)]):
            ref, hyp = one_line(row["reference"]), one_line(predicted)
            refs.append(ref)
            hyps.append(hyp)
            predictions.append({
                "source_line": row["source_line"],
                "audio": row["original_audio"],
                "duration_seconds": row["duration"],
                "lang": language_id, "reference": ref, "hypothesis": hyp,
            })
        print(f"Evaluated {start + len(chunk)}/{len(rows)}", flush=True)
    metrics = calculate(refs, hyps)
    metrics.update({
        "split": args.split, "duration_filter_seconds": [args.min_seconds, args.max_seconds],
        "skipped": skipped, "language_id": args.lang if args.lang else "manifest_or_none",
    })
    output.mkdir(parents=True, exist_ok=True)
    (output / "references.txt").write_text("\n".join(refs) + "\n", encoding="utf-8")
    (output / "hypotheses.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    (output / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in predictions), encoding="utf-8")
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
