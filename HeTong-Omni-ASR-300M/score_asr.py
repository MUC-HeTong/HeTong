#!/usr/bin/env python3
"""Unified ASR WER/CER scoring, shared by LLM and CTC evaluations.

Reimplements the **same scoring convention** as the source experiment's
score_generic_asr.py and the migrated CTC experiment's score_bravo.py /
score_umber.py. This file is standalone, requires no GPU/fairseq2, and does
not include any upstream framework implementation.
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from typing import Sequence


def normalize(text: object) -> str:
    value = str(text or "")
    if "<asr_text>" in value:
        value = value.split("<asr_text>", 1)[1]
    value = unicodedata.normalize("NFC", value).replace("\ufffd", "")
    return " ".join("".join(
        " " if ch.isspace() or unicodedata.category(ch).startswith("P") else ch
        for ch in value
    ).split())


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Levenshtein distance in O(min(len(ref), len(hyp))) memory."""
    if len(hyp) > len(ref):
        return edit_distance(hyp, ref)
    previous = list(range(len(hyp) + 1))
    for i, token in enumerate(ref, 1):
        current = [i]
        for j, guess in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (token != guess)))
        previous = current
    return previous[-1]


def calculate(references: Sequence[str], hypotheses: Sequence[str]) -> dict:
    """Compute corpus-level (micro-averaged) WER and CER, not average of utterance scores."""
    if len(references) != len(hypotheses) or not references:
        raise ValueError("Reference and hypothesis files must have equal nonzero line counts")
    word_errors = word_total = char_errors = char_total = exact = blank = 0
    for original_ref, original_hyp in zip(references, hypotheses):
        ref, hyp = normalize(original_ref), normalize(original_hyp)
        exact += int(ref == hyp)
        blank += int(not hyp)
        r_words, h_words = ref.split(), hyp.split()
        r_chars, h_chars = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
        word_errors += edit_distance(r_words, h_words)
        char_errors += edit_distance(r_chars, h_chars)
        word_total += len(r_words)
        char_total += len(r_chars)
    wer = word_errors / max(word_total, 1)
    cer = char_errors / max(char_total, 1)
    return {
        "num_samples": len(references),
        "blank_hypotheses": blank,
        "sentence_accuracy": exact / len(references),
        "sentence_accuracy_percent": 100 * exact / len(references),
        "wer": wer, "wer_percent": 100 * wer,
        "cer": cer, "cer_percent": 100 * cer,
        "word_errors": word_errors,
        "reference_word_tokens": word_total,
        "char_errors": char_errors,
        "reference_char_tokens": char_total,
        "normalization": {
            "unicode": "NFC",
            "remove_replacement_character": True,
            "strip_asr_text_prefix": True,
            "all_unicode_punctuation_to_space": True,
            "collapse_whitespace": True,
            "wer_tokenization": "whitespace_after_normalization",
            "cer_tokenization": "unicode_characters_after_removing_spaces",
        },
    }


def self_test() -> None:
    assert normalize("languageNone<asr_text>བོད་ ཡིག།") == "བོད ཡིག"
    assert normalize("ཀ༌ཁ༎") == "ཀ ཁ"
    assert edit_distance(["ཀ", "ཁ"], ["ཀ", "ག"]) == 1
    assert edit_distance(list("བོད"), list("བོད")) == 0
    assert calculate(["hello world"], ["hello world"])["wer"] == 0.0
    print("score_asr self-test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, help="UTF-8 text: one reference per line")
    parser.add_argument("--hyp", type=Path, help="UTF-8 text: one hypothesis per line")
    parser.add_argument("--json", type=Path, help="Write metrics JSON (optional)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.ref is None or args.hyp is None:
        parser.error("--ref and --hyp must be provided together")
    refs = args.ref.read_text(encoding="utf-8-sig").splitlines()
    hyps = args.hyp.read_text(encoding="utf-8-sig").splitlines()
    result = calculate(refs, hyps)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
