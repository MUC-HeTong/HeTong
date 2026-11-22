"""Manifest and migrated server path handling regression tests (no real model)."""
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import read_manifest, resolve_audio, split_of


class ManifestTests(unittest.TestCase):
    def test_filename_first_split(self):
        self.assertEqual(split_of({"split": "train"}, "foo_asr_test_0001.wav"), "test")
        self.assertEqual(split_of({"split": "validation"}, "x.wav"), "dev")

    def test_server_migration(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            new = root / "new" / "a"
            new.mkdir(parents=True)
            audio = new / "sample.wav"
            audio.write_bytes(b"test")
            old_root = Path("/old/server/audio")
            got = resolve_audio("/old/server/audio/a/sample.wav", root, root / "new", old_root)
            self.assertEqual(got, audio.resolve())

    def test_read_manifest_with_real_wav_and_duration_filter(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wav = root / "clip_asr_test_001.wav"
            with wave.open(str(wav), "wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000)
                f.writeframes(b"\x00\x00" * 16000)
            manifest = root / "label.jsonl"
            manifest.write_text(json.dumps({"audio":wav.name, "output":"<asr_text>བོད་ ཡིག།", "split":"train", "lang":"bod_Tibt"},ensure_ascii=False)+"\n",encoding="utf-8")
            rows, skipped = read_manifest(manifest, "test", 0.3, 20, 0, None, None)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["reference"], "བོད་ ཡིག།")
            self.assertEqual(rows[0]["lang"], "bod_Tibt")
            self.assertEqual(skipped["below_min"], 0)


if __name__ == "__main__": unittest.main()
