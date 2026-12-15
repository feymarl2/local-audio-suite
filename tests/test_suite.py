"""Offline test suite: stdlib unittest, no network, no model downloads.

Run:  python3 -m unittest discover -s tests -v
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from local_audio_suite import models, synth  # noqa: E402
from local_audio_suite.audio import (  # noqa: E402
    SAMPLE_RATE, measure_lufs, normalize_loudness, read_wav, write_wav,
)
from local_audio_suite.cli import generate, load_batch, main, run_job  # noqa: E402


class TestLoudness(unittest.TestCase):
    def test_sine_reference(self):
        # 1 kHz sine at amplitude 0.1 measures about -23.3 LUFS
        # (ffmpeg loudnorm: -23.05 on the same signal).
        s = [0.1 * math.sin(2 * math.pi * 1000 * i / SAMPLE_RATE)
             for i in range(SAMPLE_RATE * 3)]
        self.assertAlmostEqual(measure_lufs(s), -23.3, delta=1.0)

    def test_normalize_to_target_within_tolerance(self):
        s = [0.02 * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE)
             for i in range(SAMPLE_RATE * 2)]
        out, before, after = normalize_loudness(s, -14.0)
        self.assertLess(before, -20)
        self.assertAlmostEqual(after, -14.0, delta=0.5)
        self.assertLessEqual(max(abs(x) for x in out), 0.892)

    def test_configurable_target(self):
        s = synth.synth_sfx("notification chime", seed=1)
        _, _, after = normalize_loudness(s, -20.0)
        self.assertAlmostEqual(after, -20.0, delta=0.5)

    def test_silence_is_minus_inf(self):
        self.assertEqual(measure_lufs([0.0] * SAMPLE_RATE), float("-inf"))


class TestPipelines(unittest.TestCase):
    def test_tts_deterministic_and_nonempty(self):
        a = synth.synth_tts("Hello world.", seed=42)
        b = synth.synth_tts("Hello world.", seed=42)
        self.assertEqual(a, b)
        self.assertGreater(len(a) / SAMPLE_RATE, 0.5)
        self.assertGreater(max(abs(x) for x in a), 0.05)

    def test_music_loopable_length_and_click_free(self):
        s = synth.synth_music("calm background music", duration=6, seed=7)
        self.assertAlmostEqual(len(s) / SAMPLE_RATE, 6.0, delta=1.0)
        # Loop point: last-to-first step should not be a click.
        self.assertLess(abs(s[0] - s[-1]), 0.25)

    def test_sfx_keywords(self):
        for prompt in ("whoosh transition", "notification chime", "pop click",
                       "rain ambience", "laser zap", "success jingle",
                       "error buzz", "something unlisted"):
            s = synth.synth_sfx(prompt, seed=3)
            self.assertGreater(len(s), SAMPLE_RATE // 5, prompt)
            self.assertGreater(max(abs(x) for x in s), 0.05, prompt)

    def test_generate_manifest_fields(self):
        samples, entry = generate("sfx", "notification chime", seed=5)
        for field in ("kind", "input", "model", "model_source", "license",
                      "seed", "duration_seconds", "loudness_before_lufs",
                      "loudness_after_lufs"):
            self.assertIn(field, entry)
        self.assertAlmostEqual(entry["loudness_after_lufs"], -14.0, delta=0.5)


class TestBatchAndErrors(unittest.TestCase):
    def test_json_and_csv_batch(self):
        root = Path(__file__).resolve().parent.parent
        for name in ("examples/batch.json", "examples/batch.csv"):
            jobs = load_batch(root / name)
            self.assertGreaterEqual(len(jobs), 3)
            with tempfile.TemporaryDirectory() as tmp:
                entry = run_job(jobs[0], Path(tmp))
                self.assertTrue((Path(tmp) / entry["file"]).exists())
                self.assertEqual(len(entry["sha256"]), 64)

    def test_bad_input_errors_are_clear(self):
        with self.assertRaises(ValueError):
            generate("tts", "   ")
        with self.assertRaises(ValueError):
            generate("video", "hello")
        with self.assertRaises(ValueError):
            synth.synth_music("calm", duration=9999)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json")
            with self.assertRaises(ValueError):
                load_batch(bad)
            with self.assertRaises(ValueError):
                load_batch(Path(tmp) / "missing.json")

    def test_missing_model_error_is_clear_and_downloads_nothing(self):
        import importlib.util
        if importlib.util.find_spec('kokoro') is not None:
            self.skipTest('kokoro installed; missing-model path not applicable')
        with self.assertRaises(models.ModelUnavailable) as ctx:
            generate("tts", "hello", model="kokoro")
        self.assertIn("pip install kokoro", str(ctx.exception))
        with self.assertRaises(models.ModelUnavailable):
            generate("music", "calm", model="musicgen")  # non-commercial: never offered

    def test_wav_roundtrip(self):
        s = synth.synth_sfx("pop", seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.wav"
            write_wav(path, s)
            back, rate = read_wav(path)
            self.assertEqual(rate, SAMPLE_RATE)
            self.assertEqual(len(back), len(s))

    def test_cli_batch_end_to_end(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            code = main(["batch", str(root / "examples" / "batch.csv"),
                         "--outdir", tmp])
            self.assertEqual(code, 0)
            manifest = json.loads((Path(tmp) / "manifest.json").read_text())
            self.assertEqual(len(manifest), 3)
            for entry in manifest:
                self.assertAlmostEqual(entry["loudness_after_lufs"], -14.0, delta=0.5)

    def test_cli_bad_model_exit_code(self):
        self.assertEqual(
            main(["tts", "--text", "hi", "--out", "/tmp/x.wav",
                  "--model", "nope"]), 2)


if __name__ == "__main__":
    unittest.main()
