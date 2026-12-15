"""One CLI, three pipelines, JSON/CSV batch, manifest for every output."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

from . import models, synth
from .audio import SAMPLE_RATE, measure_lufs, normalize_loudness, read_wav, write_wav

KINDS = ("tts", "music", "sfx")


def generate(kind, text, seed=42, duration=None, model="procedural",
             target_lufs=-14.0):
    """Return (samples, manifest-entry-without-file-fields)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    if not text or not str(text).strip():
        raise ValueError(f"{kind} input text/prompt must not be empty")
    info = models.describe(model)
    started = time.perf_counter()
    if model == "procedural":
        if kind == "tts":
            samples = synth.synth_tts(str(text), seed=seed)
        elif kind == "music":
            samples = synth.synth_music(str(text), duration=duration or 20.0, seed=seed)
        else:
            samples = synth.synth_sfx(str(text), duration=duration, seed=seed)
        rate = SAMPLE_RATE
    else:
        samples, rate = models.run_optional_model(model, kind, str(text), seed, duration)
    samples, before, after = normalize_loudness(samples, target_lufs, rate)
    entry = {
        "kind": kind,
        "input": str(text),
        "model": model,
        "model_source": info["source"],
        "license": info["weights_license"],
        "seed": seed,
        "duration_seconds": round(len(samples) / rate, 3),
        "sample_rate": rate,
        "loudness_target_lufs": target_lufs,
        "loudness_before_lufs": None if before == float("-inf") else round(before, 2),
        "loudness_after_lufs": None if after == float("-inf") else round(after, 2),
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    return samples, entry


def run_job(job, outdir: Path, target_lufs=-14.0):
    kind = str(job.get("kind") or job.get("type") or "").strip().lower()
    text = job.get("input") or job.get("text") or job.get("prompt")
    if kind not in KINDS:
        raise ValueError(f"batch job has bad kind {kind!r}: {job!r}")
    if not text:
        raise ValueError(f"batch job is missing input/text/prompt: {job!r}")
    seed = int(job.get("seed") or 42)
    duration = float(job["duration"]) if job.get("duration") else None
    model = str(job.get("model") or "procedural")
    name = str(job.get("output") or f"{kind}-{seed}.wav")
    if Path(name).suffix.lower() != ".wav":
        name += ".wav"
    samples, entry = generate(kind, text, seed, duration, model, target_lufs)
    path = outdir / Path(name).name
    write_wav(path, samples, entry["sample_rate"])
    entry["file"] = path.name
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return entry


def load_batch(path: Path):
    if not path.exists():
        raise ValueError(f"batch file not found: {path}")
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"batch CSV has no data rows: {path}")
        return rows
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"batch file is not valid JSON: {path} ({exc})") from exc
    jobs = data.get("jobs") if isinstance(data, dict) else data
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("batch JSON must be a non-empty list or {\"jobs\": [...]}")
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="local-audio-suite",
        description="Offline TTS + background music + SFX. No API keys, no cloud.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for kind in KINDS:
        p = sub.add_parser(kind, help=f"generate {kind} audio")
        p.add_argument("--text" if kind == "tts" else "--prompt", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--model", default="procedural")
        p.add_argument("--lufs", type=float, default=-14.0)
        if kind != "tts":
            p.add_argument("--duration", type=float, default=None)
    p = sub.add_parser("batch", help="run a JSON/CSV batch file")
    p.add_argument("file")
    p.add_argument("--outdir", required=True)
    p.add_argument("--lufs", type=float, default=-14.0)
    p = sub.add_parser("measure", help="measure LUFS of a WAV file")
    p.add_argument("file")
    sub.add_parser("models", help="list models and their weight licenses")
    args = parser.parse_args(argv)

    try:
        if args.command == "models":
            print(json.dumps({"offered": models.REGISTRY,
                              "rejected_non_commercial": models.REJECTED}, indent=2))
            return 0
        if args.command == "measure":
            samples, rate = read_wav(args.file)
            print(json.dumps({"file": args.file, "sample_rate": rate,
                              "duration_seconds": round(len(samples) / rate, 3),
                              "lufs": round(measure_lufs(samples, rate), 2)}, indent=2))
            return 0
        if args.command == "batch":
            outdir = Path(args.outdir)
            outdir.mkdir(parents=True, exist_ok=True)
            entries = [run_job(job, outdir, args.lufs) for job in load_batch(Path(args.file))]
            manifest = outdir / "manifest.json"
            manifest.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"manifest": str(manifest), "jobs": len(entries)}, indent=2))
            return 0
        text = args.text if args.command == "tts" else args.prompt
        samples, entry = generate(
            args.command, text, seed=args.seed,
            duration=getattr(args, "duration", None),
            model=args.model, target_lufs=args.lufs,
        )
        write_wav(args.out, samples, entry["sample_rate"])
        entry["file"] = Path(args.out).name
        entry["sha256"] = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
        print(json.dumps(entry, indent=2))
        return 0
    except (ValueError, models.ModelUnavailable, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
