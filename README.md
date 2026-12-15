# Local Audio Suite

Offline-first audio pipeline for small video production: text-to-speech
voiceover, loopable background music from a text prompt, and short sound
effects — all local, no paid APIs, no cloud generation, no API keys,
cookies, session tokens or passwords anywhere. Python 3.11+, **zero
third-party dependencies** (standard library only), so it runs on an
ordinary CPU and the full test suite passes offline with no downloads.

Repo: https://github.com/feymarl2/local-audio-suite

## Quick start

```bash
python3 -m local_audio_suite tts   --text "Welcome to the local audio suite." --out voice.wav
python3 -m local_audio_suite music --prompt "calm corporate background music, key of c, 96 bpm" --duration 20 --out loop.wav
python3 -m local_audio_suite sfx   --prompt "soft whoosh transition" --out whoosh.wav
python3 -m local_audio_suite batch examples/batch.json --outdir out/   # JSON or CSV
python3 -m local_audio_suite measure out/loop.wav                      # LUFS check
python3 -m local_audio_suite models                                    # licenses
python3 -m unittest discover -s tests -v                               # offline tests
```

Every generation prints (and batch mode writes to `manifest.json`) a
manifest entry: `kind`, `input`, `model`, `model_source`, `license`,
`seed`, `duration_seconds`, `sample_rate`, loudness target and
before/after LUFS, runtime, file name and SHA-256. Same input + same
seed = byte-identical WAV (24 kHz, 16-bit mono).

Batch files are a JSON list / `{"jobs": [...]}` or a CSV with columns
`kind,input,output,seed,duration` (see `examples/`). Kinds: `tts`,
`music`, `sfx`.

## The three pipelines

1. **TTS** (`tts`): text → speech WAV. The built-in path is a formant
   synthesizer (glottal sawtooth through F1/F2 resonators) — robotic,
   honest about it, and weight-free. For production voice, select the
   optional Kokoro adapter (below).
2. **Music** (`music`): prompt → loopable WAV. Mood keywords
   (calm/ambient/happy/upbeat/energetic/dark/sad/corporate/lofi/
   cinematic), `key of X` and `NN bpm` are parsed from the prompt; a
   four-chord progression is rendered as pad + bass + arpeggio (+ soft
   kick/hat when upbeat). The tail is folded over the head so the loop
   point is click-free, and the length is an exact number of bars.
3. **SFX** (`sfx`): prompt → short WAV, synthesized from first
   principles: whoosh/swoosh, chime/bell/notification, pop/click,
   rain/storm/thunder, laser/zap, success jingle, error buzz, plus a
   neutral rising sweep for anything unlisted.

## Model selection and license reasoning (the core of this project)

**Rule: only models whose _weights_ are licensed for commercial use
(Apache-2.0 / MIT) are offered.** A permissive code license is not
enough — several popular audio models ship MIT/Apache code with
non-commercial weights, which is exactly the trap this project avoids.

| Model | Role | Source (official) | Weights license | Commercial use |
|---|---|---|---|---|
| Procedural synth (this repo) | TTS/music/SFX fallback + CI/mock path | this repository, original code | MIT, no third-party weights | Yes |
| Kokoro-82M | TTS (optional adapter) | huggingface.co/hexgrad/Kokoro-82M | Apache-2.0 | Yes |
| ACE-Step v1 3.5B | Music (optional, not bundled) | huggingface.co/ACE-Step/ACE-Step-v1-3.5B | Apache-2.0 | Yes |

Deliberately **rejected** (listed in `local_audio_suite/models.py` so the
reasoning is auditable, and the CLI refuses them by name):

- **MusicGen / AudioGen (Meta)** — weights CC-BY-NC 4.0 despite MIT code.
- **F5-TTS** — weights CC-BY-NC 4.0 despite MIT code.
- **XTTS-v2 (Coqui)** — Coqui Public Model License: non-commercial.
- **Stable Audio Open** — Stability Community License, not Apache/MIT;
  commercial terms carry revenue conditions.
- **AudioLDM2** — weights released for research/non-commercial use.

Sound effects need no model at all: a whoosh or chime synthesized from
noise and partials carries no third-party license, which is cleaner than
any SFX model whose weights are non-commercial.

Optional adapters are lazy and never download anything silently:
`--model kokoro` fails with a clear "install it yourself" message if the
package is absent. The procedural path is the small/mock model path that
lets tests and CI run fully offline without large weights.

## Voice cloning policy

**There is no voice-cloning feature.** The procedural voice is a generic
synthesizer and Kokoro uses its fixed, licensed voice bank. If cloning
is ever added, it must be restricted to your own voice or voices with
documented consent — cloning a third party without consent must never
be a feature of this tool.

## Loudness: -14 LUFS

Every output is normalized to **-14 LUFS by default** (`--lufs` to
change), with before/after measurement in the manifest. The meter
follows ITU-R BS.1770 in shape: K-weighting (high shelf + high-pass),
400 ms blocks, 75% overlap, absolute and relative gating. A soft-knee
limiter holds peaks at or below -1 dBFS when gain alone would clip.

Honest calibration: this is an approximation of a certified meter, not
one. On the bundled samples it agrees with ffmpeg's `loudnorm`
measurement to within 0.32 LU (table below), and a 1 kHz sine at
amplitude 0.1 measures -23.28 LUFS here vs -23.05 in ffmpeg.

## Measured numbers (test machine)

Machine: AMD EPYC 9D25 (4 vCPU visible), Python 3.12.3, CPU only, no GPU.
Procedural path, from `samples/manifest.json`:

| Output | Audio | Runtime | Runtime per minute of audio | LUFS before → after | ffmpeg loudnorm |
|---|---|---|---|---|---|
| `tts-welcome.wav` | 5.92 s | ~0.2–1.0 s | ~2–11 s/min | -8.08 → -14.0 | -14.11 |
| `music-calm-loop.wav` | 20.0 s | ~4–5.4 s | ~12–16 s/min | -10.13 → -14.0 | -13.96 |
| `sfx-whoosh.wav` | 0.9 s | ~0.1 s | ~7 s/min | -3.03 → -14.0 | -13.98 |
| `sfx-chime.wav` | 1.8 s | ~0.2 s | ~6 s/min | -10.16 → -14.0 | -13.68 |
| `sfx-success.wav` | 1.16 s | ~0.1 s | ~5 s/min | -9.90 → -14.0 | -13.86 |

Runtime varies with shared-CPU load; ranges are from repeated runs on
this machine. Hardware requirements: procedural path = any CPU, tens of
MB RAM, 0 GB VRAM. Optional Kokoro-82M = CPU-friendly, <1 GB VRAM.
Optional ACE-Step 3.5B = CPU offload or a ≤4 GB VRAM GPU with
quantization. Nothing here needs more than 4 GB VRAM.

## Sample outputs

`samples/` contains the outputs of exactly this command:

```bash
python3 -m local_audio_suite batch examples/batch.json --outdir samples
```

That produces a short TTS line (`tts-welcome.wav`), a 20 s music loop
(`music-calm-loop.wav`), three SFX (`sfx-whoosh.wav`, `sfx-chime.wav`,
`sfx-success.wav`) and `samples/manifest.json` with input, model, seed,
duration, license and loudness for each.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

14 tests, fully offline, standard library only: batch parsing (JSON +
CSV), manifest fields, loudness target within tolerance on synthetic
audio (including a sine reference and a configurable target),
missing-model and bad-input errors are clear, determinism, loop
click-freeness, WAV round-trip, and the mock/procedural path end to end.

## Dependencies

None. Every dependency would need justification, so there are none to
justify: WAV I/O, synthesis, loudness and CLI are all standard library.
Optional model adapters (Kokoro) are user-installed and never required.

## License

MIT (see `LICENSE`). No code, audio or model weights are included that
we do not have the right to license: the samples are generated by this
repo's own MIT code, and no third-party weights are bundled.
