"""Deterministic procedural synthesis: the offline/mock path.

These generators are original code released under MIT with this project.
They need no model weights, no network and no GPU, which is what makes
the test suite and the bundled samples reproducible in CI.  They are a
fallback and a test path, not a quality claim: for production voice and
music, use the optional commercial-licensed model adapters in models.py
(Kokoro-82M for TTS, ACE-Step for music).  Sound effects are procedural
by design -- a whoosh, chime or rain bed synthesized from first
principles carries no third-party license at all.

Everything is seeded: same input + same seed = byte-identical WAV.
"""
from __future__ import annotations

import math
import random
import re

from .audio import SAMPLE_RATE

SR = SAMPLE_RATE


def _envelope(n, attack=0.01, release=0.05):
    a, r = max(1, int(attack * SR)), max(1, int(release * SR))
    return [
        min(1.0, i / a) * min(1.0, (n - i) / r) if n > a + r else math.sin(math.pi * i / max(1, n - 1))
        for i in range(n)
    ]


def _soft_clip(samples, drive=1.4):
    return [math.tanh(drive * s) / math.tanh(drive) for s in samples]


# ---------------------------------------------------------------- TTS ---
# Grapheme -> (kind, F1, F2) formant targets for vowels; consonants are
# voiced/unvoiced noise or short closures.  This is a classic formant
# synthesizer in miniature: a sawtooth glottal source through two resonant
# formant filters, which is why it sounds robotic -- and why it is honest
# to label it a mock path rather than a voice.
_VOWELS = {
    "a": (730, 1090), "e": (530, 1840), "i": (270, 2290),
    "o": (570, 840), "u": (300, 870), "y": (270, 2290),
}
_FRICATIVES = set("sfvh")
_PLOSIVES = set("ptkbdg")
_NASALS = {"m": (250, 1000), "n": (250, 1400)}


def _resonator(samples, freq, bandwidth=120.0):
    r = math.exp(-math.pi * bandwidth / SR)
    theta = 2 * math.pi * freq / SR
    b0 = 1 - r
    a1, a2 = -2 * r * math.cos(theta), r * r
    out, y1, y2 = [], 0.0, 0.0
    for x in samples:
        y = b0 * x - a1 * y1 - a2 * y2
        out.append(y)
        y2, y1 = y1, y
    return out


def synth_tts(text: str, seed: int = 42, base_pitch: float = 118.0) -> list[float]:
    rng = random.Random(seed)
    words = re.findall(r"[A-Za-z']+|[.,!?;:]", text.lower())
    if not words:
        raise ValueError("TTS input contains no speakable words")
    out: list[float] = []
    total_chars = sum(len(w) for w in words)
    spoken = 0
    for word in words:
        if word in ".,!?;:":
            out.extend([0.0] * int((0.28 if word in ".!?" else 0.16) * SR))
            continue
        for ch in word:
            spoken += 1
            # Pitch declination across the utterance + small seeded jitter.
            pitch = base_pitch * (1.08 - 0.16 * spoken / max(1, total_chars))
            pitch *= 1 + rng.uniform(-0.015, 0.015)
            if ch in _VOWELS:
                dur = 0.115
                n = int(dur * SR)
                f1, f2 = _VOWELS[ch]
                source = []
                phase = 0.0
                for i in range(n):
                    phase += pitch / SR
                    saw = 2 * (phase - math.floor(phase + 0.5))
                    source.append(saw * (0.75 + 0.25 * math.sin(2 * math.pi * 5 * i / SR)))
                voiced = _resonator(_resonator(source, f1), f2, 160)
                env = _envelope(n, 0.02, 0.03)
                out.extend(2.6 * v * e for v, e in zip(voiced, env))
            elif ch in _NASALS:
                n = int(0.09 * SR)
                f1, f2 = _NASALS[ch]
                source, phase = [], 0.0
                for _ in range(n):
                    phase += pitch / SR
                    source.append(2 * (phase - math.floor(phase + 0.5)))
                voiced = _resonator(_resonator(source, f1, 90), f2, 200)
                env = _envelope(n, 0.02, 0.03)
                out.extend(1.8 * v * e for v, e in zip(voiced, env))
            elif ch in _FRICATIVES:
                n = int(0.085 * SR)
                noise = [rng.uniform(-1, 1) for _ in range(n)]
                hp = [noise[i] - 0.92 * noise[i - 1] if i else noise[i] for i in range(n)]
                env = _envelope(n, 0.015, 0.02)
                out.extend(0.32 * v * e for v, e in zip(hp, env))
            elif ch in _PLOSIVES:
                n = int(0.07 * SR)
                burst = [rng.uniform(-1, 1) * math.exp(-i / (0.012 * SR)) for i in range(n)]
                out.extend([0.0] * int(0.025 * SR))
                out.extend(0.4 * v for v in burst)
            elif ch in "lrw":
                n = int(0.08 * SR)
                source, phase = [], 0.0
                for _ in range(n):
                    phase += pitch / SR
                    source.append(2 * (phase - math.floor(phase + 0.5)))
                voiced = _resonator(_resonator(source, 400), 1200, 180)
                env = _envelope(n, 0.02, 0.03)
                out.extend(2.0 * v * e for v, e in zip(voiced, env))
            else:  # c, j, q, x, z and anything else: short voiced murmur
                n = int(0.055 * SR)
                env = _envelope(n, 0.015, 0.02)
                out.extend(
                    0.22 * math.sin(2 * math.pi * pitch * i / SR) * env[i]
                    for i in range(n)
                )
        out.extend([0.0] * int(0.07 * SR))  # inter-word gap
    return _soft_clip(out, 1.2)


# -------------------------------------------------------------- Music ---
_NOTE = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_MOODS = {
    # keyword -> (tempo bpm, progression in semitone offsets, minor?)
    "calm": (72, [0, 9, 5, 7], False), "ambient": (64, [0, 9, 5, 7], False),
    "happy": (116, [0, 7, 9, 5], False), "upbeat": (124, [0, 7, 9, 5], False),
    "energetic": (132, [0, 7, 9, 5], False), "dark": (84, [0, 8, 3, 10], True),
    "sad": (68, [0, 8, 3, 10], True), "corporate": (104, [0, 5, 9, 7], False),
    "lofi": (80, [0, 9, 2, 7], False), "cinematic": (76, [0, 8, 5, 10], True),
}


def _freq(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def synth_music(prompt: str, duration: float = 20.0, seed: int = 42) -> list[float]:
    if duration < 2 or duration > 300:
        raise ValueError("music duration must be between 2 and 300 seconds")
    rng = random.Random(seed)
    text = prompt.lower()
    tempo, progression, minor = 96, [0, 7, 9, 5], False
    for keyword, spec in _MOODS.items():
        if keyword in text:
            tempo, progression, minor = spec
            break
    m = re.search(r"(\d{2,3})\s*bpm", text)
    if m:
        tempo = max(40, min(200, int(m.group(1))))
    root_midi = 57  # A3
    m = re.search(r"\bkey of ([a-g])(#|b)?\b", text)
    if m:
        root_midi = 57 + ((_NOTE[m.group(1)] - 9) % 12)
        root_midi += 1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0
    beat = 60.0 / tempo
    bar = 4 * beat
    bars = max(1, round(duration / bar))
    total = int(bars * bar * SR)
    fade = int(0.4 * SR)
    out = [0.0] * (total + fade)  # extra tail folded over the head = seamless loop
    third = 3 if minor else 4

    def add(start, samples, gain=1.0):
        for i, s in enumerate(samples):
            if 0 <= start + i < len(out):
                out[start + i] += gain * s

    def tone(midi, seconds, kind="pad"):
        n = int(seconds * SR)
        f = _freq(midi)
        if kind == "pad":
            env = _envelope(n, min(0.6, seconds / 3), min(0.6, seconds / 3))
            return [
                env[i] * (
                    math.sin(2 * math.pi * f * i / SR)
                    + 0.5 * math.sin(2 * math.pi * f * 1.003 * i / SR)
                    + 0.25 * math.sin(2 * math.pi * f * 2 * i / SR)
                ) / 1.75
                for i in range(n)
            ]
        if kind == "pluck":
            return [
                math.exp(-3.2 * i / n)
                * (math.sin(2 * math.pi * f * i / SR)
                   + 0.4 * math.sin(2 * math.pi * f * 2 * i / SR)
                   + 0.15 * math.sin(2 * math.pi * f * 3 * i / SR)) / 1.55
                for i in range(n)
            ]
        # bass
        env = _envelope(n, 0.01, 0.08)
        return [env[i] * math.sin(2 * math.pi * f * i / SR) for i in range(n)]

    for b in range(bars):
        offset = progression[b % len(progression)]
        chord_root = root_midi + offset
        chord = [chord_root, chord_root + third, chord_root + 7, chord_root + 12]
        start = int(b * bar * SR)
        for note in chord:  # pad
            add(start, tone(note, bar + 0.4, "pad"), 0.16)
        for beat_i in range(4):  # bass on every beat, root/fifth pattern
            note = chord_root - 12 + (7 if beat_i == 2 else 0)
            add(start + int(beat_i * beat * SR), tone(note, beat * 0.95, "bass"), 0.30)
        scale = [0, third, 7, 12, 12 + third, 19, 24]
        for step in range(8):  # eighth-note arpeggio, seeded pattern
            note = chord_root + 12 + scale[rng.randrange(len(scale))]
            add(start + int(step * beat / 2 * SR), tone(note, beat / 2, "pluck"), 0.13)
        if tempo >= 100:  # soft kick + hat for upbeat prompts
            for beat_i in range(4):
                ks = start + int(beat_i * beat * SR)
                kick = [
                    math.sin(2 * math.pi * (120 - 70 * i / (0.12 * SR)) * i / SR)
                    * math.exp(-i / (0.05 * SR))
                    for i in range(int(0.14 * SR))
                ]
                add(ks, kick, 0.35)
                hat = [rng.uniform(-1, 1) * math.exp(-i / (0.015 * SR))
                       for i in range(int(0.05 * SR))]
                add(ks + int(beat / 2 * SR), hat, 0.05)
    loop = out[:total]
    for i in range(fade):  # fold tail over head so the loop point is click-free
        w = i / fade
        loop[i] = out[i] + out[total + i] * (1 - w)
    return _soft_clip(loop, 1.3)


# ---------------------------------------------------------------- SFX ---
def _noise(rng, n):
    return [rng.uniform(-1, 1) for _ in range(n)]


def _lowpass(samples, alpha):
    out, y = [], 0.0
    for x in samples:
        y += alpha * (x - y)
        out.append(y)
    return out


def synth_sfx(prompt: str, duration: float | None = None, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    text = prompt.lower()

    def dur(default):
        return duration if duration else default

    if any(k in text for k in ("whoosh", "swoosh", "transition", "swipe")):
        n = int(dur(0.9) * SR)
        noise = _noise(rng, n)
        out, y = [], 0.0
        for i, x in enumerate(noise):  # sweeping low-pass = air rushing past
            alpha = 0.02 + 0.5 * math.sin(math.pi * i / n) ** 2
            y += alpha * (x - y)
            out.append(y * math.sin(math.pi * i / n) ** 1.5 * 2.2)
        return _soft_clip(out)
    if any(k in text for k in ("chime", "bell", "ding", "notification")):
        n = int(dur(1.8) * SR)
        partials = [(1318.5, 1.0), (2637.0, 0.45), (3951.0, 0.22), (5274.0, 0.1)]
        return _soft_clip([
            sum(g * math.sin(2 * math.pi * f * i / SR) * math.exp(-i / (0.55 * SR * (1 + f / 4000)))
                for f, g in partials) * 0.55
            for i in range(n)
        ])
    if any(k in text for k in ("pop", "click", "tap")):
        n = int(dur(0.25) * SR)
        return [
            math.sin(2 * math.pi * (900 - 500 * i / n) * i / SR) * math.exp(-i / (0.03 * SR)) * 0.9
            for i in range(n)
        ]
    if any(k in text for k in ("rain", "storm", "thunder")):
        n = int(dur(4.0) * SR)
        bed = _lowpass(_noise(rng, n), 0.18)
        out = [0.8 * s for s in bed]
        if "thunder" in text or "storm" in text:
            rumble = _lowpass(_noise(rng, n), 0.012)
            out = [o + 2.4 * r * math.sin(math.pi * min(1, i / (0.7 * n))) ** 2
                   for i, (o, r) in enumerate(zip(out, rumble))]
        env = _envelope(n, 0.3, 0.3)
        return _soft_clip([o * e for o, e in zip(out, env)])
    if any(k in text for k in ("laser", "zap", "sci-fi", "scifi")):
        n = int(dur(0.5) * SR)
        return [
            math.sin(2 * math.pi * (1600 * (0.25 ** (i / n))) * i / SR)
            * _envelope(n, 0.005, 0.08)[i] * 0.7
            for i in range(n)
        ]
    if any(k in text for k in ("success", "win", "complete", "jingle")):
        notes = [523.25, 659.25, 783.99, 1046.5]
        step = int(0.14 * SR)
        n = step * len(notes) + int(0.6 * SR)
        out = [0.0] * n
        for idx, f in enumerate(notes):
            for i in range(n - idx * step):
                out[idx * step + i] += (
                    0.4 * math.sin(2 * math.pi * f * i / SR) * math.exp(-i / (0.35 * SR))
                )
        return _soft_clip(out)
    if any(k in text for k in ("error", "buzz", "fail", "alarm")):
        n = int(dur(0.6) * SR)
        env = _envelope(n, 0.01, 0.05)
        return [
            0.45 * env[i] * (1 if math.sin(2 * math.pi * 185 * i / SR) >= 0 else -1)
            * (0.7 + 0.3 * math.sin(2 * math.pi * 13 * i / SR))
            for i in range(n)
        ]
    # Default: a neutral rising sweep, so any prompt yields a usable SFX.
    n = int(dur(0.8) * SR)
    env = _envelope(n, 0.02, 0.1)
    return [
        0.55 * env[i] * math.sin(2 * math.pi * (300 + 700 * i / n) * i / SR)
        for i in range(n)
    ]
