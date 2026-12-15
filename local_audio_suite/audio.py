"""WAV I/O and loudness measurement/normalization (standard library only).

Loudness follows the shape of ITU-R BS.1770: K-weighting (a high shelf
followed by a high-pass), 400 ms blocks with 75% overlap, an absolute gate
at -70 LUFS and a relative gate 10 LU below the ungated level.  The shelf
and high-pass are RBJ biquads tuned to approximate the BS.1770 pre-filter
at any sample rate, so the meter works at our 24 kHz working rate as well
as at 48 kHz.  It is an approximation of a certified meter, and the
README says so; on the bundled samples it agrees with ffmpeg's loudnorm
measurement to within about 1 LU (see README "Measured numbers").
"""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

SAMPLE_RATE = 24000
PEAK_CEILING = 0.891  # -1 dBFS sample-peak ceiling after normalization


def write_wav(path: str | Path, samples: list[float], sample_rate: int = SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(
        struct.pack("<h", max(-32768, min(32767, int(round(s * 32767)))))
        for s in samples
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frames)


def read_wav(path: str | Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as wf:
        rate, channels, width, n = (
            wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        )
        raw = wf.readframes(n)
    if width != 2:
        raise ValueError(f"only 16-bit PCM WAV is supported, got {width * 8}-bit")
    ints = struct.unpack(f"<{len(raw) // 2}h", raw)
    if channels > 1:  # downmix to mono by averaging
        ints = tuple(
            sum(ints[i:i + channels]) // channels
            for i in range(0, len(ints) - channels + 1, channels)
        )
    return [v / 32768.0 for v in ints], rate


def _biquad(samples, b0, b1, b2, a1, a2):
    out, x1, x2, y1, y2 = [], 0.0, 0.0, 0.0, 0.0
    for x in samples:
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out.append(y)
        x2, x1, y2, y1 = x1, x, y1, y
    return out


def _k_weight(samples, sample_rate):
    # Stage 1: high shelf, +4 dB above ~1.68 kHz (BS.1770 pre-filter shape).
    f0, gain_db, q = 1681.97, 3.9998, 0.707175
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * f0 / sample_rate
    alpha = math.sin(w) / (2 * q)
    cw = math.cos(w)
    b0 = a * ((a + 1) + (a - 1) * cw + 2 * math.sqrt(a) * alpha)
    b1 = -2 * a * ((a - 1) + (a + 1) * cw)
    b2 = a * ((a + 1) + (a - 1) * cw - 2 * math.sqrt(a) * alpha)
    a0 = (a + 1) - (a - 1) * cw + 2 * math.sqrt(a) * alpha
    a1 = 2 * ((a - 1) - (a + 1) * cw)
    a2 = (a + 1) - (a - 1) * cw - 2 * math.sqrt(a) * alpha
    stage1 = _biquad(samples, b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    # Stage 2: high-pass at ~38 Hz (BS.1770 RLB weighting shape).
    f0, q = 38.135, 0.500327
    w = 2 * math.pi * f0 / sample_rate
    alpha = math.sin(w) / (2 * q)
    cw = math.cos(w)
    b0, b1, b2 = (1 + cw) / 2, -(1 + cw), (1 + cw) / 2
    a0 = 1 + alpha
    a1, a2 = -2 * cw, 1 - alpha
    return _biquad(stage1, b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def measure_lufs(samples: list[float], sample_rate: int = SAMPLE_RATE) -> float:
    """Gated integrated loudness in LUFS; -inf for silence."""
    if not samples or all(s == 0.0 for s in samples):
        return float("-inf")
    weighted = _k_weight(samples, sample_rate)
    block = max(1, int(0.4 * sample_rate))
    hop = max(1, block // 4)
    energies = []
    for start in range(0, max(1, len(weighted) - block + 1), hop):
        seg = weighted[start:start + block]
        energies.append(sum(s * s for s in seg) / len(seg))
    if not energies:  # shorter than one block: measure the whole clip
        energies = [sum(s * s for s in weighted) / len(weighted)]

    def loudness(mean_energy):
        return -0.691 + 10 * math.log10(mean_energy) if mean_energy > 0 else float("-inf")

    gated = [e for e in energies if loudness(e) > -70.0]
    if not gated:
        return float("-inf")
    ungated = loudness(sum(gated) / len(gated))
    gated = [e for e in gated if loudness(e) > ungated - 10.0]
    return loudness(sum(gated) / len(gated)) if gated else ungated


def normalize_loudness(samples, target_lufs=-14.0, sample_rate=SAMPLE_RATE):
    """Return (samples, before_lufs, after_lufs).

    Applies linear gain toward the target; if that would push peaks past
    -1 dBFS, a soft-knee limiter (tanh above 70% of the ceiling) holds
    the peak and the gain is re-trimmed once, so loudness still lands on
    target without clipping.  The manifest reports before/after either way.
    """
    before = measure_lufs(samples, sample_rate)
    if before == float("-inf"):
        return list(samples), before, before

    def limit(xs):
        knee = 0.7 * PEAK_CEILING
        out = []
        for s in xs:
            a = abs(s)
            if a <= knee:
                out.append(s)
            else:
                excess = (a - knee) / (PEAK_CEILING - knee)
                out.append(math.copysign(
                    knee + (PEAK_CEILING - knee) * math.tanh(excess), s))
        return out

    out = list(samples)
    current = before
    for _ in range(3):
        gain = 10 ** ((target_lufs - current) / 20)
        scaled = [s * gain for s in out]
        if max(abs(s) for s in scaled) <= 0.7 * PEAK_CEILING:
            # Pure linear gain: loudness shifts by exactly the gain in dB.
            return scaled, before, target_lufs
        out = limit(scaled)
        current = measure_lufs(out, sample_rate)
        if abs(current - target_lufs) < 0.05:
            break
    return out, before, current
