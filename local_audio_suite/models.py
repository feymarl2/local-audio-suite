"""Model registry: commercial-license-clean choices, and the rejects.

Rule enforced here: a model is only offered if its *weights* are under a
permissive commercial license (Apache-2.0 / MIT).  A permissive code
license is not enough -- several popular audio models ship Apache/MIT
code with non-commercial weights, and those are listed under REJECTED so
the reasoning is auditable instead of implied.

Optional adapters are lazy: nothing is downloaded and no dependency is
required for the procedural path.  Selecting a model whose package or
weights are absent raises a clear, actionable error.
"""
from __future__ import annotations

REGISTRY = {
    "procedural": {
        "kind": "tts/music/sfx",
        "source": "this repository (original code)",
        "weights_license": "MIT (no third-party weights)",
        "commercial_use": True,
        "hardware": "any CPU; ~24 kHz mono synthesis",
        "notes": "Deterministic fallback/mock path; robotic TTS, simple music.",
    },
    "kokoro": {
        "kind": "tts",
        "source": "https://huggingface.co/hexgrad/Kokoro-82M (official)",
        "weights_license": "Apache-2.0",
        "commercial_use": True,
        "hardware": "82M params; CPU real-time-ish, <1 GB VRAM on GPU",
        "notes": "Fixed voice bank, no cloning. Install: pip install kokoro",
    },
    "ace-step": {
        "kind": "music",
        "source": "https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B (official)",
        "weights_license": "Apache-2.0",
        "commercial_use": True,
        "hardware": "3.5B params; use CPU/offload or <=4 GB VRAM with quantization",
        "notes": "Text-to-music; generate then trim/crossfade to a loop here.",
    },
}

# Popular but NOT usable for commercial work -- do not add adapters.
REJECTED = {
    "MusicGen / AudioGen (Meta)": "weights CC-BY-NC 4.0 despite MIT code",
    "F5-TTS": "weights CC-BY-NC 4.0 despite MIT code",
    "XTTS-v2 (Coqui)": "Coqui Public Model License: non-commercial",
    "Stable Audio Open": "Stability Community License, not Apache/MIT; "
                         "commercial terms have revenue conditions",
    "AudioLDM2": "weights released for research/non-commercial use",
}


class ModelUnavailable(RuntimeError):
    pass


def describe(name: str) -> dict:
    if name not in REGISTRY:
        raise ModelUnavailable(
            f"unknown model {name!r}; choose one of {sorted(REGISTRY)} "
            f"(rejected non-commercial models are never offered: "
            f"{', '.join(REJECTED)})"
        )
    return REGISTRY[name]


def run_optional_model(name: str, kind: str, text: str, seed: int, duration=None):
    """Run a real model adapter, or fail clearly.  Never downloads silently."""
    info = describe(name)
    if info["kind"] not in (kind, "tts/music/sfx"):
        raise ModelUnavailable(f"model {name!r} is for {info['kind']}, not {kind}")
    if name == "kokoro":
        try:
            from kokoro import KPipeline  # type: ignore
        except ImportError as exc:
            raise ModelUnavailable(
                "Kokoro is not installed. Install it yourself with "
                "`pip install kokoro` (Apache-2.0 weights from "
                "hexgrad/Kokoro-82M), or use --model procedural for the "
                "offline path. Nothing was downloaded."
            ) from exc
        pipeline = KPipeline(lang_code="a")
        chunks = [audio for _, _, audio in pipeline(text, voice="af_heart")]
        samples = [float(s) for chunk in chunks for s in chunk]
        return samples, 24000
    if name == "ace-step":
        raise ModelUnavailable(
            "ACE-Step adapter is intentionally not bundled: install the "
            "official ACE-Step package and weights (Apache-2.0, "
            "ACE-Step/ACE-Step-v1-3.5B) and point it at this CLI, or use "
            "--model procedural. Nothing was downloaded."
        )
    raise ModelUnavailable(f"model {name!r} has no adapter; use procedural")
