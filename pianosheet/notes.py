"""Hear which piano keys are struck, and when."""
from dataclasses import dataclass
from importlib.resources import files

import numpy as np


@dataclass(frozen=True)
class Note:
    start: float  # seconds
    end: float
    pitch: int  # MIDI number, 60 is middle C
    velocity: int = 64


def detect(samples: np.ndarray, rate: int) -> list[Note]:
    """samples has shape (frames, channels)."""
    import moduleconf
    import soxr
    import torch

    folder = files("transkun") / "pretrained"
    conf = moduleconf.parseFromFile(str(folder / "2.0.conf"))["Model"]
    model = conf.module.TransKun(conf=conf.config)
    weights = torch.load(str(folder / "2.0.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(weights["state_dict"], strict=False)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    if rate != model.fs:
        samples = soxr.resample(samples, rate, model.fs)
    with torch.inference_mode():
        found = model.transcribe(torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(device))
    notes = [Note(float(n.start), float(n.end), int(n.pitch), int(n.velocity)) for n in found]
    # The model also reports pedal movements, as negative pitches.
    return sorted((n for n in notes if 21 <= n.pitch <= 108), key=lambda n: (n.start, n.pitch))
