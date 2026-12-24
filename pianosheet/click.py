"""Mix clicks into a recording so bar lines can be checked by ear."""
from pathlib import Path

import numpy as np

from .beats import Bar

BAR_HZ, BEAT_HZ = 1760, 880
CLICK_SECONDS = 0.06


def write(path: Path, samples: np.ndarray, rate: int, bars: list[Bar]) -> None:
    """High click on each bar's first beat, low click on the others."""
    import soundfile

    sound = samples.mean(axis=1)
    mix = 0.6 * sound / (float(np.abs(sound).max()) or 1.0)
    t = np.arange(int(CLICK_SECONDS * rate)) / rate
    fade = np.exp(-t * 60)
    for number, bar in enumerate(bars):
        # A short first bar is an upbeat: it does not start on a first beat.
        upbeat = number == 0 and len(bars) > 1 and len(bar.beats) < len(bars[1].beats)
        for i, time in enumerate(bar.beats):
            at = round(time * rate)
            if not 0 <= at < len(mix):
                continue
            first = i == 0 and not upbeat
            tone = np.sin(2 * np.pi * (BAR_HZ if first else BEAT_HZ) * t) * fade * (0.4 if first else 0.2)
            part = mix[at : at + len(tone)]
            part += tone[: len(part)]
    soundfile.write(str(path), mix, rate)
