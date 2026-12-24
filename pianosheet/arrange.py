"""From heard notes and beats to a Score."""
import numpy as np

from . import beats as beat_module
from . import hands, score
from .notes import Note

BASS, FORCE = 1.0, 1.0  # how much a low note and a loud, full chord suggest a bar line


def arrange(notes: list[Note], pulse: beat_module.Pulse, count: int | None = None) -> score.Score:
    starts = np.array([n.start for n in notes])
    heard = beat_module.repair(pulse.beats)
    opening = np.array([pulse.opens_at(t) for t in heard])
    beats = _cover(beat_module.snap(heard, starts), starts)
    # Beats added around the heard ones say nothing about bars.
    opening = np.interp(beats, beat_module.snap(heard, starts), opening, left=beat_module.FLOOR, right=beat_module.FLOOR)
    bars = beat_module.make_bars(beats, _with_accents(opening, notes, beats), count)
    count = count or max((len(b.beats) for b in bars), key=[len(b.beats) for b in bars].count)
    compound = score.is_compound(notes, bars)
    beat = score.DOTTED if compound else score.QUARTER

    groups = hands.chords(notes)
    left, right = [], []
    for group, k in zip(groups, hands.split(groups)):
        left += group[:k]
        right += group[k:]
    right_events, lost_right = score.place(right, bars, beat)
    left_events, lost_left = score.place(left, bars, beat)
    fifths, minor = score.find_key(notes)
    gaps = np.diff([t for b in bars for t in b.beats])
    return score.Score(
        score.measures(right_events, left_events, bars, beat),
        beat, count, fifths, minor, 60 / float(np.median(gaps)), lost_right + lost_left,
    )


def _cover(beats: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Extend or trim the beats so that they span exactly the notes."""
    if len(beats) < 2:
        raise ValueError("no steady beat found")
    first, last = starts.min(), starts.max()
    before, after = beats[1] - beats[0], beats[-1] - beats[-2]
    while first < beats[0] - 0.1 * before:
        beats = np.insert(beats, 0, beats[0] - before)
    while last > beats[-1] + 0.9 * after:
        beats = np.append(beats, beats[-1] + after)
    keep = slice(max(0, np.searchsorted(beats, first + 0.1 * before) - 1), np.searchsorted(beats, last + 0.1 * after))
    beats = beats[keep]
    if len(beats) < 2:
        raise ValueError("no steady beat found")
    return beats


def _with_accents(opening: np.ndarray, notes: list[Note], beats: np.ndarray) -> np.ndarray:
    """Raise the odds of a bar line where a low or full chord is struck, lower them elsewhere."""
    depth, weight = np.zeros(len(beats)), np.zeros(len(beats))
    gaps = np.diff(beats, append=2 * beats[-1] - beats[-2])
    for note in notes:
        i = int(np.abs(beats - note.start).argmin())
        if abs(beats[i] - note.start) < 0.15 * gaps[i]:
            depth[i] = max(depth[i], 108 - note.pitch)
            weight[i] += note.velocity
    accent = np.zeros(len(beats))
    for values, importance in ((depth, BASS), (weight, FORCE)):
        # Compare with the surrounding beats only: music gets louder and lower over time.
        for i in range(len(beats)):
            near = values[max(0, i - 6) : i + 7]
            accent[i] += importance * (values[i] - near.mean()) / (near.std() + 1e-6)
    p = np.clip(opening, beat_module.FLOOR, 1 - beat_module.FLOOR)
    return 1 / (1 + (1 - p) / p * np.exp(-accent))
