"""Find the beats and bar lines."""
import os
from dataclasses import dataclass

import numpy as np

SNAP = 0.05  # seconds; the tracker works in 20 ms frames, note starts are more exact
SQUEEZED = 0.6  # a gap this small next to its neighbours has a beat too many
SKIPPED = 1.75  # and one this large a beat too few
REACH = 0.15  # seconds a listener's mark may be off
BEND = 0.35  # how far, in beats, playing may push or pull a beat inside a marked bar
FLOOR = 0.02  # never be surer than this about where a bar opens
BREAK = 6.0  # cost of a bar with an unusual number of beats, in log likelihood
COUNTS = {4: 0.0, 3: 0.0, 2: 0.0, 6: 0.15, 5: 0.15}  # beats in a bar, and the cost per beat of rarer ones
STRETCH = 0.25  # a bar this close to its neighbours' length has miscounted beats, not a new meter


@dataclass(frozen=True)
class Bar:
    beats: tuple[float, ...]  # start time of each beat
    end: float


@dataclass(frozen=True)
class Pulse:
    """What the tracker heard: beat times, and how likely a bar starts in each frame."""

    beats: np.ndarray
    opens: np.ndarray  # probability per frame
    rate: float = 50.0  # frames per second

    def opens_at(self, time: float) -> float:
        middle = round(time * self.rate)
        near = self.opens[max(0, middle - 3) : max(0, middle + 4)]
        return float(near.max()) if len(near) else 0.0


def track(samples: np.ndarray, rate: int, checkpoint: str = "final0") -> Pulse:
    import certifi
    from beat_this.inference import Audio2Frames
    from beat_this.model.postprocessor import Postprocessor

    # The weights are downloaded once; Python on macOS often has no certificates of its own.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    beat, downbeat = Audio2Frames(checkpoint_path=checkpoint)(samples.mean(axis=1), rate)
    beats, _ = Postprocessor(type="minimal")(beat, downbeat)
    return Pulse(np.asarray(beats, dtype=float), downbeat.sigmoid().cpu().numpy())


def snap(times: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Move each time onto the middle of the notes that start around it."""
    out = [float(np.median(near)) if len(near := starts[np.abs(starts - t) <= SNAP]) else float(t) for t in times]
    return np.asarray(out)


def repair(beats: np.ndarray) -> np.ndarray:
    """Drop beats squeezed between others and fill in skipped ones."""
    beats = list(beats)
    i = 0
    while i + 1 < len(beats) and len(beats) > 4:
        usual = _usual_gap(beats, i)
        if beats[i + 1] - beats[i] < SQUEEZED * usual:
            # Drop whichever of the two leaves the more even pulse.
            uneven = []
            for j in (i, i + 1):
                rest = beats[max(0, i - 2) : j] + beats[j + 1 : i + 4]
                uneven.append((float(np.ptp(np.diff(rest))), j))
            del beats[min(uneven)[1]]
            i = max(0, i - 1)
        else:
            i += 1
    out = beats[:1]
    for i, (a, b) in enumerate(zip(beats, beats[1:])):
        ratio = (b - a) / _usual_gap(beats, i)
        parts = round(ratio) if SKIPPED <= ratio <= 3.3 else 1
        out += [a + (b - a) * k / parts for k in range(1, parts + 1)]
    return np.asarray(out)


def _usual_gap(beats: list[float], i: int) -> float:
    return float(np.median(np.diff(beats[max(0, i - 4) : i + 6])))


def make_bars(beats: np.ndarray, opening: np.ndarray, count: int | None = None) -> list[Bar]:
    """Group beats into bars of count beats (default: whichever count fits best).

    opening is the probability that each beat opens a bar. A break in the pattern is trusted
    only if it persists. The first bar may be an upbeat.
    """
    if len(beats) < 2:
        raise ValueError("no steady beat found")
    opening = np.clip(opening, FLOOR, 1 - FLOOR)
    count = count or min(COUNTS, key=lambda n: _follow(opening, n)[0] + COUNTS[n] * len(beats))
    states = _follow(opening, count)[1]
    opens = [i for i, s in enumerate(states) if s == 0]
    edges = np.append(beats, 2 * beats[-1] - beats[-2])
    if not opens or opens[0]:
        opens.insert(0, 0)
    opens.append(len(beats))
    bars = [Bar(tuple(edges[a:b].tolist()), float(edges[b])) for a, b in zip(opens, opens[1:])]
    bars = _absorb(bars, count)
    return [bars[0]] + [_even_out(bars, i, count) for i in range(1, len(bars))]


def bars_from_marks(marks: list[float], beats: np.ndarray, starts: np.ndarray, count: int) -> list[Bar]:
    """Bars that open where the listener marked them.

    beats are the heard ones: they correct the listener's timing and place the beats inside
    each bar. A gap of about two bars counts as one missed mark, and so on.
    """
    if len(marks) < 2:
        raise ValueError("mark the first beat of at least two bars")
    places = [_nearest(m, beats, starts) for m in marks]
    places = [p for i, p in enumerate(places) if i == 0 or p > places[i - 1]]
    gaps = np.diff(places)
    if not len(gaps):
        raise ValueError("mark the first beat of at least two bars")
    # The lower middle value, so that one long gap out of two is still seen as long.
    usual = float(np.sort(gaps)[(len(gaps) - 1) // 2])
    edges = [places[0]]
    for a, b in zip(places, places[1:]):
        parts = max(1, round((b - a) / usual)) if (b - a) / usual >= SKIPPED else 1
        inner = [a + (b - a) * k / parts for k in range(1, parts)]
        edges += [_nearest(t, beats, starts) for t in inner] + [b]
    while edges[-1] <= starts.max() + 0.05:
        edges.append(_nearest(2 * edges[-1] - edges[-2], beats, starts))
    bars = []
    for a, b in zip(edges, edges[1:]):
        inside = [a]
        for left in range(count - 1, 0, -1):
            # Expect the rest of the bar to be even, then follow the playing where a beat is heard.
            step = (b - inside[-1]) / (left + 1)
            inside.append(_nearest(inside[-1] + step, beats, starts, BEND * step))
        bars.append(Bar(tuple(inside), b))
    step = (edges[1] - edges[0]) / count
    before = int(np.ceil((edges[0] - starts.min()) / step - 0.1))  # beats with notes before the first mark
    while before > 0:
        size = min(before, count)
        end = bars[0].beats[0]
        bars.insert(0, Bar(tuple(end - step * k for k in range(size, 0, -1)), end))
        before -= size
    return bars


def _nearest(time: float, beats: np.ndarray, starts: np.ndarray, reach: float = REACH) -> float:
    """A hand-made mark moved onto a heard beat, or else onto a note, if one is close."""
    for targets in (beats, starts):
        if len(targets):
            target = float(targets[np.abs(targets - time).argmin()])
            if abs(target - time) <= reach:
                return target
    return time


def _follow(opening: np.ndarray, count: int) -> tuple[float, list[int]]:
    """The likeliest place in the bar of every beat, and how unlikely that is."""
    first, other = -np.log(opening), -np.log(1 - opening)
    cost, back = np.full(count, other[0]), []
    cost[0] = first[0]
    for a, b in zip(first[1:], other[1:]):
        jump = int(cost.argmin())
        broken = cost[jump] + BREAK
        cost, origin = np.roll(cost, 1), np.roll(np.arange(count), 1)
        if broken < cost[0]:  # start a new bar early
            cost[0], origin[0] = broken, jump
        back.append(origin)
        cost += b
        cost[0] += a - b
    state = int(cost.argmin())
    states = [state]
    for origin in reversed(back):
        state = int(origin[state])
        states.append(state)
    return float(cost.min()), states[::-1]


def _absorb(bars: list[Bar], count: int) -> list[Bar]:
    """Join a short bar to the one before it when together they last one usual bar."""
    usual = [b.end - b.beats[0] for b in bars if len(b.beats) == count]
    out = bars[:1]
    for bar in bars[1:]:
        before = out[-1]
        if usual and len(out) > 1 and len(bar.beats) < count:
            length = bar.end - before.beats[0]
            if abs(length / float(np.median(usual)) - 1) <= STRETCH:
                out[-1] = Bar(before.beats + bar.beats, bar.end)
                continue
        out.append(bar)
    return out


def _even_out(bars: list[Bar], i: int, count: int) -> Bar:
    """Re-divide a bar that lasts as long as its neighbours but has the wrong number of beats."""
    bar = bars[i]
    if len(bar.beats) == count or i == len(bars) - 1:
        return bar
    near = [b.end - b.beats[0] for b in bars[max(1, i - 4) : i + 5] if len(b.beats) == count]
    length = bar.end - bar.beats[0]
    if near and abs(length / float(np.median(near)) - 1) <= STRETCH:
        return Bar(tuple(np.linspace(bar.beats[0], bar.end, count, endpoint=False)), bar.end)
    return bar
