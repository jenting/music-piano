"""Turn timed notes into measures that can be written down."""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from .beats import Bar
from .hands import TOGETHER, chords
from .notes import Note

QUARTER = 24  # ticks; divisible by both 32nds and triplet 32nds
DOTTED = 36
# Subdivisions of a beat, and how much better than a simpler one each must fit.
SIMPLE = {1: 0.0, 2: 0.4, 4: 1.0, 3: 1.6, 6: 3.0, 8: 3.5, 12: 6.0}
COMPOUND = {1: 0.0, 3: 0.4, 6: 1.2, 2: 2.5, 4: 3.0, 12: 3.5}
MERGED = 6.0  # cost of writing two separate strikes as one
LOOSENESS = 0.02  # seconds of timing error that is normal in playing
HABIT = 1.0  # how strongly a piece's usual subdivisions are preferred
OVERLAP = 0.12  # seconds a key stays down into the next note in ordinary smooth playing
HELD = 1.0  # a note is held over moving ones if it outlasts the next note by this share of its length
OPENING = 15.0  # seconds; a piece mostly starts in its home key


@dataclass
class Event:
    start: int  # ticks from the start of the piece
    end: int
    notes: tuple[Note, ...]


@dataclass
class Hand:
    """What one hand plays: the moving notes, and those it holds down meanwhile."""

    moving: list[Event]
    held: list[Event] = field(default_factory=list)


@dataclass(frozen=True)
class Piece:
    """One written note, chord or rest inside a measure."""

    start: int  # ticks from the start of the measure
    length: int
    pitches: tuple[int, ...] = ()
    from_before: bool = False  # tied to the previous piece
    into_next: bool = False
    triplet: bool = False
    hidden: bool = False  # a gap in a second voice, where the other voice is enough to count by


@dataclass
class Measure:
    """Each hand has one voice or two, the higher one first."""

    beats: int
    right: list[list[Piece]] = field(default_factory=list)
    left: list[list[Piece]] = field(default_factory=list)


@dataclass
class Score:
    measures: list[Measure]
    beat: int  # ticks: QUARTER, or DOTTED in 6/8 and the like
    count: int  # beats in a full measure
    fifths: int
    minor: bool
    bpm: float
    dropped: int = 0
    bars: list[Bar] = field(default_factory=list)  # when each measure and beat is played


def is_compound(notes: list[Note], bars: list[Bar]) -> bool:
    """Whether most divided beats fall into three parts."""
    starts = np.array([g[0].start for g in chords(notes)])
    votes = []
    for begin, end in _spans(bars):
        inside = (starts[(starts >= begin) & (starts < end)] - begin) / (end - begin)
        inside = inside[(inside > 0.12) & (inside < 0.88)]
        if len(inside):
            error = {g: float(np.abs(inside * g - np.round(inside * g)).mean()) for g in (6, 4)}
            votes.append(error[6] < error[4])
    return bool(votes) and float(np.mean(votes)) > 0.6


def awkwardness(starts: np.ndarray, bars: list[Bar]) -> float:
    """How complicated these starts look, per bar, when written with these beats."""
    begins = np.unique(starts)
    begins = begins[np.diff(begins, prepend=-1.0) > TOGETHER]
    totals = {QUARTER: 0.0, DOTTED: 0.0}
    for begin, end in _spans(bars):
        inside = begins[(begins >= begin - 0.02) & (begins < end - 0.02)]
        places = np.clip((inside - begin) / (end - begin), 0, 1).tolist()
        for beat, costs in ((QUARTER, SIMPLE), (DOTTED, COMPOUND)):
            totals[beat] += _subdivision_cost(places, end - begin, costs)
    return min(totals.values()) / len(bars)


def place(notes: list[Note], bars: list[Bar], beat: int) -> tuple[Hand, int]:
    """Put one hand's notes on the grid. Returns them and how many notes were dropped."""
    spans = _spans(bars)
    begins = [b for b, _ in spans]
    in_beat: dict[int, list[list[Note]]] = {}
    for group in chords(notes):
        i = max(0, bisect_right(begins, _time(group)) - 1)
        in_beat.setdefault(i, []).append(group)
    places = {}
    for i, groups in in_beat.items():
        begin, end = spans[i]
        places[i] = [min(1.0, max(0.0, (_time(g) - begin) / (end - begin))) for g in groups]
    costs = SIMPLE if beat == QUARTER else COMPOUND
    divisions = {i: _subdivision(x, spans[i][1] - spans[i][0], costs) for i, x in places.items()}
    # Second look: a lone triplet in a piece of sixteenths is more likely uneven playing.
    used = Counter(divisions.values())
    costs = {g: c - HABIT * np.log((used[g] + 0.5) / (len(places) + 0.5 * len(costs))) for g, c in costs.items()}
    divisions = {i: _subdivision(x, spans[i][1] - spans[i][0], costs) for i, x in places.items()}
    at: dict[int, list[Note]] = {}
    dropped = 0
    for i, groups in sorted(in_beat.items()):
        parts = divisions[i]
        for group, x in zip(groups, places[i]):
            tick = i * beat + round(x * parts) * (beat // parts)
            for note in group:
                chord = at.setdefault(tick, [])
                rivals = [n for n in chord if abs(n.pitch - note.pitch) <= 2 and note.start - n.start > 0.03]
                same = [n for n in chord if n.pitch == note.pitch]
                if same or rivals:  # an ornament too fast for the grid: keep its last, main note
                    dropped += len({id(n) for n in same + rivals})
                    at[tick] = [n for n in chord if n not in same and n not in rivals]
                at[tick].append(note)
    last = len(spans) * beat
    lost = dropped + sum(len(at[t]) for t in at if t >= last)
    return _voices({t: at[t] for t in sorted(at) if t < last}, spans, beat), lost


def _voices(at: dict[int, list[Note]], spans: list[tuple[float, float]], beat: int) -> Hand:
    """Separate notes held over others, and decide how long everything lasts."""
    last = len(spans) * beat
    ticks = list(at)
    moving, held = [], []
    for i, tick in enumerate(ticks):
        following = ticks[i + 1] if i + 1 < len(ticks) else last
        # While one note is held for long, others go on in the moving voice.
        free = not held or held[-1].end < tick + 0.9 * beat
        over = [n for n in at[tick] if free and _is_held(n, i, ticks, at, spans, beat)]
        rest = [n for n in at[tick] if n not in over]
        if over:
            released = float(np.median([_tick_at(n.end, spans, beat) for n in over]))
            edges = [t for t in ticks[i + 2 :] if t <= released + 2 * beat]
            edges += range((following // beat + 1) * beat, int(released + 2 * beat), beat)
            end = min(edges, key=lambda t: (abs(t - released), t)) if edges else last
            if held and held[-1].end > tick:
                held[-1].end = tick
            held.append(Event(tick, min(end, last), tuple(over)))
        if rest:
            released = _tick_at(max(n.end for n in rest), spans, beat)
            end = _end(tick, following, released, beat, following == last)
            moving.append(Event(tick, end, tuple(sorted(rest, key=lambda n: n.pitch))))
    return Hand(moving, held)


def _is_held(note: Note, i: int, ticks: list[int], at: dict[int, list[Note]], spans: list[tuple[float, float]], beat: int) -> bool:
    """Whether a key stays down while the same hand goes on above or below it."""
    if i + 2 >= len(ticks):
        return False
    tick, following, then = ticks[i : i + 3]
    released = _tick_at(note.end, spans, beat)
    if released < max(tick + 0.9 * beat, following + HELD * min(then - following, beat)):
        return False
    if note.end - min(n.start for n in at[following]) < OVERLAP:
        return False
    during = [n.pitch for t in ticks[i + 1 :] if t < released - 1 for n in at[t]]
    return all(p < note.pitch for p in during) or all(p > note.pitch for p in during)


def _spans(bars: list[Bar]) -> list[tuple[float, float]]:
    return [span for bar in bars for span in zip(bar.beats, bar.beats[1:] + (bar.end,))]


def _time(group: list[Note]) -> float:
    return float(np.mean([n.start for n in group]))


def _subdivision(places: list[float], seconds: float, costs: dict[int, float]) -> int:
    return _fit(places, seconds, costs)[1]


def _subdivision_cost(places: list[float], seconds: float, costs: dict[int, float]) -> float:
    return _fit(places, seconds, costs)[0]


def _fit(places: list[float], seconds: float, costs: dict[int, float]) -> tuple[float, int]:
    """The best number of parts for a beat, after its cost."""
    loose = max(0.035, LOOSENESS / seconds)

    def cost(parts: int) -> float:
        slots = [round(x * parts) for x in places]
        error = sum(((x - s / parts) / loose) ** 2 for x, s in zip(places, slots)) / 2
        return costs[parts] + error + MERGED * (len(slots) - len(set(slots)))

    return min((cost(parts), parts) for parts in costs)


def _tick_at(time: float, spans: list[tuple[float, float]], beat: int) -> float:
    i = max(0, bisect_right([b for b, _ in spans], time) - 1)
    begin, end = spans[i]
    return (i + min(1.0, max(0.0, (time - begin) / (end - begin)))) * beat


def _end(start: int, following: int, released: float, beat: int, final: bool) -> int:
    """Hold a note until the next one, unless it clearly stops long before."""
    gap = following - start
    if not final and (gap <= beat or released - start >= 0.6 * gap):
        return following
    boundary = (int(max(released, start + 1) - 1) // beat + 1) * beat
    return min(following, max(boundary, start + 1))


def measures(right: Hand, left: Hand, bars: list[Bar], beat: int) -> list[Measure]:
    out = []
    start = 0
    for bar in bars:
        end = start + len(bar.beats) * beat
        out.append(Measure(len(bar.beats), _staff(right, start, end, beat), _staff(left, start, end, beat)))
        start = end
    return out


def _staff(hand: Hand, start: int, end: int, beat: int) -> list[list[Piece]]:
    moving = _write(hand.moving, start, end, beat)
    if not any(e.start < end and e.end > start for e in hand.held):
        return [moving]
    held = [replace(p, hidden=not p.pitches) for p in _write(hand.held, start, end, beat)]
    pitches = [[p for piece in voice for p in piece.pitches] for voice in (held, moving)]
    if pitches[1] and np.mean(pitches[0]) < np.mean(pitches[1]):
        return [moving, held]
    return [held, moving]


def _write(events: list[Event], start: int, end: int, beat: int) -> list[Piece]:
    """Cut one hand's events into notatable pieces for the measure from start to end."""
    parts: list[tuple[int, int, Event | None]] = []
    at = start
    for event in events:
        if event.end <= start or event.start >= end:
            continue
        a, b = max(event.start, start), min(event.end, end)
        if a > at:
            parts.append((at, a, None))
        parts.append((a, b, event))
        at = b
    if at < end:
        parts.append((at, end, None))
    if len(parts) == 1 and parts[0][2] is None:
        return [Piece(0, end - start)]
    edges = {t - start for a, b, _ in parts for t in (a, b)}
    triplets = {t // beat for t in edges if beat == QUARTER and t % 3}
    out = []
    for a, b, event in parts:
        lengths = _lengths(a - start, b - start, beat, triplets, event is None)
        pitches = tuple(n.pitch for n in event.notes) if event else ()
        for i, (offset, length) in enumerate(lengths):
            before = event is not None and (i > 0 or event.start < a)
            after = event is not None and (i < len(lengths) - 1 or event.end > b)
            whole = offset % beat == 0 and length >= beat
            out.append(Piece(offset, length, pitches, before, after, offset // beat in triplets and not whole))
    return out


def _lengths(a: int, b: int, beat: int, triplets: set[int], rest: bool) -> list[tuple[int, int]]:
    """Split a..b so that every part is a plain or dotted note value and beats stay visible."""
    if beat == QUARTER:
        whole, inside = (4, 3, 2, 1), (18, 12, 9, 6, 3)
    else:
        whole, inside = (4, 2, 1), (24, 18, 12, 9, 6, 3)
    if rest:
        whole = tuple(w for w in whole if w != 3)
    out = []
    while a < b:
        here = a // beat
        if a % beat == 0 and b - a >= beat:
            size = next(w for w in whole if w * beat <= b - a) * beat
        elif not rest and beat == QUARTER and a % beat == 12 and b - a == QUARTER and not {here, here + 1} & triplets:
            size = QUARTER  # the usual way to write a syncopation
        else:
            room = min(b, (here + 1) * beat) - a
            values = (16, 12, 8, 4, 2) if here in triplets else inside
            size = next(v for v in values if v <= room)
        out.append((a, size))
        a += size
    return out


MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def find_key(notes: list[Note]) -> tuple[int, bool]:
    """Sharps (positive) or flats (negative) in the signature, and whether the key is minor."""
    opening = min(n.start for n in notes) + OPENING
    weight = np.zeros(12)
    for note in notes:
        weight[note.pitch % 12] += (min(note.end - note.start, 1.0) + 0.1) * (3 if note.start < opening else 1)
    if np.ptp(weight) == 0:
        return 0, False
    fits = {}
    for tonic in range(12):
        for minor, profile in ((False, MAJOR), (True, MINOR)):
            fifths = fifths_of(tonic, minor)
            in_scale = sum(weight[f * 7 % 12] for f in range(fifths - 1, fifths + 6)) / weight.sum()
            fits[tonic, minor] = np.corrcoef(np.roll(profile, tonic), weight)[0, 1] + 4 * in_scale
    tonic, minor = max(fits, key=fits.get)
    return fifths_of(tonic, minor), minor


def fifths_of(tonic: int, minor: bool) -> int:
    fifths = (tonic + (3 if minor else 0)) * 7 % 12
    return fifths - 12 if fifths > 6 else fifths


def spell(pitch: int, fifths: int, minor: bool) -> tuple[str, int, int]:
    """Letter, alteration and octave that suit the key."""
    lowest = fifths - (2 if minor else 4)
    place = lowest + (pitch * 7 - lowest) % 12  # position on the line of fifths, C = 0
    letter = "FCGDAEB"[(place + 1) % 7]
    alter = (place + 1) // 7
    octave = (pitch - alter) // 12 - 1
    return letter, alter, octave
