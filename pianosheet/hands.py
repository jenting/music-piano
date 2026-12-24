"""Decide which hand plays each note."""
from .notes import Note

TOGETHER = 0.04  # seconds; notes starting closer than this are one chord
REACH = 12  # semitones a hand spans with ease
MIDDLE = 60
SIDE = 0.06  # cost per semitone on the other hand's side of the keyboard
MOVE = 0.15  # cost per semitone a hand jumps, beyond what the fingers cover
FREE = 4


def chords(notes: list[Note]) -> list[list[Note]]:
    """Group notes struck together, each group ordered from low to high."""
    groups: list[list[Note]] = []
    for note in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if groups and note.start - groups[-1][0].start <= TOGETHER:
            groups[-1].append(note)
        else:
            groups.append([note])
    return [sorted(g, key=lambda n: n.pitch) for g in groups]


def split(groups: list[list[Note]]) -> list[int]:
    """How many of each group's lowest notes belong to the left hand.

    Shortest path: hands should stay within reach, move little and keep to their side.
    """
    if not groups:
        return []
    # Per choice for the latest group: total cost, (centre, time) of each hand, earlier choices.
    start = ((48.0, -10.0), (72.0, -10.0))
    paths = [(0.0, start, None)]
    for group in groups:
        now = group[0].start
        following = []
        for k in range(len(group) + 1):
            low, high = group[:k], group[k:]
            fixed = _shape(low) + _shape(high)
            fixed += sum(max(0, n.pitch - MIDDLE) for n in low) * SIDE
            fixed += sum(max(0, MIDDLE - n.pitch) for n in high) * SIDE
            options = []
            for path in paths:
                left, right = path[1]
                moved = fixed + _move(low, left, now) + _move(high, right, now)
                new_left = (_centre(low), now) if low else left
                new_right = (_centre(high), now) if high else right
                # A hand reaching past where the other one just was.
                if new_left[0] > new_right[0]:
                    moved += 1.5
                options.append((path[0] + moved, (new_left, new_right), (k, path[2])))
            following.append(min(options, key=lambda p: p[0]))
        paths = following
    _, _, link = min(paths, key=lambda p: p[0])
    choices = []
    while link:
        choices.append(link[0])
        link = link[1]
    return choices[::-1]


def _centre(notes: list[Note]) -> float:
    return (notes[0].pitch + notes[-1].pitch) / 2


def _shape(notes: list[Note]) -> float:
    if not notes:
        return 0.0
    span = notes[-1].pitch - notes[0].pitch
    return max(0, span - REACH) * 1.5 + max(0, len(notes) - 5) * 5.0


def _move(notes: list[Note], hand: tuple[float, float], now: float) -> float:
    if not notes:
        return 0.0
    centre, then = hand
    # Small moves are free: the fingers cover them. Long pauses leave time to travel.
    return max(0.0, abs(_centre(notes) - centre) - FREE) * MOVE / (1 + max(0.0, now - then))
