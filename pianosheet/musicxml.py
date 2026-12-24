"""Write a Score as MusicXML, which notation programs and the engraver read."""
import xml.etree.ElementTree as ET

from .score import DOTTED, QUARTER, Piece, Score, spell

TYPES = {96: "whole", 48: "half", 24: "quarter", 12: "eighth", 6: "16th", 3: "32nd"}
FLAGS = {"eighth": 1, "16th": 2, "32nd": 3}
CLEFS = {"treble": ("G", "2", 71), "bass": ("F", "4", 50)}  # sign, line, middle of the staff
CLEF_CHANGE = 14.0  # how many semitones of ledger lines a clef change must save


def value(piece: Piece) -> tuple[str, bool]:
    """Note type and whether it is dotted."""
    length = piece.length * 3 // 2 if piece.triplet else piece.length
    if length in TYPES:
        return TYPES[length], False
    return TYPES[length * 2 // 3], True


def to_xml(score: Score, title: str) -> str:
    root = ET.Element("score-partwise", version="4.0")
    ET.SubElement(ET.SubElement(root, "work"), "work-title").text = title
    player = ET.SubElement(ET.SubElement(root, "part-list"), "score-part", id="P1")
    ET.SubElement(player, "part-name", {"print-object": "no"}).text = "Piano"
    part = ET.SubElement(root, "part", id="P1")
    clefs = [_clefs([m.right for m in score.measures], "treble"), _clefs([m.left for m in score.measures], "bass")]
    pickup = len(score.measures) > 1 and score.measures[0].beats < score.count
    beats = None
    for i, measure in enumerate(score.measures):
        node = ET.SubElement(part, "measure", number=str(i if pickup else i + 1))
        if i == 0 and pickup:
            node.set("implicit", "yes")
        shown = score.count if i == 0 and pickup else measure.beats
        changed = [s for s in (0, 1) if i == 0 or clefs[s][i] != clefs[s][i - 1]]
        if i == 0 or shown != beats or changed:
            attributes = ET.SubElement(node, "attributes")
            if i == 0:
                ET.SubElement(attributes, "divisions").text = str(QUARTER)
                key = ET.SubElement(attributes, "key")
                ET.SubElement(key, "fifths").text = str(score.fifths)
                ET.SubElement(key, "mode").text = "minor" if score.minor else "major"
            if shown != beats:
                time = ET.SubElement(attributes, "time")
                ET.SubElement(time, "beats").text = str(shown * 3 if score.beat == DOTTED else shown)
                ET.SubElement(time, "beat-type").text = "8" if score.beat == DOTTED else "4"
            if i == 0:
                ET.SubElement(attributes, "staves").text = "2"
            for s in changed:
                clef = ET.SubElement(attributes, "clef", number=str(s + 1))
                sign, line, _ = CLEFS[clefs[s][i]]
                ET.SubElement(clef, "sign").text = sign
                ET.SubElement(clef, "line").text = line
        beats = shown
        if i == 0:
            ET.SubElement(node, "sound", tempo=f"{score.bpm * score.beat / QUARTER:.0f}")
        for staff, voices in ((1, measure.right), (2, measure.left)):
            signs = _accidentals(voices, score)
            for n, pieces in enumerate(voices):
                if staff == 2 or n:
                    _skip(node, "backup", measure.beats * score.beat)
                _voice(node, pieces, staff, 4 * (staff - 1) + n + 1, len(voices) > 1, signs[n], score)
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _skip(node: ET.Element, way: str, ticks: int) -> None:
    ET.SubElement(ET.SubElement(node, way), "duration").text = str(ticks)


def _clefs(staff: list[list[list[Piece]]], usual: str) -> list[str]:
    """One clef per measure: few ledger lines, few changes."""
    cost = {c: 0.0 if c == usual else CLEF_CHANGE for c in CLEFS}
    back = []
    for voices in staff:
        origin, new = {}, {}
        for clef, (_, _, middle) in CLEFS.items():
            origin[clef] = min(CLEFS, key=lambda c: cost[c] + CLEF_CHANGE * (c != clef))
            new[clef] = cost[origin[clef]] + CLEF_CHANGE * (origin[clef] != clef)
            new[clef] += sum(max(0, abs(p - middle) - 11) for pieces in voices for piece in pieces for p in piece.pitches)
        back.append(origin)
        cost = new
    clef = min(CLEFS, key=lambda c: (cost[c], c != usual))
    out = []
    for origin in reversed(back):
        out.append(clef)
        clef = origin[clef]
    return out[::-1]


def _accidentals(voices: list[list[Piece]], score: Score) -> list[dict[tuple[int, int], str]]:
    """The signs to print in a measure, per voice, by piece start and pitch.

    One sign counts for the whole staff until the bar line, whichever voice it stands in.
    """
    signature = {step: 0 for step in "CDEFGAB"}
    for step in "FCGDAEB"[: max(0, score.fifths)]:
        signature[step] = 1
    for step in "BEADGCF"[: max(0, -score.fifths)]:
        signature[step] = -1
    changed: dict[tuple[str, int], int] = {}
    out: list[dict[tuple[int, int], str]] = [{} for _ in voices]
    for start, n, pitches in sorted((p.start, n, p.pitches) for n, v in enumerate(voices) for p in v if not p.from_before):
        for pitch in pitches:
            step, alter, octave = spell(pitch, score.fifths, score.minor)
            if changed.get((step, octave), signature[step]) != alter:
                out[n][start, pitch] = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}[alter]
                changed[step, octave] = alter
    return out


def _voice(node: ET.Element, pieces: list[Piece], staff: int, voice: int, shared: bool, signs: dict[tuple[int, int], str], score: Score) -> None:
    beams = _beams(pieces, score.beat)
    for i, piece in enumerate(pieces):
        if piece.hidden:
            _skip(node, "forward", piece.length)
            continue
        group = [p for p in pieces if p.triplet and p.start // score.beat == piece.start // score.beat]
        for n, pitch in enumerate(piece.pitches or (None,)):
            note = ET.SubElement(node, "note")
            accidental = signs.get((piece.start, pitch))
            if pitch is None:
                rest = ET.SubElement(note, "rest")
                if len(pieces) == 1:
                    rest.set("measure", "yes")
            else:
                if n:
                    ET.SubElement(note, "chord")
                step, alter, octave = spell(pitch, score.fifths, score.minor)
                where = ET.SubElement(note, "pitch")
                ET.SubElement(where, "step").text = step
                if alter:
                    ET.SubElement(where, "alter").text = str(alter)
                ET.SubElement(where, "octave").text = str(octave)
            ET.SubElement(note, "duration").text = str(piece.length)
            if piece.from_before:
                ET.SubElement(note, "tie", type="stop")
            if piece.into_next:
                ET.SubElement(note, "tie", type="start")
            ET.SubElement(note, "voice").text = str(voice)
            if len(pieces) > 1 or pitch is not None:
                kind, dotted = value(piece)
                ET.SubElement(note, "type").text = kind
                if dotted:
                    ET.SubElement(note, "dot")
            if accidental:
                ET.SubElement(note, "accidental").text = accidental
            if piece.triplet:
                change = ET.SubElement(note, "time-modification")
                ET.SubElement(change, "actual-notes").text = "3"
                ET.SubElement(change, "normal-notes").text = "2"
            if shared and pitch is not None:
                ET.SubElement(note, "stem").text = "up" if voice % 4 == 1 else "down"
            ET.SubElement(note, "staff").text = str(staff)
            if n == 0:
                for level, state in enumerate(beams[i], 1):
                    ET.SubElement(note, "beam", number=str(level)).text = state
            edges = piece.triplet and n == 0 and (piece is group[0] or piece is group[-1])
            if piece.from_before or piece.into_next or edges:
                marks = ET.SubElement(note, "notations")
                if piece.from_before:
                    ET.SubElement(marks, "tied", type="stop")
                if piece.into_next:
                    ET.SubElement(marks, "tied", type="start")
                if edges and piece is group[0]:
                    ET.SubElement(marks, "tuplet", type="start")
                if edges and piece is group[-1]:
                    ET.SubElement(marks, "tuplet", type="stop")


def _beams(pieces: list[Piece], beat: int) -> list[list[str]]:
    """Beam states per piece and level, joining short notes within a beat."""
    flags = [FLAGS.get(value(p)[0], 0) if p.pitches else 0 for p in pieces]

    def joined(i: int, j: int, level: int) -> bool:
        return (
            0 <= i < len(pieces) and 0 <= j < len(pieces)
            and min(flags[i], flags[j]) >= level
            and pieces[i].start // beat == pieces[j].start // beat
        )

    out = []
    for i in range(len(pieces)):
        states = []
        if joined(i - 1, i, 1) or joined(i, i + 1, 1):
            for level in range(1, flags[i] + 1):
                before, after = joined(i - 1, i, level), joined(i, i + 1, level)
                if before or after:
                    states.append("continue" if before and after else "end" if before else "begin")
                else:
                    states.append("backward hook" if joined(i - 1, i, 1) else "forward hook")
        out.append(states)
    return out
