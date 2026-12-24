import random
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pianosheet import beats, cli, hands, musicxml, pdf, score
from pianosheet.arrange import arrange
from pianosheet.notes import Note


def pulse(times, opens):
    curve = np.full(int(max(times) * 50) + 50, 0.05)
    for t in opens:
        curve[round(t * 50)] = 0.95
    return beats.Pulse(np.asarray(times, dtype=float), curve)


def tune(pitches, step=0.5, length=0.45):
    return [Note(1 + i * step, 1 + i * step + length, p) for i, p in enumerate(pitches)]


def simple(notes, bars=4, per=4, step=0.5, count=None):
    times = 1 + step * np.arange(bars * per)
    return arrange(notes, pulse(times, times[::per]), count)


def written(pieces):
    return [(p.start, p.length, p.pitches) for p in pieces]


def test_quarter_notes_fill_a_bar():
    result = simple(tune([72, 74, 76, 77] * 4))
    assert result.count == 4 and result.beat == score.QUARTER and len(result.measures) == 4
    assert written(result.measures[0].right) == [(0, 24, (72,)), (24, 24, (74,)), (48, 24, (76,)), (72, 24, (77,))]
    assert written(result.measures[0].left) == [(0, 96, ())]


def test_three_beats_per_bar_is_found():
    times = 1 + 0.5 * np.arange(24)
    assert arrange(tune([72, 74, 76] * 8), pulse(times, times[::3])).count == 3


def test_given_count_wins():
    assert simple(tune([72, 74, 76, 77] * 4), count=2).count == 2


def test_upbeat_becomes_a_short_first_bar():
    times = 1 + 0.5 * np.arange(13)
    result = arrange(tune([67] + [72, 74, 76, 77] * 3), pulse(times, times[1::4]))
    assert [m.beats for m in result.measures] == [1, 4, 4, 4]
    root = ET.fromstring(musicxml.to_xml(result, "x"))
    assert [m.get("number") for m in root.iter("measure")] == ["0", "1", "2", "3"]


def test_triplets():
    result = simple(tune([72, 74, 76] * 8 + [72], step=1 / 6), bars=4)
    first = [p for p in result.measures[0].right if p.start < 24]
    assert result.beat == score.DOTTED or all(p.triplet and p.length == 8 for p in first)


def test_mostly_thirds_reads_as_compound_meter():
    result = simple(tune([72, 74, 76] * 16, step=1 / 6), per=2, bars=8)
    root = ET.fromstring(musicxml.to_xml(result, "x"))
    assert (root.findtext(".//time/beats"), root.findtext(".//time/beat-type")) == ("6", "8")


def test_repair_drops_extra_and_fills_missing_beats():
    steady = np.arange(12) * 0.5
    assert np.allclose(beats.repair(np.insert(steady, 5, 2.2)), steady)
    assert np.allclose(beats.repair(np.delete(steady, 5)), steady)


def test_one_wrong_downbeat_does_not_shift_the_bars():
    opening = np.full(32, 0.05)
    opening[::4] = 0.9
    opening[9], opening[8] = 0.9, 0.1
    bars = beats.make_bars(np.arange(32) * 0.5, opening)
    assert [len(b.beats) for b in bars] == [4] * 8


def test_hands_share_a_wide_chord():
    assert hands.split([[Note(0, 1, p) for p in (36, 43, 72, 76)]]) == [2]


def test_hands_never_stretch_too_far():
    groups = hands.chords([Note(i, i + 1, p) for i in range(5) for p in (40, 47, 64, 72, 79)])
    for group, k in zip(groups, hands.split(groups)):
        for part in (group[:k], group[k:]):
            assert not part or part[-1].pitch - part[0].pitch <= 17


@pytest.mark.parametrize("tonic, fifths", [(0, 0), (7, 1), (2, 2), (5, -1), (3, -3), (8, -4)])
def test_major_keys(tonic, fifths):
    scale = [0, 4, 7, 0, 2, 4, 5, 7, 9, 11, 0]
    assert score.find_key(tune([60 + tonic + p for p in scale])) == (fifths, False)


@pytest.mark.parametrize("pitch, fifths, minor, name", [
    (60, 0, False, ("C", 0, 4)), (66, 1, False, ("F", 1, 4)), (70, -1, False, ("B", -1, 4)),
    (68, 0, True, ("G", 1, 4)), (59, -6, False, ("C", -1, 4)), (60, 7, False, ("B", 1, 3)),
])
def test_spelling(pitch, fifths, minor, name):
    assert score.spell(pitch, fifths, minor) == name


def test_random_music_always_makes_full_valid_bars():
    """Whatever comes in, each hand's written values add up and nothing written is unplayable notation."""
    for seed in range(40):
        rng = random.Random(seed)
        notes, t = [], 1.0
        while t < 13:
            for _ in range(rng.choice([1, 1, 2, 4])):
                notes.append(Note(t, t + rng.uniform(0.05, 3), rng.randint(21, 108)))
            t += rng.choice([0.05, 0.12, 0.167, 0.25, 0.5, 0.5, 1.7])
        times = np.cumsum([1.0] + [rng.uniform(0.35, 0.65) for _ in range(24)])
        result = arrange(notes, pulse(times, times[:: rng.choice([2, 3, 4])]))
        for measure in result.measures:
            for hand in (measure.left, measure.right):
                at = 0
                for piece in hand:
                    assert piece.start == at and piece.length > 0
                    if len(hand) > 1:
                        musicxml.value(piece)  # raises KeyError if no such note value exists
                    at += piece.length
                assert at == measure.beats * result.beat
        ties = [(p.into_next, q.from_before) for m in result.measures for h in (m.left, m.right) for p, q in zip(h, h[1:])]
        assert all(a == b for a, b in ties)
        assert result.dropped + sum(
            len(p.pitches) for m in result.measures for h in (m.left, m.right) for p in h if not p.from_before
        ) == len(notes)


def test_accidental_is_written_once_per_bar():
    xml = ET.fromstring(musicxml.to_xml(simple(tune([60, 61, 61, 60] + [60, 64, 67, 72] * 3)), "x"))
    signs = [n.findtext("accidental") for n in xml.find(".//measure").iter("note") if n.find("pitch") is not None]
    assert signs == [None, "sharp", None, "natural"]


@pytest.mark.parametrize("title", ["Plain", "樂興之時", "Café", "\U0001F3B9"])
def test_pdf(tmp_path, title):
    path = tmp_path / "x.pdf"
    assert pdf.write(path, musicxml.to_xml(simple(tune([72, 74, 76, 77] * 4)), title), title) == 1
    assert path.read_bytes().startswith(b"%PDF")


def test_too_few_beats_is_an_error():
    with pytest.raises(ValueError, match="no steady beat"):
        arrange(tune([60, 62]), beats.Pulse(np.array([1.0]), np.zeros(100)))


@pytest.mark.parametrize("text, value", [("75", 75), ("1:15", 75), ("0:07.5", 7.5)])
def test_seconds(text, value):
    assert cli.seconds(text) == value


@pytest.mark.parametrize("argv", [["missing.mp4"], [__file__, "--start", "5", "--end", "2"]])
def test_bad_arguments(argv):
    with pytest.raises(SystemExit):
        cli.main(argv)


def test_unreadable_file_is_reported(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    assert cli.main([str(bad)]) == 1
    assert "cannot decode" in capsys.readouterr().err
    assert not (tmp_path / "bad.pdf").exists()
