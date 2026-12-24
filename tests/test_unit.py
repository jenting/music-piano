import random
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import soundfile

from pianosheet import beats, cli, click, hands, musicxml, pdf, score, tap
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
    assert written(result.measures[0].right[0]) == [(0, 24, (72,)), (24, 24, (74,)), (48, 24, (76,)), (72, 24, (77,))]
    assert written(result.measures[0].left[0]) == [(0, 96, ())]


def melody_over_eighths():
    """A half note on top, held while the same hand plays eighths below it."""
    notes = []
    for i in range(8):
        notes.append(Note(1 + i, 1 + i + 0.95, 84))
        notes += [Note(1 + i + j * 0.25, 1 + i + j * 0.25 + 0.23, p) for j, p in enumerate((72, 76, 74, 76))]
    return notes


def test_held_note_gets_its_own_voice():
    result = simple(melody_over_eighths())
    held, moving = result.measures[1].right
    assert written(held) == [(0, 48, (84,)), (48, 48, (84,))]
    assert written(moving)[:4] == [(0, 12, (72,)), (12, 12, (76,)), (24, 12, (74,)), (36, 12, (76,))]
    root = ET.fromstring(musicxml.to_xml(result, "x"))
    stems = {n.find("voice").text: n.find("stem").text for n in root.iter("note") if n.find("stem") is not None}
    assert stems == {"1": "up", "2": "down"}


def test_a_long_bass_is_not_cut_by_the_next_held_note():
    notes = []
    for i in range(8):  # as in Bach's first prelude: C stays down, then E as well
        notes += [Note(1 + i + j * 0.125, 1 + i + 0.95, p) for j, p in enumerate((72, 76))]
        notes += [Note(1 + i + j * 0.125, 1 + i + j * 0.125 + 0.1, p) for j, p in enumerate((79, 84, 88, 79, 84, 88), 2)]
    voices = simple(notes).measures[1].right
    assert written(voices[1])[0] == (0, 48, (72,))


def test_smooth_overlap_is_not_a_second_voice():
    result = simple(tune([72, 74, 76, 77, 79, 77, 76, 74] * 4, step=0.25, length=0.33))
    assert all(len(m.right) == 1 for m in result.measures)


def test_accidentals_count_for_both_voices():
    first = [score.Piece(0, 96, (78,))]
    second = [score.Piece(0, 48, (66,)), score.Piece(48, 48, (77,))]
    whole = score.Score([score.Measure(4, [first, second], [[score.Piece(0, 96)]])], score.QUARTER, 4, 0, False, 120)
    root = ET.fromstring(musicxml.to_xml(whole, "x"))
    assert [n.text for n in root.iter("accidental")] == ["sharp", "sharp", "natural"]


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
    first = [p for p in result.measures[0].right[0] if p.start < 24]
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
            for hand in measure.left + measure.right:
                at = 0
                for piece in hand:
                    assert piece.start == at and piece.length > 0
                    if len(hand) > 1:
                        musicxml.value(piece)  # raises KeyError if no such note value exists
                    at += piece.length
                assert at == measure.beats * result.beat
        ties = [(p.into_next, q.from_before) for m in result.measures for h in m.left + m.right for p, q in zip(h, h[1:])]
        assert all(a == b for a, b in ties)
        assert result.dropped + sum(
            len(p.pitches) for m in result.measures for h in m.left + m.right for p in h if not p.from_before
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


STEADY = np.arange(1, 13, 0.5)
STARTS = np.arange(1, 13, 0.25)


def test_marks_open_bars_despite_loose_timing():
    bars = beats.bars_from_marks([1.08, 2.93, 5.1, 7.05, 8.96], STEADY, STARTS, 4)
    assert [b.beats[0] for b in bars[:5]] == [1, 3, 5, 7, 9]
    assert bars[0].beats == (1, 1.5, 2, 2.5)
    assert bars[-1].end > STARTS.max()


def test_missed_mark_is_filled_in():
    bars = beats.bars_from_marks([1, 3, 7, 9], STEADY, STARTS, 4)
    assert [b.beats[0] for b in bars[:5]] == [1, 3, 5, 7, 9]


def test_notes_before_the_first_mark_become_an_upbeat():
    bars = beats.bars_from_marks([2, 4, 6], STEADY, STARTS, 4)
    assert [len(b.beats) for b in bars[:2]] == [2, 4]
    assert bars[0].beats == (1, 1.5) and bars[0].end == 2


def test_marks_work_without_any_heard_beat():
    bars = beats.bars_from_marks([1, 3, 5], np.array([]), STARTS, 4)
    assert bars[0].beats == (1, 1.5, 2, 2.5)


@pytest.mark.parametrize("marks", [[1.0], [1.0, 1.02]])
def test_one_bar_line_is_not_enough(marks):
    with pytest.raises(ValueError, match="at least two bars"):
        beats.bars_from_marks(marks, STEADY, STARTS, 4)


def test_marks_overrule_what_was_heard():
    times = 1 + 0.5 * np.arange(24)
    notes = tune([72, 74, 76, 77] * 6)
    result = arrange(notes, pulse(times, times[::4]), 4, [2.0, 4.0, 6.0])
    assert [m.beats for m in result.measures[:3]] == [2, 4, 4]


def test_random_marks_always_make_full_bars():
    for seed in range(30):
        rng = random.Random(seed)
        notes = [Note(t, t + 0.3, rng.randint(30, 90)) for t in np.cumsum([1] + [rng.uniform(0.06, 0.7) for _ in range(40)])]
        times = np.arange(1, 25, 0.5)
        marks = np.cumsum([rng.uniform(0.5, 4)] + [rng.uniform(0.3, 4) for _ in range(5)]).tolist()
        result = arrange(notes, pulse(times, times[::4]), rng.choice([None, 2, 3, 4]), marks)
        edges = [t for b in result.bars for t in b.beats]
        assert all(a < b for a, b in zip(edges, edges[1:]))
        for m in result.measures:
            assert {sum(p.length for p in v) for v in m.right + m.left} == {m.beats * result.beat}


@pytest.mark.parametrize("text, value", [
    ("3", (3, None)), ("4/4", (4, False)), ("6/8", (2, True)), ("12/8", (4, True)), ("3/8", (3, False)), ("2/2", (2, False)),
])
def test_meter(text, value):
    assert cli.meter(text) == value


@pytest.mark.parametrize("text", ["1/4", "9", "x", "4/5", "7/8"])
def test_bad_meter(text):
    with pytest.raises(cli.argparse.ArgumentTypeError):
        cli.meter(text)


def test_given_six_eight_is_written_as_six_eight():
    times = 1 + 0.75 * np.arange(16)
    result = arrange(tune([72, 74, 76] * 14, step=0.25), pulse(times, times[::2]), 2, None, True)
    root = ET.fromstring(musicxml.to_xml(result, "x"))
    assert (root.findtext(".//time/beats"), root.findtext(".//time/beat-type")) == ("6", "8")


def keys_at(presses):
    """A keyboard and a clock: each entry is (time, key)."""
    clock, queue = [-0.5], list(presses)

    def read():
        clock[0] += 0.01
        return queue.pop(0)[1] if queue and queue[0][0] <= clock[0] else ""

    return read, lambda: clock[0]


def test_taps_are_timed_and_can_be_undone():
    read, now = keys_at([(1, " "), (2, " "), (2.1, " "), (3, " "), (3.5, "\x7f"), (4, " "), (5, "q"), (6, " ")])
    assert tap.collect(read, now, 10) == pytest.approx([1, 2, 4], abs=0.02)


def test_slightly_early_first_tap_counts():
    read, now = keys_at([(-0.2, " "), (2, " ")])
    assert tap.collect(read, now, 3) == pytest.approx([0, 2], abs=0.02)


def test_clicks_fall_on_beats(tmp_path):
    bars = [beats.Bar((0.5,), 1.0), beats.Bar((1.0, 1.5), 2.0)]
    click.write(tmp_path / "c.wav", np.zeros((3 * 8000, 2)), 8000, bars)
    sound, _ = soundfile.read(tmp_path / "c.wav")
    level = [np.abs(sound[int(t * 8000) : int(t * 8000) + 400]).max() for t in (0.2, 0.5, 1.0, 1.5)]
    assert level[0] == 0 and level[1] == pytest.approx(level[3], abs=0.02) and level[2] > 1.5 * level[1]


@pytest.mark.parametrize("options", [
    ["--tap", "--downbeat", "1,2"], ["--downbeat", "5"], ["--downbeat", "3,2"], ["--downbeat", "1,9", "--end", "5"],
])
def test_bad_marks(options):
    with pytest.raises(SystemExit):
        cli.main([__file__, *options])
