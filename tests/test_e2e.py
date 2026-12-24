"""Runs the real models on a synthesized piano-like sound inside a real video file."""
import subprocess
import xml.etree.ElementTree as ET

import imageio_ffmpeg
import numpy as np
import pytest
import soundfile

from pianosheet import cli

pytestmark = pytest.mark.e2e
RATE = 44100
# Low notes only: the model does not take high synthesized tones for a piano.
TUNE = [48, 43, 45, 40, 41, 43, 48, 47, 45, 43, 41, 43]


def tone(pitch, seconds, rng):
    """Slightly stretched, detuned partials that fade in two stages, a hammer knock and a damper."""
    t = np.arange(int((seconds + 0.3) * RATE)) / RATE
    base = 440 * 2 ** ((pitch - 69) / 12)
    wave = 0.1 * rng.normal(size=len(t)) * np.exp(-t * 90)
    for k in range(1, 16):
        fade = 0.7 * np.exp(-t * (2 + 0.5 * k)) + 0.3 * np.exp(-t * (0.4 + 0.08 * k))
        for detune in (0.9998, 1.0003):
            partial = base * k * np.sqrt(1 + 4e-4 * k * k) * detune
            wave += np.sin(2 * np.pi * partial * t + rng.uniform(0, 6)) * fade / k**1.6 / 2
    return 0.1 * wave * np.where(t > seconds, np.exp(-(t - seconds) * 25), 1)


def test_video_to_pdf(tmp_path):
    sound = np.zeros(int(14 * RATE))
    rng = np.random.default_rng(0)
    for i, pitch in enumerate(TUNE):
        part = tone(pitch, 0.95, rng)
        at = (1 + i) * RATE
        sound[at : at + len(part)] += part
    wav, video = tmp_path / "a.wav", tmp_path / "tune.mp4"
    soundfile.write(wav, sound, RATE)
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=5",
         "-i", str(wav), "-shortest", "-pix_fmt", "yuv420p", str(video)], check=True)

    assert cli.main([str(video), "--musicxml"]) == 0

    assert (tmp_path / "tune.pdf").read_bytes().startswith(b"%PDF")
    root = ET.parse(tmp_path / "tune.musicxml").getroot()
    heard = []
    for note in root.iter("note"):
        if note.find("pitch") is not None and not any(t.get("type") == "stop" for t in note.iter("tie")):
            step = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[note.findtext("pitch/step")]
            pitch = step + int(note.findtext("pitch/alter") or 0) + 12 * (int(note.findtext("pitch/octave")) + 1)
            assert note.findtext("staff") == "2"
            heard.append(pitch)
    assert heard == TUNE
    assert root.findtext(".//key/fifths") == "0"


def test_silence(tmp_path, capsys):
    soundfile.write(tmp_path / "quiet.wav", np.zeros(5 * RATE), RATE)
    assert cli.main([str(tmp_path / "quiet.wav")]) == 1
    assert "No piano notes" in capsys.readouterr().err
