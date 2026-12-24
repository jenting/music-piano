"""Decode the sound of any audio or video file."""
import subprocess
from pathlib import Path

import imageio_ffmpeg

SAMPLE_RATE = 44100


def extract(source: Path, target: Path, start: float = 0.0, end: float | None = None) -> None:
    """Write source's sound as a stereo WAV file."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y"]
    if start:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-t", str(end - start)]
    cmd += ["-i", str(source.resolve()), "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE), str(target)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"cannot decode audio from {source}: {result.stderr.strip()}")
