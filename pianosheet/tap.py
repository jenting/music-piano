"""Play a recording and collect the times at which the user taps the space bar."""
import contextlib
import os
import select
import sys
import termios
import time
import tty
from collections.abc import Callable, Iterator
from pathlib import Path

MIN_GAP = 0.25  # seconds; closer presses are key bounce or a double hit
EARLY = 0.3  # seconds; a tap this long before the sound starts still marks its first beat


class Player:
    """Plays a WAV file and knows which moment of it is being heard."""

    def __init__(self, wav: Path):
        import sounddevice
        import soundfile

        self._samples, self._rate = soundfile.read(str(wav), dtype="float32", always_2d=True)
        self._next = 0
        self._origin: float | None = None  # stream time at which sample 0 is heard
        # The default block is so small that Python cannot keep up and playback stalls.
        self._stream = sounddevice.OutputStream(
            samplerate=self._rate,
            channels=self._samples.shape[1],
            callback=self._fill,
            blocksize=1024,
            latency=0.2,
        )

    def _fill(self, out, frames, when, status) -> None:
        block = self._samples[self._next : self._next + frames]
        out[: len(block)] = block
        out[len(block) :] = 0
        # Recomputed every block, so a dropout does not shift later taps.
        self._origin = when.outputBufferDacTime - self._next / self._rate
        self._next += frames

    def __enter__(self) -> "Player":
        self._stream.start()
        return self

    def __exit__(self, *_) -> None:
        self._stream.abort()
        self._stream.close()

    def position(self) -> float:
        """Seconds into the recording; negative before sound starts."""
        return -1.0 if self._origin is None else self._stream.time - self._origin

    @property
    def length(self) -> float:
        return len(self._samples) / self._rate


@contextlib.contextmanager
def _single_keys() -> Iterator[Callable[[], str]]:
    """Yields a function returning the next key, or '' if none arrives within 10 ms."""
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)

    def read() -> str:
        ready, _, _ = select.select([fd], [], [], 0.01)
        return os.read(fd, 1).decode("latin-1") if ready else ""

    try:
        tty.setcbreak(fd)
        yield read
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, saved)


def collect(read: Callable[[], str], position: Callable[[], float], length: float, show=lambda taps, now: None) -> list[float]:
    """Space or Enter taps, Backspace removes the last tap, q finishes early."""
    taps: list[float] = []
    while (now := position()) < length:
        key = read()
        if key in (" ", "\n", "\r"):
            now = position()
            if now >= -EARLY and (not taps or now - taps[-1] >= MIN_GAP):
                taps.append(max(now, 0.0))
        elif key in ("\x7f", "\b") and taps:
            taps.pop()
        elif key == "q":
            break
        show(taps, now)
    return taps


def record(wav: Path) -> list[float]:
    if not sys.stdin.isatty():
        raise ValueError("--tap needs an interactive terminal")
    try:
        player = Player(wav)
    except Exception as error:  # PortAudio raises its own types when no output device exists
        raise ValueError(f"cannot play audio: {error}") from error

    def show(taps, now):
        print(f"\r  {max(now, 0):6.1f} / {player.length:.1f} s   taps: {len(taps):<4}", end="", flush=True)

    print("Tap SPACE on the first beat of every bar. Backspace: undo, q: finish early.")
    with _single_keys() as read:
        for count in (3, 2, 1):
            print(f"\r  starting in {count} ", end="", flush=True)
            time.sleep(1)
        while read():  # ignore keys pressed during the countdown
            pass
        with player:
            taps = collect(read, player.position, player.length, show)
    print()
    return taps
