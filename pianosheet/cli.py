import argparse
import re
import sys
import tempfile
import warnings
from pathlib import Path

from . import audio, beats, click, musicxml, notes, pdf
from .arrange import arrange


def seconds(text: str) -> float:
    """Accepts 75, 75.5 or 1:15."""
    if not re.fullmatch(r"(\d+:)?\d+(\.\d+)?", text):
        raise argparse.ArgumentTypeError(f"not a time: {text}")
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def meter(text: str) -> tuple[int, bool | None]:
    """Beats in a bar, and whether they divide into threes (None: not said)."""
    match = re.fullmatch(r"(\d+)(?:/(2|4|8|16))?", text.strip())
    if match:
        count, unit = int(match[1]), match[2]
        if unit in ("8", "16") and count % 3 == 0 and count > 3:
            count, compound = count // 3, True
        else:
            compound = False if unit else None
        if 2 <= count <= 6:
            return count, compound
    raise argparse.ArgumentTypeError(f"not a supported time signature: {text}")


def ask_meter() -> tuple[str, tuple[int, bool | None]] | None:
    while True:
        text = input("Time signature, e.g. 4/4, 3/4 or 6/8 (Enter: work it out): ").strip()
        if not text:
            return None
        try:
            return text, meter(text)
        except argparse.ArgumentTypeError as error:
            print(error)


def time_list(text: str) -> list[float]:
    times = [seconds(part.strip()) for part in text.split(",")]
    if len(times) < 2 or any(b <= a for a, b in zip(times, times[1:])):
        raise argparse.ArgumentTypeError("give at least two times in increasing order")
    return times


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pianosheet", description="Draft sheet music (PDF) from a local audio or video file of solo piano."
    )
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, help="PDF to write (default: next to the input)")
    p.add_argument("--start", type=seconds, default=0.0, help="start time, e.g. 12.5 or 1:05")
    p.add_argument("--end", type=seconds, help="end time")
    p.add_argument("--meter", "--beats-per-bar", type=meter, metavar="3/4",
                   help="time signature, or just the number of beats in a bar (default: work it out)")
    p.add_argument("--tap", action="store_true",
                   help="play the recording and tap SPACE on the first beat of every bar, to get the bar lines right")
    p.add_argument("--downbeat", type=time_list, metavar="TIME,TIME...",
                   help="the first beat of every bar, as printed by an earlier --tap")
    p.add_argument("--check", action="store_true",
                   help="also write the recording with clicks: high on each bar's first beat, low on the others")
    p.add_argument("--title", help="title on the page (default: the file name)")
    p.add_argument("--musicxml", action="store_true", help="also write a .musicxml file, to correct in MuseScore")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"no such file: {args.input}")
    if args.end is not None and args.end <= args.start:
        parser.error("--end must be after --start")
    if args.tap and args.downbeat:
        parser.error("use either --tap or --downbeat")
    if args.downbeat and (args.downbeat[0] < args.start or (args.end is not None and args.downbeat[-1] > args.end)):
        parser.error("--downbeat must lie between --start and --end")
    output = args.output or args.input.with_suffix(".pdf")
    if output.suffix.lower() != ".pdf":
        output = Path(f"{output}.pdf")
    title = args.title or args.input.stem
    warnings.filterwarnings("ignore", module="torch")  # advice for the models' authors, not for users
    try:
        import soundfile

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            audio.extract(args.input, wav, args.start, args.end)
            samples, rate = soundfile.read(str(wav), dtype="float32", always_2d=True)
            marks = [t - args.start for t in args.downbeat or []]
            if args.tap:
                from . import tap  # needs a Unix terminal

                marks = tap.record(wav)
                if len(marks) < 2:
                    print("Fewer than two taps; nothing written.", file=sys.stderr)
                    return 1
                again = f"--downbeat {','.join(f'{t + args.start:.2f}' for t in marks)}"
                if args.meter is None and (answer := ask_meter()):
                    args.meter = answer[1]
                    again += f" --meter {answer[0]}"
                print(f"To reuse these taps: {again}")
        length = len(samples) / rate
        print(f"Listening to {length:.0f} s of piano...", flush=True)
        count, compound = args.meter or (None, None)
        heard = notes.detect(samples, rate)
        if not heard:
            print("No piano notes found.", file=sys.stderr)
            return 1
        score = arrange(heard, beats.track(samples, rate), count, marks, compound)
        xml = musicxml.to_xml(score, title)
        output.parent.mkdir(parents=True, exist_ok=True)
        pages = pdf.write(output, xml, title, f"about {score.bpm:.0f} beats per minute")
        if args.check:
            check = output.with_suffix(".check.wav")
            click.write(check, samples, rate, score.bars)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (ValueError, OSError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{len(heard)} notes, {score.dropped} left out as too fast to write; {len(score.measures)} bars")
    print(f"Wrote {output} ({pages} page{'s' * (pages > 1)})")
    if args.check:
        print(f"Wrote {check}: the high click should fall on the first beat of every bar")
    if args.musicxml:
        path = output.with_suffix(".musicxml")
        path.write_text(xml, encoding="utf-8")
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
