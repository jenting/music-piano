import argparse
import re
import sys
import tempfile
import warnings
from pathlib import Path

from . import audio, beats, musicxml, notes, pdf
from .arrange import arrange


def seconds(text: str) -> float:
    """Accepts 75, 75.5 or 1:15."""
    if not re.fullmatch(r"(\d+:)?\d+(\.\d+)?", text):
        raise argparse.ArgumentTypeError(f"not a time: {text}")
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pianosheet", description="Draft sheet music (PDF) from a local audio or video file of solo piano."
    )
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, help="PDF to write (default: next to the input)")
    p.add_argument("--start", type=seconds, default=0.0, help="start time, e.g. 12.5 or 1:05")
    p.add_argument("--end", type=seconds, help="end time")
    p.add_argument("--beats-per-bar", type=int, choices=range(2, 7), metavar="2-6",
                   help="counted beats in a bar; 6/8 has 2 (default: work it out)")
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
        length = len(samples) / rate
        print(f"Listening to {length:.0f} s of piano...", flush=True)
        heard = notes.detect(samples, rate)
        if not heard:
            print("No piano notes found.", file=sys.stderr)
            return 1
        score = arrange(heard, beats.track(samples, rate), args.beats_per_bar)
        xml = musicxml.to_xml(score, title)
        output.parent.mkdir(parents=True, exist_ok=True)
        pages = pdf.write(output, xml, title, f"about {score.bpm:.0f} beats per minute")
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{len(heard)} notes, {score.dropped} left out as too fast to write; {len(score.measures)} bars")
    print(f"Wrote {output} ({pages} page{'s' * (pages > 1)})")
    if args.musicxml:
        path = output.with_suffix(".musicxml")
        path.write_text(xml, encoding="utf-8")
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
