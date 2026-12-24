# 🎹 pianosheet

**Turn a solo piano video or recording into sheet music (PDF).**
繁體中文說明在[下方](#中文說明).

```console
$ pianosheet my-recording.mp4
668 notes, 15 left out as too fast to write; 51 bars
Wrote my-recording.pdf (2 pages)
```

You get a grand staff with treble and bass clefs, key and time signature, beams, triplets and ties.
Everything runs on your own computer; your recording is never uploaded.

## Install

Python 3.10 or newer. The download is about 1 GB, mostly PyTorch.

```console
$ python3 -m venv .venv && source .venv/bin/activate
$ pip install --upgrade pip   # older versions of pip cannot install one of the parts
$ pip install git+https://github.com/jenting/music-piano
```

The first run also downloads the beat model (78 MB). Tested on an Apple Silicon Mac, where a
one-minute recording takes about 20 seconds. Without a GPU, expect about the length of the recording.

## Use

| Option | What it does |
|---|---|
| `--start 0:30 --end 1:45` | only this part |
| `--beats-per-bar 3` | set the meter if it was guessed wrong (6/8 has 2) |
| `--title "My song"` | title on the page |
| `--musicxml` | also write a file you can correct in MuseScore |
| `-o score.pdf` | where to write |

## How good is it?

Measured on the first minute of 7 competition recordings (Bach, Beethoven, Chopin, Liszt,
Rachmaninoff) against the published scores. None of them was used to build or adjust this tool.

| | |
|---|---|
| Written notes that are right | 98% |
| Notes in the score that were found | 95% |
| Notes given to the right hand/left hand correctly | 91% |
| Key signature | 7 of 7 |
| Notes at the right place in the bar | 65% (from 23% to 100%) |

**So: trust the notes, check the rhythm.** Steady playing comes out well. With a lot of rubato, bar
lines can be wrong for a whole piece. In 3 of the 7 pieces the number of beats per bar was not found.
A piece may also be written in doubled or halved note values, which the table counts as right.

Known limits:

- Solo piano only. No singing or other instruments.
- Each hand is written as one voice, so a melody held over moving notes looks shorter than it is.
- No dynamics, pedal, slurs, fingering or key changes. Fast trills and ornaments are simplified.
- It only listens; the picture in a video is not used.

## How it works

1. [Transkun](https://github.com/Yujia-Yan/Transkun) hears which keys are struck.
2. [Beat This!](https://github.com/CPJKU/beat_this) finds beats and likely bar lines.
3. This project picks the meter and key, splits the hands, and turns seconds into note values.
4. [Verovio](https://www.verovio.org) engraves the page.

Please only transcribe recordings you have the right to use. The test recordings and scores came
from [MAESTRO](https://magenta.tensorflow.org/datasets/maestro) and
[ASAP](https://github.com/fosfrancesco/asap-dataset); they are not part of this repository.

For guitar, see [music-guitar](https://github.com/jenting/music-guitar).

## 中文說明

把**鋼琴獨奏**的影片或錄音轉成可列印的五線譜 PDF。全程在自己的電腦上執行，不會上傳錄音。

```console
$ python3 -m venv .venv && source .venv/bin/activate
$ pip install --upgrade pip   # older versions of pip cannot install one of the parts
$ pip install git+https://github.com/jenting/music-piano
$ pianosheet 我的錄音.mp4
```

- 拍號猜錯時，用 `--beats-per-bar 3` 指定每小節幾拍（6/8 請填 2）。
- 想自己修改，加上 `--musicxml`，再用 MuseScore 開啟。
- **音高很可靠，節奏要檢查。** 在 7 段沒用來調整過的錄音上，寫出的音 98% 正確，但只有 65%
  落在小節內正確的位置。速度自由的演奏最容易出錯。

## License

MIT
