<p align="center">
  <img src="docs/hero.svg" alt="A piano waveform above the staff notation pianosheet wrote from it" width="100%">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-4d9aff" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/output-PDF%20%2B%20MusicXML-4d9aff" alt="Writes PDF and MusicXML">
  <img src="https://img.shields.io/badge/runs-100%25%20locally-4d9aff" alt="Runs locally">
  <img src="https://img.shields.io/badge/piano-solo%20only-4d9aff" alt="Solo piano only">
</p>

**Turn a solo piano video or recording into sheet music you can print, or correct in MuseScore.**
Give it an audio or video file. It finds the notes, splits them between the hands, and writes the bars.

```sh
pianosheet my-recording.mp4
```

## Why pianosheet

- 🎹 **Real piano notation.** A grand staff with key and time signature, beams, triplets and ties. A melody held over moving notes gets its own voice.
- 🎯 **Notes you can trust.** 98% of the notes it wrote were right, measured on 21 recordings.
- 🥁 **Tap the bars yourself.** Press space on each first beat while the recording plays, when the player speeds up and slows down too much to follow.
- 👂 **Check it by ear.** `--check` adds clicks to the recording, so you can hear whether the bar lines are right.
- 🔒 **Your recordings stay with you.** Everything runs on your computer. No account, no upload.
- 📏 **Honest numbers.** The results below include the bad ones.

## See it work

The Prelude in A-flat, BWV 862, played by Kimiko Ishizaka ([CC0 recording](https://commons.wikimedia.org/wiki/File:Kimiko_Ishizaka_-_Bach_-_Well-Tempered_Clavier,_Book_1_-_33_Prelude_No._17_in_A-flat_major,_BWV_862.ogg)). Fully automatic, nothing corrected:

![The first nine bars of the prelude as written by pianosheet](docs/example.png)

Compared with a published score, 173 of the 174 notes in the first 13 bars are there, at the right place in the right bar. One note is missing, one is extra, and four are given to the wrong hand.

This is close to the best case: the playing is steady. Free, romantic playing comes out much worse, see [How good is it?](#how-good-is-it)

## Quick start

You need Python 3.10 or newer. ffmpeg is included. The download is about 1 GB, mostly PyTorch.

```sh
python3 -m venv pianosheet-env
pianosheet-env/bin/pip install --upgrade pip   # older versions of pip cannot install one of the parts
pianosheet-env/bin/pip install git+https://github.com/jenting/music-piano
pianosheet-env/bin/pianosheet my-recording.mp4
```

This writes `my-recording.pdf`. The first run also downloads the beat model (78 MB). On an Apple Silicon Mac, one minute of music takes about 20 seconds. Without a GPU, expect about the length of the recording.

## Get a better score in three steps

1. **Tell it the time signature** if you know it: `--meter 3/4`.
2. **Tap the bars and listen back.**
   ```sh
   pianosheet my-recording.mp4 --tap --check
   ```
   Press space on the first beat of every bar, then type the time signature. In the `.check.wav` file, the high click should land on beat 1.
3. **Fix the rest** in MuseScore or another notation program: add `--musicxml`.

Your taps need not be perfect. They are moved onto the notes, and a bar you miss is filled in. The command prints your taps, so you can reuse them without tapping again.

## How good is it?

Measured on the first minute of 21 competition recordings, from Bach to Rachmaninoff, against published scores:

| | |
|---|---|
| Written notes that are right | **98%** |
| Notes in the score that were found | **95%** |
| Right hand or left hand | **88%** |
| Key signature | **20 of 21** |
| Beats per bar | 12 of 21 |
| Notes at the right place in the bar | 54% (from 11% to 100%) |

**So: trust the notes, check the rhythm.** Steady playing comes out well. In ballades and other free playing, bar lines and note values are often wrong.

Tapping helps. On 14 of these recordings, the share of notes at the right place in the bar rose from 49% to **65%**.

<details>
<summary>How these were measured</summary>

- Recordings are from [MAESTRO](https://magenta.tensorflow.org/datasets/maestro), scores from [ASAP](https://github.com/fosfrancesco/asap-dataset). Neither is part of this repository.
- None of the 21 was used to adjust these results. They were used to decide whether separate voices for held notes were worth keeping, which does not change the numbers in the table.
- The beat model was trained on many of these pieces, so for this test it was replaced by versions that had not seen the piece in question. The note model was trained on MAESTRO, so its numbers may be somewhat optimistic.
- A piece may be written in doubled or halved note values, for example 2/4 instead of 2/2. That counts as right.
- Tapping was simulated: the true bar lines, about 0.06 s off, with 5% missing and the time signature given. The 14 recordings are those not used to adjust tapping.
- The example above is not one of the 21. Another performance of the same prelude was used during development.

</details>

## Options

| Option | What it does |
|---|---|
| `--start`, `--end` | Only part of the file, e.g. `--start 0:30 --end 1:45` |
| `--meter` | Time signature, e.g. `3/4` or `6/8`, if it was guessed wrong |
| `--tap` | Play the recording and tap space on each bar's first beat |
| `--downbeat` | Bar start times, if you already know them, e.g. `0:01,0:03.2,0:05.4` |
| `--check` | Also write the recording with clicks on the beats |
| `--musicxml` | Also write a file that notation programs can edit |
| `--title` | Title on the page |
| `-o` | Where to write the PDF |

While tapping: Backspace undoes, `q` finishes early. Use speakers or wired headphones, because Bluetooth delay shifts the taps.

## How it works

```mermaid
flowchart LR
    A[Audio or video] --> B[Find notes<br/>Transkun]
    B --> C[Find beats and bars<br/>Beat This! or your taps]
    C --> D[Split hands and voices,<br/>choose note values]
    D --> E[PDF, MusicXML<br/>Verovio]
```

## Limits

- **Solo piano only.** No singing or other instruments.
- It writes a **draft**. Read it next to the recording before you rely on it.
- At most two voices per hand. A note that only the pedal keeps sounding is written short.
- No dynamics, pedal marks, slurs, fingering or key changes. Fast trills and ornaments are simplified.
- It only listens. The picture in a video is not used.
- Tested on an Apple Silicon Mac. `--tap` needs a macOS or Linux terminal.

Please use it on your own playing or on recordings you have the right to use. It reads local files and does not download videos.

## Development

```sh
git clone https://github.com/jenting/music-piano && cd music-piano
python3 -m venv .venv && .venv/bin/pip install --upgrade pip
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

Found a recording it gets badly wrong? [Open an issue](https://github.com/jenting/music-piano/issues) with the command you ran and what you expected.

Playing guitar instead? See [music-guitar](https://github.com/jenting/music-guitar).

## Thanks

[Transkun](https://github.com/Yujia-Yan/Transkun), [Beat This!](https://github.com/CPJKU/beat_this), [Verovio](https://www.verovio.org), the MAESTRO and ASAP datasets, and Kimiko Ishizaka for giving Bach recordings to everyone.

## License

[MIT](LICENSE)
