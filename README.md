# Keyword spotting on the device, in English, Spanish and Mandarin

A small C program that listens to a microphone and fires when it hears a keyword. Everything runs locally: 80 ms of
audio goes in, it's processed in under a millisecond on a laptop CPU, and nothing leaves the machine.

**Try it:** https://semajyllek.github.io/kws-demo/ . Touch the word and say "diatom", and a diatom floats onto
the screen. Say "diatom small" or "diatom large" for another size. The listening runs in your browser, in
WebAssembly; about 21 MB downloads the first time. The other phrases are at
https://semajyllek.github.io/kws-demo/phrases.html .

This repo has the listener (in C, and its port to the browser) and ten prebuilt detectors. The system that builds a
detector for a new phrase isn't included: it takes the phrase's spelling and six recordings of someone saying it, and
trains offline.

| language | phrases |
|---|---|
| English | diatom, diatom small, diatom medium, diatom large; hey lumen |
| Spanish | francisco, oye lumen |
| Mandarin | 你好米雅, 你好小鹿, 人口变化 |

### The diatom page

Four detectors listen at once. If "diatom small", "diatom medium" or "diatom large" fires, that's the size. If only
"diatom" fires and no size follows within 1.2 s, the diatom is medium. The diatom detectors were each built from six
of my recordings; on four more of each that they never saw, all 16 gave the right size. The diatom images are
darkfield micrographs simulated by my diatom generator.

## Try it

You need CMake and a C compiler: the Xcode command line tools on macOS, or `build-essential` on Linux.

```bash
bash scripts/fetch_deps.sh          # downloads onnxruntime 1.31.1 and miniaudio into third_party/
cmake -S c -B build -DORT_DIR=third_party/onnxruntime-osx-arm64-1.31.1   # use the folder fetch_deps.sh printed
cmake --build build -j

./build/kws listen models/en/*.kwd       # English: say "hey lumen"
./build/kws listen models/es/*.kwd       # Spanish: "francisco" or "oye lumen"
./build/kws listen models/zh/*.kwd       # Mandarin: 你好米雅, 你好小鹿 or 人口变化
```

Each detection prints one line, `seconds TAB phrase TAB probability`, for example `8.96	oye lumen	1.000`. Stop with
Ctrl-C.

| option | what it does |
|---|---|
| `--on 'COMMAND'` | run a shell command on every detection, with `KWS_PHRASE` and `KWS_PROBABILITY` set |
| `--on 'PHRASE=COMMAND'` | run it only for that phrase (repeat `--on` for several) |
| `--threshold X` | 0 to 1; higher gives fewer false alarms and more misses. Each detector's own threshold gives about 0.5 false alarms per hour of speech |
| `--device N` | which microphone; `./build/kws devices` lists them |
| `--wav FILE` | read a 16 kHz mono wav instead of the microphone |

For example, `./build/kws listen models/en/hey_lumen.kwd --on 'say "yes?"'` answers you on macOS.

A detector finds its language's encoder by file name, so keep each `.kwd` beside its `encoder-*.onnx`.

On Windows, download `onnxruntime-win-x64-1.31.1.zip` from onnxruntime's GitHub releases and unzip it into
`third_party/`. Put `miniaudio.h` (v0.11.21) in `third_party/miniaudio/`. Then run
`cmake -S c -B build -DORT_DIR=third_party/onnxruntime-win-x64-1.31.1` and `cmake --build build --config Release`.

### In your own program

The build also makes `build/libkwspot.a`, the detector without the microphone, and `c/kwspot.h` is its whole API.
Call `kws_open()` with the detector files, then `kws_process()` once per 80 ms (1280 samples) of 16 kHz mono float
audio. Each call reports every phrase's probability and whether it just fired. Link onnxruntime too.

## Models

Every model, for the C program. A detector needs its language's encoder beside it. The browser versions are in
`docs/models/`: the same detectors, with encoders converted for onnxruntime-web (about 21 MB each).

| language | file | size | what |
|---|---|---|---|
| English | [`encoder-8ae6ee78612d.onnx`](https://github.com/semajyllek/kws-demo/raw/main/models/en/encoder-8ae6ee78612d.onnx) | 20.5 MB | encoder, shared by the language's detectors |
| English | [`diatom.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom.kwd) | 1.1 MB | detector: diatom |
| English | [`diatom_large.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom_large.kwd) | 1.1 MB | detector: diatom large |
| English | [`diatom_medium.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom_medium.kwd) | 1.1 MB | detector: diatom medium |
| English | [`diatom_small.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom_small.kwd) | 1.1 MB | detector: diatom small |
| English | [`hey_lumen.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/hey_lumen.kwd) | 1.1 MB | detector: hey lumen |
| Spanish | [`encoder-c2036d3c1133.onnx`](https://github.com/semajyllek/kws-demo/raw/main/models/es/encoder-c2036d3c1133.onnx) | 20.5 MB | encoder, shared by the language's detectors |
| Spanish | [`francisco.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/es/francisco.kwd) | 1.1 MB | detector: francisco |
| Spanish | [`oye_lumen.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/es/oye_lumen.kwd) | 1.1 MB | detector: oye lumen |
| Mandarin | [`encoder-179b09f22b3e.onnx`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/encoder-179b09f22b3e.onnx) | 20.6 MB | encoder, shared by the language's detectors |
| Mandarin | [`人口变化.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/%E4%BA%BA%E5%8F%A3%E5%8F%98%E5%8C%96.kwd) | 1.1 MB | detector: 人口变化 |
| Mandarin | [`你好小鹿.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/%E4%BD%A0%E5%A5%BD%E5%B0%8F%E9%B9%BF.kwd) | 1.1 MB | detector: 你好小鹿 |
| Mandarin | [`你好米雅.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/%E4%BD%A0%E5%A5%BD%E7%B1%B3%E9%9B%85.kwd) | 1.1 MB | detector: 你好米雅 |

## Files

| path | what |
|---|---|
| `c/kwspot.c`, `c/kwspot.h` | the detector: runs the encoder through onnxruntime, the per-phrase heads, the veto and the trigger |
| `c/dwconv.c`, `c/dwconv_op.c` | the encoder's streaming depthwise convolution, in C, as an onnxruntime custom op |
| `c/kws_main.c`, `c/mic.c`, `c/run.c`, `c/wav.c` | the `kws` program: microphone, commands, wav input |
| `models/<language>/` | that language's encoder and its phrases' detectors |
| `scripts/fetch_deps.sh` | downloads onnxruntime and miniaudio |
| `docs/` | the website (GitHub Pages): the diatom page (`index.html`, `diatom.js`, `cutout.js`), the phrase page (`phrases.html`, `phrases.js`) and the browser listener (`worker.js`, `detector.js`, `capture.js`), which runs the same detectors in JavaScript and the encoders on onnxruntime-web |
| `docs/diatoms/` | the 150 diatom images, 50 per size |

## How well it works

Each phrase was compared with openWakeWord, the strongest open-source keyword spotter we tested. Both systems used
the same test clips and the same number of false alarms, and openWakeWord's threshold was tuned on the test set itself,
which favours it. openWakeWord was trained with its own published recipe, adapted to Spanish and Mandarin with the
same voices and sound-alike words we used. The table counts clips missed, clean / with noise / far from the
microphone:

| phrase | test clips | this repo | openWakeWord |
|---|---|---|---|
| hey lumen | 206 synthetic | 2 / 5 / 22 | 8 / 8 / 34 |
| francisco | 50 real speakers | 1 / 0 / 2 | 20 / 23 / 22 |
| oye lumen | 208 synthetic | 19 / 18 / 47 | 66 / 55 / 95 |
| 人口变化 | 200 real speakers | 17 / 15 / 24 | 85 / 91 / 112 |
| 你好米雅 | 13,620 real (HI-MIA) | 1,503 | 4,207 |
| 你好小鹿 | 104 synthetic | 0 / 0 / 0 | 0 / 0 / 2 |

Every detector was trained from six recordings of one speaker and tested on other people. Noise is mixed in at
10 dB; far adds real room reverberation and noise at 5 dB.

## How it works

1. **Features.** Each 80 ms of audio becomes 64 log-mel bands every 10 ms.
2. **Encoder** (one per language, 20 MB at int8). A stack of 18 convolutional blocks, trained to recognise the
   language's speech sounds, turns the features into one vector every 20 ms. It looks 160 ms ahead.
3. **Head** (one per phrase, 1.1 MB). A small network reads the last 1.28 s of encoder vectors and gives the
   probability that the phrase was just said.
4. **Veto** (English). A small decoder follows the phrase's speech sounds through the encoder's output, and a detection
   counts only if it heard them in order. That halves the sound-alike words that get through.
5. **Decision.** Fire when the probability passes the phrase's threshold, then ignore the next 1.5 s.

The encoder runs on onnxruntime, with its depthwise convolutions in hand-written C (`c/dwconv.c`). The head and the
veto are plain C (`c/kwspot.c`).

## Licence

The code in `c/`, `scripts/` and `docs/` is MIT. The models in `models/` and `docs/models/`, and the diatom images in
`docs/diatoms/`, are CC BY-NC 4.0, non-commercial: see
[`models/LICENSE.md`](models/LICENSE.md), which also credits the training data. onnxruntime (MIT) and miniaudio
(public domain or MIT-0) are downloaded by `scripts/fetch_deps.sh` and keep their own licences. The Rubik Microbe
font in `docs/fonts/` is under the SIL Open Font License (`docs/fonts/OFL.txt`).
