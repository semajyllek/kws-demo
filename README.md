# Keyword spotting on the device, in English, Spanish and Mandarin

A small C program that listens to a microphone and fires when it hears a keyword. Everything runs locally: 80 ms of
audio goes in, it's processed in under a millisecond on a laptop CPU, and nothing leaves the machine.

**Try it:** https://semajyllek.github.io/kws-demo/ . Touch the word and say "diatom", and a diatom floats onto
the screen. Say "diatom small" or "diatom large" for another size, or switch to 中文 and say 硅藻, 硅藻小号 or
硅藻大号. The listening runs in your browser, in WebAssembly; about 21 MB downloads the first time. The other phrases are at
https://semajyllek.github.io/kws-demo/phrases.html .

This repo has the listener (in C, and its port to the browser) and sixteen prebuilt detectors (plus smaller versions of the seven English ones). The system that builds a
detector for a new phrase isn't included: it takes the phrase's spelling and six recordings of someone saying it, and
trains offline.

| language | phrases |
|---|---|
| English | diatom, diatom small, diatom medium, diatom large; hey lumen; zorbixmus, melchizar |
| Spanish | francisco, oye lumen |
| Mandarin | 硅藻, 硅藻小号, 硅藻中号, 硅藻大号; 你好米雅, 你好小鹿, 人口变化 |

### Invented words

zorbixmus and melchizar aren't words, which is the point: a detector needs only the spelling and six recordings. On
25 more recordings of zorbixmus that it never saw, it caught all 25. Neither fired on any of my other recordings
(the diatom phrases, "computer", "serious" and others). zorbixmus also fires on "zorbix" alone, the front of the word.

### The diatom page

Four detectors listen at once. If "diatom small", "diatom medium" or "diatom large" fires, that's the size; if more
than one fires, the most confident wins, and nothing else counts for 1.5 s. If only "diatom" fires and no size follows
within 1.2 s, the diatom is medium. The English diatom detectors were each built from six of my recordings; on four
more of each that they never saw, all 16 gave the right size.

The Mandarin ones (硅藻 and its sizes) were built from six synthetic takes each (two Kokoro voices held out of the
detectors' training data), with no human recordings. On 24 takes each from six other held-out synthetic voices, 93 of
96 gave the right size. Synthetic voices are easier than people, so expect it to do worse with a real speaker, and
plain 硅藻 is only two syllables. The diatom images are darkfield micrographs simulated by my diatom generator.

### Smaller models (English)

English also comes in two smaller sizes, switchable on both pages ("small" and "tiny"). Each has its own encoder, a
narrower network distilled from the full one, and its own copy of all seven English detectors, built the same way
from the same recordings. A detector only works with the encoder it was built for.

| size | encoder (C) | encoder (browser) | detector | ms per 80 ms, C / browser | diatom sizes right | other takes caught |
|---|---|---|---|---|---|---|
| full (B16) | 20.5 MB | 21.4 MB | 1.1 MB | 0.80 / 7.6 | 16 / 16 | 87 / 87 |
| small (S16) | 1.6 MB | 2.4 MB | 0.29 MB | 0.23 / 1.3 | 15 / 16 | 86 / 87 |
| tiny (W48) | 0.44 MB | 1.3 MB | 0.12 MB | 0.15 / 0.6 | 15 / 16 | 86 / 87 |

Speeds are on an M-series MacBook, one thread. "Other takes caught" counts my held-out recordings of each English
phrase (41 zorbixmus, 6 melchizar, 10 of each diatom phrase) caught by their own detector; none of the sizes fired
on the sound-alikes ("computer", "serious", "siri", "alexa" and others). The smaller sizes each miss one "diatom
large" (the small one also made one stray zorbixmus between takes). The browser encoders are bigger than the C ones
because they carry the front end's 0.8 MB of tables that the C program computes when it loads.

## Try it

You need CMake and a C compiler: the Xcode command line tools on macOS, or `build-essential` on Linux.

```bash
bash scripts/fetch_deps.sh          # downloads onnxruntime 1.31.1 and miniaudio into third_party/
cmake -S c -B build -DORT_DIR=third_party/onnxruntime-osx-arm64-1.31.1   # use the folder fetch_deps.sh printed
cmake --build build -j

./build/kws listen models/en/*.kwd       # English: say "hey lumen"
./build/kws listen models/es/*.kwd       # Spanish: "francisco" or "oye lumen"
./build/kws listen models/zh/*.kwd       # Mandarin: 硅藻 (and sizes), 你好米雅, 你好小鹿 or 人口变化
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
`docs/models/`: the same detectors, with encoders converted for onnxruntime-web (about 21 MB each). The smaller English
models are in `models/en/S16/` and `models/en/W48/` (each folder: its encoder and the seven English detectors).

| language | file | size | what |
|---|---|---|---|
| English | [`encoder-8ae6ee78612d.onnx`](https://github.com/semajyllek/kws-demo/raw/main/models/en/encoder-8ae6ee78612d.onnx) | 20.5 MB | encoder, shared by the language's detectors |
| English | [`diatom.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom.kwd) | 1.1 MB | detector: diatom |
| English | [`diatom_large.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom_large.kwd) | 1.1 MB | detector: diatom large |
| English | [`diatom_medium.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom_medium.kwd) | 1.1 MB | detector: diatom medium |
| English | [`diatom_small.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/diatom_small.kwd) | 1.1 MB | detector: diatom small |
| English | [`hey_lumen.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/hey_lumen.kwd) | 1.1 MB | detector: hey lumen |
| English | [`melchizar.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/melchizar.kwd) | 1.1 MB | detector: melchizar |
| English | [`zorbixmus.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/en/zorbixmus.kwd) | 1.1 MB | detector: zorbixmus |
| Spanish | [`encoder-c2036d3c1133.onnx`](https://github.com/semajyllek/kws-demo/raw/main/models/es/encoder-c2036d3c1133.onnx) | 20.5 MB | encoder, shared by the language's detectors |
| Spanish | [`francisco.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/es/francisco.kwd) | 1.1 MB | detector: francisco |
| Spanish | [`oye_lumen.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/es/oye_lumen.kwd) | 1.1 MB | detector: oye lumen |
| Mandarin | [`encoder-179b09f22b3e.onnx`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/encoder-179b09f22b3e.onnx) | 20.6 MB | encoder, shared by the language's detectors |
| Mandarin | [`硅藻.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/%E7%A1%85%E8%97%BB.kwd) | 1.1 MB | detector: 硅藻 |
| Mandarin | [`硅藻大号.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/%E7%A1%85%E8%97%BB%E5%A4%A7%E5%8F%B7.kwd) | 1.1 MB | detector: 硅藻大号 |
| Mandarin | [`硅藻中号.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/%E7%A1%85%E8%97%BB%E4%B8%AD%E5%8F%B7.kwd) | 1.1 MB | detector: 硅藻中号 |
| Mandarin | [`硅藻小号.kwd`](https://github.com/semajyllek/kws-demo/raw/main/models/zh/%E7%A1%85%E8%97%BB%E5%B0%8F%E5%8F%B7.kwd) | 1.1 MB | detector: 硅藻小号 |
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

## Licence

The code in `c/`, `scripts/` and `docs/` is MIT. The models in `models/` and `docs/models/`, and the diatom images in
`docs/diatoms/`, are CC BY-NC 4.0, non-commercial: see
[`models/LICENSE.md`](models/LICENSE.md), which also credits the training data. onnxruntime (MIT) and miniaudio
(public domain or MIT-0) are downloaded by `scripts/fetch_deps.sh` and keep their own licences. The Rubik Microbe
font in `docs/fonts/` is under the SIL Open Font License (`docs/fonts/OFL.txt`).
