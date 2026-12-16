# Model and image licence

The files in `models/` and `docs/models/` (the three encoders, their browser versions and the `.kwd` detectors, including the smaller English sizes in `en/S16` and `en/W48`)
and the diatom images in `docs/diatoms/` are licensed under
**Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**:
https://creativecommons.org/licenses/by-nc/4.0/

You may use, share and adapt them for non-commercial purposes, with attribution. Commercial use is not licensed. Some
of the training data and speech synthesis voices behind these models are themselves licensed for research or
non-commercial use only (see below), so no commercial licence can be offered for these files.

The code in `c/`, `scripts/` and `docs/` is under the MIT licence in the repository root. The font in `docs/fonts/` is
under the SIL Open Font License (`docs/fonts/OFL.txt`).

The diatom images are darkfield micrographs simulated by the author's own diatom generator; no photographs are in
them.

## Training data and attribution

The encoders were trained by distillation from a phone recogniser, on speech with noise and room reverberation added.
The detectors were trained on synthetic speech of each phrase, six recordings of one speaker (for the Mandarin 硅藻
detectors, six takes of two held-out synthetic voices instead), and speech and noise that does not contain the phrase.
Each `diatom` and `硅藻` sized detector also learned the other phrases of its set as things not to detect.

| source | licence | used for |
|---|---|---|
| LibriSpeech (Panayotov et al., OpenSLR 12) | CC BY 4.0 | English encoder; negatives; calibration |
| Mozilla Common Voice 19 (en, es) and 27 (zh) | CC0 | encoders; negatives; the `francisco` recordings |
| Multilingual LibriSpeech, Spanish (OpenSLR 94) | CC BY 4.0 | Spanish negatives; calibration |
| AISHELL-1 (OpenSLR 33), AISHELL-3 (OpenSLR 93), THCHS-30 (OpenSLR 18) | Apache 2.0; AISHELL-1 and THCHS-30 are described by their publishers as free for academic use | Mandarin encoder |
| HI-MIA (OpenSLR 85) | Apache 2.0 | the `你好米雅` recordings |
| MUSAN (OpenSLR 17) | CC BY 4.0 and per-file CC licences | noise augmentation |
| RIRS_NOISES, simulated room responses (OpenSLR 28) | Apache 2.0 | reverberation augmentation |
| DEMAND (Zenodo 1227121) | CC BY 4.0 / CC BY-SA 3.0 | calibration noise |
| facebook/wav2vec2-lv-60-espeak-cv-ft | Apache 2.0 | the teacher the encoders were distilled from |
| Piper voices (rhasspy/piper-voices), several fine-tuned from the lessac voice | the lessac data is research-only | synthetic speech |
| Kokoro-82M (hexgrad) | Apache 2.0 | synthetic speech |
| macOS system voices | Apple: personal, non-commercial use | the `oye lumen` recordings |
