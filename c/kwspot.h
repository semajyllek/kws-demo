/* kwspot: on-device keyword spotting in C.
 *
 * Feed 16 kHz mono float audio in 80 ms chunks (KWS_CHUNK samples). One streaming encoder pass per chunk (ONNX,
 * via onnxruntime's C API) is shared by every loaded phrase; each phrase then runs its own small head over the last
 * 1.28 s of encoder features and reports a probability. A detection starts when the probability reaches the
 * phrase's calibrated threshold; steps within 1.5 s of the previous above-threshold step belong to the same
 * detection.
 *
 * Detectors built with the sound-alike veto (.kwd layout 2) also run a small phone decoder for the phrase over the
 * encoder's phone posteriors. A step's probability then counts only if the decoder heard the phrase's phones nearby
 * (or the head alone is very confident), and is reported 3 steps (0.24 s) later; a vetoed step reports 0.
 *
 *   char err[256];
 *   const char *dets[] = {"hey_lumen.kwd"};
 *   kws_spotter *sp = kws_open(NULL, dets, 1, 1, err, sizeof err);   (NULL: the detector's own encoder)
 *   kws_result res[1];
 *   while (read 1280 samples into chunk)
 *       if (kws_process(sp, chunk, res) == 0 && res[0].fired) ...
 *   kws_close(sp);
 *
 * Not thread-safe per spotter; use one spotter per audio stream.
 */
#ifndef KWSPOT_H
#define KWSPOT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KWS_SAMPLE_RATE 16000
#define KWS_CHUNK 1280 /* 80 ms */
#define KWS_ENCODER_PREFIX "encoder-" /* encoder file name: prefix + first 12 hex of its sha256 + ".onnx" */

typedef struct kws_spotter kws_spotter;

typedef struct {
    const char *phrase; /* owned by the spotter */
    float probability;  /* 0 until 1.28 s of audio has been heard; with the veto, the step 3 chunks back */
    int fired;          /* 1 on the first step of a detection */
} kws_result;

/* Load n detector files (.kwd) and the encoder they were built for. Each detector records its encoder's sha256, so
 * encoder_onnx is normally NULL: the encoder is then found from the first detector, as
 * KWS_ENCODER_PREFIX + 12 hex digits of that sha256 + ".onnx", beside the detector or one directory up. A path given
 * instead overrides the search. Either way every detector's recorded sha256 must match the encoder file.
 * threads: onnxruntime intra-op threads (1 is enough).
 * Returns NULL on failure, with a message in err. */
kws_spotter *kws_open(const char *encoder_onnx, const char *const *detector_paths, int n, int threads,
                      char *err, size_t errlen);

/* Consume one chunk of KWS_CHUNK samples; write one result per phrase (in load order) to out.
 * Returns 0, or -1 on an onnxruntime error. */
int kws_process(kws_spotter *sp, const float *chunk, kws_result *out);

/* Forget all audio heard so far (the encoder hears silence before the next chunk). */
void kws_reset(kws_spotter *sp);

int kws_num_phrases(const kws_spotter *sp);
const char *kws_phrase(const kws_spotter *sp, int i);
double kws_threshold(const kws_spotter *sp, int i);
void kws_set_threshold(kws_spotter *sp, int i, double threshold);

void kws_close(kws_spotter *sp);

#ifdef __cplusplus
}
#endif
#endif
