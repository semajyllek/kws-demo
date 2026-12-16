/* dwconv: the encoder's depthwise temporal conv, y[c][t] = b[c] + sum_j w[c][j] * x[c][t + j] (as torch conv1d). */
#ifndef DWCONV_H
#define DWCONV_H

/* Depthwise conv over C channels, channel-major: x [C][t_in], w [C][k], b [C], y [C][t_in - k + 1]; NEON when it fits. */
void dwconv(const float *x, const float *w, const float *b, int C, int k, int t_in, float *y);

/* The same conv in plain C (no intrinsics): the reference and the fallback on targets without NEON. */
void dwconv_scalar(const float *x, const float *w, const float *b, int C, int k, int t_in, float *y);

#define DWCONV_MAX_T 64 /* longest [cache | x] (k - 1 + n frames) dwconv_stream accepts */

/* The streaming block's conv on [cache | x] without building it: cache [C][k - 1], x [C][n] -> y [C][n] (as dwconv),
 * skip [C][n] = frames skip_start .. skip_start + n - 1 of [cache | x], new_cache [C][k - 1] = its last k - 1 frames. */
void dwconv_stream(const float *cache, const float *x, const float *w, const float *b, int C, int k, int n,
                   int skip_start, float *y, float *skip, float *new_cache);

#endif
