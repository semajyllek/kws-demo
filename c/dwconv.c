/* dwconv: see dwconv.h. The streaming encoder emits 4 frames per chunk, so one channel's outputs fill one NEON vector. */
#include "dwconv.h"

#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define DW_NEON 1
#endif

/* One channel's outputs in plain C. */
static void channel_scalar(const float *x, const float *w, float b, int k, int t_out, float *y) {
    for (int t = 0; t < t_out; t++) {
        float acc = b;
        for (int j = 0; j < k; j++) acc += w[j] * x[t + j];
        y[t] = acc;
    }
}

/* Plain-C conv over all channels (dwconv.h). */
void dwconv_scalar(const float *x, const float *w, const float *b, int C, int k, int t_in, float *y) {
    int t_out = t_in - k + 1;
    for (int c = 0; c < C; c++) channel_scalar(x + c * t_in, w + c * k, b[c], k, t_out, y + c * t_out);
}

#ifdef DW_NEON
/* Four channels of 4 outputs each; four independent accumulators hide the FMA latency. */
static void block4_neon(const float *x, const float *w, const float *b, int k, int t_in, float *y) {
    float32x4_t a0 = vdupq_n_f32(b[0]), a1 = vdupq_n_f32(b[1]), a2 = vdupq_n_f32(b[2]), a3 = vdupq_n_f32(b[3]);
    for (int j = 0; j < k; j++) {
        a0 = vfmaq_n_f32(a0, vld1q_f32(x + j), w[j]);
        a1 = vfmaq_n_f32(a1, vld1q_f32(x + t_in + j), w[k + j]);
        a2 = vfmaq_n_f32(a2, vld1q_f32(x + 2 * t_in + j), w[2 * k + j]);
        a3 = vfmaq_n_f32(a3, vld1q_f32(x + 3 * t_in + j), w[3 * k + j]);
    }
    vst1q_f32(y, a0), vst1q_f32(y + 4, a1), vst1q_f32(y + 8, a2), vst1q_f32(y + 12, a3);
}

/* All channels at t_out == 4: blocks of four, then any leftover channels in plain C. */
static void dwconv4_neon(const float *x, const float *w, const float *b, int C, int k, int t_in, float *y) {
    int c = 0;
    for (; c + 4 <= C; c += 4) block4_neon(x + c * t_in, w + c * k, b + c, k, t_in, y + c * 4);
    for (; c < C; c++) channel_scalar(x + c * t_in, w + c * k, b[c], k, 4, y + c * 4);
}
#endif

/* m channels of [cache | x] laid out one after another in buf, t_in = k - 1 + n frames each. */
static void join(const float *cache, const float *x, int m, int k, int n, float *buf) {
    for (int i = 0; i < m; i++) {
        memcpy(buf + i * (k - 1 + n), cache + i * (k - 1), (size_t)(k - 1) * sizeof(float));
        memcpy(buf + i * (k - 1 + n) + k - 1, x + i * n, (size_t)n * sizeof(float));
    }
}

/* The skip frames and the next cache of m joined channels, read back out of buf. */
static void split(const float *buf, int m, int k, int n, int skip_start, float *skip, float *new_cache) {
    for (int i = 0; i < m; i++) {
        memcpy(skip + i * n, buf + i * (k - 1 + n) + skip_start, (size_t)n * sizeof(float));
        memcpy(new_cache + i * (k - 1), buf + i * (k - 1 + n) + n, (size_t)(k - 1) * sizeof(float));
    }
}

/* join() for the shipped shape (k = 15, n = 4): constant sizes, so the copies compile to vector moves. */
static void join_15_4(const float *cache, const float *x, int m, float *buf) {
    for (int i = 0; i < m; i++) {
        memcpy(buf + i * 18, cache + i * 14, 14 * sizeof(float));
        memcpy(buf + i * 18 + 14, x + i * 4, 4 * sizeof(float));
    }
}

/* split() for the shipped shape (k = 15, n = 4). */
static void split_15_4(const float *buf, int m, int skip_start, float *skip, float *new_cache) {
    for (int i = 0; i < m; i++) {
        memcpy(skip + i * 4, buf + i * 18 + skip_start, 4 * sizeof(float));
        memcpy(new_cache + i * 14, buf + i * 18 + 4, 14 * sizeof(float));
    }
}

/* The streaming conv (dwconv.h), four channels at a time through a small buffer on the stack. */
void dwconv_stream(const float *cache, const float *x, const float *w, const float *b, int C, int k, int n,
                   int skip_start, float *y, float *skip, float *new_cache) {
    float buf[4 * DWCONV_MAX_T];
    int shipped = k == 15 && n == 4;
    for (int c = 0; c < C; c += 4) {
        int m = C - c < 4 ? C - c : 4;
        if (shipped) join_15_4(cache + c * 14, x + c * 4, m, buf);
        else join(cache + c * (k - 1), x + c * n, m, k, n, buf);
        dwconv(buf, w + c * k, b + c, m, k, k - 1 + n, y + c * n);
        if (shipped) split_15_4(buf, m, skip_start, skip + c * 4, new_cache + c * 14);
        else split(buf, m, k, n, skip_start, skip + c * n, new_cache + c * (k - 1));
    }
}

/* The conv over all channels (dwconv.h): NEON at 4 outputs per channel, plain C otherwise. */
void dwconv(const float *x, const float *w, const float *b, int C, int k, int t_in, float *y) {
#ifdef DW_NEON
    if (t_in - k + 1 == 4) {
        dwconv4_neon(x, w, b, C, k, t_in, y);
        return;
    }
#endif
    dwconv_scalar(x, w, b, C, k, t_in, y);
}
