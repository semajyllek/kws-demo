/* kwspot: see kwspot.h. Per 80 ms chunk:
 *   encoder  one onnxruntime run; its cache outputs ("<name>_out") become the next run's inputs
 *   feature  the chunk's 4 encoder frames averaged into one 80 ms feature
 *   head     LayerNorm over the last F features -> Linear(F*D, H) -> GELU -> Linear(H, H) -> GELU -> Linear(H, 1)
 *            -> sigmoid (exact-erf GELU, LayerNorm eps 1e-5)
 *   veto     (layout-2 detectors) a decoder follows the phrase's phones through the encoder's phone log posteriors;
 *            step t's probability counts only if the decoder's confidence reached tau_s in steps t-12 .. t+3 or the
 *            probability is >= tau_hi, so step t is decided at step t+3
 *   trigger  fired on the first above-threshold step more than 18 steps (1.5 s) after the previous one
 *   int8     (flag KWD_INT8_HEAD) the heads' Linear weights are int8 per output row with float32 scales, dequantized
 *            at load
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L /* setenv */
#endif
#include "kwspot.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dwconv_op.h"
#include "onnxruntime_c_api.h"
#include "sha256.h"

#define REFRACTORY_STEPS 18
#define GATE_BACK 12
#define GATE_FWD 3
#define SCORE_TEMP 10.0
#define LN_EPS 1e-5
#define MAX_IO 64
#define KWD_INT8_HEAD 0x100u /* version-field flag; the layout version is the low byte */

/* The sound-alike veto: a segment-chain decoder over phone frames and the last steps' probabilities and decoder
 * confidences. */
typedef struct {
    double tau_s, tau_hi, alpha, blank_bias;
    int V, R, N, W;
    double *log_prior;                         /* [V] */
    int32_t *phone, *dmin, *dmax, *cap, *prev; /* [R] */
    int32_t *last;                             /* [N] */
    double *bonus;                             /* [N] */
    double *E;                                 /* [W][V] last W frames' emissions, oldest first */
    double *D, *Dn;                            /* [R][W + 1] chain scores at boundaries b - W .. b; Dn scratch */
    double *pk, *pb, *g, *e;                   /* scratch: [W + 1] x 3, [V] */
    int seen;                                  /* boundaries that exist, capped at W + 1 */
    float p_hist[GATE_FWD + 1];
    double s_hist[GATE_BACK + GATE_FWD + 1];
    int n_hist;
} veto;

typedef struct {
    float *ln_w, *ln_b, *w1, *b1, *w2, *b2, *w3, b3; /* Linear weights row-major (out, in) */
} head_weights;

typedef struct {
    char *phrase;
    double threshold;
    veto *veto; /* NULL: the head alone */
    int frames, dim, hidden;
    head_weights w;
    long last_hit; /* step of the last above-threshold step, -1 if none */
} phrase_head;

struct kws_spotter {
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *opts;
    OrtCustomOpDomain *ops; /* kws.ops: the encoder's streaming depthwise conv (dwconv_op.h) */
    OrtSession *session;
    OrtMemoryInfo *mem;
    size_t n_in, n_out;
    char *in_names[MAX_IO], *out_names[MAX_IO];
    float *in_bufs[MAX_IO]; /* [0] = chunk, then the caches */
    size_t in_len[MAX_IO];  /* elements */
    OrtValue *in_vals[MAX_IO];
    int state_out[MAX_IO]; /* input i (>= 1) is refreshed from output state_out[i] */
    int hidden_out, logp_out, dim, hidden_frames, n_phones;
    float *ring; /* window_len features, ring-buffered */
    int window_len, ring_pos, ring_fill;
    long k; /* steps consumed - 1 */
    phrase_head *heads;
    int n_heads;
    float *x, *h1, *h2; /* scratch */
};

/* ---------------------------------------------------------------- helpers */
static int fail(char *err, size_t errlen, const char *msg, const char *detail) {
    if (err && errlen) snprintf(err, errlen, "%s%s%s", msg, detail ? ": " : "", detail ? detail : "");
    return -1;
}

static int ort_ok(const OrtApi *api, OrtStatus *st, char *err, size_t errlen) {
    if (!st) return 0;
    fail(err, errlen, "onnxruntime", api->GetErrorMessage(st));
    api->ReleaseStatus(st);
    return -1;
}

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else { /* subnormal: normalize */
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) man <<= 1, exp--;
            bits = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* ---------------------------------------------------------------- .kwd detector files */
typedef struct {
    const unsigned char *p, *end;
} reader;

static int take(reader *r, void *dst, size_t n) {
    if ((size_t)(r->end - r->p) < n) return -1;
    memcpy(dst, r->p, n);
    r->p += n;
    return 0;
}

static float *take_halves(reader *r, size_t n) {
    float *out = malloc(n * sizeof(float));
    if (!out || (size_t)(r->end - r->p) < 2 * n) return free(out), NULL;
    for (size_t i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, r->p + 2 * i, 2);
        out[i] = half_to_float(h);
    }
    r->p += 2 * n;
    return out;
}

/* rows x cols int8 weights then rows float32 scales -> float weights, w = (float)q * scale. */
static float *take_q8(reader *r, size_t rows, size_t cols) {
    size_t n = rows * cols;
    float *out = malloc(n * sizeof(float));
    if (!out || (size_t)(r->end - r->p) < n + 4 * rows) return free(out), NULL;
    for (size_t i = 0; i < rows; i++) {
        float scale;
        memcpy(&scale, r->p + n + 4 * i, 4);
        for (size_t j = 0; j < cols; j++) out[i * cols + j] = (float)(int8_t)r->p[i * cols + j] * scale;
    }
    r->p += n + 4 * rows;
    return out;
}

static void *take_array(reader *r, size_t n, size_t size) {
    void *out = malloc(n ? n * size : 1);
    if (!out || take(r, out, n * size)) return free(out), NULL;
    return out;
}

static void free_veto(veto *v) {
    if (!v) return;
    free(v->log_prior), free(v->phone), free(v->dmin), free(v->dmax), free(v->cap), free(v->prev), free(v->last);
    free(v->bonus), free(v->E), free(v->D), free(v->Dn), free(v->pk), free(v->pb), free(v->g), free(v->e), free(v);
}

static void veto_reset(veto *v) {
    memset(v->E, 0, (size_t)v->W * v->V * sizeof(double));
    for (size_t i = 0; i < (size_t)v->R * (v->W + 1); i++) v->D[i] = -INFINITY;
    v->seen = 1;
    v->n_hist = 0;
}

static veto *load_veto(reader *r) {
    veto *v = calloc(1, sizeof *v);
    uint32_t V, R, N;
    if (!v || take(r, &v->tau_s, 8) || take(r, &v->tau_hi, 8) || take(r, &v->alpha, 8) || take(r, &v->blank_bias, 8) ||
        take(r, &V, 4) || !(v->log_prior = take_array(r, V, 8)) || take(r, &R, 4) || R == 0)
        return free_veto(v), NULL;
    int32_t *rows = take_array(r, (size_t)R * 5, 4);
    if (!rows || take(r, &N, 4) || N == 0 || !(v->last = take_array(r, N, 4)) || !(v->bonus = take_array(r, N, 8)))
        return free(rows), free_veto(v), NULL;
    v->V = V, v->R = R, v->N = N, v->W = 0;
    v->phone = malloc(R * 4), v->dmin = malloc(R * 4), v->dmax = malloc(R * 4), v->cap = malloc(R * 4);
    v->prev = malloc(R * 4);
    for (uint32_t i = 0; i < R; i++) {
        v->phone[i] = rows[5 * i], v->dmin[i] = rows[5 * i + 1], v->dmax[i] = rows[5 * i + 2];
        v->cap[i] = rows[5 * i + 3], v->prev[i] = rows[5 * i + 4];
        if (v->dmax[i] > v->W) v->W = v->dmax[i];
    }
    free(rows);
    for (uint32_t i = 0; i < R; i++)
        if (v->phone[i] < 0 || v->phone[i] >= (int)V || v->dmin[i] < 1 || v->prev[i] >= (int)i) return free_veto(v), NULL;
    for (uint32_t i = 0; i < N; i++)
        if (v->last[i] < 0 || v->last[i] >= (int)R) return free_veto(v), NULL;
    size_t n = (size_t)v->W + 1;
    v->E = malloc((size_t)v->W * V * sizeof(double)), v->D = malloc(R * n * sizeof(double));
    v->Dn = malloc(R * sizeof(double)), v->pk = malloc(n * sizeof(double)), v->pb = malloc(n * sizeof(double));
    v->g = malloc(n * sizeof(double)), v->e = malloc(V * sizeof(double));
    veto_reset(v);
    return v;
}

/* One frame of phone log posteriors -> the best log-ratio of a keyword occurrence ending at it. */
static double veto_push(veto *v, const float *logp) {
    int V = v->V, W = v->W, n = W + 1;
    double mx = -INFINITY;
    for (int c = 0; c < V; c++) {
        v->e[c] = (double)logp[c] - v->alpha * v->log_prior[c] + (c == 0 ? v->blank_bias : 0.0);
        if (v->e[c] > mx) mx = v->e[c];
    }
    if (W > 1) memmove(v->E, v->E + V, (size_t)(W - 1) * V * sizeof(double));
    for (int c = 0; c < V; c++) v->E[(size_t)(W - 1) * V + c] = v->e[c] - mx;
    if (v->seen < n) v->seen++;
    v->pb[0] = 0;
    for (int x = 0; x < W; x++) v->pb[x + 1] = v->pb[x] + v->E[(size_t)x * V];
    for (int r = 0; r < v->R; r++) {
        int k = v->phone[r];
        v->pk[0] = 0;
        for (int x = 0; x < W; x++) v->pk[x + 1] = v->pk[x] + v->E[(size_t)x * V + k];
        double run = -INFINITY, best = -INFINITY;
        /* a from W down to 0: run = max of g[m] over m in (a, W] (m = W excluded for cap rows) */
        for (int a = W; a >= 0; a--) {
            int lag = W - a;
            if (a < W && lag >= v->dmin[r] && lag <= v->dmax[r] && a >= n - v->seen) {
                /* the previous row's chain at boundary a: held (shifted) D, i.e. D[prev][a + 1] before the shift */
                double dp = v->prev[r] < 0 ? 0.0 : v->D[(size_t)v->prev[r] * n + a + 1];
                double s = dp - v->pk[a] + v->pb[W] + run;
                if (s > best) best = s;
            }
            double g = v->pk[a] - v->pb[a];
            if (!(a == W && v->cap[r])) run = g > run ? g : run;
            if (lag >= v->dmax[r]) break;
        }
        v->Dn[r] = best;
    }
    for (int r = 0; r < v->R; r++) {
        memmove(v->D + (size_t)r * n, v->D + (size_t)r * n + 1, (size_t)W * sizeof(double));
        v->D[(size_t)r * n + W] = v->Dn[r];
    }
    double out = -INFINITY;
    for (int i = 0; i < v->N; i++) {
        double s = v->Dn[v->last[i]] + v->bonus[i];
        if (s > out) out = s;
    }
    return out;
}

static double confidence(double lr) {
    if (lr < -700) lr = -700;
    if (lr > 700) lr = 700;
    return 1.0 / (1.0 + exp(-lr / SCORE_TEMP));
}

static void free_weights(head_weights *w) {
    free(w->ln_w), free(w->ln_b), free(w->w1), free(w->b1), free(w->w2), free(w->b2), free(w->w3);
}

/* One head's arrays (ln_w ln_b w1 b1 w2 b2 w3 b3: float16, or with q8 the Linear weights int8 per row + float32
 * scales) into w; nonzero if truncated (w's arrays then freed). */
static int load_weights(reader *r, size_t fd, uint32_t hidden, int q8, head_weights *w) {
    float *b3;
    w->ln_w = take_halves(r, fd), w->ln_b = take_halves(r, fd);
    w->w1 = q8 ? take_q8(r, hidden, fd) : take_halves(r, hidden * fd), w->b1 = take_halves(r, hidden);
    w->w2 = q8 ? take_q8(r, hidden, hidden) : take_halves(r, (size_t)hidden * hidden), w->b2 = take_halves(r, hidden);
    w->w3 = q8 ? take_q8(r, 1, hidden) : take_halves(r, hidden), b3 = take_halves(r, 1);
    if (!w->ln_w || !w->ln_b || !w->w1 || !w->b1 || !w->w2 || !w->b2 || !w->w3 || !b3) {
        free_weights(w), free(b3);
        memset(w, 0, sizeof *w);
        return 1;
    }
    w->b3 = b3[0];
    free(b3);
    return 0;
}

static int load_head(const char *path, const char *encoder_sha, phrase_head *ph, char *err, size_t errlen) {
    FILE *f = fopen(path, "rb");
    if (!f) return fail(err, errlen, "can't open detector", path);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(size);
    if (!buf || fread(buf, 1, size, f) != (size_t)size) return fclose(f), free(buf), fail(err, errlen, "can't read", path);
    fclose(f);
    reader r = {buf, buf + size};
    char magic[4], sha[65] = {0};
    uint32_t version, frames, dim, hidden, len;
    int bad = take(&r, magic, 4) || memcmp(magic, "KWD1", 4) || take(&r, &version, 4) ||
              (version & ~(0xffu | KWD_INT8_HEAD)) || (version & 0xffu) < 1 || (version & 0xffu) > 2 ||
              take(&r, &frames, 4) || take(&r, &dim, 4) || take(&r, &hidden, 4) || take(&r, &ph->threshold, 8) ||
              take(&r, sha, 64) || take(&r, &len, 4);
    if (bad) return free(buf), fail(err, errlen, "not a KWD1 detector file", path);
    int q8 = (version & KWD_INT8_HEAD) != 0;
    version &= 0xffu;
    if (strcmp(sha, encoder_sha) != 0) return free(buf), fail(err, errlen, "calibrated for a different encoder", path);
    ph->phrase = calloc(len + 1, 1);
    if (take(&r, ph->phrase, len) || take(&r, &len, 4) || (size_t)(r.end - r.p) < len)
        return free(buf), fail(err, errlen, "truncated detector file", path);
    r.p += len; /* calibration record: informational */
    ph->frames = frames, ph->dim = dim, ph->hidden = hidden, ph->last_hit = -1;
    size_t fd = (size_t)frames * dim;
    if (load_weights(&r, fd, hidden, q8, &ph->w))
        return free(buf), fail(err, errlen, "truncated detector weights", path);
    ph->veto = NULL;
    if (version >= 2 && !(ph->veto = load_veto(&r)))
        return free(buf), fail(err, errlen, "bad veto section in detector file", path);
    free(buf);
    return 0;
}

static void free_head(phrase_head *ph) {
    free(ph->phrase), free_weights(&ph->w), free_veto(ph->veto);
}

/* ---------------------------------------------------------------- head */
/* The probability that counts at a decided step: p if the decoder's window max reached tau_s or p >= tau_hi (the
 * bypass); else 0. */
static float gate_step(const veto *v, float p, double smax) {
    return smax >= v->tau_s || (double)p >= v->tau_hi ? p : 0.0f;
}

/* Dot product with 8 independent float accumulators, so the compiler can vectorize it (SIMD) without -ffast-math. */
static float dot(const float *a, const float *b, int n) {
    float acc[8] = {0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; j++) acc[j] += a[i + j] * b[i + j];
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

static void linear_gelu(const float *w, const float *b, const float *in, int n_in, int n_out, float *out) {
    for (int o = 0; o < n_out; o++) out[o] = gelu(b[o] + dot(w + (size_t)o * n_in, in, n_in));
}

/* Probability of head w for the last ph->frames features of the ring (chronological order). */
static float head_forward(kws_spotter *sp, const phrase_head *ph, const head_weights *w) {
    int F = ph->frames, D = ph->dim;
    size_t n = (size_t)F * D;
    for (int t = 0; t < F; t++) { /* oldest first */
        int slot = (sp->ring_pos - F + t + 2 * sp->window_len) % sp->window_len;
        memcpy(sp->x + (size_t)t * D, sp->ring + (size_t)slot * D, D * sizeof(float));
    }
    double mean = 0, var = 0;
    for (size_t i = 0; i < n; i++) mean += sp->x[i];
    mean /= n;
    for (size_t i = 0; i < n; i++) var += (sp->x[i] - mean) * (sp->x[i] - mean);
    double inv = 1.0 / sqrt(var / n + LN_EPS);
    for (size_t i = 0; i < n; i++) sp->x[i] = (float)((sp->x[i] - mean) * inv) * w->ln_w[i] + w->ln_b[i];
    linear_gelu(w->w1, w->b1, sp->x, (int)n, ph->hidden, sp->h1);
    linear_gelu(w->w2, w->b2, sp->h1, ph->hidden, ph->hidden, sp->h2);
    float z = w->b3 + dot(w->w3, sp->h2, ph->hidden);
    return 1.0f / (1.0f + expf(-z));
}

/* ---------------------------------------------------------------- encoder */
#ifdef _WIN32
#include <windows.h>
/* onnxruntime takes wide-character paths on Windows */
static OrtStatus *create_session(kws_spotter *sp, const char *path) {
    wchar_t wpath[4096];
    if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 4096))
        return sp->api->CreateStatus(ORT_INVALID_ARGUMENT, "encoder path too long or not UTF-8");
    return sp->api->CreateSession(sp->env, wpath, sp->opts, &sp->session);
}
#else
static OrtStatus *create_session(kws_spotter *sp, const char *path) {
    return sp->api->CreateSession(sp->env, path, sp->opts, &sp->session);
}
#endif

/* onnxruntime >= 1.31 ships Microsoft's telemetry uploader switched on by default. Opt out before the environment is
 * created (onnxruntime reads ORT_DISABLE_TELEMETRY then) unless the host application already set it, and disable
 * events on the environment as well. */
static void opt_out_of_telemetry(void) {
    if (getenv("ORT_DISABLE_TELEMETRY")) return;
#ifdef _WIN32
    _putenv_s("ORT_DISABLE_TELEMETRY", "1");
#else
    setenv("ORT_DISABLE_TELEMETRY", "1", 0);
#endif
}

static int open_encoder(kws_spotter *sp, const char *path, int threads, char *err, size_t errlen) {
    const OrtApi *api = sp->api;
    OrtAllocator *alloc;
    opt_out_of_telemetry();
    if (ort_ok(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "kwspot", &sp->env), err, errlen) ||
        ort_ok(api, api->DisableTelemetryEvents(sp->env), err, errlen) ||
        ort_ok(api, api->CreateSessionOptions(&sp->opts), err, errlen) ||
        ort_ok(api, api->SetIntraOpNumThreads(sp->opts, threads), err, errlen) ||
        ort_ok(api, api->SetInterOpNumThreads(sp->opts, 1), err, errlen) ||
        ort_ok(api, api->SetSessionGraphOptimizationLevel(sp->opts, ORT_ENABLE_ALL), err, errlen) ||
        ort_ok(api, kws_add_custom_ops(api, sp->opts, &sp->ops), err, errlen) ||
        ort_ok(api, create_session(sp, path), err, errlen) ||
        ort_ok(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &sp->mem), err, errlen) ||
        ort_ok(api, api->GetAllocatorWithDefaultOptions(&alloc), err, errlen) ||
        ort_ok(api, api->SessionGetInputCount(sp->session, &sp->n_in), err, errlen) ||
        ort_ok(api, api->SessionGetOutputCount(sp->session, &sp->n_out), err, errlen))
        return -1;
    if (sp->n_in > MAX_IO || sp->n_out > MAX_IO || sp->n_out != sp->n_in + 1)
        return fail(err, errlen, "unexpected encoder inputs/outputs", path);
    for (size_t i = 0; i < sp->n_in; i++) { /* inputs: chunk, then caches; static shapes */
        OrtTypeInfo *ti;
        const OrtTensorTypeAndShapeInfo *tti;
        size_t nd;
        int64_t dims[8];
        if (ort_ok(api, api->SessionGetInputName(sp->session, i, alloc, &sp->in_names[i]), err, errlen) ||
            ort_ok(api, api->SessionGetInputTypeInfo(sp->session, i, &ti), err, errlen) ||
            ort_ok(api, api->CastTypeInfoToTensorInfo(ti, &tti), err, errlen) ||
            ort_ok(api, api->GetDimensionsCount(tti, &nd), err, errlen) ||
            ort_ok(api, api->GetDimensions(tti, dims, nd), err, errlen))
            return -1;
        size_t len = 1;
        for (size_t d = 0; d < nd; d++) len *= (size_t)dims[d];
        api->ReleaseTypeInfo(ti);
        sp->in_len[i] = len;
        sp->in_bufs[i] = calloc(len, sizeof(float));
        if (ort_ok(api, api->CreateTensorWithDataAsOrtValue(sp->mem, sp->in_bufs[i], len * sizeof(float), dims, nd,
                                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &sp->in_vals[i]),
                   err, errlen))
            return -1;
    }
    if (sp->in_len[0] != KWS_CHUNK) return fail(err, errlen, "encoder chunk is not 1280 samples", path);
    sp->hidden_out = sp->logp_out = -1;
    for (size_t o = 0; o < sp->n_out; o++) {
        if (ort_ok(api, api->SessionGetOutputName(sp->session, o, alloc, &sp->out_names[o]), err, errlen)) return -1;
        if (!strcmp(sp->out_names[o], "hidden")) sp->hidden_out = (int)o;
        if (!strcmp(sp->out_names[o], "logp")) sp->logp_out = (int)o;
        for (size_t i = 1; i < sp->n_in; i++) { /* "<cache>_out" refreshes input "<cache>" */
            size_t l = strlen(sp->in_names[i]);
            if (!strncmp(sp->out_names[o], sp->in_names[i], l) && !strcmp(sp->out_names[o] + l, "_out"))
                sp->state_out[i] = (int)o;
        }
    }
    for (size_t i = 1; i < sp->n_in; i++)
        if (!sp->state_out[i]) return fail(err, errlen, "no output for cache", sp->in_names[i]);
    if (sp->hidden_out < 0) return fail(err, errlen, "encoder has no 'hidden' output", path);
    if (sp->logp_out >= 0) { /* (1, 4, V) phone log posteriors: the veto's input */
        OrtTypeInfo *ti;
        const OrtTensorTypeAndShapeInfo *tti;
        size_t nd;
        int64_t dims[8];
        if (ort_ok(api, api->SessionGetOutputTypeInfo(sp->session, sp->logp_out, &ti), err, errlen) ||
            ort_ok(api, api->CastTypeInfoToTensorInfo(ti, &tti), err, errlen) ||
            ort_ok(api, api->GetDimensionsCount(tti, &nd), err, errlen) ||
            ort_ok(api, api->GetDimensions(tti, dims, nd), err, errlen))
            return -1;
        api->ReleaseTypeInfo(ti);
        sp->n_phones = nd == 3 ? (int)dims[2] : -1;
    }
    return 0;
}

/* The encoder a detector was built for: the sha256 in its header names it, as KWS_ENCODER_PREFIX + the first 12 hex
 * digits + ".onnx", looked for beside the detector, then one directory up. Writes the path to out; 0 if found. */
static int find_encoder(const char *kwd, char *out, size_t outlen, char *err, size_t errlen) {
    unsigned char head[92]; /* magic, version, frames, dim, hidden (4 each), threshold (8), sha256 hex (64) */
    FILE *f = fopen(kwd, "rb");
    if (!f) return fail(err, errlen, "can't open detector", kwd);
    size_t got = fread(head, 1, sizeof head, f);
    fclose(f);
    if (got != sizeof head || memcmp(head, "KWD1", 4)) return fail(err, errlen, "not a KWD1 detector file", kwd);
    char name[64];
    snprintf(name, sizeof name, "%s%.12s.onnx", KWS_ENCODER_PREFIX, (const char *)head + 28);
    const char *slash = strrchr(kwd, '/');
#ifdef _WIN32
    const char *bslash = strrchr(kwd, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
    int dir_len = slash ? (int)(slash - kwd + 1) : 0;
    const char *dirs[] = {"", "../"};
    for (int i = 0; i < 2; i++) {
        snprintf(out, outlen, "%.*s%s%s", dir_len, kwd, dirs[i], name);
        if ((f = fopen(out, "rb"))) return fclose(f), 0;
    }
    if (err && errlen) snprintf(err, errlen, "%s needs its encoder %s, beside it or one directory up", kwd, name);
    return -1;
}

/* ---------------------------------------------------------------- API */
kws_spotter *kws_open(const char *encoder_onnx, const char *const *detector_paths, int n, int threads, char *err,
                      size_t errlen) {
    char sha[65], found[4096];
    if (n < 1) return fail(err, errlen, "no detectors given", NULL), NULL;
    if (!encoder_onnx) {
        if (find_encoder(detector_paths[0], found, sizeof found, err, errlen)) return NULL;
        encoder_onnx = found;
    }
    if (sha256_file_hex(encoder_onnx, sha)) return fail(err, errlen, "can't read encoder", encoder_onnx), NULL;
    kws_spotter *sp = calloc(1, sizeof *sp);
    sp->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    sp->heads = calloc(n, sizeof(phrase_head));
    for (int i = 0; i < n; i++, sp->n_heads++)
        if (load_head(detector_paths[i], sha, &sp->heads[i], err, errlen)) return kws_close(sp), NULL;
    if (open_encoder(sp, encoder_onnx, threads > 0 ? threads : 1, err, errlen)) return kws_close(sp), NULL;
    sp->dim = sp->heads[0].dim;
    for (int i = 0; i < n; i++)
        if (sp->heads[i].veto && (sp->logp_out < 0 || sp->n_phones != sp->heads[i].veto->V))
            return fail(err, errlen, "encoder's phone posteriors don't match the detector's veto", detector_paths[i]),
                   kws_close(sp), NULL;
    sp->hidden_frames = 4; /* KWS_CHUNK / 320-sample encoder hop */
    size_t max_fd = 0;
    int max_h = 0;
    for (int i = 0; i < n; i++) {
        phrase_head *ph = &sp->heads[i];
        if (ph->dim != sp->dim) return fail(err, errlen, "detectors disagree on feature size", NULL), kws_close(sp), NULL;
        if (ph->frames > sp->window_len) sp->window_len = ph->frames;
        if ((size_t)ph->frames * ph->dim > max_fd) max_fd = (size_t)ph->frames * ph->dim;
        if (ph->hidden > max_h) max_h = ph->hidden;
    }
    sp->ring = calloc((size_t)sp->window_len * sp->dim, sizeof(float));
    sp->x = malloc(max_fd * sizeof(float)), sp->h1 = malloc(max_h * sizeof(float)), sp->h2 = malloc(max_h * sizeof(float));
    kws_reset(sp);
    return sp;
}

void kws_reset(kws_spotter *sp) {
    for (size_t i = 1; i < sp->n_in; i++) memset(sp->in_bufs[i], 0, sp->in_len[i] * sizeof(float));
    sp->ring_pos = sp->ring_fill = 0;
    sp->k = -1;
    for (int i = 0; i < sp->n_heads; i++) {
        sp->heads[i].last_hit = -1;
        if (sp->heads[i].veto) veto_reset(sp->heads[i].veto);
    }
}

int kws_process(kws_spotter *sp, const float *chunk, kws_result *out) {
    const OrtApi *api = sp->api;
    OrtValue *outs[MAX_IO] = {0};
    memcpy(sp->in_bufs[0], chunk, KWS_CHUNK * sizeof(float));
    OrtStatus *st = api->Run(sp->session, NULL, (const char *const *)sp->in_names, (const OrtValue *const *)sp->in_vals,
                             sp->n_in, (const char *const *)sp->out_names, sp->n_out, outs);
    if (st) {
        fprintf(stderr, "kwspot: %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        return -1;
    }
    float *hid = NULL, *logp = NULL; /* hid (1, D, 4) -> mean over the 4 frames; logp (1, 4, V) */
    for (size_t i = 1; i < sp->n_in && !st; i++) { /* carry the caches */
        float *p;
        if (!(st = api->GetTensorMutableData(outs[sp->state_out[i]], (void **)&p)))
            memcpy(sp->in_bufs[i], p, sp->in_len[i] * sizeof(float));
    }
    if (!st) st = api->GetTensorMutableData(outs[sp->hidden_out], (void **)&hid);
    if (!st && sp->logp_out >= 0) st = api->GetTensorMutableData(outs[sp->logp_out], (void **)&logp);
    if (st) {
        fprintf(stderr, "kwspot: %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        for (size_t o = 0; o < sp->n_out; o++) api->ReleaseValue(outs[o]);
        return -1;
    }
    float *slot = sp->ring + (size_t)sp->ring_pos * sp->dim;
    for (int d = 0; d < sp->dim; d++) {
        float s = 0;
        for (int t = 0; t < sp->hidden_frames; t++) s += hid[d * sp->hidden_frames + t];
        slot[d] = s / sp->hidden_frames;
    }
    sp->ring_pos = (sp->ring_pos + 1) % sp->window_len;
    if (sp->ring_fill < sp->window_len) sp->ring_fill++;
    sp->k++;
    for (int i = 0; i < sp->n_heads; i++) {
        phrase_head *ph = &sp->heads[i];
        int full = sp->ring_fill >= ph->frames;
        float p = full ? head_forward(sp, ph, &ph->w) : 0.0f;
        long k = sp->k;
        veto *v = ph->veto;
        if (v) { /* decide step k - GATE_FWD */
            double s = 0;
            for (int t = 0; t < sp->hidden_frames; t++) {
                double c = confidence(veto_push(v, logp + (size_t)t * v->V));
                if (t == 0 || c > s) s = c;
            }
            int nh = v->n_hist < GATE_BACK + GATE_FWD + 1 ? v->n_hist + 1 : GATE_BACK + GATE_FWD + 1;
            memmove(v->p_hist, v->p_hist + 1, GATE_FWD * sizeof(float)); /* newest last */
            v->p_hist[GATE_FWD] = p;
            memmove(v->s_hist, v->s_hist + 1, (GATE_BACK + GATE_FWD) * sizeof(double));
            v->s_hist[GATE_BACK + GATE_FWD] = s;
            v->n_hist = nh;
            k -= GATE_FWD;
            if (k < 0) {
                p = 0.0f;
            } else {
                double smax = -INFINITY;
                for (int j = GATE_BACK + GATE_FWD + 1 - nh; j <= GATE_BACK + GATE_FWD; j++)
                    if (v->s_hist[j] > smax) smax = v->s_hist[j];
                p = gate_step(v, v->p_hist[0], smax);
            }
        }
        int fired = 0;
        if (k >= 0 && p >= ph->threshold) {
            fired = ph->last_hit < 0 || k - ph->last_hit > REFRACTORY_STEPS;
            ph->last_hit = k;
        }
        out[i].phrase = ph->phrase, out[i].probability = p, out[i].fired = fired;
    }
    for (size_t o = 0; o < sp->n_out; o++) api->ReleaseValue(outs[o]);
    return 0;
}

int kws_num_phrases(const kws_spotter *sp) { return sp->n_heads; }
const char *kws_phrase(const kws_spotter *sp, int i) { return sp->heads[i].phrase; }
double kws_threshold(const kws_spotter *sp, int i) { return sp->heads[i].threshold; }
void kws_set_threshold(kws_spotter *sp, int i, double threshold) { sp->heads[i].threshold = threshold; }

void kws_close(kws_spotter *sp) {
    if (!sp) return;
    const OrtApi *api = sp->api;
    OrtAllocator *alloc = NULL;
    if (api) {
        OrtStatus *st = api->GetAllocatorWithDefaultOptions(&alloc);
        if (st) api->ReleaseStatus(st), alloc = NULL;
    }
    for (size_t i = 0; i < sp->n_in; i++) {
        if (sp->in_vals[i]) api->ReleaseValue(sp->in_vals[i]);
        free(sp->in_bufs[i]);
        if (sp->in_names[i] && alloc) alloc->Free(alloc, sp->in_names[i]);
    }
    for (size_t o = 0; o < sp->n_out; o++)
        if (sp->out_names[o] && alloc) alloc->Free(alloc, sp->out_names[o]);
    if (sp->mem) api->ReleaseMemoryInfo(sp->mem);
    if (sp->session) api->ReleaseSession(sp->session);
    if (sp->opts) api->ReleaseSessionOptions(sp->opts);
    if (sp->ops) api->ReleaseCustomOpDomain(sp->ops);
    if (sp->env) api->ReleaseEnv(sp->env);
    for (int i = 0; i < sp->n_heads; i++) free_head(&sp->heads[i]);
    free(sp->heads), free(sp->ring), free(sp->x), free(sp->h1), free(sp->h2), free(sp);
}
