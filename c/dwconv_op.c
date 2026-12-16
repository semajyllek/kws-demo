/* dwconv_op: see dwconv_op.h.
 *   DwConvStream(cache, X, W, B) -> Y, skip, new_cache   the depthwise conv on [cache | X] plus the block's residual
 *                                                        frames and next cache, so the graph needs no Concat or Slice */
#include "dwconv_op.h"

#include <limits.h>
#include <stdlib.h>

#include "dwconv.h"

#define TRY(expr)                        \
    do {                                 \
        OrtStatus *st_ = (expr);         \
        if (st_) return st_;             \
    } while (0)

/* ---------------------------------------------------------------- callbacks */

/* Runs on the CPU execution provider. */
static const char *op_provider(const OrtCustomOp *op) { return "CPUExecutionProvider"; }

/* Every input and output is float32. */
static ONNXTensorElementDataType op_float(const OrtCustomOp *op, size_t i) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

/* Every input and output is required (none optional or variadic). */
static OrtCustomOpInputOutputCharacteristic op_required(const OrtCustomOp *op, size_t i) {
    return INPUT_OUTPUT_REQUIRED;
}

/* Inputs live in ordinary CPU memory. */
static OrtMemType op_mem(const OrtCustomOp *op, size_t i) { return OrtMemTypeDefault; }

/* Unused (no variadic inputs or outputs); onnxruntime still asks. */
static int op_one(const OrtCustomOp *op) { return 1; }

/* The ops exist from version 1 of the kws.ops domain on. */
static int op_start(const OrtCustomOp *op) { return 1; }

/* ... with no end version. */
static int op_end(const OrtCustomOp *op) { return INT_MAX; }

/* No output may reuse an input's buffer. */
static size_t op_no_pairs(int **in, int **out) { return *in = NULL, *out = NULL, 0; }

/* Nothing to release for an empty in-place or alias list. */
static void op_free_pairs(int *in, int *out) {}

/* A tensor's 3 dimensions; an error for any other rank. */
static OrtStatus *dims3(const OrtApi *api, const OrtValue *v, int64_t dims[3]) {
    OrtTensorTypeAndShapeInfo *info;
    size_t rank;
    TRY(api->GetTensorTypeAndShape(v, &info));
    OrtStatus *st = api->GetDimensionsCount(info, &rank);
    if (!st && rank != 3) st = api->CreateStatus(ORT_INVALID_ARGUMENT, "kws.ops: X, W and cache must be 3-D");
    if (!st) st = api->GetDimensions(info, dims, 3);
    api->ReleaseTensorTypeAndShapeInfo(info);
    return st;
}

/* Input i's data, and its 3 dimensions when dims is not NULL. */
static OrtStatus *input(const OrtApi *api, OrtKernelContext *ctx, size_t i, const float **data, int64_t dims[3]) {
    const OrtValue *v;
    TRY(api->KernelContext_GetInput(ctx, i, &v));
    if (dims) TRY(dims3(api, v, dims));
    return api->GetTensorData(v, (const void **)data);
}

/* Output i, shaped dims, and its data pointer. */
static OrtStatus *output(const OrtApi *api, OrtKernelContext *ctx, size_t i, const int64_t dims[3], float **data) {
    OrtValue *v;
    TRY(api->KernelContext_GetOutput(ctx, i, dims, 3, &v));
    return api->GetTensorMutableData(v, (void **)data);
}

/* An op with the common callbacks; the caller fills in name, counts, kernel and compute. */
static OrtCustomOp common_op(void) {
    OrtCustomOp op = {
        .version = ORT_API_VERSION,
        .GetExecutionProviderType = op_provider,
        .GetInputType = op_float,
        .GetOutputType = op_float,
        .GetInputCharacteristic = op_required,
        .GetOutputCharacteristic = op_required,
        .GetInputMemoryType = op_mem,
        .GetVariadicInputMinArity = op_one,
        .GetVariadicInputHomogeneity = op_one,
        .GetVariadicOutputMinArity = op_one,
        .GetVariadicOutputHomogeneity = op_one,
        .GetStartVersion = op_start,
        .GetEndVersion = op_end,
        .GetMayInplace = op_no_pairs,
        .ReleaseMayInplace = op_free_pairs,
        .GetAliasMap = op_no_pairs,
        .ReleaseAliasMap = op_free_pairs,
    };
    return op;
}

/* ---------------------------------------------------------------- DwConvStream(cache, X, W, B) -> Y, skip, new_cache */

typedef struct {
    const OrtApi *api;
    int64_t skip_start; /* attribute: first frame of [cache | X] that the block's residual path takes */
} stream_kernel;

/* The op's name in the kws.ops domain. */
static const char *st_name(const OrtCustomOp *op) { return "DwConvStream"; }

/* Four inputs: cache, X, W, B. */
static size_t st_n_inputs(const OrtCustomOp *op) { return 4; }

/* Three outputs: Y, skip, new_cache. */
static size_t st_n_outputs(const OrtCustomOp *op) { return 3; }

/* A kernel holding the API table and the node's skip_start attribute. */
static OrtStatus *st_create(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel) {
    stream_kernel *k = malloc(sizeof *k);
    if (!k) return api->CreateStatus(ORT_FAIL, "DwConvStream: out of memory");
    k->api = api;
    OrtStatus *st = api->KernelInfoGetAttribute_int64(info, "skip_start", &k->skip_start);
    if (st) return free(k), st;
    *kernel = k;
    return NULL;
}

/* Free the kernel made by st_create. */
static void st_destroy(void *kernel) { free(kernel); }

/* cache [N, C, K-1] and X [N, C, n] share N and C, W is [C, 1, K], and the skip frames lie inside [cache | X]. */
static int st_shapes_fit(const int64_t cd[3], const int64_t xd[3], const int64_t wd[3], int64_t skip_start) {
    return cd[0] == xd[0] && cd[1] == xd[1] && wd[0] == xd[1] && wd[1] == 1 && cd[2] == wd[2] - 1 &&
           cd[2] + xd[2] <= DWCONV_MAX_T && skip_start >= 0 && skip_start <= cd[2];
}

/* Y, skip, new_cache = DwConvStream(cache, X, W, B) for each batch item. */
static OrtStatus *st_compute(void *kernel, OrtKernelContext *ctx) {
    const stream_kernel *k = kernel;
    const OrtApi *api = k->api;
    const float *c, *x, *w, *b;
    int64_t cd[3], xd[3], wd[3];
    float *y, *skip, *nc;
    TRY(input(api, ctx, 0, &c, cd));
    TRY(input(api, ctx, 1, &x, xd));
    TRY(input(api, ctx, 2, &w, wd));
    TRY(input(api, ctx, 3, &b, NULL));
    if (!st_shapes_fit(cd, xd, wd, k->skip_start))
        return api->CreateStatus(ORT_INVALID_ARGUMENT, "DwConvStream: shapes or skip_start don't fit");
    TRY(output(api, ctx, 0, xd, &y));
    TRY(output(api, ctx, 1, xd, &skip));
    TRY(output(api, ctx, 2, cd, &nc));
    int64_t cs = cd[1] * cd[2], xs = xd[1] * xd[2];
    for (int64_t n = 0; n < xd[0]; n++)
        dwconv_stream(c + n * cs, x + n * xs, w, b, (int)xd[1], (int)wd[2], (int)xd[2], (int)k->skip_start,
                      y + n * xs, skip + n * xs, nc + n * cs);
    return NULL;
}

/* ---------------------------------------------------------------- registration */

static OrtCustomOp stream_op; /* filled once; onnxruntime keeps a pointer to it */

/* Fill the op table (idempotent). */
static void build_ops(void) {
    stream_op = common_op();
    stream_op.GetName = st_name, stream_op.GetInputTypeCount = st_n_inputs, stream_op.GetOutputTypeCount = st_n_outputs;
    stream_op.CreateKernelV2 = st_create, stream_op.KernelComputeV2 = st_compute, stream_op.KernelDestroy = st_destroy;
}

/* Add the kws.ops domain, with DwConvStream, to opts (dwconv_op.h). */
OrtStatus *kws_add_custom_ops(const OrtApi *api, OrtSessionOptions *opts, OrtCustomOpDomain **domain) {
    build_ops();
    TRY(api->CreateCustomOpDomain("kws.ops", domain));
    TRY(api->CustomOpDomain_Add(*domain, &stream_op));
    return api->AddCustomOpDomain(opts, *domain);
}
