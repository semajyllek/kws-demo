/* dwconv_op: dwconv_stream (dwconv.h) as an onnxruntime custom op, kws.ops:DwConvStream, which the encoder files use in
 * place of their depthwise Conv nodes. */
#ifndef DWCONV_OP_H
#define DWCONV_OP_H

#include "onnxruntime_c_api.h"

/* Add the kws.ops domain to opts; release *domain (api->ReleaseCustomOpDomain) after every session using it is gone. */
OrtStatus *kws_add_custom_ops(const OrtApi *api, OrtSessionOptions *opts, OrtCustomOpDomain **domain);

#endif
