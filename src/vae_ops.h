#pragma once

#include <string>

#include "net.h"

namespace qwenimage {

void register_vae_ops(ncnn::Net& net);

#if NCNN_VULKAN
void clear_vae_ops_pipeline_cache();
#endif

// Rewrites encoder/decoder param in-memory to fuse:
// 1. Normalize + Scale [+ Swish] -> QwenVaeNormScaleSwish (preserves .bin order)
// 2. Bottleneck Reshape+Permute+Slice+SDPA+Squeeze+Permute+Reshape ->
//    QwenVaeFlashAttention (O(N) tiled FP32-accum online softmax, zero weights)
// 3. BinaryOp(Add) [+ Split] + QwenVaeNormScaleSwish -> QwenVaeAddNormScaleSwish
//    (when no weight-bearing layer or external consumer sits in between)
bool rewrite_qwen_vae_fused_param(std::string& param);

} // namespace qwenimage
