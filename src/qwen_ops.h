#pragma once

#include <string>

#include "net.h"

namespace qwenimage {

void register_qwen_ops(ncnn::Net& net);
bool qwen_sage_attention_enabled();
bool qwen_net_sage_active(const ncnn::Net& net);

#if NCNN_VULKAN
void clear_qwen_ops_pipeline_cache();
bool qwen_sage_attention_available(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt);
#endif

// Rewrites blocks.ncnn.param in-memory to fuse LayerNorm+AdaLN, TanH+Gate+Add,
// Swish+Mul (SwiGLU), QwenPrepV (Reshape+Permute), QwenAttnUnpack
// (Permute+Reshape) and QwenPermuteRope (Permute+RotaryEmbed), and upgrade
// SDPA to QwenSageAttention without altering any weight-bearing layers
// (QuantGemm / RMSNorm) or .bin weight order.
bool rewrite_qwen_dit_fused_param(std::string& param, bool enable_adaln_swiglu, bool enable_sage);

} // namespace qwenimage
