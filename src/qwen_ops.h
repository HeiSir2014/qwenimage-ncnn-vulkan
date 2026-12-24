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

// Rewrites blocks.ncnn.param (and controlnet.ncnn.param) in-memory to fuse
// LayerNorm+AdaLN, TanH+Gate+Add, Swish+Mul (SwiGLU), QwenPrepV
// (Reshape+Permute), QwenAttnUnpack (Permute+Reshape) and QwenPermuteRope
// (Permute+RotaryEmbed), and upgrade SDPA to QwenSageAttention without altering
// any weight-bearing layers (QuantGemm / RMSNorm) or .bin weight order.
bool rewrite_qwen_dit_fused_param(
    std::string& param,
    bool enable_adaln_swiglu,
    bool enable_sage,
    const ncnn::VulkanDevice* vkdev = nullptr,
    bool use_cooperative_matrix = false,
    bool allow_swiglu_gemm_fuse = true);

// Rewrites text_encoder.ncnn.param in-memory to:
// 1. Optionally prune unused multimodal edit_* zero-input branches for pure T2I
// 2. Optionally upgrade all 36 SDPA layers to kv_cache=1 (te_cache_k/v_in/out_00..35)
// 3. Fuse Swish+Mul (QwenSwiGLU) and optionally layout ops (QwenPrepV, QwenAttnUnpack,
//    QwenPermuteRope half-split) without touching any weight-bearing layers or .bin order.
bool rewrite_qwen_te_fused_param(
    std::string& param,
    bool enable_kvcache = false,
    bool prune_edit_inputs = false,
    bool enable_layout_fuse = true,
    int* out_kvcache_layers = nullptr,
    bool* out_pruned_edit = nullptr,
    const ncnn::VulkanDevice* vkdev = nullptr,
    bool use_cooperative_matrix = false);

} // namespace qwenimage
