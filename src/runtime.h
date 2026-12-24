// qwen-image implemented with ncnn library

#pragma once

#include <cstdint>
#include <string>

#include "mat.h"
#include "net.h"
#include "lora.h"

namespace qwenimage {

enum class LogLevel : int32_t
{
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

using LogSinkFn = void (*)(int32_t level, const char* tag, const char* message, void* user_data);

void set_log_sink(LogSinkFn cb, void* user_data);
void log_message(LogLevel level, const char* tag, const char* fmt, ...);

enum class ModelStage
{
    TokenizerEmbedding,
    VisionPatch,
    VisionEncoder,
    TextEncoder,
    VaeEncoder,
    Transformer,
    VaeDecoder,
};

struct ModelFiles
{
    std::string param;
    std::string bin;
};

struct RuntimeConfig
{
    bool use_vulkan_compute = false;
    int vulkan_device_index = 0;
    int num_threads = 8;

    bool use_fp16_storage = false;
    bool use_fp16_packed = false;
    bool use_fp16_arithmetic = false;
    bool use_bf16_storage = true;
    bool use_bf16_packed = true;
    bool use_packing_layout = true;
    // -1 selects automatically from the generation's vulkan heap budget
    // 0 disables host-backed weights and 1 forces low-vram mode
    int low_vram = -1;
    // capture once per generation; standalone stages may query their own budget
    uint64_t gpu_memory_budget = UINT64_MAX;
    bool use_weights_in_host_memory = false;
    bool use_kvcache_in_host_memory = false;
    // Number of leading transformer blocks whose prefix KV cache stays in GPU VRAM when
    // use_kvcache_in_host_memory is true (<= 0 = all host, 1..(kv_layers-1) = hybrid; ignored when false).
    int kvcache_gpu_layers = -1;
    bool use_local_pool_allocator = true;
    bool use_winograd_convolution = true;

    // Optional safetensors LoRA applied to the Transformer at load time.
    // The runtime keeps the adapter factorized and executes two extra Gemms
    // per targeted projection, so no dense 3072x3072 delta is materialized.
    std::string transformer_lora_path;
    float transformer_lora_scale = 1.f;

    bool keep_resident = false;
    // Dynamic resident reserve for DiT + VAE computed from actual model file sizes (0 = legacy 8 GiB fallback).
    uint64_t resident_dit_vae_reserve_bytes = 0;
    bool verbose = false;
    bool profile = false;
};

RuntimeConfig normalize_runtime_config(RuntimeConfig config = {});

// capture the budget before loading any model stage
bool initialize_memory_budget(RuntimeConfig& config);

// total physical host RAM in bytes (0 if unavailable)
uint64_t get_system_memory_bytes();

// resolve the transformer policy once the actual prefix lengths are available
bool configure_auto_low_vram(RuntimeConfig& config, int width, int height, int prefix_tokens, int negative_prefix_tokens, uint64_t transformer_weights, bool use_prefix_cache = true, int kv_layers = 32, bool transformer_already_resident_in_vram = false);

#if NCNN_VULKAN
bool has_separate_host_heap(const ncnn::VulkanDevice* vkdev);
uint64_t get_gpu_memory_budget(const RuntimeConfig& config, const ncnn::VulkanDevice* vkdev);
// Query live free DEVICE_LOCAL VRAM via VK_EXT_memory_budget (heapBudget - heapUsage).
// Returns true when the extension is supported and live_free_bytes is populated.
bool get_gpu_live_free_memory(const ncnn::VulkanDevice* vkdev, uint64_t& live_free_bytes);
#endif

ncnn::Option make_ncnn_option(const RuntimeConfig& config, ModelStage stage);

bool load_net(ncnn::Net& net, const ModelFiles& files, const RuntimeConfig& config, ModelStage stage, TransformerLoRA* lora = nullptr, TransformerPart part = TransformerPart::Input);

} // namespace qwenimage
