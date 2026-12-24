// qwen-image implemented with ncnn library

#include "runtime.h"
#include "gpu.h"
#include "dupup3d.h"
#include "avgdown3d.h"
#include "quant_gemm.h"
#include "qwen_ops.h"
#include "vae_ops.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace qwenimage {

namespace {
std::mutex g_log_mutex;
LogSinkFn g_log_sink = nullptr;
void* g_log_user_data = nullptr;
} // namespace

void set_log_sink(LogSinkFn cb, void* user_data)
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_sink = cb;
    g_log_user_data = user_data;
}

void log_message(LogLevel level, const char* tag, const char* fmt, ...)
{
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    LogSinkFn sink = nullptr;
    void* ud = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        sink = g_log_sink;
        ud = g_log_user_data;
    }
    if (sink)
    {
        sink(static_cast<int32_t>(level), tag ? tag : "engine", buf, ud);
    }
    else
    {
        std::fprintf(stderr, "[%s] %s\n", tag ? tag : "engine", buf);
    }
}

RuntimeConfig normalize_runtime_config(RuntimeConfig config)
{
    return config;
}

bool initialize_memory_budget(RuntimeConfig& config)
{
    config.use_weights_in_host_memory = config.low_vram > 0;
    config.use_kvcache_in_host_memory = false;
    config.kvcache_gpu_layers = -1;
    config.gpu_memory_budget = UINT64_MAX;
#if NCNN_VULKAN
    if (config.use_vulkan_compute)
    {
        if (ncnn::get_gpu_count() == 0)
            return false;
        int device = config.vulkan_device_index;
        if (device < 0 || device >= ncnn::get_gpu_count())
            device = ncnn::get_default_gpu_index();
        config.gpu_memory_budget = (uint64_t)ncnn::get_gpu_device(device)->get_heap_budget() * 1024 * 1024;
    }
#endif
    return true;
}

uint64_t get_system_memory_bytes()
{
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st))
        return static_cast<uint64_t>(st.ullTotalPhys);
    return 0;
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0)
        return mem;
    return 0;
#elif defined(__linux__)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0)
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    return 0;
#else
    return 0;
#endif
}

#if NCNN_VULKAN
uint64_t get_gpu_memory_budget(const RuntimeConfig& config, const ncnn::VulkanDevice* vkdev)
{
    // Query live OS VRAM budget so dynamic VRAM pressure from desktop apps or sibling
    // engines triggers host-weight fallback instead of failing mid-load with Vulkan OOM.
    const uint64_t live_budget = vkdev
        ? (uint64_t)vkdev->get_heap_budget() * 1024 * 1024
        : UINT64_MAX;
    if (config.gpu_memory_budget != UINT64_MAX && live_budget != UINT64_MAX)
        return std::min(config.gpu_memory_budget, live_budget);
    if (config.gpu_memory_budget != UINT64_MAX)
        return config.gpu_memory_budget;
    return live_budget;
}

bool has_separate_host_heap(const ncnn::VulkanDevice* vkdev)
{
    const VkPhysicalDeviceMemoryProperties& properties = vkdev->info.physicalDeviceMemoryProperties();
    for (uint32_t i = 0; i < properties.memoryTypeCount; i++)
    {
        const VkMemoryType& type = properties.memoryTypes[i];
        if ((type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(properties.memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
            return true;
    }
    return false;
}

bool get_gpu_live_free_memory(const ncnn::VulkanDevice* vkdev, uint64_t& live_free_bytes)
{
    live_free_bytes = 0;
    if (!vkdev || !vkdev->info.support_VK_EXT_memory_budget() || !ncnn::vkGetPhysicalDeviceMemoryProperties2KHR)
        return false;

    const VkPhysicalDeviceMemoryProperties& mem_props = vkdev->info.physicalDeviceMemoryProperties();
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_props = {};
    budget_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2KHR props2 = {};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2_KHR;
    props2.pNext = &budget_props;
    ncnn::vkGetPhysicalDeviceMemoryProperties2KHR(vkdev->info.physical_device(), &props2);

    uint64_t max_device_local_size = 0;
    uint32_t heap_idx = 0;
    bool found = false;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; i++)
    {
        if ((mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            && mem_props.memoryHeaps[i].size > max_device_local_size)
        {
            max_device_local_size = mem_props.memoryHeaps[i].size;
            heap_idx = i;
            found = true;
        }
    }
    if (!found)
        return false;

    live_free_bytes = budget_props.heapBudget[heap_idx] > budget_props.heapUsage[heap_idx]
        ? (budget_props.heapBudget[heap_idx] - budget_props.heapUsage[heap_idx])
        : 0;
    return true;
}
#endif

namespace {
bool select_transformer_memory(RuntimeConfig& config, uint64_t budget, bool separate_host_heap, uint64_t weights, uint64_t prefix_cache, uint64_t upload_cache, uint64_t workspace, int kv_layers, uint64_t& selected)
{
    config.use_weights_in_host_memory = config.low_vram > 0;
    config.use_kvcache_in_host_memory = false;
    config.kvcache_gpu_layers = -1;
    auto required = [&](bool host_weights, bool host_cache) {
        // host allocations on a shared heap still consume the same memory budget
        const uint64_t device_weights = host_weights && separate_host_heap ? 0 : weights;
        const uint64_t cache = host_cache ? upload_cache + (separate_host_heap ? 0 : prefix_cache) : prefix_cache;
        return device_weights + cache + workspace;
    };
    selected = required(config.use_weights_in_host_memory, false);
    if (selected <= budget)
        return true;

    const bool host_weights_fit = config.low_vram != 0 && required(true, false) <= budget;
    const bool host_cache_fit = required(config.use_weights_in_host_memory, true) <= budget;
    // Prefer keeping transformer weights resident in VRAM and spilling only the
    // overflow prefix KV cache layers to host memory when tight.  Evicting transformer
    // weights forces a full model reload on resident engines and makes every GEMM PCIe-bound.
    if (host_cache_fit)
    {
        config.use_kvcache_in_host_memory = true;
    }
    else if (host_weights_fit)
    {
        config.use_weights_in_host_memory = true;
    }
    else
    {
        if (config.low_vram != 0)
            config.use_weights_in_host_memory = true;
        config.use_kvcache_in_host_memory = true;
    }
    selected = required(config.use_weights_in_host_memory, config.use_kvcache_in_host_memory);
    if (config.use_kvcache_in_host_memory)
    {
        config.kvcache_gpu_layers = 0;
        const char* kivi_env = std::getenv("QWENIMAGE_KIVI_KV");
        const bool kivi_enabled = !(kivi_env && kivi_env[0] == '0');
        // Default to KIVI INT8 KV (Key per-channel + Value per-token) when prefix KV spills
        // to host (~52% of BF16 bytes). Set QWENIMAGE_KIVI_KV=0 to force raw BF16.
        const uint64_t effective_prefix = kivi_enabled
            ? ((prefix_cache * 132ULL + 255ULL) / 256ULL)
            : prefix_cache;
        const uint64_t hybrid_margin = config.keep_resident
            ? (1280ULL * 1024 * 1024)
            : (512ULL * 1024 * 1024);
        const int blocks = std::max(1, kv_layers);
        if (separate_host_heap && effective_prefix > 0 && budget > selected + hybrid_margin)
        {
            const uint64_t per_layer = (effective_prefix + blocks - 1) / blocks;
            if (per_layer > 0)
            {
                const uint64_t avail = budget - selected - hybrid_margin;
                const int gpu_layers = static_cast<int>(std::min<uint64_t>(blocks - 1, avail / per_layer));
                if (gpu_layers > 0)
                {
                    config.kvcache_gpu_layers = gpu_layers;
                    selected += static_cast<uint64_t>(gpu_layers) * per_layer;
                }
            }
        }
    }
    return selected <= budget;
}
}

bool configure_auto_low_vram(RuntimeConfig& config, int width, int height, int prefix_tokens, int negative_prefix_tokens, uint64_t transformer_weights, bool use_prefix_cache, int kv_layers, bool transformer_already_resident_in_vram)
{
    config.use_weights_in_host_memory = config.low_vram > 0;
    config.use_kvcache_in_host_memory = false;
    config.kvcache_gpu_layers = -1;
    if (width <= 0 || height <= 0 || width % 16 || height % 16 || prefix_tokens <= 0 || negative_prefix_tokens < 0)
        return false;
    const uint64_t target = (uint64_t)(width / 16) * (height / 16);
    const uint64_t prefix = std::max(prefix_tokens, negative_prefix_tokens);
    if (target + prefix > INT_MAX)
    {
        fprintf(stderr, "transformer sequence is too large\n");
        return false;
    }
#if NCNN_VULKAN
    if (!config.use_vulkan_compute || ncnn::get_gpu_count() == 0)
        return true;

    int device = config.vulkan_device_index;
    if (device < 0 || device >= ncnn::get_gpu_count())
        device = ncnn::get_default_gpu_index();
    const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device);
    const uint64_t mib = 1024 * 1024;
    uint64_t raw_budget = get_gpu_memory_budget(config, vkdev);
#ifdef _WIN32
    // Windows WDDM proactively trims VK_EXT_memory_budget's heapBudget by ~1 GiB while
    // our own resident transformer occupies VRAM. Compensate up to 1.25 GiB (capped at
    // startup idle budget) only when the exact requested transformer is already resident
    // in VRAM, preventing false low_vram=1 eviction while still honoring real external
    // VRAM pressure from other apps.
    if (transformer_already_resident_in_vram
        && config.gpu_memory_budget != UINT64_MAX
        && raw_budget < config.gpu_memory_budget)
    {
        const uint64_t wddm_self_trim_allowance = 1280ULL * mib;
        const uint64_t recovered = raw_budget <= UINT64_MAX - wddm_self_trim_allowance
            ? raw_budget + wddm_self_trim_allowance
            : UINT64_MAX;
        raw_budget = std::min(config.gpu_memory_budget, recovered);
    }
#else
    (void)transformer_already_resident_in_vram;
#endif
    const bool separate_host = has_separate_host_heap(vkdev);
    // Reserve realistic headroom for OS/display compositor, Vulkan allocator fragmentation,
    // and sibling resident modules (VAE/Vision/Cutout) so borderline cases (e.g. 15.18GB vs 15.29GB
    // or 12GB Windows WDDM with desktop apps) spill prefix KV cache cleanly to KIVI-INT8 hybrid/host
    // instead of hitting WDDM PCIe paging spikes (50-190s/step) or Vulkan OOM.
#ifdef _WIN32
    const uint64_t resident_headroom = 2048 * mib;
#else
    const uint64_t resident_headroom = 1536 * mib;
#endif
    const uint64_t headroom = separate_host
        ? (config.keep_resident ? resident_headroom : 1024 * mib)
        : 512 * mib;
    const uint64_t budget = raw_budget > headroom * 2 ? raw_budget - headroom : raw_budget;
    const uint64_t both_prefixes = (uint64_t)prefix_tokens + negative_prefix_tokens;
    const uint64_t branches = negative_prefix_tokens > 0 ? 2 : 1;
    const uint64_t hidden_row = 4096 * 2;
    const uint64_t cache_row = hidden_row * 2;
    const uint64_t effective_kv_layers = (uint64_t)std::max(1, kv_layers);
    const uint64_t prefix_cache = use_prefix_cache ? both_prefixes * cache_row * effective_kv_layers : 0;

    // bf16 one-block workspace envelope calibrated against t2i and edit
    // include the larger prefill/decode mask and both cfg scratch cache pools
    const uint64_t activations = std::max(prefix, target) * hidden_row * 24;
    const uint64_t mask = std::max(prefix * prefix, target * (prefix + target)) * 2;
    const uint64_t decode_cache = use_prefix_cache ? (both_prefixes + branches * target) * cache_row * 3 / 2 : 0;
    const uint64_t workspace = activations + mask + decode_cache + 384 * mib;
    // each cfg branch retains 1-layer BF16 scratch + 2-layer INT8 ping-pong upload buffers
    const uint64_t upload_cache = use_prefix_cache ? (both_prefixes * cache_row * 2) : 0;
    if (transformer_weights > std::numeric_limits<uint64_t>::max() - workspace - prefix_cache - upload_cache)
        return false;
    const uint64_t estimate = transformer_weights + prefix_cache + workspace;
    uint64_t selected = 0;
    const bool fits = select_transformer_memory(config, budget, separate_host, transformer_weights, prefix_cache, upload_cache, workspace, (int)effective_kv_layers, selected);
    auto megabytes = [&](uint64_t bytes) { return (unsigned long long)(bytes / mib + (bytes % mib != 0)); };
    char kv_loc_buf[32];
    if (!use_prefix_cache)
        std::snprintf(kv_loc_buf, sizeof(kv_loc_buf), "disabled");
    else if (!config.use_kvcache_in_host_memory)
        std::snprintf(kv_loc_buf, sizeof(kv_loc_buf), "gpu");
    else if (config.kvcache_gpu_layers > 0)
        std::snprintf(kv_loc_buf, sizeof(kv_loc_buf), "hybrid(%d/%d)", config.kvcache_gpu_layers, (int)effective_kv_layers);
    else
        std::snprintf(kv_loc_buf, sizeof(kv_loc_buf), "host");
    log_message(
        LogLevel::Info,
        "vram",
        "low_vram=%d heap=%lluMB eff_budget=%lluMB est_transformer=%lluMB prefix_cache=%lluMB kv_loc=%s working=%lluMB",
        config.use_weights_in_host_memory ? 1 : 0,
        megabytes(raw_budget),
        megabytes(budget),
        megabytes(estimate),
        megabytes(prefix_cache),
        kv_loc_buf,
        megabytes(selected));
    if (!fits)
    {
        log_message(
            LogLevel::Error,
            "vram",
            "insufficient Vulkan memory for transformer: estimated %llu MB, budget %llu MB",
            megabytes(selected),
            megabytes(budget));
        return false;
    }
#endif
    return true;
}

ncnn::Option make_ncnn_option(const RuntimeConfig& config, ModelStage stage)
{
    ncnn::Option option;
    option.num_threads = config.num_threads;
    // Use Vulkan for every stage when requested.  The pipeline unloads each
    // stage before loading the next one, so the GPU path does not require
    // keeping text, transformer, and VAE graphs resident together.
    option.use_vulkan_compute = config.use_vulkan_compute;
    option.vulkan_device_index = config.vulkan_device_index;
    option.use_fp16_storage = false;
    option.use_fp16_packed = false;
    option.use_fp16_arithmetic = false;
    option.use_int8_inference = false;
    option.use_fp16_uniform = false;
    option.use_int8_uniform = false;
    option.use_bf16_storage = config.use_bf16_storage;
    option.use_bf16_packed = config.use_bf16_packed;
    option.use_packing_layout = config.use_packing_layout;
    option.use_local_pool_allocator = config.use_local_pool_allocator;
    option.use_weights_in_host_memory = stage == ModelStage::Transformer ? config.use_weights_in_host_memory : config.low_vram > 0;
    option.use_mapped_model_loading = true;
    option.use_winograd_convolution = config.use_winograd_convolution;
    option.use_cooperative_matrix = true;
    option.use_shader_local_memory = true;
    option.use_subgroup_ops = true;

    if (stage == ModelStage::VaeEncoder || stage == ModelStage::VaeDecoder)
    {
        // winograd creates a large temporary workspace for the vae
        option.use_winograd_convolution = false;
    }

    return option;
}

bool load_net(ncnn::Net& net, const ModelFiles& files, const RuntimeConfig& config, ModelStage stage, TransformerLoRA* lora, TransformerPart part)
{
    net.opt = make_ncnn_option(config, stage);
#if NCNN_VULKAN
    if (config.use_vulkan_compute && stage != ModelStage::Transformer)
    {
        if (ncnn::get_gpu_count() == 0)
            return false;
        int device = config.vulkan_device_index;
        if (device < 0 || device >= ncnn::get_gpu_count())
            device = ncnn::get_default_gpu_index();
        const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device);
        if (!vkdev)
            return false;
        std::error_code error;
        const uint64_t weights = std::filesystem::file_size(files.bin, error);
        if (error)
            return false;
        const uint64_t mib = 1024 * 1024;
        const uint64_t reserve = 384 * mib;
        // When keep_resident is enabled on discrete GPUs (separate host heap), reserve space
        // for DiT Transformer + VAE Decoder based on actual quantized model sizes (falling back
        // to 8 GiB when unspecified) so 16GB GPUs keep Q4_SQ TE+DiT+VAE resident together while
        // <=12GB GPUs cleanly place TextEncoder/VisionEncoder in System RAM without WDDM spikes.
        const uint64_t dynamic_reserve = config.resident_dit_vae_reserve_bytes > 0
            ? config.resident_dit_vae_reserve_bytes
            : (8192ULL * mib);
        const uint64_t resident_vram_reserve =
            (config.keep_resident && has_separate_host_heap(vkdev)
             && (stage == ModelStage::TextEncoder || stage == ModelStage::VisionEncoder))
                ? dynamic_reserve
                : reserve;
        const uint64_t budget = get_gpu_memory_budget(config, vkdev);
        if (config.low_vram < 0 && (weights > budget || resident_vram_reserve > budget - weights))
            net.opt.use_weights_in_host_memory = true;
        const uint64_t resident_weights = net.opt.use_weights_in_host_memory && has_separate_host_heap(vkdev) ? 0 : weights;
        if (resident_weights > budget || reserve > budget - resident_weights)
        {
            fprintf(stderr, "insufficient Vulkan memory to load %s (budget=%llu MB)\n", files.bin.c_str(), (unsigned long long)(budget / mib));
            return false;
        }
    }
#endif
    register_quant_gemm_layer(net);
    if (stage == ModelStage::VaeDecoder)
        register_dupup3d_layer(net);
    if (stage == ModelStage::VaeEncoder)
        register_avgdown3d_layer(net);
    const bool is_vae = (stage == ModelStage::VaeDecoder || stage == ModelStage::VaeEncoder);
    const bool is_te = (stage == ModelStage::TextEncoder);
    if (is_vae)
        register_vae_ops(net);
    if (is_te)
        register_qwen_ops(net);
    if (lora && register_transformer_lora(net, lora, part) != 0)
    {
        fprintf(stderr, "failed to register transformer LoRA layers for %s\n", files.param.c_str());
        return false;
    }
    net.opt.lightmode = true;
    if (is_vae || is_te)
    {
        std::ifstream pfile(files.param);
        if (!pfile)
        {
            fprintf(stderr, "failed to read ncnn param %s\n", files.param.c_str());
            return false;
        }
        std::ostringstream pbuf;
        pbuf << pfile.rdbuf();
        std::string param = pbuf.str();
        const bool ok = is_vae ? rewrite_qwen_vae_fused_param(param) : rewrite_qwen_te_fused_param(param);
        if (!ok || net.load_param_mem(param.c_str()) != 0)
        {
            fprintf(stderr, "failed to load fused %s param %s\n", is_vae ? "vae" : "text_encoder", files.param.c_str());
            return false;
        }
    }
    else if (net.load_param(files.param.c_str()) != 0)
    {
        fprintf(stderr, "failed to load ncnn param %s\n", files.param.c_str());
        return false;
    }
    if (net.load_model(files.bin.c_str()) != 0)
    {
        fprintf(stderr, "failed to load ncnn model %s\n", files.bin.c_str());
        return false;
    }
    return true;
}

} // namespace qwenimage
