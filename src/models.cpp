// qwen-image implemented with ncnn library

#include "models.h"
#include "quant_gemm.h"
#include "qwen_ops.h"

#include <chrono>
#include <filesystem>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

namespace qwenimage {
namespace {
bool exists(const std::string& path)
{
    std::ifstream stream(path, std::ios::binary);
    return static_cast<bool>(stream);
}
bool valid_file_pair(const ModelFiles& files)
{
    return exists(files.param) && exists(files.bin);
}

std::string join_tokens(const std::vector<std::string>& tokens)
{
    std::string line;
    for (size_t i = 0; i < tokens.size(); i++)
    {
        if (i) line += ' ';
        line += tokens[i];
    }
    return line;
}

bool make_sdpa_kvcache_param(const std::string& path, char prefix_char, int expected_blocks, std::string& param)
{
    std::ifstream file(path);
    if (!file)
        return false;

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        lines.push_back(line);
    }
    if (!file.eof() || lines.size() < 2)
        return false;

    int layer_count = 0;
    int blob_count = 0;
    std::istringstream header(lines[1]);
    if (!(header >> layer_count >> blob_count))
        return false;

    int sdpa_count = 0;
    int cached_sdpa_count = 0;
    std::vector<std::string> transformed(lines.size());
    std::vector<std::string> input_layers;
    for (size_t i = 2; i < lines.size(); i++)
    {
        std::istringstream line_stream(lines[i]);
        std::vector<std::string> tokens;
        std::string token;
        while (line_stream >> token)
            tokens.push_back(token);
        if (tokens.size() < 4 || tokens[0] != "SDPA")
        {
            transformed[i] = lines[i];
            continue;
        }

        sdpa_count++;
        int bottom_count = 0;
        int top_count = 0;
        std::istringstream bottom_stream(tokens[2]);
        std::istringstream top_stream(tokens[3]);
        if (!(bottom_stream >> bottom_count) || !(top_stream >> top_count))
            return false;
        if (bottom_count == 6 && top_count == 3)
        {
            bool has_kv_cache = false;
            for (size_t j = 4 + bottom_count + top_count; j < tokens.size(); j++)
                if (tokens[j] == "7=1") has_kv_cache = true;
            if (!has_kv_cache)
                return false;
            cached_sdpa_count++;
            transformed[i] = lines[i];
            continue;
        }
        if (bottom_count != 4 || top_count != 1 || tokens.size() < 9)
            return false;

        const std::string& name = tokens[1];
        if (name.size() < 5 || name[0] != prefix_char
            || name[1] < '0' || name[1] > '9'
            || name[2] < '0' || name[2] > '9')
            return false;
        const int block = (name[1] - '0') * 10 + name[2] - '0';
        if (block >= expected_blocks || name.compare(3, 5, "_sdpa") != 0)
            return false;

        char suffix[8];
        char layer_name[32];
        std::snprintf(suffix, sizeof(suffix), "%02d", block);
        const std::string p(1, prefix_char);
        const std::string key_in = p + suffix + "_cache_k_in";
        const std::string value_in = p + suffix + "_cache_v_in";
        const std::string key_out = p + suffix + "_cache_k_out";
        const std::string value_out = p + suffix + "_cache_v_out";

        std::vector<std::string> upgraded;
        upgraded.reserve(tokens.size() + 6);
        upgraded.insert(upgraded.end(), tokens.begin(), tokens.begin() + 4);
        upgraded[2] = "6";
        upgraded[3] = "3";
        upgraded.insert(upgraded.end(), tokens.begin() + 4, tokens.begin() + 8);
        upgraded.push_back(key_in);
        upgraded.push_back(value_in);
        upgraded.push_back(tokens[8]);
        upgraded.push_back(key_out);
        upgraded.push_back(value_out);
        bool has_kv_cache = false;
        for (size_t j = 9; j < tokens.size(); j++)
        {
            if (tokens[j].compare(0, 2, "7=") == 0)
            {
                upgraded.push_back("7=1");
                has_kv_cache = true;
            }
            else
            {
                upgraded.push_back(tokens[j]);
            }
        }
        if (!has_kv_cache)
            upgraded.push_back("7=1");
        transformed[i] = join_tokens(upgraded);

        std::snprintf(layer_name, sizeof(layer_name), "kvcache_%c_k_%02d", prefix_char, block);
        input_layers.push_back(std::string("Input ") + layer_name + " 0 1 " + key_in);
        std::snprintf(layer_name, sizeof(layer_name), "kvcache_%c_v_%02d", prefix_char, block);
        input_layers.push_back(std::string("Input ") + layer_name + " 0 1 " + value_in);
    }

    if (sdpa_count != expected_blocks)
        return false;
    if (cached_sdpa_count == sdpa_count)
    {
        param.clear();
        for (const std::string& source_line : lines)
            param += source_line + '\n';
        return true;
    }
    if (cached_sdpa_count != 0 || (int)input_layers.size() != expected_blocks * 2)
        return false;

    std::ostringstream counts;
    counts << layer_count + expected_blocks * 2 << ' ' << blob_count + expected_blocks * 4;
    param = lines[0] + '\n' + counts.str() + '\n';
    for (const std::string& input_layer : input_layers)
        param += input_layer + '\n';
    for (size_t i = 2; i < lines.size(); i++)
        param += transformed[i] + '\n';
    return true;
}

bool append_control_projection_graph(std::string& param, float control_scale)
{
    std::istringstream input(param);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line))
        lines.push_back(line);
    if (lines.size() < 2)
        return false;

    int layers = 0;
    int blobs = 0;
    std::istringstream counts(lines[1]);
    if (!(counts >> layers >> blobs))
        return false;
    char scale[64];
    std::snprintf(scale, sizeof(scale), "%.9g", control_scale);
    std::vector<std::string> extra;
    extra.push_back("Input control_base_input_layer 0 1 control_base_input");
    extra.push_back("Input control_before_input_layer 0 1 control_before_input");
    extra.push_back("BinaryOp control_add_before 2 1 control_before_input control_base_input control_add_before_output 0=0");
    for (int i = 0; i < 16; i++)
    {
        char hint[32];
        char scaled[40];
        char block[32];
        char scale_layer[40];
        char add[40];
        std::snprintf(hint, sizeof(hint), "control_after_%02d_input", i);
        std::snprintf(scaled, sizeof(scaled), "control_scaled_%02d", i);
        std::snprintf(block, sizeof(block), "b%02d_out", i * 2);
        std::snprintf(scale_layer, sizeof(scale_layer), "control_scale_%02d", i);
        std::snprintf(add, sizeof(add), "control_add_%02d", i);
        extra.push_back(std::string("Input ") + hint + "_layer 0 1 " + hint);
        extra.push_back(std::string("BinaryOp ") + scale_layer + " 1 1 " + hint + " " + scaled
                        + " 0=2 1=1 2=" + scale);
        extra.push_back(std::string("BinaryOp ") + add + " 2 1 " + block + " " + scaled
                        + " control_add_" + (i < 10 ? "0" : "") + std::to_string(i) + "_output 0=0");
    }
    std::ostringstream output;
    output << lines[0] << '\n' << layers + (int)extra.size() << ' '
           << blobs + (int)extra.size() << '\n';
    for (size_t i = 2; i < lines.size(); i++)
        output << lines[i] << '\n';
    for (const std::string& extra_line : extra)
        output << extra_line << '\n';
    param = output.str();
    return true;
}

bool load_transformer_blocks_net(ncnn::Net& net, const ModelFiles& files, const RuntimeConfig& config, TransformerLoRA* lora, bool controlnet, float control_scale)
{
    net.opt = make_ncnn_option(config, ModelStage::Transformer);
    net.opt.lightmode = true;

    const ncnn::VulkanDevice* target_vkdev = nullptr;
#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute && ncnn::get_gpu_count() > 0)
    {
        int dev = config.vulkan_device_index;
        if (dev < 0 || dev >= ncnn::get_gpu_count())
            dev = ncnn::get_default_gpu_index();
        target_vkdev = ncnn::get_gpu_device(dev);
    }
#endif

    std::string param;
    if (!make_sdpa_kvcache_param(files.param, 'b', 32, param))
    {
        fprintf(stderr, "failed to prepare transformer KV-cache param %s\n", files.param.c_str());
        return false;
    }
    // Non-PDD runtime LoRAs wrap QuantGemm blocks (including img_mlp.out / gemm_6),
    // which requires the standard single-input [silu(gate)*up] tensor rather than
    // the 2-input fused SwiGLU+QuantGemm shortcut.
    const bool allow_swiglu_gemm_fuse = !(lora && lora->has_lora() && !lora->has_pdd_output());
    if (!rewrite_qwen_dit_fused_param(param, true, qwen_sage_attention_enabled(), target_vkdev, net.opt.use_cooperative_matrix, allow_swiglu_gemm_fuse))
    {
        fprintf(stderr, "failed to rewrite fused transformer param %s\n", files.param.c_str());
        return false;
    }
    if (controlnet && !append_control_projection_graph(param, control_scale))
    {
        fprintf(stderr, "failed to prepare in-memory ControlNet graph %s\n", files.param.c_str());
        return false;
    }
    register_quant_gemm_layer(net);
    register_qwen_ops(net);
    if (lora && register_transformer_lora(net, lora, TransformerPart::Blocks) != 0)
    {
        fprintf(stderr, "failed to register transformer block LoRA layers\n");
        return false;
    }
    if (net.load_param_mem(param.c_str()) != 0)
    {
        fprintf(stderr, "failed to load transformer KV-cache param %s\n", files.param.c_str());
        return false;
    }
    if (net.load_model(files.bin.c_str()) != 0)
    {
        fprintf(stderr, "failed to load ncnn model %s\n", files.bin.c_str());
        return false;
    }
    return true;
}
#if NCNN_VULKAN
void set_stage_vkallocators(ncnn::Net& net, std::unique_ptr<ncnn::VkBlobAllocator>& blob_vkallocator, std::unique_ptr<ncnn::VkStagingAllocator>& staging_vkallocator, std::unique_ptr<ncnn::VkBlobAllocator>* workspace_vkallocator = nullptr)
{
    if (!net.opt.use_vulkan_compute)
        return;

    if (!blob_vkallocator)
        blob_vkallocator.reset(new ncnn::VkBlobAllocator(net.vulkan_device()));
    if (!staging_vkallocator)
        staging_vkallocator.reset(new ncnn::VkStagingAllocator(net.vulkan_device()));

    ncnn::VkAllocator* workspace = blob_vkallocator.get();
    if (workspace_vkallocator)
    {
        if (!*workspace_vkallocator)
            workspace_vkallocator->reset(new ncnn::VkBlobAllocator(net.vulkan_device()));
        workspace = workspace_vkallocator->get();
    }

    net.opt.blob_vkallocator = blob_vkallocator.get();
    net.opt.workspace_vkallocator = workspace;
    net.opt.staging_vkallocator = staging_vkallocator.get();
}
#endif
}
bool is_turbo_model_dir(const std::string& model_dir)
{
    std::filesystem::path path = std::filesystem::path(model_dir).lexically_normal();
    if (path.filename().empty())
        path = path.parent_path();
    std::string name = path.filename().string();
    for (char& c : name)
        c = (char)std::tolower((unsigned char)c);
    return name.size() >= 6 && name.compare(name.size() - 6, 6, "-turbo") == 0;
}

std::string resolve_model_file(const std::string& model_dir, const std::string& relative_path)
{
    std::filesystem::path root = std::filesystem::path(model_dir).lexically_normal();
    if (root.filename().empty())
        root = root.parent_path();
    const std::string path = (root / relative_path).string();
    if (!is_turbo_model_dir(model_dir) || exists(path))
        return path;

    const std::string base_path = (root.parent_path() / "qwenimage21" / relative_path).string();
    return exists(base_path) ? base_path : path;
}

ModelPaths make_model_paths(const std::string& model_dir)
{
    auto files = [&](const char* component, const char* name) -> ModelFiles {
        const std::string prefix = std::string(component) + "/" + name + ".ncnn";
        return {resolve_model_file(model_dir, prefix + ".param"),
                resolve_model_file(model_dir, prefix + ".bin")};
    };

    ModelPaths paths;
    paths.text_encoder = files("text_encoder", "text_encoder");
    paths.text_encoder_edit = files("text_encoder_edit", "text_encoder");
    paths.vision_encoder = files("vision", "vision_encoder");
    paths.vae_encoder = files("vae", "encoder");
    paths.vae_decoder = files("vae", "decoder");
    paths.transformer_input = files("transformer", "input");
    paths.transformer_blocks = files("transformer", "blocks");
    paths.transformer_output = files("transformer", "output");
    paths.controlnet = files("controlnet", "controlnet");
    paths.processor_vocab = resolve_model_file(model_dir, "processor/vocab.txt");
    paths.processor_merges = resolve_model_file(model_dir, "processor/merges.txt");
    paths.vision_pos_embed = resolve_model_file(model_dir, "vision/vision_pos_embed.f32");

    return paths;
}
bool validate_model_paths(const ModelPaths& paths, std::string* error)
{
    if (!valid_file_pair(paths.text_encoder)
        || !valid_file_pair(paths.vae_decoder)
        || !valid_file_pair(paths.transformer_input)
        || !valid_file_pair(paths.transformer_blocks)
        || !valid_file_pair(paths.transformer_output))
    {
        if (error) *error = "model graph files are incomplete";
        return false;
    }
    return true;
}
bool validate_edit_model_paths(const ModelPaths& paths, std::string* error)
{
    // The final unified package stores one multimodal text graph.  Older
    // edit packages may still provide a second text_encoder_edit directory.
    if ((!valid_file_pair(paths.text_encoder_edit)
         && !valid_file_pair(paths.text_encoder))
        || !valid_file_pair(paths.vision_encoder)
        || !valid_file_pair(paths.vae_encoder))
    {
        if (error) *error = "edit model graph files are incomplete";
        return false;
    }
    return validate_model_paths(paths, error);
}

bool get_transformer_weight_size(const ModelPaths& paths, uint64_t& bytes, const std::string& controlnet_param, const std::string& lora_path)
{
    bytes = 0;
    for (const ModelFiles* files : {&paths.transformer_input, &paths.transformer_blocks, &paths.transformer_output})
    {
        std::error_code error;
        const uintmax_t size = std::filesystem::file_size(files->bin, error);
        if (error || size > UINT64_MAX - bytes)
        {
            fprintf(stderr, "failed to get transformer model size %s\n", files->bin.c_str());
            return false;
        }
        bytes += size;
    }
    if (!controlnet_param.empty())
    {
        std::string controlnet_bin = controlnet_param;
        const std::string suffix = ".param";
        if (controlnet_bin.size() < suffix.size()
            || controlnet_bin.compare(controlnet_bin.size() - suffix.size(), suffix.size(), suffix) != 0)
        {
            fprintf(stderr, "ControlNet path must point to a .param file\n");
            return false;
        }
        controlnet_bin.replace(controlnet_bin.size() - suffix.size(), suffix.size(), ".bin");
        if (controlnet_param == paths.controlnet.param)
            controlnet_bin = paths.controlnet.bin;
        std::error_code error;
        const uintmax_t size = std::filesystem::file_size(controlnet_bin, error);
        if (error || size > UINT64_MAX - bytes)
        {
            fprintf(stderr, "failed to get executable ControlNet model size %s\n", controlnet_bin.c_str());
            return false;
        }
        bytes += size;
    }
    if (!lora_path.empty())
    {
        std::error_code error;
        const uintmax_t size = std::filesystem::file_size(lora_path, error);
        // safetensors LoRA tensors are expanded to float32 Mat weights
        if (error || size > (UINT64_MAX - bytes) / 2)
        {
            fprintf(stderr, "failed to estimate LoRA adapter weight size %s\n", lora_path.c_str());
            return false;
        }
        bytes += (uint64_t)size * 2;
    }
    return true;
}

QwenModelSet::~QwenModelSet()
{
    unload_all();
}

uint64_t compute_dynamic_dit_vae_reserve(const ModelPaths& paths)
{
    constexpr uint64_t mib = 1024ULL * 1024ULL;
    uint64_t dit_bytes = 0;
    uint64_t vae_bytes = 0;
    std::error_code ec;
    const std::string dit_bins[3] = {
        paths.transformer_input.bin,
        paths.transformer_blocks.bin,
        paths.transformer_output.bin,
    };
    for (const auto& p : dit_bins)
    {
        if (p.empty()) continue;
        const auto sz = std::filesystem::file_size(p, ec);
        if (!ec) dit_bytes += static_cast<uint64_t>(sz);
    }
    if (!paths.vae_decoder.bin.empty())
    {
        const auto sz = std::filesystem::file_size(paths.vae_decoder.bin, ec);
        if (!ec) vae_bytes = static_cast<uint64_t>(sz);
    }
    if (dit_bytes == 0)
        return 8192ULL * mib;
#ifdef _WIN32
    // Preserve extra WDDM DWM headroom on Windows discrete GPUs.
    const uint64_t margin = 1792ULL * mib;
#else
    // Linear VAE FlashAttention workspace eliminates the 1-3.5 GiB quadratic spike.
    const uint64_t margin = 1280ULL * mib;
#endif
    const uint64_t total = dit_bytes + vae_bytes + margin;
    const uint64_t min_reserve = 5632ULL * mib;
    const uint64_t max_reserve = 8192ULL * mib;
    return std::max(min_reserve, std::min(max_reserve, total));
}

bool load_text_encoder_net(
    ncnn::Net& net,
    const ModelFiles& files,
    const RuntimeConfig& config,
    bool edit_mode,
    int& kvcache_layers_out,
    bool& pruned_edit_out,
    uint64_t* effective_reserve_out = nullptr)
{
    kvcache_layers_out = 0;
    pruned_edit_out = false;
    net.opt = make_ncnn_option(config, ModelStage::TextEncoder);
    const ncnn::VulkanDevice* target_vkdev = nullptr;
#if NCNN_VULKAN
    if (config.use_vulkan_compute)
    {
        if (ncnn::get_gpu_count() == 0)
            return false;
        int device = config.vulkan_device_index;
        if (device < 0 || device >= ncnn::get_gpu_count())
            device = ncnn::get_default_gpu_index();
        const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device);
        if (!vkdev)
            return false;
        target_vkdev = vkdev;
        std::error_code error;
        const uint64_t weights = std::filesystem::file_size(files.bin, error);
        if (error)
            return false;
        const uint64_t mib = 1024ULL * 1024ULL;
        const uint64_t reserve = 384ULL * mib;
        const uint64_t dynamic_reserve = config.resident_dit_vae_reserve_bytes > 0
            ? config.resident_dit_vae_reserve_bytes
            : (8192ULL * mib);
        const uint64_t resident_vram_reserve =
            (config.keep_resident && has_separate_host_heap(vkdev)) ? dynamic_reserve : reserve;
        if (effective_reserve_out)
            *effective_reserve_out = resident_vram_reserve;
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
#else
    (void)effective_reserve_out;
#endif
    register_quant_gemm_layer(net);
    register_qwen_ops(net);
    net.opt.lightmode = true;

    std::ifstream pfile(files.param);
    if (!pfile)
    {
        fprintf(stderr, "failed to read text encoder param %s\n", files.param.c_str());
        return false;
    }
    std::ostringstream pbuf;
    pbuf << pfile.rdbuf();
    std::string param = pbuf.str();

    // Benchmark-verified policy:
    // - Edit mode (long sequences T=400..2000): enable full layout fusion, keep edit inputs intact.
    // - Pure T2I mode (short sequences): prune zero edit_* branches, enable 36-layer System Prompt
    //   Prefix KV Cache, and default layout_fuse off on short T2I unless QWEN_TE_LAYOUT_FUSE=1.
    bool enable_layout_fuse = edit_mode;
    if (const char* force_layout = std::getenv("QWEN_TE_LAYOUT_FUSE"))
    {
        if (force_layout[0] != '\0')
            enable_layout_fuse = (std::strcmp(force_layout, "0") != 0);
    }
    const bool enable_kvcache = !edit_mode;
    const bool prune_edit_inputs = !edit_mode;
    if (!rewrite_qwen_te_fused_param(param, enable_kvcache, prune_edit_inputs, enable_layout_fuse,
                                     &kvcache_layers_out, &pruned_edit_out,
                                     target_vkdev, net.opt.use_cooperative_matrix))
    {
        fprintf(stderr, "failed to rewrite text encoder param %s\n", files.param.c_str());
        return false;
    }
    if (net.load_param_mem(param.c_str()) != 0)
    {
        fprintf(stderr, "failed to load fused text encoder param %s\n", files.param.c_str());
        return false;
    }
    if (net.load_model(files.bin.c_str()) != 0)
    {
        fprintf(stderr, "failed to load ncnn model %s\n", files.bin.c_str());
        return false;
    }
    return true;
}

bool QwenModelSet::load_text_encoder(const ModelPaths& paths, const RuntimeConfig& config, bool edit_mode)
{
    const ModelFiles& text_files = edit_mode
        && valid_file_pair(paths.text_encoder_edit)
        ? paths.text_encoder_edit : paths.text_encoder;
    if (config.keep_resident && text_encoder && cached_text_bin_ == text_files.bin
        && cached_text_edit_mode_ == edit_mode
        && (!edit_mode || !text_encoder->opt.use_weights_in_host_memory
            || config.low_vram > 0 || cached_text_host_fallback_))
        return true;

    const auto t0 = std::chrono::steady_clock::now();
    unload_text_encoder();
    // In multimodal edit mode (~1000-2000 tokens), prefer Device VRAM for text_encoder
    // (edit_pipeline unloads it immediately after encoding on <18GB cards) so 12GB GPUs
    // avoid slow PCIe streaming over long sequences while T2I stays host-backed.
    RuntimeConfig load_cfg = config;
    if (edit_mode)
        load_cfg.keep_resident = false;
    if (load_cfg.resident_dit_vae_reserve_bytes == 0)
        load_cfg.resident_dit_vae_reserve_bytes = compute_dynamic_dit_vae_reserve(paths);

    bool te_wants_host = (load_cfg.low_vram > 0);
    bool can_host_fallback = false;
#if NCNN_VULKAN
    std::error_code fsec;
    const uint64_t te_bytes = static_cast<uint64_t>(std::filesystem::file_size(text_files.bin, fsec));
    const bool file_exists = !fsec && te_bytes > 0;
    if (load_cfg.use_vulkan_compute && ncnn::get_gpu_count() > 0)
    {
        int dev = load_cfg.vulkan_device_index;
        if (dev < 0 || dev >= ncnn::get_gpu_count())
            dev = ncnn::get_default_gpu_index();
        const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(dev);
        if (vkdev)
        {
            const uint64_t mib = 1024ULL * 1024ULL;
            const uint64_t reserve = 384ULL * mib;
            const uint64_t resident_vram_reserve =
                (load_cfg.keep_resident && has_separate_host_heap(vkdev))
                ? load_cfg.resident_dit_vae_reserve_bytes
                : reserve;
            const uint64_t budget = get_gpu_memory_budget(load_cfg, vkdev);
            if (load_cfg.low_vram < 0 && file_exists
                && (te_bytes > budget || resident_vram_reserve > budget - te_bytes))
                te_wants_host = true;
            can_host_fallback = !te_wants_host && file_exists && has_separate_host_heap(vkdev);

            if (!te_wants_host)
            {
                uint64_t live_free = 0;
                const uint64_t need_bytes = (file_exists ? te_bytes : 0ULL) + (1024ULL * 1024 * 1024);
                if (get_gpu_live_free_memory(vkdev, live_free) && live_free < need_bytes)
                {
                    if (transformer_blocks || vision_encoder || vae_decoder || vae_encoder)
                    {
                        log_message(LogLevel::Info, "model",
                                    "evicting resident modules before text_encoder load (live_free=%lluMB < need=%lluMB)",
                                    static_cast<unsigned long long>(live_free / (1024ULL * 1024)),
                                    static_cast<unsigned long long>(need_bytes / (1024ULL * 1024)));
                        unload_transformer();
                        unload_vision_encoder();
                        unload_vae_decoder();
                        unload_vae_encoder();
                    }
                }
            }
        }
    }
#endif
    text_encoder.reset(new ncnn::Net());
    int kvc_layers = 0;
    bool pruned_edit = false;
    bool used_host_fallback = false;
    uint64_t effective_reserve = 0;
    if (!load_text_encoder_net(*text_encoder, text_files, load_cfg, edit_mode, kvc_layers, pruned_edit, &effective_reserve))
    {
        unload_text_encoder();
#if NCNN_VULKAN
        if (can_host_fallback)
        {
            // OOM recovery: evict any remaining resident modules and fall back to host-backed weights
            if (transformer_blocks || vision_encoder || vae_decoder || vae_encoder)
            {
                unload_transformer();
                unload_vision_encoder();
                unload_vae_decoder();
                unload_vae_encoder();
            }
            RuntimeConfig host_cfg = load_cfg;
            host_cfg.use_weights_in_host_memory = true;
            host_cfg.low_vram = 1;
            log_message(LogLevel::Warn, "model",
                        "text_encoder VRAM load failed; retrying with host-backed weights");
            text_encoder.reset(new ncnn::Net());
            if (!load_text_encoder_net(*text_encoder, text_files, host_cfg, edit_mode, kvc_layers, pruned_edit, &effective_reserve))
            {
                unload_text_encoder();
                return false;
            }
            used_host_fallback = true;
        }
        else
#endif
        {
            return false;
        }
    }
#if NCNN_VULKAN
    set_stage_vkallocators(*text_encoder, text_encoder_blob_vkallocator, text_encoder_staging_vkallocator);
#endif
    cached_text_bin_ = text_files.bin;
    cached_text_edit_mode_ = edit_mode;
    cached_text_host_fallback_ = used_host_fallback || (load_cfg.low_vram < 0 && text_encoder->opt.use_weights_in_host_memory);
    text_encoder_kvcache_layers_ = kvc_layers;
    text_encoder_pruned_edit_ = pruned_edit;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    log_message(LogLevel::Info, "model", "load text_encoder ms=%.1f edit=%d weights=%s reserve=%lluMB",
                ms, edit_mode ? 1 : 0, text_encoder->opt.use_weights_in_host_memory ? "host" : "vram",
                static_cast<unsigned long long>(effective_reserve / (1024ULL * 1024)));
    return true;
}

bool QwenModelSet::load_vision_encoder(const ModelPaths& paths, const RuntimeConfig& config)
{
    if (config.keep_resident && vision_encoder)
        return true;
    const auto t0 = std::chrono::steady_clock::now();
    unload_vision_encoder();
#if NCNN_VULKAN
    if (config.use_vulkan_compute && !config.use_weights_in_host_memory && ncnn::get_gpu_count() > 0)
    {
        int dev = config.vulkan_device_index;
        if (dev < 0 || dev >= ncnn::get_gpu_count())
            dev = ncnn::get_default_gpu_index();
        const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(dev);
        uint64_t live_free = 0;
        std::error_code fsec;
        const uint64_t vis_bytes = static_cast<uint64_t>(std::filesystem::file_size(paths.vision_encoder.bin, fsec));
        const uint64_t need_bytes = (fsec ? 0ULL : vis_bytes) + (768ULL * 1024 * 1024);
        if (vkdev && get_gpu_live_free_memory(vkdev, live_free) && live_free < need_bytes)
        {
            if (transformer_blocks || text_encoder || vae_decoder || vae_encoder)
            {
                log_message(LogLevel::Info, "model",
                            "evicting resident modules before vision_encoder load (live_free=%lluMB < need=%lluMB)",
                            static_cast<unsigned long long>(live_free / (1024ULL * 1024)),
                            static_cast<unsigned long long>(need_bytes / (1024ULL * 1024)));
                unload_transformer();
                unload_text_encoder();
                unload_vae_decoder();
                unload_vae_encoder();
            }
        }
    }
#endif
    vision_encoder.reset(new ncnn::Net());
    RuntimeConfig vis_cfg = config;
    if (vis_cfg.resident_dit_vae_reserve_bytes == 0)
        vis_cfg.resident_dit_vae_reserve_bytes = compute_dynamic_dit_vae_reserve(paths);
    if (!load_net(*vision_encoder, paths.vision_encoder, vis_cfg,
                  ModelStage::VisionEncoder))
    {
        unload_vision_encoder();
        return false;
    }
#if NCNN_VULKAN
    set_stage_vkallocators(*vision_encoder, vision_encoder_blob_vkallocator, vision_encoder_staging_vkallocator);
#endif
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    log_message(LogLevel::Info, "model", "load vision_encoder ms=%.1f", ms);
    return true;
}

bool QwenModelSet::load_vae_encoder(const ModelPaths& paths, const RuntimeConfig& config)
{
    if (config.keep_resident && vae_encoder)
        return true;
    const auto t0 = std::chrono::steady_clock::now();
    unload_vae_encoder();
    vae_encoder.reset(new ncnn::Net());
    if (!load_net(*vae_encoder, paths.vae_encoder, config,
                  ModelStage::VaeEncoder))
    {
        unload_vae_encoder();
        return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    log_message(LogLevel::Info, "model", "load vae_encoder ms=%.1f", ms);
    return true;
}

bool QwenModelSet::load_vae_decoder(const ModelPaths& paths, const RuntimeConfig& config)
{
    if (config.keep_resident && vae_decoder)
        return true;
    const auto t0 = std::chrono::steady_clock::now();
    unload_vae_decoder();
    vae_decoder.reset(new ncnn::Net());
    if (!load_net(*vae_decoder, paths.vae_decoder, config,
                  ModelStage::VaeDecoder))
    {
        unload_vae_decoder();
        return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    log_message(LogLevel::Info, "model", "load vae_decoder ms=%.1f", ms);
    return true;
}

namespace {
std::string make_transformer_config_prefix(
    const ModelPaths& paths,
    const std::string& lora_path,
    float lora_scale,
    const std::string& controlnet_path,
    float control_scale)
{
    return paths.transformer_blocks.bin + "|" + lora_path + "|" + std::to_string(lora_scale)
        + "|" + controlnet_path + "|" + std::to_string(control_scale) + "|";
}
}

bool QwenModelSet::has_resident_transformer_in_vram(
    const ModelPaths& paths,
    const std::string& lora_path,
    float lora_scale,
    const std::string& controlnet_path,
    float control_scale) const
{
    if (!transformer_blocks || !transformer_input || !transformer_output)
        return false;
    const std::string vram_key = make_transformer_config_prefix(
        paths, lora_path, lora_scale, controlnet_path, control_scale) + "0";
    return cached_transformer_key_ == vram_key;
}

void QwenModelSet::unload_transformer_if_config_changed(
    const ModelPaths& paths,
    const std::string& lora_path,
    float lora_scale,
    const std::string& controlnet_path,
    float control_scale)
{
    if (!transformer_blocks && !transformer_input && !transformer_output)
        return;
    const std::string prefix = make_transformer_config_prefix(
        paths, lora_path, lora_scale, controlnet_path, control_scale);
    if (cached_transformer_key_.compare(0, prefix.size(), prefix) != 0)
        unload_transformer();
}

bool QwenModelSet::load_transformer(const ModelPaths& paths, const RuntimeConfig& config, const std::string& lora_path, float lora_scale, const std::string& controlnet_path, float control_scale)
{
    const std::string key = make_transformer_config_prefix(
        paths, lora_path, lora_scale, controlnet_path, control_scale)
        + (config.use_weights_in_host_memory ? "1" : "0");
    if (config.keep_resident && transformer_blocks && transformer_input && transformer_output
        && cached_transformer_key_ == key)
        return true;

    const auto t0 = std::chrono::steady_clock::now();
    unload_transformer();
#if NCNN_VULKAN
    if (config.use_vulkan_compute && !config.use_weights_in_host_memory && ncnn::get_gpu_count() > 0)
    {
        int dev = config.vulkan_device_index;
        if (dev < 0 || dev >= ncnn::get_gpu_count())
            dev = ncnn::get_default_gpu_index();
        const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(dev);
        uint64_t live_free = 0;
        std::error_code fsec;
        const uint64_t dit_bytes = static_cast<uint64_t>(std::filesystem::file_size(paths.transformer_blocks.bin, fsec));
        const uint64_t need_bytes = (fsec ? 0ULL : dit_bytes) + (1024ULL * 1024 * 1024);
        if (vkdev && get_gpu_live_free_memory(vkdev, live_free) && live_free < need_bytes)
        {
            if (text_encoder || vision_encoder || vae_encoder || vae_decoder)
            {
                log_message(LogLevel::Info, "model",
                            "evicting resident modules before transformer load (live_free=%lluMB < need=%lluMB)",
                            static_cast<unsigned long long>(live_free / (1024ULL * 1024)),
                            static_cast<unsigned long long>(need_bytes / (1024ULL * 1024)));
                unload_text_encoder();
                unload_vision_encoder();
                unload_vae_encoder();
                unload_vae_decoder();
            }
        }
    }
#endif
    if (!lora_path.empty())
    {
        transformer_lora.reset(new TransformerLoRA(lora_path, lora_scale));
        if (!transformer_lora->valid())
        {
            fprintf(stderr, "failed to load transformer LoRA: %s\n", transformer_lora->error().c_str());
            unload_transformer();
            return false;
        }
    }

    RuntimeConfig transformer_config = config;
    if (!controlnet_path.empty())
    {
        transformer_controlnet.reset(new ncnn::Net());
        transformer_controlnet->opt = make_ncnn_option(transformer_config, ModelStage::Transformer);
        transformer_controlnet->opt.lightmode = true;
        register_quant_gemm_layer(*transformer_controlnet);
        register_qwen_ops(*transformer_controlnet);
        std::string controlnet_bin = controlnet_path;
        const std::string suffix = ".param";
        if (controlnet_bin.size() < suffix.size()
            || controlnet_bin.compare(controlnet_bin.size() - suffix.size(), suffix.size(), suffix) != 0)
        {
            fprintf(stderr, "ControlNet path must point to a .param file\n");
            unload_transformer();
            return false;
        }
        controlnet_bin.replace(controlnet_bin.size() - suffix.size(), suffix.size(), ".bin");
        if (controlnet_path == paths.controlnet.param)
            controlnet_bin = paths.controlnet.bin;
        std::string control_param;
        if (!make_sdpa_kvcache_param(controlnet_path, 'c', 16, control_param))
        {
            fprintf(stderr, "failed to prepare ControlNet KV-cache param %s\n", controlnet_path.c_str());
            unload_transformer();
            return false;
        }
        const ncnn::VulkanDevice* cn_vkdev = nullptr;
#if NCNN_VULKAN
        if (transformer_controlnet->opt.use_vulkan_compute && ncnn::get_gpu_count() > 0)
        {
            int dev = transformer_config.vulkan_device_index;
            if (dev < 0 || dev >= ncnn::get_gpu_count())
                dev = ncnn::get_default_gpu_index();
            cn_vkdev = ncnn::get_gpu_device(dev);
        }
#endif
        if (!rewrite_qwen_dit_fused_param(control_param, true, qwen_sage_attention_enabled(),
                                          cn_vkdev, transformer_controlnet->opt.use_cooperative_matrix))
        {
            fprintf(stderr, "failed to rewrite fused ControlNet param %s\n", controlnet_path.c_str());
            unload_transformer();
            return false;
        }
        if (transformer_controlnet->load_param_mem(control_param.c_str()) != 0
            || transformer_controlnet->load_model(controlnet_bin.c_str()) != 0)
        {
            fprintf(stderr, "failed to load executable ControlNet graph %s\n", controlnet_path.c_str());
            unload_transformer();
            return false;
        }
        fprintf(stderr, "ControlNet weights = %s-backed\n",
                transformer_config.use_weights_in_host_memory ? "host" : "device");
    }

    transformer_input.reset(new ncnn::Net());
    if (!load_net(*transformer_input, paths.transformer_input, transformer_config,
                  ModelStage::Transformer, transformer_lora.get(), TransformerPart::Input))
    {
        unload_transformer();
        return false;
    }
    transformer_blocks.reset(new ncnn::Net());
    if (!load_transformer_blocks_net(*transformer_blocks, paths.transformer_blocks,
                                     transformer_config, transformer_lora.get(),
                                     !controlnet_path.empty(), control_scale))
    {
        unload_transformer();
        return false;
    }
    transformer_output.reset(new ncnn::Net());
    if (!load_net(*transformer_output, paths.transformer_output, transformer_config,
                  ModelStage::Transformer, transformer_lora.get(), TransformerPart::Output))
    {
        unload_transformer();
        return false;
    }
    if (transformer_lora && transformer_lora->matched_targets() != transformer_lora->expected_targets())
    {
        bool blocks_has_quant = false;
        for (const ncnn::Layer* layer : transformer_blocks->layers())
        {
            if (layer && layer->type == "QuantGemm")
            {
                blocks_has_quant = true;
                break;
            }
        }
        if (blocks_has_quant && transformer_lora->matched_targets() > 0)
        {
            fprintf(stderr, "LoRA matched %zu of %zu Gemm targets (QuantGemm blocks pre-fused; input/output/PDD/RMSNorm active)\n",
                    transformer_lora->matched_targets(), transformer_lora->expected_targets());
        }
        else
        {
            fprintf(stderr, "LoRA matched %zu of %zu projection targets\n",
                    transformer_lora->matched_targets(), transformer_lora->expected_targets());
            unload_transformer();
            return false;
        }
    }
#if NCNN_VULKAN
    set_stage_vkallocators(*transformer_input, transformer_blob_vkallocator, transformer_staging_vkallocator, &transformer_workspace_vkallocator);
    set_stage_vkallocators(*transformer_blocks, transformer_blob_vkallocator, transformer_staging_vkallocator, &transformer_workspace_vkallocator);
    set_stage_vkallocators(*transformer_output, transformer_blob_vkallocator, transformer_staging_vkallocator, &transformer_workspace_vkallocator);
    if (transformer_controlnet)
        set_stage_vkallocators(*transformer_controlnet, transformer_blob_vkallocator, transformer_staging_vkallocator, &transformer_workspace_vkallocator);
#endif
    cached_transformer_key_ = key;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    log_message(
        LogLevel::Info,
        "model",
        "load transformer ms=%.1f weights=%s lora=%s",
        ms,
        config.use_weights_in_host_memory ? "host" : "vram",
        lora_path.empty() ? "none" : "active");
    return true;
}

void QwenModelSet::unload_text_encoder()
{
    text_encoder.reset();
    cached_text_bin_.clear();
    cached_text_edit_mode_ = false;
    cached_text_host_fallback_ = false;
    text_encoder_kvcache_layers_ = 0;
    text_encoder_pruned_edit_ = false;
#if NCNN_VULKAN
    text_encoder_blob_vkallocator.reset();
    text_encoder_staging_vkallocator.reset();
#endif
}

void QwenModelSet::unload_vision_encoder()
{
    vision_encoder.reset();
#if NCNN_VULKAN
    vision_encoder_blob_vkallocator.reset();
    vision_encoder_staging_vkallocator.reset();
#endif
}

void QwenModelSet::unload_vae_encoder()
{
    vae_encoder.reset();
}

void QwenModelSet::unload_vae_decoder()
{
    vae_decoder.reset();
}

void QwenModelSet::unload_transformer()
{
    if (on_before_unload_transformer)
        on_before_unload_transformer();
    // release the large block graph before the small input/output graphs
    cached_transformer_key_.clear();
    transformer_controlnet.reset();
    transformer_blocks.reset();
    transformer_input.reset();
    transformer_output.reset();
    transformer_lora.reset();
#if NCNN_VULKAN
    transformer_workspace_vkallocator.reset();
    transformer_blob_vkallocator.reset();
    transformer_staging_vkallocator.reset();
#endif
}

void QwenModelSet::clear_transformer_workspace() const
{
#if NCNN_VULKAN
    // Workspace allocations use a dedicated allocator so clearing them can never
    // destroy model weights or in-flight blob views, which share the main blob
    // allocator. Staging buffers are left to the allocator's normal reuse and are
    // released on unload.
    if (transformer_workspace_vkallocator)
        transformer_workspace_vkallocator->clear();
#endif
}

void QwenModelSet::unload_all()
{
    unload_text_encoder();
    unload_vision_encoder();
    unload_vae_encoder();
    unload_vae_decoder();
    unload_transformer();
}

bool QwenModelSet::has_loaded_models() const
{
    return static_cast<bool>(text_encoder)
        || static_cast<bool>(vision_encoder)
        || static_cast<bool>(vae_encoder)
        || static_cast<bool>(vae_decoder)
        || static_cast<bool>(transformer_blocks);
}
}
