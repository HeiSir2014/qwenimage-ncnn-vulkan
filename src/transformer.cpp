// qwen-image implemented with ncnn library

#include "transformer.h"
#include "qwen_ops.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <memory>
#include <thread>
#include <unordered_map>

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace qwenimage {
namespace {
constexpr int kLatentDim = 64;
constexpr int kHiddenDim = 4096;
constexpr int kRopeDim = 64;
constexpr int kModulationDim = 16384;
constexpr int kTheta = 10000;
constexpr int kTransformerBlocks = 32;

float round_to_bfloat16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= 0xffff0000u;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// sdpa binds the attention-mask buffer as a 16-bit storage buffer when bf16
// storage is active, and VkCompute::record_clone() copies the host bytes
// verbatim (no type cast).  The host mask therefore has to be pre-converted to
// bf16 to match the shader.  Guarding this on use_bf16_storage alone missed the
// bf16 *packed* fallback that ncnn selects on a device without native bf16
// storage (net.cpp clears use_bf16_storage but keeps use_bf16_packed): on such a
// device (e.g. Tesla V100, no VK_KHR_shader_bfloat16) the fp32 mask was uploaded
// raw and re-read as bf16, corrupting the attention mask and garbling prompt
// following.  The fp32 build keeps fp32 blobs, so the mask is used as-is.
bool cast_mask_to_storage(const ncnn::Mat& src, ncnn::Mat& dst, const ncnn::Option& opt)
{
    if (opt.use_bf16_storage || opt.use_bf16_packed)
    {
        ncnn::cast_float32_to_bfloat16(src, dst, opt);
        return !dst.empty();
    }
    dst = src;
    return !dst.empty();
}

bool is_matrix(const ncnn::Mat& value, int width, int height)
{
    return !value.empty() && value.dims == 2 && value.w == width && value.h == height && value.elempack == 1 && value.elembits() == 32 && value.refcount;
}

bool valid_hidden(const ncnn::Mat& value, int sequence)
{
    return !value.empty() && value.refcount && value.dims == 2 && value.w == kHiddenDim && value.h * value.elempack == sequence && (value.elembits() == 16 || value.elembits() == 32);
}

void make_axis(double position, int dim, float* cos, float* sin)
{
    for (int i = 0; i < dim / 2; i++)
    {
        const float inv = 1.f / std::pow((float)kTheta, (float)(2 * i) / dim);
        const float angle = static_cast<float>(position) * inv;
        cos[i] = std::cos(angle);
        sin[i] = std::sin(angle);
    }
}

bool blocks_use_fused_adaln(const ncnn::Net& net)
{
    for (const ncnn::Layer* layer : net.layers())
    {
        if (layer && layer->type == "QwenAdaLNAffine")
            return true;
    }
    return false;
}

bool can_broadcast_modulation(const QwenModelSet& models)
{
    return models.transformer_blocks
        && !models.transformer_controlnet
        && blocks_use_fused_adaln(*models.transformer_blocks);
}

bool use_sage_target_mask_sentinel(const QwenModelSet& models, const RuntimeConfig& config)
{
#if NCNN_VULKAN
    return config.use_vulkan_compute
        && models.transformer_blocks
        && !models.transformer_controlnet
        && qwen_sage_attention_available(models.transformer_blocks->vulkan_device(), models.transformer_blocks->opt);
#else
    (void)models;
    (void)config;
    return false;
#endif
}

bool make_modulation_rows(const ncnn::Mat& source, int source_row, int rows, std::array<ncnn::Mat, 4>& expanded, bool row_broadcast = false)
{
    if (source.dims != 2 || source.w != kModulationDim || source.h != 2 || source.elempack != 1 || source.elembits() != 32 || source_row < 0 || source_row >= source.h || rows <= 0)
        return false;
    const int out_rows = row_broadcast ? 1 : rows;
    for (int part = 0; part < 4; part++)
    {
        expanded[part].create(kHiddenDim, out_rows);
        if (expanded[part].empty())
            return false;
        for (int row = 0; row < out_rows; row++)
            std::memcpy(expanded[part].row(row), source.row(source_row) + (size_t)part * kHiddenDim, (size_t)kHiddenDim * sizeof(float));
    }
    return true;
}

bool expand_temb_row(const ncnn::Mat& source, int source_row, int rows, ncnn::Mat& expanded)
{
    if (source.dims != 2 || source.w != kHiddenDim || source.h != 2 || source.elempack != 1 || source.elembits() != 32 || source_row < 0 || source_row >= source.h || rows <= 0)
        return false;
    expanded.create(kHiddenDim, rows);
    if (expanded.empty())
        return false;
    for (int row = 0; row < rows; row++)
        std::memcpy(expanded.row(row), source.row(source_row), (size_t)kHiddenDim * sizeof(float));
    return true;
}

bool copy_rows(const ncnn::Mat& source, int first_row, int rows, int width, ncnn::Mat& output)
{
    if (source.dims != 2 || source.w != width || source.elempack != 1 || source.elembits() != 32 || first_row < 0 || rows <= 0 || first_row + rows > source.h)
        return false;
    output.create(width, rows);
    if (output.empty())
        return false;
    for (int row = 0; row < rows; row++)
        std::memcpy(output.row(row), source.row(first_row + row), (size_t)width * sizeof(float));
    return true;
}

bool crop_square_prefix(const ncnn::Mat& source, int prefix_tokens, ncnn::Mat& output)
{
    if (source.dims != 2 || source.w != source.h || prefix_tokens <= 0 || prefix_tokens > source.h || source.elempack != 1 || source.elembits() != 32)
        return false;
    output.create(prefix_tokens, prefix_tokens);
    if (output.empty())
        return false;
    for (int row = 0; row < prefix_tokens; row++)
        std::memcpy(output.row(row), source.row(row), (size_t)prefix_tokens * sizeof(float));
    return true;
}

bool make_target_mask(int prefix_tokens, int target_tokens, ncnn::Mat& mask, bool sage_sentinel = false)
{
    if (prefix_tokens <= 0 || target_tokens <= 0)
        return false;
    if (sage_sentinel)
    {
        mask.create(1);
        if (mask.empty())
            return false;
        mask.fill(0.f);
        return true;
    }
    mask.create(prefix_tokens + target_tokens, target_tokens);
    if (mask.empty())
        return false;
    mask.fill(0.f);
    return true;
}

bool build_edit_layout(int text_tokens, const std::vector<unsigned char>& text_image_slots, const std::vector<TransformerImageShape>& image_shapes, int target_tokens, std::vector<int>& image_ids, std::vector<unsigned char>& target_mask, int& condition_tokens)
{
    if (text_tokens <= 0 || text_image_slots.size() != (size_t)text_tokens || image_shapes.size() < 2)
        return false;
    const int condition_count = (int)image_shapes.size() - 1;
    int expected_slots = 0;
    condition_tokens = 0;
    for (int i = 0; i < condition_count; i++)
    {
        const int h = image_shapes[i].height;
        const int w = image_shapes[i].width;
        if (h <= 0 || w <= 0 || (h * w) % 4 != 0)
            return false;
        expected_slots += h * w / 4;
        condition_tokens += h * w;
    }
    const int target_h = image_shapes.back().height;
    const int target_w = image_shapes.back().width;
    if (target_h <= 0 || target_w <= 0 || target_h * target_w != target_tokens || target_tokens % 4)
        return false;

    int actual_slots = 0;
    for (unsigned char value : text_image_slots)
        actual_slots += value ? 1 : 0;
    if (actual_slots != expected_slots)
        return false;

    image_ids.clear();
    target_mask.clear();
    image_ids.reserve((size_t)text_tokens + target_tokens);
    target_mask.reserve((size_t)text_tokens + target_tokens);
    int block = 0;
    int used_in_block = 0;
    for (int i = 0; i < text_tokens; i++)
    {
        if (!text_image_slots[i])
        {
            image_ids.push_back(-1);
            target_mask.push_back(0);
            continue;
        }
        while (block < condition_count && used_in_block >= image_shapes[block].height * image_shapes[block].width / 4)
        {
            block++;
            used_in_block = 0;
        }
        if (block >= condition_count)
            return false;
        for (int j = 0; j < 4; j++)
        {
            image_ids.push_back(block);
            target_mask.push_back(0);
        }
        used_in_block++;
    }
    int counted = 0;
    for (int id : image_ids)
        if (id >= 0) counted++;
    if (counted != condition_tokens)
        return false;
    const int target_block = condition_count;
    for (int i = 0; i < target_tokens; i++)
    {
        image_ids.push_back(target_block);
        target_mask.push_back(1);
    }
    return true;
}

bool make_edit_rope(const std::vector<int>& image_ids, const std::vector<TransformerImageShape>& image_shapes, ncnn::Mat& cos, ncnn::Mat& sin)
{
    const int sequence = (int)image_ids.size();
    const int block_count = (int)image_shapes.size();
    std::vector<int> frame(sequence, 0);
    std::vector<int> height(sequence, 0);
    std::vector<int> width(sequence, 0);
    int cursor = 0;
    int position = 0;
    for (int block = 0; block < block_count; block++)
    {
        int begin = -1;
        for (int i = cursor; i < sequence; i++)
            if (image_ids[i] == block)
            {
                begin = i;
                break;
            }
        if (begin < 0)
            return false;
        for (int i = cursor; i < begin; i++)
            frame[i] = position++;
        const int h = image_shapes[block].height;
        const int w = image_shapes[block].width;
        const int count = h * w;
        if (begin + count > sequence)
            return false;
        int row = begin;
        for (int y = -(h - h / 2); y < h / 2; y++)
            for (int x = 0; x < w; x++, row++)
            {
                frame[row] = position;
                height[row] = y;
            }
        row = begin;
        for (int y = 0; y < h; y++)
            for (int x = -(w - w / 2); x < w / 2; x++, row++)
                width[row] = x;
        cursor = begin + count;
        position += std::max(h, w);
    }
    for (int i = cursor; i < sequence; i++)
        frame[i] = position++;
    for (int i = 0; i < sequence; i++)
        if (image_ids[i] < 0)
        {
            height[i] = frame[i];
            width[i] = frame[i];
        }

    cos.create(kRopeDim, sequence);
    sin.create(kRopeDim, sequence);
    if (cos.empty() || sin.empty())
        return false;
    for (int i = 0; i < sequence; i++)
    {
        make_axis(frame[i], 16, cos.row(i), sin.row(i));
        make_axis(height[i], 56, cos.row(i) + 8, sin.row(i) + 8);
        make_axis(width[i], 56, cos.row(i) + 36, sin.row(i) + 36);
    }
    return true;
}

bool make_edit_attention_mask(const std::vector<int>& image_ids, int prefix_tokens, ncnn::Mat& mask)
{
    if (prefix_tokens <= 0 || prefix_tokens > (int)image_ids.size())
        return false;
    mask.create(prefix_tokens, prefix_tokens);
    if (mask.empty())
        return false;
    mask.fill(-1.0e30f);
    for (int q = 0; q < prefix_tokens; q++)
    {
        float* row = mask.row(q);
        for (int k = 0; k < prefix_tokens; k++)
        {
            const bool same_image = image_ids[q] >= 0 && image_ids[q] == image_ids[k];
            if (k <= q || same_image)
                row[k] = 0.f;
        }
    }
    return true;
}
}

bool QwenTransformer::make_rope(int text_tokens, int valid_text_tokens, int latent_height, int latent_width, ncnn::Mat& cos, ncnn::Mat& sin)
{
    if (text_tokens <= 0 || latent_height <= 0 || latent_width <= 0)
        return false;
    const int sequence = text_tokens + latent_height * latent_width;
    cos.create(kRopeDim, sequence);
    sin.create(kRopeDim, sequence);
    if (cos.empty() || sin.empty())
        return false;
    for (int i = 0; i < text_tokens; i++)
    {
        make_axis(i, 16, cos.row(i), sin.row(i));
        make_axis(i, 56, cos.row(i) + 8, sin.row(i) + 8);
        make_axis(i, 56, cos.row(i) + 36, sin.row(i) + 36);
    }
    for (int y = 0; y < latent_height; y++)
        for (int x = 0; x < latent_width; x++)
        {
            const int row = text_tokens + y * latent_width + x;
            make_axis(valid_text_tokens, 16, cos.row(row), sin.row(row));
            make_axis(y - (latent_height - latent_height / 2), 56, cos.row(row) + 8, sin.row(row) + 8);
            make_axis(x - (latent_width - latent_width / 2), 56, cos.row(row) + 36, sin.row(row) + 36);
        }
    return true;
}

bool QwenTransformer::make_attention_mask(int text_tokens, int valid_text_tokens, int image_tokens, ncnn::Mat& mask)
{
    const int sequence = text_tokens + image_tokens;
    if (text_tokens <= 0 || valid_text_tokens < 0 || valid_text_tokens > text_tokens || image_tokens <= 0)
        return false;
    mask.create(sequence, sequence);
    if (mask.empty())
        return false;
    mask.fill(-1.0e30f);
    for (int q = 0; q < sequence; q++)
    {
        float* row = mask.row(q);
        for (int k = 0; k < sequence; k++)
        {
            const bool allowed = q < text_tokens ? k <= q && k < valid_text_tokens : k < valid_text_tokens || k >= text_tokens;
            if (allowed)
                row[k] = 0.f;
        }
    }
    return true;
}

bool QwenTransformer::initialize_block_blobs()
{
    if (!models_.transformer_blocks)
        return false;
    const std::vector<ncnn::Blob>& blobs = models_.transformer_blocks->blobs();
    auto find_blob = [&](const std::string& name) {
        for (size_t i = 0; i < blobs.size(); i++)
            if (blobs[i].name == name)
                return (int)i;
        return -1;
    };
    for (int block = 0; block < kTransformerBlocks; block++)
    {
        char prefix[8];
        std::snprintf(prefix, sizeof(prefix), "b%02d", block);
        const std::string p = prefix;
        BlockBlobs& b = block_blobs_[block];
        b.residual = find_blob(p + "_1");
        b.normalized = find_blob(p + "_2");
        b.modulation[0] = find_blob(p + "_10");
        b.modulation[1] = find_blob(p + "_11");
        b.modulation[2] = find_blob(p + "_86");
        b.modulation[3] = find_blob(p + "_87");
        b.cos_q = find_blob(p + "_rotary_cos_q");
        b.cos_k = find_blob(p + "_rotary_cos_k");
        b.sin_q = find_blob(p + "_rotary_sin_q");
        b.sin_k = find_blob(p + "_rotary_sin_k");
        b.mask = find_blob(p + "_in4");
        b.output = find_blob(block == kTransformerBlocks - 1 ? "out0" : p + "_out");
        b.cache_k_in = find_blob(p + "_cache_k_in");
        b.cache_v_in = find_blob(p + "_cache_v_in");
        b.cache_k_out = find_blob(p + "_cache_k_out");
        b.cache_v_out = find_blob(p + "_cache_v_out");
        if (b.residual < 0 || b.normalized < 0 || b.output < 0 || b.mask < 0
            || b.cos_q < 0 || b.cos_k < 0 || b.sin_q < 0 || b.sin_k < 0
            || b.cache_k_in < 0 || b.cache_v_in < 0 || b.cache_k_out < 0 || b.cache_v_out < 0
            || b.modulation[0] < 0 || b.modulation[1] < 0 || b.modulation[2] < 0 || b.modulation[3] < 0)
        {
            fprintf(stderr, "transformer block %02d blob map invalid: residual=%d normalized=%d mod=%d,%d,%d,%d rope=%d,%d,%d,%d mask=%d output=%d cache=%d,%d,%d,%d\n",
                    block, b.residual, b.normalized, b.modulation[0], b.modulation[1], b.modulation[2], b.modulation[3], b.cos_q, b.cos_k, b.sin_q, b.sin_k, b.mask, b.output, b.cache_k_in, b.cache_v_in, b.cache_k_out, b.cache_v_out);
            return false;
        }
    }
    if (models_.transformer_controlnet)
    {
        const std::vector<ncnn::Blob>& control_blobs = models_.transformer_controlnet->blobs();
        auto find_control_blob = [&](const std::string& name) {
            for (size_t i = 0; i < control_blobs.size(); i++)
                if (control_blobs[i].name == name)
                    return (int)i;
            return -1;
        };
        control_net_blobs_.image_input = find_control_blob("control_context");
        control_net_blobs_.image_output = find_control_blob("control_image_features");
        control_net_blobs_.before_input = find_control_blob("control_joint");
        control_net_blobs_.before_output = find_control_blob("control_before_output");
        control_net_blobs_.rope_cos = find_control_blob("control_rope_cos");
        control_net_blobs_.rope_sin = find_control_blob("control_rope_sin");
        control_net_blobs_.mask = find_control_blob("control_mask");
        const char* const mod_suffixes[4] = {"10", "11", "86", "87"};
        for (int i = 0; i < 16; i++)
        {
            char prefix[16];
            char name[64];
            std::snprintf(prefix, sizeof(prefix), "c%02d", i);
            control_net_blobs_.hidden[i] = find_control_blob(std::string(prefix) + "_hidden");
            control_net_blobs_.output[i] = find_control_blob(std::string(prefix) + "_state");
            std::snprintf(name, sizeof(name), "control_after_%02d_output", i);
            control_net_blobs_.after_output[i] = find_control_blob(name);
            control_net_blobs_.cache_k_in[i] = find_control_blob(std::string(prefix) + "_cache_k_in");
            control_net_blobs_.cache_v_in[i] = find_control_blob(std::string(prefix) + "_cache_v_in");
            control_net_blobs_.cache_k_out[i] = find_control_blob(std::string(prefix) + "_cache_k_out");
            control_net_blobs_.cache_v_out[i] = find_control_blob(std::string(prefix) + "_cache_v_out");
            for (int j = 0; j < 4; j++)
                control_net_blobs_.modulation[i][j] = find_control_blob(std::string(prefix) + "_" + mod_suffixes[j]);
        }
        if (control_net_blobs_.image_input < 0 || control_net_blobs_.image_output < 0
            || control_net_blobs_.before_input < 0 || control_net_blobs_.before_output < 0
            || control_net_blobs_.rope_cos < 0 || control_net_blobs_.rope_sin < 0
            || control_net_blobs_.mask < 0)
            return false;
        for (int i = 0; i < 16; i++)
        {
            if (control_net_blobs_.hidden[i] < 0 || control_net_blobs_.output[i] < 0
                || control_net_blobs_.after_output[i] < 0
                || control_net_blobs_.cache_k_in[i] < 0 || control_net_blobs_.cache_v_in[i] < 0
                || control_net_blobs_.cache_k_out[i] < 0 || control_net_blobs_.cache_v_out[i] < 0)
                return false;
            for (int j = 0; j < 4; j++)
                if (control_net_blobs_.modulation[i][j] < 0)
                    return false;
        }

        control_blobs_.before_input = find_blob("control_before_input");
        control_blobs_.base_input = find_blob("control_base_input");
        control_blobs_.add_before_output = find_blob("control_add_before_output");
        for (int i = 0; i < 16; i++)
        {
            char name[64];
            std::snprintf(name, sizeof(name), "control_after_%02d_input", i);
            control_blobs_.after_input[i] = find_blob(name);
            std::snprintf(name, sizeof(name), "control_add_%02d_output", i);
            control_blobs_.add_output[i] = find_blob(name);
        }
        if (control_blobs_.before_input < 0 || control_blobs_.base_input < 0
            || control_blobs_.add_before_output < 0)
            return false;
        for (int i = 0; i < 16; i++)
            if (control_blobs_.after_input[i] < 0 || control_blobs_.add_output[i] < 0)
                return false;
    }
    return true;
}

bool QwenTransformer::project_text(const ncnn::Mat& text, ncnn::Mat& projected, int output_type) const
{
    if (!models_.transformer_input || !is_matrix(text, kHiddenDim, text_tokens_))
        return false;
    ncnn::Extractor ex = models_.transformer_input->create_extractor();
    if (ex.input("in1", text) != 0 || ex.extract("9", projected, output_type) != 0)
        return false;
    return valid_hidden(projected, text_tokens_);
}

bool QwenTransformer::project_latents(const ncnn::Mat& latents, ncnn::Mat& projected, int output_type) const
{
    if (!models_.transformer_input || !is_matrix(latents, kLatentDim, latents.h))
        return false;
    ncnn::Extractor ex = models_.transformer_input->create_extractor();
    if (ex.input("in0", latents) != 0 || ex.extract("5", projected, output_type) != 0)
        return false;
    return valid_hidden(projected, latents.h);
}

#if NCNN_VULKAN
bool QwenTransformer::project_latents_vulkan(const ncnn::Mat& latents, ncnn::VkMat& projected) const
{
    if (!models_.transformer_input || !is_matrix(latents, kLatentDim, latents.h))
        return false;
    const ncnn::Net& net = *models_.transformer_input;
    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("in0", latents) != 0)
        return false;
    ncnn::VkCompute cmd(net.vulkan_device());
    return ex.extract("5", projected, cmd) == 0 && cmd.submit_and_wait() == 0 && !projected.empty() && projected.dims == 2 && projected.w == kHiddenDim && projected.h * projected.elempack == latents.h;
}
#endif

bool QwenTransformer::run_time_condition(float timestep, ncnn::Mat& modulation, ncnn::Mat& temb) const
{
    if (!models_.transformer_input)
        return false;
    ncnn::Mat time(1);
    if (time.empty())
        return false;
    if (models_.transformer_lora && models_.transformer_lora->has_pdd_output())
    {
        const float timestep_scaled = round_to_bfloat16(timestep * 1000.f);
        timestep = round_to_bfloat16(timestep_scaled / 1000.f);
    }
    time[0] = timestep;
    ncnn::Extractor ex = models_.transformer_input->create_extractor();
    if (ex.input("in2", time) != 0 || ex.extract("out1", modulation) != 0 || ex.extract("out2", temb) != 0)
        return false;
    return is_matrix(modulation, kModulationDim, 2) && is_matrix(temb, kHiddenDim, 2);
}

bool QwenTransformer::prepare_prefix(const ncnn::Mat& hidden, const ncnn::Mat& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask)
{
    prefix_ready_ = false;
    reset_step_cache();
#if NCNN_VULKAN
    target_cos_vk_.release();
    target_sin_vk_.release();
    target_mask_vk_.release();
#endif
    std::array<ncnn::Mat, 4> prefix_modulation;
    if (!models_.transformer_blocks || prefix_tokens_ <= 0 || !valid_hidden(hidden, prefix_tokens_)
        || !is_matrix(cos, kRopeDim, prefix_tokens_) || !is_matrix(sin, kRopeDim, prefix_tokens_)
        || !is_matrix(mask, prefix_tokens_, prefix_tokens_)
        || !make_modulation_rows(modulation, 1, prefix_tokens_, prefix_modulation, can_broadcast_modulation(models_)))
        return false;
    if (!initialize_block_blobs())
    {
        fprintf(stderr, "transformer block internal blob metadata is incomplete\n");
        return false;
    }

    prefix_cache_.clear();
    prefix_cache_.resize(kTransformerBlocks);
    prefix_kvcache_allocator_.reset(new ncnn::PoolAllocator());
    decode_kvcache_allocator_.reset(new ncnn::PoolAllocator());
#if NCNN_VULKAN
    prefix_kvcache_vkallocator_.reset();
    decode_kvcache_vkallocator_.reset();
    prefetch_blob_vkallocator_.reset();
    prefetch_staging_vkallocator_.reset();
#endif

#if NCNN_VULKAN
    if (config_.use_vulkan_compute)
    {
        const ncnn::Net& net = *models_.transformer_blocks;
        prefix_kvcache_vkallocator_.reset(new ncnn::VkBlobAllocator(net.vulkan_device()));
        decode_kvcache_vkallocator_.reset(new ncnn::VkBlobAllocator(net.vulkan_device()));
        if (config_.use_kvcache_in_host_memory)
        {
            prefetch_blob_vkallocator_.reset(new ncnn::VkBlobAllocator(net.vulkan_device()));
            prefetch_staging_vkallocator_.reset(new ncnn::VkStagingAllocator(net.vulkan_device()));
        }
        ncnn::VkMat hidden_vk;
        {
            ncnn::VkCompute upload_cmd(net.vulkan_device());
            upload_cmd.record_upload(hidden, hidden_vk, net.opt);
            if (hidden_vk.empty() || upload_cmd.submit_and_wait() != 0)
                return false;
        }
        ncnn::VkMat final_hidden;
        if (!run_blocks_vulkan(hidden_vk, prefix_modulation, cos, sin, mask, true, final_hidden))
            return false;
    }
    else
#endif
    {
        ncnn::Mat final_hidden;
        if (!run_blocks_cpu(hidden, prefix_modulation, cos, sin, mask, true, final_hidden))
            return false;
    }
    // prefill views are gone; persistent kv uses separate allocators
    models_.clear_transformer_workspace();
    prefix_ready_ = true;
    return true;
}

bool QwenTransformer::prepare_controlnet(const ncnn::Mat& control_context, const ncnn::Mat& prefix_hidden, const ncnn::Mat& modulation, const ncnn::Mat& prefix_cos, const ncnn::Mat& prefix_sin, const ncnn::Mat& prefix_mask)
{
    control_ready_ = false;
    prefix_ready_ = false;
    reset_step_cache();
    control_before_target_.release();
#if NCNN_VULKAN
    control_before_target_vk_.release();
    target_cos_vk_.release();
    target_sin_vk_.release();
    target_mask_vk_.release();
#endif
    std::array<ncnn::Mat, 4> prefix_modulation;
    if (!models_.transformer_controlnet || !models_.transformer_blocks
        || prefix_tokens_ <= 0 || image_tokens_ <= 0
        || !is_matrix(control_context, 129, image_tokens_)
        || !valid_hidden(prefix_hidden, prefix_tokens_)
        || !is_matrix(prefix_cos, kRopeDim, prefix_tokens_)
        || !is_matrix(prefix_sin, kRopeDim, prefix_tokens_)
        || !is_matrix(prefix_mask, prefix_tokens_, prefix_tokens_)
        || !make_modulation_rows(modulation, 1, prefix_tokens_, prefix_modulation))
        return false;
    if (!initialize_block_blobs())
    {
        fprintf(stderr, "ControlNet graph blob map is incomplete\n");
        return false;
    }

    ncnn::Mat image_features;
#if NCNN_VULKAN
    const bool use_vulkan = config_.use_vulkan_compute;
    if (use_vulkan)
    {
        const ncnn::Net& controlnet = *models_.transformer_controlnet;
        ncnn::VkCompute image_cmd(controlnet.vulkan_device());
        ncnn::VkMat context_vk;
        ncnn::VkMat image_features_vk;
        image_cmd.record_upload(control_context, context_vk, controlnet.opt);
        ncnn::Extractor image_ex = controlnet.create_extractor();
        if (context_vk.empty() || image_ex.input(control_net_blobs_.image_input, context_vk) != 0
            || image_ex.extract(control_net_blobs_.image_output, image_features_vk, image_cmd) != 0
            || image_cmd.submit_and_wait() != 0 || image_features_vk.empty())
            return false;

        ncnn::VkCompute download_cmd(controlnet.vulkan_device());
        download_cmd.record_download(image_features_vk, image_features, controlnet.opt);
        if (image_features.empty() || download_cmd.submit_and_wait() != 0)
            return false;
        if (image_features.elempack != 1)
        {
            ncnn::Mat unpacked;
            ncnn::convert_packing(image_features, unpacked, 1, controlnet.opt);
            if (unpacked.empty())
                return false;
            image_features = unpacked;
        }
    }
    else
#endif
    {
        ncnn::Extractor image_ex = models_.transformer_controlnet->create_extractor();
        if (image_ex.input(control_net_blobs_.image_input, control_context) != 0
            || image_ex.extract(control_net_blobs_.image_output, image_features, 0) != 0)
            return false;
    }
    if (image_features.empty() || image_features.dims != 2 || image_features.w != kHiddenDim
        || image_features.h != image_tokens_ || image_features.elempack != 1
        || (image_features.elembits() != 16 && image_features.elembits() != 32))
    {
        fprintf(stderr, "ControlNet image projection failed\n");
        return false;
    }

    ncnn::Mat prefix_zeros;
    prefix_zeros.create(kHiddenDim, prefix_tokens_, image_features.elemsize, 1);
    if (prefix_zeros.empty())
        return false;
    std::memset(prefix_zeros.data, 0, prefix_zeros.total() * prefix_zeros.elemsize);

    prefix_cache_.clear();
    prefix_cache_.resize(kTransformerBlocks);
    control_prefix_cache_.clear();
    control_prefix_cache_.resize(16);
    prefix_kvcache_allocator_.reset(new ncnn::PoolAllocator());
    decode_kvcache_allocator_.reset(new ncnn::PoolAllocator());
#if NCNN_VULKAN
    prefix_kvcache_vkallocator_.reset();
    decode_kvcache_vkallocator_.reset();
    if (use_vulkan)
    {
        const ncnn::Net& controlnet = *models_.transformer_controlnet;
        const ncnn::Net& blocks_net = *models_.transformer_blocks;
        prefix_kvcache_vkallocator_.reset(new ncnn::VkBlobAllocator(blocks_net.vulkan_device()));
        decode_kvcache_vkallocator_.reset(new ncnn::VkBlobAllocator(blocks_net.vulkan_device()));
        ncnn::Option persistent_opt = blocks_net.opt;
        persistent_opt.blob_vkallocator = prefix_kvcache_vkallocator_.get();

        ncnn::VkMat control_before_prefix_vk;
        {
            ncnn::VkCompute before_cmd(controlnet.vulkan_device());
            ncnn::VkMat prefix_zeros_vk;
            before_cmd.record_upload(prefix_zeros, prefix_zeros_vk, controlnet.opt);
            ncnn::Extractor before_ex = controlnet.create_extractor();
            if (prefix_zeros_vk.empty()
                || before_ex.input(control_net_blobs_.before_input, prefix_zeros_vk) != 0
                || before_ex.extract(control_net_blobs_.before_output, control_before_prefix_vk, before_cmd) != 0
                || before_cmd.submit_and_wait() != 0 || control_before_prefix_vk.empty()
                || control_before_prefix_vk.dims != 2 || control_before_prefix_vk.w != kHiddenDim
                || control_before_prefix_vk.h * control_before_prefix_vk.elempack != prefix_tokens_)
                return false;
        }
        prefix_zeros.release();
        {
            ncnn::VkCompute before_cmd(controlnet.vulkan_device());
            ncnn::VkMat target_feat_vk;
            ncnn::VkMat target_before_tmp;
            before_cmd.record_upload(image_features, target_feat_vk, controlnet.opt);
            ncnn::Extractor before_ex = controlnet.create_extractor();
            if (target_feat_vk.empty()
                || before_ex.input(control_net_blobs_.before_input, target_feat_vk) != 0
                || before_ex.extract(control_net_blobs_.before_output, target_before_tmp, before_cmd) != 0
                || target_before_tmp.empty()
                || target_before_tmp.dims != 2 || target_before_tmp.w != kHiddenDim
                || target_before_tmp.h * target_before_tmp.elempack != image_tokens_)
                return false;
            before_cmd.record_clone(target_before_tmp, control_before_target_vk_, persistent_opt);
            if (control_before_target_vk_.empty() || before_cmd.submit_and_wait() != 0)
                return false;
        }
        image_features.release();

        ncnn::VkMat prefix_hidden_vk;
        std::array<ncnn::VkMat, 4> prefix_mod_vk;
        ncnn::VkMat prefix_cos_vk;
        ncnn::VkMat prefix_sin_vk;
        ncnn::VkMat prefix_mask_vk;
        {
            ncnn::VkCompute upload_cmd(blocks_net.vulkan_device());
            upload_cmd.record_upload(prefix_hidden, prefix_hidden_vk, blocks_net.opt);
            for (int i = 0; i < 4; i++)
                upload_cmd.record_upload(prefix_modulation[i], prefix_mod_vk[i], blocks_net.opt);
            upload_cmd.record_upload(prefix_cos, prefix_cos_vk, blocks_net.opt);
            upload_cmd.record_upload(prefix_sin, prefix_sin_vk, blocks_net.opt);
            ncnn::Mat mask_storage;
            if (!cast_mask_to_storage(prefix_mask, mask_storage, blocks_net.opt) || mask_storage.empty())
                return false;
            upload_cmd.record_clone(mask_storage, prefix_mask_vk, blocks_net.opt);
            if (prefix_hidden_vk.empty() || prefix_cos_vk.empty() || prefix_sin_vk.empty() || prefix_mask_vk.empty())
                return false;
            for (int i = 0; i < 4; i++)
                if (prefix_mod_vk[i].empty())
                    return false;
            if (upload_cmd.submit_and_wait() != 0)
                return false;
        }
        control_ready_ = true;
        ncnn::VkMat final_prefix_vk;
        if (!run_control_blocks_vulkan(prefix_hidden_vk, control_before_prefix_vk, prefix_mod_vk, prefix_cos_vk, prefix_sin_vk, prefix_mask_vk, true, final_prefix_vk))
        {
            control_ready_ = false;
            return false;
        }
        if (!upload_control_static())
        {
            control_ready_ = false;
            return false;
        }
    }
    else
#endif
    {
        ncnn::Mat control_before_prefix;
        {
            ncnn::Extractor before_ex = models_.transformer_controlnet->create_extractor();
            if (before_ex.input(control_net_blobs_.before_input, prefix_zeros) != 0
                || before_ex.extract(control_net_blobs_.before_output, control_before_prefix, 0) != 0
                || !valid_hidden(control_before_prefix, prefix_tokens_))
            {
                fprintf(stderr, "ControlNet prefix condition projection failed\n");
                return false;
            }
        }
        prefix_zeros.release();
        {
            ncnn::Extractor before_ex = models_.transformer_controlnet->create_extractor();
            if (before_ex.input(control_net_blobs_.before_input, image_features) != 0
                || before_ex.extract(control_net_blobs_.before_output, control_before_target_, 0) != 0
                || !valid_hidden(control_before_target_, image_tokens_))
            {
                fprintf(stderr, "ControlNet target condition projection failed\n");
                return false;
            }
        }
        image_features.release();
        control_ready_ = true;
        ncnn::Mat final_prefix;
        if (!run_control_blocks_cpu(prefix_hidden, control_before_prefix, prefix_modulation, prefix_cos, prefix_sin, prefix_mask, true, final_prefix))
        {
            control_ready_ = false;
            return false;
        }
    }

    models_.clear_transformer_workspace();
    prefix_ready_ = true;
    return true;
}

#if NCNN_VULKAN
bool QwenTransformer::upload_control_static()
{
    const ncnn::Net& net = *models_.transformer_blocks;
    ncnn::Option persistent_opt = net.opt;
    persistent_opt.blob_vkallocator = prefix_kvcache_vkallocator_.get();
    ncnn::VkCompute cmd(net.vulkan_device());
    cmd.record_upload(target_cos_, target_cos_vk_, persistent_opt);
    cmd.record_upload(target_sin_, target_sin_vk_, persistent_opt);
    ncnn::Mat mask_storage;
    if (!cast_mask_to_storage(target_mask_, mask_storage, persistent_opt))
        return false;
    if (control_before_target_vk_.empty() || target_cos_vk_.empty() || target_sin_vk_.empty() || mask_storage.empty())
        return false;
    cmd.record_clone(mask_storage, target_mask_vk_, persistent_opt);
    return !target_mask_vk_.empty() && cmd.submit_and_wait() == 0;
}
#endif

bool QwenTransformer::prepare_text_to_image(const ncnn::Mat& text, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, float first_timestep, const ncnn::Mat& control_context)
{
    edit_ready_ = false;
    prefix_ready_ = false;
    control_ready_ = false;
    const int sequence = text_tokens_ + image_tokens_;
    if (!is_matrix(text, kHiddenDim, text_tokens_) || !is_matrix(cos, kRopeDim, sequence)
        || !is_matrix(sin, kRopeDim, sequence) || !is_matrix(mask, sequence, sequence))
        return false;

    const bool controlnet = models_.transformer_controlnet != nullptr;
    ncnn::Mat prefix_hidden;
    ncnn::Mat modulation;
    ncnn::Mat temb;
    ncnn::Mat prefix_cos;
    ncnn::Mat prefix_sin;
    ncnn::Mat prefix_mask;
    if (!project_text(text, prefix_hidden, controlnet ? 0 : 1) || !run_time_condition(first_timestep, modulation, temb)
        || !copy_rows(cos, 0, text_tokens_, kRopeDim, prefix_cos)
        || !copy_rows(sin, 0, text_tokens_, kRopeDim, prefix_sin)
        || !crop_square_prefix(mask, text_tokens_, prefix_mask)
        || !copy_rows(cos, text_tokens_, image_tokens_, kRopeDim, target_cos_)
        || !copy_rows(sin, text_tokens_, image_tokens_, kRopeDim, target_sin_)
        || !make_target_mask(text_tokens_, image_tokens_, target_mask_, use_sage_target_mask_sentinel(models_, config_)))
        return false;

    prefix_tokens_ = text_tokens_;
    target_row_begin_ = prefix_tokens_;
    joint_tokens_ = sequence;
    if (controlnet)
        return prepare_controlnet(control_context, prefix_hidden, modulation, prefix_cos, prefix_sin, prefix_mask);
    if (!prepare_prefix(prefix_hidden, modulation, prefix_cos, prefix_sin, prefix_mask))
        return false;
    return true;
}

bool QwenTransformer::run_blocks_cpu(ncnn::Mat hidden, const std::array<ncnn::Mat, 4>& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, bool prefill, ncnn::Mat& output)
{
    const int sequence = hidden.h * hidden.elempack;
    const bool valid_mask = (!prefill && mask.dims == 1 && mask.w == 1 && mask.elempack == 1 && mask.elembits() == 32)
        || (mask.dims == 2 && mask.h == sequence && mask.elempack == 1 && mask.elembits() == 32);
    if (!valid_hidden(hidden, sequence) || !is_matrix(cos, kRopeDim, sequence) || !is_matrix(sin, kRopeDim, sequence)
        || !valid_mask)
        return false;
    const bool teacache_active = !prefill && teacache_enabled_ && teacache_total_steps_ >= 4;
    const bool can_skip_step = teacache_active
        && teacache_has_prev_
        && teacache_step_idx_ >= (teacache_total_steps_ >= 8 ? 2 : 1)
        && teacache_step_idx_ < (teacache_total_steps_ >= 12 ? (teacache_total_steps_ - 2) : (teacache_total_steps_ - 1))
        && teacache_consec_skipped_ < 2;
    ncnn::Mat b0_saved;
    for (int block = 0; block < kTransformerBlocks; block++)
    {
        const BlockBlobs& b = block_blobs_[block];
        ncnn::Extractor ex = models_.transformer_blocks->create_extractor();
        ex.set_kvcache_allocator(prefill ? prefix_kvcache_allocator_.get() : decode_kvcache_allocator_.get());
        ex.set_kvcache_max_seqlen_hint(prefill ? prefix_tokens_ : prefix_tokens_ + image_tokens_);
        if (ex.input(b.residual, hidden) != 0 || ex.input(b.normalized, hidden) != 0)
            return false;
        for (int i = 0; i < 4; i++)
            if ((!is_matrix(modulation[i], kHiddenDim, sequence) && !is_matrix(modulation[i], kHiddenDim, 1))
                || ex.input(b.modulation[i], modulation[i]) != 0)
                return false;
        if (ex.input(b.cos_q, cos) != 0 || ex.input(b.cos_k, cos) != 0 || ex.input(b.sin_q, sin) != 0 || ex.input(b.sin_k, sin) != 0 || ex.input(b.mask, mask) != 0)
            return false;
        ncnn::Mat empty;
        const ncnn::Mat& key_cache = prefill ? empty : prefix_cache_[block].key;
        const ncnn::Mat& value_cache = prefill ? empty : prefix_cache_[block].value;
        if (ex.input(b.cache_k_in, key_cache) != 0 || ex.input(b.cache_v_in, value_cache) != 0)
            return false;
        ncnn::Mat next;
        if (ex.extract(b.output, next, 1) != 0 || !valid_hidden(next, sequence))
            return false;
        if (prefill)
        {
            if (ex.extract(b.cache_k_out, prefix_cache_[block].key, 1) != 0 || ex.extract(b.cache_v_out, prefix_cache_[block].value, 1) != 0
                || prefix_cache_[block].key.empty() || prefix_cache_[block].value.empty()
                || prefix_cache_[block].key.h != prefix_tokens_ || prefix_cache_[block].value.h != prefix_tokens_)
                return false;
        }
        hidden = next;

        if (block == 0 && teacache_active && (hidden.elembits() == 32 || hidden.elembits() == 16))
        {
            const bool prev_match = teacache_has_prev_
                && teacache_prev_b0_cpu_.w == hidden.w
                && teacache_prev_b0_cpu_.h == hidden.h
                && teacache_prev_b0_cpu_.elempack == hidden.elempack
                && teacache_prev_b0_cpu_.elemsize == hidden.elemsize
                && teacache_prev_res_cpu_.w == hidden.w
                && teacache_prev_res_cpu_.h == hidden.h
                && teacache_prev_res_cpu_.elempack == hidden.elempack
                && teacache_prev_res_cpu_.elemsize == hidden.elemsize;
            if (teacache_has_prev_ && !prev_match)
            {
                teacache_has_prev_ = false;
                teacache_has_prev2_ = false;
                teacache_prev_b0_cpu_.release();
                teacache_prev_res_cpu_.release();
                teacache_prev2_res_cpu_.release();
            }
            if (prev_match)
            {
                const size_t total = (size_t)hidden.w * (size_t)hidden.h * (size_t)hidden.elempack;
                const bool is_bf16 = (hidden.elembits() == 16);
                double s_diff = 0.0;
                double s_ref = 0.0;
                if (is_bf16)
                {
                    const unsigned short* cur_p = static_cast<const unsigned short*>(hidden.data);
                    const unsigned short* prev_p = static_cast<const unsigned short*>(teacache_prev_b0_cpu_.data);
                    for (size_t i = 0; i < total; ++i)
                    {
                        const float cv = ncnn::bfloat16_to_float32(cur_p[i]);
                        const float pv = ncnn::bfloat16_to_float32(prev_p[i]);
                        s_diff += std::fabs(cv - pv);
                        s_ref += std::fabs(pv);
                    }
                }
                else
                {
                    const float* cur_p = hidden;
                    const float* prev_p = teacache_prev_b0_cpu_;
                    for (size_t i = 0; i < total; ++i)
                    {
                        s_diff += std::fabs(cur_p[i] - prev_p[i]);
                        s_ref += std::fabs(prev_p[i]);
                    }
                }
                const float rel_l1 = (float)(s_diff / std::max(s_ref, 1e-6));
                teacache_accum_l1_ = rel_l1;
                if (can_skip_step && teacache_accum_l1_ < teacache_thresh_)
                {
                    output.create(hidden.w, hidden.h, hidden.elemsize, hidden.elempack);
                    if (output.empty())
                        return false;
                    const bool prev2_match = teacache_taylor_ && teacache_has_prev2_
                        && teacache_prev2_res_cpu_.w == hidden.w
                        && teacache_prev2_res_cpu_.h == hidden.h
                        && teacache_prev2_res_cpu_.elempack == hidden.elempack
                        && teacache_prev2_res_cpu_.elemsize == hidden.elemsize;
                    const float dt_prev = static_cast<float>(std::max(1, teacache_prev_step_idx_ - teacache_prev2_step_idx_));
                    const float dt_cur = static_cast<float>(std::max(1, teacache_step_idx_ - teacache_prev_step_idx_));
                    const float coef = prev2_match ? std::min(0.7f, 0.35f * (dt_cur / dt_prev)) : 0.0f;
                    if (is_bf16)
                    {
                        const unsigned short* cur_p = static_cast<const unsigned short*>(hidden.data);
                        const unsigned short* r1 = static_cast<const unsigned short*>(teacache_prev_res_cpu_.data);
                        const unsigned short* r2 = prev2_match ? static_cast<const unsigned short*>(teacache_prev2_res_cpu_.data) : r1;
                        unsigned short* dst = static_cast<unsigned short*>(output.data);
                        for (size_t i = 0; i < total; ++i)
                        {
                            const float cv = ncnn::bfloat16_to_float32(cur_p[i]);
                            const float v1 = ncnn::bfloat16_to_float32(r1[i]);
                            const float v2 = ncnn::bfloat16_to_float32(r2[i]);
                            dst[i] = ncnn::float32_to_bfloat16(cv + v1 + coef * (v1 - v2));
                        }
                    }
                    else
                    {
                        const float* cur_p = hidden;
                        const float* r1 = teacache_prev_res_cpu_;
                        const float* r2 = prev2_match ? (const float*)teacache_prev2_res_cpu_ : r1;
                        float* dst = output;
                        for (size_t i = 0; i < total; ++i)
                            dst[i] = cur_p[i] + r1[i] + coef * (r1[i] - r2[i]);
                    }
                    teacache_skipped_++;
                    teacache_consec_skipped_++;
                    teacache_step_idx_++;
                    return true;
                }
            }
            b0_saved = hidden.clone();
        }
    }
    output = hidden;
    if (teacache_active && !b0_saved.empty()
        && output.w == b0_saved.w && output.h == b0_saved.h
        && output.elempack == b0_saved.elempack && output.elemsize == b0_saved.elemsize
        && (output.elembits() == 32 || output.elembits() == 16))
    {
        const size_t total = (size_t)output.w * (size_t)output.h * (size_t)output.elempack;
        const bool is_bf16 = (output.elembits() == 16);
        ncnn::Mat new_res;
        new_res.create(output.w, output.h, output.elemsize, output.elempack);
        if (!new_res.empty())
        {
            if (is_bf16)
            {
                const unsigned short* op = static_cast<const unsigned short*>(output.data);
                const unsigned short* bp = static_cast<const unsigned short*>(b0_saved.data);
                unsigned short* rp = static_cast<unsigned short*>(new_res.data);
                for (size_t i = 0; i < total; ++i)
                    rp[i] = ncnn::float32_to_bfloat16(ncnn::bfloat16_to_float32(op[i]) - ncnn::bfloat16_to_float32(bp[i]));
            }
            else
            {
                const float* op = output;
                const float* bp = b0_saved;
                float* rp = new_res;
                for (size_t i = 0; i < total; ++i)
                    rp[i] = op[i] - bp[i];
            }
            if (teacache_has_prev_ && teacache_prev_res_cpu_.w == output.w && teacache_prev_res_cpu_.h == output.h
                && teacache_prev_res_cpu_.elempack == output.elempack && teacache_prev_res_cpu_.elemsize == output.elemsize)
            {
                teacache_prev2_res_cpu_ = teacache_prev_res_cpu_;
                teacache_prev2_step_idx_ = teacache_prev_step_idx_;
                teacache_has_prev2_ = true;
            }
            else
            {
                teacache_prev2_res_cpu_.release();
                teacache_prev2_step_idx_ = -1;
                teacache_has_prev2_ = false;
            }
            teacache_prev_res_cpu_ = new_res;
            teacache_prev_b0_cpu_ = b0_saved;
            teacache_prev_step_idx_ = teacache_step_idx_;
            teacache_has_prev_ = true;
        }
        else
        {
            teacache_has_prev_ = false;
            teacache_has_prev2_ = false;
            teacache_prev_step_idx_ = -1;
            teacache_prev2_step_idx_ = -1;
            teacache_prev_b0_cpu_.release();
            teacache_prev_res_cpu_.release();
            teacache_prev2_res_cpu_.release();
        }
        teacache_accum_l1_ = 0.0f;
        teacache_consec_skipped_ = 0;
        teacache_step_idx_++;
    }
    return true;
}

bool QwenTransformer::run_control_net_block_cpu(int block, const ncnn::Mat& hidden,
                                                       const std::array<ncnn::Mat, 4>& modulation,
                                                       const ncnn::Mat& cos, const ncnn::Mat& sin,
                                                       const ncnn::Mat& mask, bool prefill,
                                                       ncnn::Mat& output, ncnn::Mat& hint)
{
    if (block < 0 || block >= 16 || !models_.transformer_controlnet)
        return false;
    const int sequence = hidden.h * hidden.elempack;
    const ncnn::Net& net = *models_.transformer_controlnet;
    ncnn::Extractor ex = net.create_extractor();
    ex.set_kvcache_allocator(prefill ? prefix_kvcache_allocator_.get() : decode_kvcache_allocator_.get());
    ex.set_kvcache_max_seqlen_hint(prefill ? prefix_tokens_ : prefix_tokens_ + image_tokens_);
    if (ex.input(control_net_blobs_.hidden[block], hidden) != 0)
        return false;
    for (int i = 0; i < 4; i++)
        if (ex.input(control_net_blobs_.modulation[block][i], modulation[i]) != 0)
            return false;
    ncnn::Mat empty;
    const ncnn::Mat& key_cache = prefill ? empty : control_prefix_cache_[block].key;
    const ncnn::Mat& value_cache = prefill ? empty : control_prefix_cache_[block].value;
    if (ex.input(control_net_blobs_.rope_cos, cos) != 0
        || ex.input(control_net_blobs_.rope_sin, sin) != 0
        || ex.input(control_net_blobs_.mask, mask) != 0
        || ex.input(control_net_blobs_.cache_k_in[block], key_cache) != 0
        || ex.input(control_net_blobs_.cache_v_in[block], value_cache) != 0
        || ex.extract(control_net_blobs_.output[block], output, 0) != 0
        || ex.extract(control_net_blobs_.after_output[block], hint, 0) != 0)
        return false;
    if (prefill)
    {
        if (ex.extract(control_net_blobs_.cache_k_out[block], control_prefix_cache_[block].key, 1) != 0
            || ex.extract(control_net_blobs_.cache_v_out[block], control_prefix_cache_[block].value, 1) != 0
            || control_prefix_cache_[block].key.empty() || control_prefix_cache_[block].value.empty()
            || control_prefix_cache_[block].key.h != prefix_tokens_
            || control_prefix_cache_[block].value.h != prefix_tokens_)
            return false;
    }
    return valid_hidden(output, sequence) && valid_hidden(hint, sequence);
}

bool QwenTransformer::run_control_blocks_cpu(const ncnn::Mat& hidden_input,
                                              const ncnn::Mat& control_before,
                                              const std::array<ncnn::Mat, 4>& modulation,
                                              const ncnn::Mat& cos, const ncnn::Mat& sin,
                                              const ncnn::Mat& mask, bool prefill,
                                              ncnn::Mat& output)
{
    const int sequence = hidden_input.h * hidden_input.elempack;
    const bool valid_mask = (!prefill && mask.dims == 1 && mask.w == 1 && mask.elempack == 1 && mask.elembits() == 32)
        || (mask.dims == 2 && mask.h == sequence && mask.elempack == 1 && mask.elembits() == 32);
    if (!control_ready_ || !valid_hidden(hidden_input, sequence) || !valid_hidden(control_before, sequence)
        || !is_matrix(cos, kRopeDim, sequence) || !is_matrix(sin, kRopeDim, sequence)
        || !valid_mask)
        return false;
    for (int i = 0; i < 4; i++)
        if (!is_matrix(modulation[i], kHiddenDim, sequence))
            return false;

    const ncnn::Net& net = *models_.transformer_blocks;
    auto run_base_block = [&](int block, const ncnn::Mat& hidden, const ncnn::Mat* hint_ptr, int hint_idx, ncnn::Mat& next) {
        const BlockBlobs& b = block_blobs_[block];
        ncnn::Extractor ex = net.create_extractor();
        ex.set_kvcache_allocator(prefill ? prefix_kvcache_allocator_.get() : decode_kvcache_allocator_.get());
        ex.set_kvcache_max_seqlen_hint(prefill ? prefix_tokens_ : prefix_tokens_ + image_tokens_);
        if (ex.input(b.residual, hidden) != 0 || ex.input(b.normalized, hidden) != 0)
            return false;
        for (int i = 0; i < 4; i++)
            if (ex.input(b.modulation[i], modulation[i]) != 0)
                return false;
        ncnn::Mat empty;
        const ncnn::Mat& key_cache = prefill ? empty : prefix_cache_[block].key;
        const ncnn::Mat& value_cache = prefill ? empty : prefix_cache_[block].value;
        if (ex.input(b.cos_q, cos) != 0 || ex.input(b.cos_k, cos) != 0
            || ex.input(b.sin_q, sin) != 0 || ex.input(b.sin_k, sin) != 0
            || ex.input(b.mask, mask) != 0
            || ex.input(b.cache_k_in, key_cache) != 0 || ex.input(b.cache_v_in, value_cache) != 0)
            return false;
        if (hint_ptr && ex.input(control_blobs_.after_input[hint_idx], *hint_ptr) != 0)
            return false;
        const int out_blob = hint_ptr ? control_blobs_.add_output[hint_idx] : b.output;
        if (ex.extract(out_blob, next, 0) != 0 || !valid_hidden(next, sequence))
            return false;
        if (prefill)
        {
            if (ex.extract(b.cache_k_out, prefix_cache_[block].key, 1) != 0
                || ex.extract(b.cache_v_out, prefix_cache_[block].value, 1) != 0
                || prefix_cache_[block].key.empty() || prefix_cache_[block].value.empty()
                || prefix_cache_[block].key.h != prefix_tokens_ || prefix_cache_[block].value.h != prefix_tokens_)
                return false;
        }
        return true;
    };

    ncnn::Extractor before = net.create_extractor();
    ncnn::Mat hidden = hidden_input;
    ncnn::Mat control;
    if (before.input(control_blobs_.before_input, control_before) != 0
        || before.input(control_blobs_.base_input, hidden) != 0
        || before.extract(control_blobs_.add_before_output, control, 0) != 0
        || !valid_hidden(control, sequence))
        return false;

    for (int i = 0; i < 16; i++)
    {
        ncnn::Mat control_next;
        ncnn::Mat hint;
        ncnn::Mat added;
        if (!run_control_net_block_cpu(i, control, modulation, cos, sin, mask, prefill, control_next, hint)
            || !run_base_block(i * 2, hidden, &hint, i, added))
            return false;
        hidden = added;
        control = control_next;

        ncnn::Mat odd_next;
        if (!run_base_block(i * 2 + 1, hidden, nullptr, -1, odd_next))
        {
            fprintf(stderr, "base transformer block %d inference failed\n", i * 2 + 1);
            return false;
        }
        hidden = odd_next;
    }
    output = hidden;
    return true;
}

#if NCNN_VULKAN
bool QwenTransformer::run_control_net_block_vulkan(int block, const ncnn::VkMat& hidden,
                                                     const std::array<ncnn::VkMat, 4>& modulation,
                                                     const ncnn::VkMat& cos, const ncnn::VkMat& sin,
                                                     const ncnn::VkMat& mask, bool prefill,
                                                     const ncnn::Option& cache_opt,
                                                     ncnn::VkMat& output, ncnn::VkMat& hint)
{
    if (block < 0 || block >= 16 || !models_.transformer_controlnet || hidden.empty())
        return false;
    const int sequence = hidden.h * hidden.elempack;
    const ncnn::Net& net = *models_.transformer_controlnet;
    LayerCache& cache = control_prefix_cache_[block];
    const int kv_slot = kTransformerBlocks + block;
    const bool layer_in_host = config_.use_kvcache_in_host_memory
        && (config_.kvcache_gpu_layers < 0 || kv_slot >= config_.kvcache_gpu_layers);

    ncnn::VkCompute cmd(net.vulkan_device());
    ncnn::Extractor ex = net.create_extractor();
    ex.set_kvcache_vkallocator(prefill ? prefix_kvcache_vkallocator_.get() : decode_kvcache_vkallocator_.get());
    ex.set_kvcache_max_seqlen_hint(prefill ? prefix_tokens_ : prefix_tokens_ + image_tokens_);
    if (ex.input(control_net_blobs_.hidden[block], hidden) != 0)
    {
        fprintf(stderr, "ControlNet block %d hidden input failed\n", block);
        return false;
    }
    for (int i = 0; i < 4; i++)
        if (ex.input(control_net_blobs_.modulation[block][i], modulation[i]) != 0)
        {
            fprintf(stderr, "ControlNet block %d modulation %d input failed\n", block, i);
            return false;
        }
    if (ex.input(control_net_blobs_.rope_cos, cos) != 0
        || ex.input(control_net_blobs_.rope_sin, sin) != 0
        || ex.input(control_net_blobs_.mask, mask) != 0)
    {
        fprintf(stderr, "ControlNet block %d rope/mask input failed\n", block);
        return false;
    }

    ncnn::VkMat key_cache;
    ncnn::VkMat value_cache;
    if (!prefill)
    {
        if (layer_in_host)
        {
            if (!upload_cache(cache.key, cache.key_layout, key_cache, cmd, cache_opt)
                || !upload_cache(cache.value, cache.value_layout, value_cache, cmd, cache_opt))
                return false;
        }
        else
        {
            key_cache = cache.key_vk;
            value_cache = cache.value_vk;
        }
    }
    if (ex.input(control_net_blobs_.cache_k_in[block], key_cache) != 0
        || ex.input(control_net_blobs_.cache_v_in[block], value_cache) != 0)
        return false;

    const int state_ret = ex.extract(control_net_blobs_.output[block], output, cmd);
    if (state_ret != 0)
    {
        fprintf(stderr, "ControlNet block %d state extraction failed: %d\n", block, state_ret);
        return false;
    }
    const int hint_ret = ex.extract(control_net_blobs_.after_output[block], hint, cmd);
    if (hint_ret != 0)
    {
        fprintf(stderr, "ControlNet block %d hint extraction failed: %d\n", block, hint_ret);
        return false;
    }
    if (prefill)
    {
        if (ex.extract(control_net_blobs_.cache_k_out[block], key_cache, cmd) != 0
            || ex.extract(control_net_blobs_.cache_v_out[block], value_cache, cmd) != 0
            || key_cache.empty() || value_cache.empty()
            || key_cache.h != prefix_tokens_ || value_cache.h != prefix_tokens_)
            return false;
        if (layer_in_host)
        {
            if (!download_cache(key_cache, cache.key, cache.key_layout, cmd, cache_opt)
                || !download_cache(value_cache, cache.value, cache.value_layout, cmd, cache_opt))
                return false;
        }
        else
        {
            cache.key_vk = key_cache;
            cache.value_vk = value_cache;
        }
    }
    const int submit_ret = cmd.submit_and_wait();
    if (submit_ret != 0)
    {
        fprintf(stderr, "ControlNet block %d command submit failed: %d\n", block, submit_ret);
        return false;
    }
    return !output.empty() && !hint.empty()
        && output.dims == 2 && output.w == kHiddenDim
        && output.h * output.elempack == sequence
        && hint.dims == 2 && hint.w == kHiddenDim
        && hint.h * hint.elempack == sequence;
}

bool QwenTransformer::run_control_blocks_vulkan(const ncnn::VkMat& hidden_input,
                                                 const ncnn::VkMat& control_before,
                                                 const std::array<ncnn::VkMat, 4>& modulation,
                                                 const ncnn::VkMat& cos, const ncnn::VkMat& sin,
                                                 const ncnn::VkMat& mask, bool prefill,
                                                 ncnn::VkMat& output)
{
    const int sequence = hidden_input.h * hidden_input.elempack;
    if (!control_ready_ || hidden_input.empty() || hidden_input.dims != 2
        || hidden_input.w != kHiddenDim || sequence <= 0
        || control_before.empty() || control_before.dims != 2 || control_before.w != kHiddenDim
        || control_before.h * control_before.elempack != sequence
        || cos.empty() || sin.empty() || mask.empty())
        return false;
    for (int i = 0; i < 4; i++)
        if (modulation[i].empty())
            return false;

    const ncnn::Net& net = *models_.transformer_blocks;
    if (prefill && config_.use_kvcache_in_host_memory && net.opt.staging_vkallocator)
        net.opt.staging_vkallocator->clear();

    ncnn::Option cache_opt = net.opt;
    cache_opt.blob_allocator = prefix_kvcache_allocator_.get();
    cache_opt.blob_vkallocator = prefix_kvcache_vkallocator_.get();

    auto run_base_block = [&](int block, const ncnn::VkMat& hidden, const ncnn::VkMat* hint_ptr, int hint_idx, ncnn::VkMat& next) {
        const BlockBlobs& b = block_blobs_[block];
        LayerCache& cache = prefix_cache_[block];
        const bool layer_in_host = config_.use_kvcache_in_host_memory
            && (config_.kvcache_gpu_layers < 0 || block >= config_.kvcache_gpu_layers);
        ncnn::VkCompute cmd(net.vulkan_device());
        ncnn::Extractor ex = net.create_extractor();
        ex.set_kvcache_vkallocator(prefill ? prefix_kvcache_vkallocator_.get() : decode_kvcache_vkallocator_.get());
        ex.set_kvcache_max_seqlen_hint(prefill ? prefix_tokens_ : prefix_tokens_ + image_tokens_);
        if (ex.input(b.residual, hidden) != 0 || ex.input(b.normalized, hidden) != 0)
            return false;
        for (int i = 0; i < 4; i++)
            if (ex.input(b.modulation[i], modulation[i]) != 0)
                return false;
        if (ex.input(b.cos_q, cos) != 0 || ex.input(b.cos_k, cos) != 0
            || ex.input(b.sin_q, sin) != 0 || ex.input(b.sin_k, sin) != 0
            || ex.input(b.mask, mask) != 0)
            return false;

        ncnn::VkMat key_cache;
        ncnn::VkMat value_cache;
        if (!prefill)
        {
            if (layer_in_host)
            {
                if (!upload_cache(cache.key, cache.key_layout, key_cache, cmd, cache_opt)
                    || !upload_cache(cache.value, cache.value_layout, value_cache, cmd, cache_opt))
                    return false;
            }
            else
            {
                key_cache = cache.key_vk;
                value_cache = cache.value_vk;
            }
        }
        if (ex.input(b.cache_k_in, key_cache) != 0 || ex.input(b.cache_v_in, value_cache) != 0)
            return false;
        if (hint_ptr && ex.input(control_blobs_.after_input[hint_idx], *hint_ptr) != 0)
            return false;

        const int out_blob = hint_ptr ? control_blobs_.add_output[hint_idx] : b.output;
        if (ex.extract(out_blob, next, cmd) != 0 || next.empty() || next.dims != 2
            || next.w != kHiddenDim || next.h * next.elempack != sequence)
            return false;

        if (prefill)
        {
            if (ex.extract(b.cache_k_out, key_cache, cmd) != 0
                || ex.extract(b.cache_v_out, value_cache, cmd) != 0
                || key_cache.empty() || value_cache.empty()
                || key_cache.h != prefix_tokens_ || value_cache.h != prefix_tokens_)
                return false;
            if (layer_in_host)
            {
                if (!download_cache(key_cache, cache.key, cache.key_layout, cmd, cache_opt)
                    || !download_cache(value_cache, cache.value, cache.value_layout, cmd, cache_opt))
                    return false;
            }
            else
            {
                cache.key_vk = key_cache;
                cache.value_vk = value_cache;
            }
        }
        return cmd.submit_and_wait() == 0;
    };

    ncnn::VkCompute before_cmd(net.vulkan_device());
    ncnn::Extractor before = net.create_extractor();
    ncnn::VkMat hidden = hidden_input;
    ncnn::VkMat control;
    if (before.input(control_blobs_.before_input, control_before) != 0
        || before.input(control_blobs_.base_input, hidden) != 0
        || before.extract(control_blobs_.add_before_output, control, before_cmd) != 0
        || before_cmd.submit_and_wait() != 0 || control.empty())
        return false;

    for (int i = 0; i < 16; i++)
    {
        ncnn::VkMat control_next;
        ncnn::VkMat hint;
        ncnn::VkMat added;
        if (!run_control_net_block_vulkan(i, control, modulation, cos, sin, mask, prefill, cache_opt,
                                          control_next, hint))
        {
            fprintf(stderr, "ControlNet block %d inference failed\n", i);
            return false;
        }
        if (!run_base_block(i * 2, hidden, &hint, i, added))
        {
            fprintf(stderr, "base transformer block %d + hint injection failed\n", i * 2);
            return false;
        }
        hidden = added;
        control = control_next;

        ncnn::VkMat odd_next;
        if (!run_base_block(i * 2 + 1, hidden, nullptr, -1, odd_next))
        {
            fprintf(stderr, "base transformer block %d inference failed\n", i * 2 + 1);
            return false;
        }
        hidden = odd_next;
    }
    output = hidden;
    return true;
}


#endif

#if NCNN_VULKAN
bool QwenTransformer::download_cache(const ncnn::VkMat& source, ncnn::Mat& data, CacheLayout& layout, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    if (source.empty() || source.dims != 3 || source.n != 1 || source.offset != 0 || source.elempack != 1 || source.total() > INT_MAX || source.buffer_capacity() != source.total() * source.elemsize)
        return false;
    layout.w = source.w;
    layout.h = source.h;
    layout.c = source.c;
    layout.cstep = source.cstep;

    // spill the opaque cache including its capacity and channel padding
    // clone copies bytes without casting or changing the packing
    ncnn::VkMat raw = source;
    raw.dims = 1;
    raw.w = (int)source.total();
    raw.h = raw.d = raw.c = 1;
    raw.cstep = raw.w;
    // check staging allocation before the buffer-to-host clone recurses
    if (raw.allocator->mappable)
    {
        if (!raw.data->mapped_ptr)
            return false;
        cmd.record_clone(raw, data, opt);
    }
    else
    {
        if (!opt.staging_vkallocator || !opt.staging_vkallocator->mappable)
            return false;
        ncnn::Option staging_opt = opt;
        staging_opt.blob_vkallocator = opt.staging_vkallocator;
        ncnn::VkMat staging;
        cmd.record_clone(raw, staging, staging_opt);
        if (staging.empty() || !staging.data->mapped_ptr)
            return false;
        cmd.record_clone(staging, data, opt);
    }
    return !data.empty();
}

bool QwenTransformer::upload_cache(const ncnn::Mat& data, const CacheLayout& layout, ncnn::VkMat& cache, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    if (data.empty() || data.dims != 1 || layout.w <= 0 || layout.h <= 0 || layout.c <= 0 || layout.cstep < (size_t)layout.w * layout.h || data.total() != layout.cstep * layout.c)
        return false;
    cmd.record_clone(data, cache, opt);
    if (cache.empty())
        return false;
    cache.dims = 3;
    cache.w = layout.w;
    cache.h = layout.h;
    cache.d = 1;
    cache.c = layout.c;
    cache.cstep = layout.cstep;
    return true;
}

namespace {

const char kKvQuantizeBf16ToInt8Glsl[] = R"glsl(
#version 450
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer src_blob { uint src_data[]; };
layout(binding = 1) writeonly buffer dst_q_blob { uint dst_q_data[]; };
layout(binding = 2) writeonly buffer dst_scale_blob { float dst_scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep_u32;
} p;

shared float smax[32];

void main()
{
    uint tid = gl_LocalInvocationID.x;
    uint row_h = gl_WorkGroupID.x;
    uint head_c = gl_WorkGroupID.y;
    if (int(row_h) >= p.h || int(head_c) >= p.c)
        return;

    uint w_u32_src = uint(p.w) >> 1u;
    uint w_u32_dst = uint(p.w) >> 2u;
    uint src_row_base = head_c * uint(p.cstep_u32) + row_h * w_u32_src;
    uint row_idx = head_c * uint(p.h) + row_h;
    uint dst_row_base = row_idx * w_u32_dst;

    float local_max = 0.0;
    for (uint q = tid; q < w_u32_dst; q += 32u)
    {
        uint w0 = src_data[src_row_base + q * 2u];
        uint w1 = src_data[src_row_base + q * 2u + 1u];
        float v0 = uintBitsToFloat((w0 & 0xFFFFu) << 16u);
        float v1 = uintBitsToFloat(w0 & 0xFFFF0000u);
        float v2 = uintBitsToFloat((w1 & 0xFFFFu) << 16u);
        float v3 = uintBitsToFloat(w1 & 0xFFFF0000u);
        local_max = max(local_max, max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
    }
    smax[tid] = local_max;
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            smax[tid] = max(smax[tid], smax[tid + s]);
        barrier();
    }

    float row_max = smax[0];
    float scale = row_max * (1.0 / 127.0);
    float inv_scale = (row_max > 0.0) ? (127.0 / row_max) : 0.0;
    if (tid == 0u)
        dst_scale_data[row_idx] = scale;

    for (uint q = tid; q < w_u32_dst; q += 32u)
    {
        uint w0 = src_data[src_row_base + q * 2u];
        uint w1 = src_data[src_row_base + q * 2u + 1u];
        float v0 = uintBitsToFloat((w0 & 0xFFFFu) << 16u);
        float v1 = uintBitsToFloat(w0 & 0xFFFF0000u);
        float v2 = uintBitsToFloat((w1 & 0xFFFFu) << 16u);
        float v3 = uintBitsToFloat(w1 & 0xFFFF0000u);
        int q0 = clamp(int(roundEven(v0 * inv_scale)), -127, 127);
        int q1 = clamp(int(roundEven(v1 * inv_scale)), -127, 127);
        int q2 = clamp(int(roundEven(v2 * inv_scale)), -127, 127);
        int q3 = clamp(int(roundEven(v3 * inv_scale)), -127, 127);
        uint packed = (uint(q0) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        dst_q_data[dst_row_base + q] = packed;
    }
}
)glsl";

const char kKvDequantizeInt8ToBf16Glsl[] = R"glsl(
#version 450
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer src_q_blob { uint src_q_data[]; };
layout(binding = 1) readonly buffer src_scale_blob { float src_scale_data[]; };
layout(binding = 2) writeonly buffer dst_blob { uint dst_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep_u32;
} p;

uint float_to_bf16(float f)
{
    uint u = floatBitsToUint(f);
    uint rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    return (u + rounding_bias) >> 16u;
}

void main()
{
    uint tid = gl_LocalInvocationID.x;
    uint row_h = gl_WorkGroupID.x;
    uint head_c = gl_WorkGroupID.y;
    if (int(row_h) >= p.h || int(head_c) >= p.c)
        return;

    uint w_u32_dst = uint(p.w) >> 1u;
    uint w_u32_src = uint(p.w) >> 2u;
    uint row_idx = head_c * uint(p.h) + row_h;
    uint src_row_base = row_idx * w_u32_src;
    uint dst_row_base = head_c * uint(p.cstep_u32) + row_h * w_u32_dst;

    float scale = src_scale_data[row_idx];
    for (uint q = tid; q < w_u32_src; q += 32u)
    {
        uint packed = src_q_data[src_row_base + q];
        float v0 = float(bitfieldExtract(int(packed), 0, 8)) * scale;
        float v1 = float(bitfieldExtract(int(packed), 8, 8)) * scale;
        float v2 = float(bitfieldExtract(int(packed), 16, 8)) * scale;
        float v3 = float(bitfieldExtract(int(packed), 24, 8)) * scale;
        dst_data[dst_row_base + q * 2u] = float_to_bf16(v0) | (float_to_bf16(v1) << 16u);
        dst_data[dst_row_base + q * 2u + 1u] = float_to_bf16(v2) | (float_to_bf16(v3) << 16u);
    }
}
)glsl";

const char kKvKeyQuantizePerChannelGlsl[] = R"glsl(
#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer src_blob { uint src_data[]; };
layout(binding = 1) writeonly buffer dst_q_blob { uint dst_q_data[]; };
layout(binding = 2) writeonly buffer dst_scale_blob { float dst_scale_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep_u32;
} p;

shared vec4 smax[64];

void main()
{
    uint tid = gl_LocalInvocationID.x;
    uint d_quad = gl_WorkGroupID.x;
    uint head_c = gl_WorkGroupID.y;
    uint w_u32_src = uint(p.w) >> 1u;
    uint w_u32_dst = uint(p.w) >> 2u;
    if (d_quad >= w_u32_dst || int(head_c) >= p.c)
        return;

    uint head_src_base = head_c * uint(p.cstep_u32);
    vec4 local_max = vec4(0.0);
    for (uint row_h = tid; row_h < uint(p.h); row_h += 64u)
    {
        uint off = head_src_base + row_h * w_u32_src + d_quad * 2u;
        uint w0 = src_data[off];
        uint w1 = src_data[off + 1u];
        vec4 v = vec4(
            uintBitsToFloat((w0 & 0xFFFFu) << 16u),
            uintBitsToFloat(w0 & 0xFFFF0000u),
            uintBitsToFloat((w1 & 0xFFFFu) << 16u),
            uintBitsToFloat(w1 & 0xFFFF0000u)
        );
        local_max = max(local_max, abs(v));
    }
    smax[tid] = local_max;
    barrier();
    for (uint s = 32u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            smax[tid] = max(smax[tid], smax[tid + s]);
        barrier();
    }

    vec4 ch_max = smax[0];
    vec4 scale = ch_max * (1.0 / 127.0);
    vec4 inv_scale = vec4(
        ch_max.x > 0.0 ? (127.0 / ch_max.x) : 0.0,
        ch_max.y > 0.0 ? (127.0 / ch_max.y) : 0.0,
        ch_max.z > 0.0 ? (127.0 / ch_max.z) : 0.0,
        ch_max.w > 0.0 ? (127.0 / ch_max.w) : 0.0
    );
    if (tid == 0u)
    {
        uint sbase = head_c * uint(p.w) + d_quad * 4u;
        dst_scale_data[sbase + 0u] = scale.x;
        dst_scale_data[sbase + 1u] = scale.y;
        dst_scale_data[sbase + 2u] = scale.z;
        dst_scale_data[sbase + 3u] = scale.w;
    }

    for (uint row_h = tid; row_h < uint(p.h); row_h += 64u)
    {
        uint off = head_src_base + row_h * w_u32_src + d_quad * 2u;
        uint w0 = src_data[off];
        uint w1 = src_data[off + 1u];
        float v0 = uintBitsToFloat((w0 & 0xFFFFu) << 16u);
        float v1 = uintBitsToFloat(w0 & 0xFFFF0000u);
        float v2 = uintBitsToFloat((w1 & 0xFFFFu) << 16u);
        float v3 = uintBitsToFloat(w1 & 0xFFFF0000u);
        int q0 = clamp(int(roundEven(v0 * inv_scale.x)), -127, 127);
        int q1 = clamp(int(roundEven(v1 * inv_scale.y)), -127, 127);
        int q2 = clamp(int(roundEven(v2 * inv_scale.z)), -127, 127);
        int q3 = clamp(int(roundEven(v3 * inv_scale.w)), -127, 127);
        uint packed = (uint(q0) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        uint row_idx = head_c * uint(p.h) + row_h;
        dst_q_data[row_idx * w_u32_dst + d_quad] = packed;
    }
}
)glsl";

const char kKvKeyDequantizePerChannelGlsl[] = R"glsl(
#version 450
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer src_q_blob { uint src_q_data[]; };
layout(binding = 1) readonly buffer src_scale_blob { float src_scale_data[]; };
layout(binding = 2) writeonly buffer dst_blob { uint dst_data[]; };

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep_u32;
} p;

uint float_to_bf16(float f)
{
    uint u = floatBitsToUint(f);
    uint rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    return (u + rounding_bias) >> 16u;
}

void main()
{
    uint tid = gl_LocalInvocationID.x;
    uint row_h = gl_WorkGroupID.x;
    uint head_c = gl_WorkGroupID.y;
    if (int(row_h) >= p.h || int(head_c) >= p.c)
        return;

    uint w_u32_dst = uint(p.w) >> 1u;
    uint w_u32_src = uint(p.w) >> 2u;
    uint row_idx = head_c * uint(p.h) + row_h;
    uint src_row_base = row_idx * w_u32_src;
    uint dst_row_base = head_c * uint(p.cstep_u32) + row_h * w_u32_dst;
    uint head_sbase = head_c * uint(p.w);

    for (uint q = tid; q < w_u32_src; q += 32u)
    {
        uint packed = src_q_data[src_row_base + q];
        uint sbase = head_sbase + q * 4u;
        float v0 = float(bitfieldExtract(int(packed), 0, 8)) * src_scale_data[sbase + 0u];
        float v1 = float(bitfieldExtract(int(packed), 8, 8)) * src_scale_data[sbase + 1u];
        float v2 = float(bitfieldExtract(int(packed), 16, 8)) * src_scale_data[sbase + 2u];
        float v3 = float(bitfieldExtract(int(packed), 24, 8)) * src_scale_data[sbase + 3u];
        dst_data[dst_row_base + q * 2u] = float_to_bf16(v0) | (float_to_bf16(v1) << 16u);
        dst_data[dst_row_base + q * 2u + 1u] = float_to_bf16(v2) | (float_to_bf16(v3) << 16u);
    }
}
)glsl";

const char kTeaCacheRelL1P1Glsl[] = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer cur_blob { sfp cur_data[]; };
layout(binding = 1) readonly buffer prev_blob { sfp prev_data[]; };
layout(binding = 2) writeonly buffer out_blob { float partials[]; };

layout(push_constant) uniform parameter
{
    int N;
} p;

shared float s_diff[256];
shared float s_ref[256];

void main()
{
    const uint tid = gl_LocalInvocationID.x;
    const uint gid = gl_GlobalInvocationID.x;
    const uint stride = gl_NumWorkGroups.x * 256u;
    float d = 0.0;
    float r = 0.0;
    for (uint i = gid; i < uint(p.N); i += stride)
    {
        float cv = float(buffer_ld1(cur_data, int(i)));
        float pv = float(buffer_ld1(prev_data, int(i)));
        d += abs(cv - pv);
        r += abs(pv);
    }
    s_diff[tid] = d;
    s_ref[tid] = r;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_diff[tid] += s_diff[tid + s];
            s_ref[tid] += s_ref[tid + s];
        }
        barrier();
    }
    if (tid == 0u)
    {
        partials[gl_WorkGroupID.x * 2u + 0u] = s_diff[0];
        partials[gl_WorkGroupID.x * 2u + 1u] = s_ref[0];
    }
}
)glsl";

const char kTeaCacheRelL1P4Glsl[] = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer cur_blob { sfpvec4 cur_data[]; };
layout(binding = 1) readonly buffer prev_blob { sfpvec4 prev_data[]; };
layout(binding = 2) writeonly buffer out_blob { float partials[]; };

layout(push_constant) uniform parameter
{
    int N;
} p;

shared float s_diff[256];
shared float s_ref[256];

void main()
{
    const uint tid = gl_LocalInvocationID.x;
    const uint gid = gl_GlobalInvocationID.x;
    const uint stride = gl_NumWorkGroups.x * 256u;
    float d = 0.0;
    float r = 0.0;
    for (uint i = gid; i < uint(p.N); i += stride)
    {
        vec4 cv = vec4(buffer_ld4(cur_data, int(i)));
        vec4 pv = vec4(buffer_ld4(prev_data, int(i)));
        vec4 ad = abs(cv - pv);
        vec4 ar = abs(pv);
        d += (ad.x + ad.y) + (ad.z + ad.w);
        r += (ar.x + ar.y) + (ar.z + ar.w);
    }
    s_diff[tid] = d;
    s_ref[tid] = r;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            s_diff[tid] += s_diff[tid + s];
            s_ref[tid] += s_ref[tid + s];
        }
        barrier();
    }
    if (tid == 0u)
    {
        partials[gl_WorkGroupID.x * 2u + 0u] = s_diff[0];
        partials[gl_WorkGroupID.x * 2u + 1u] = s_ref[0];
    }
}
)glsl";

const char kTeaCacheSubP1Glsl[] = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer a_blob { sfp a_data[]; };
layout(binding = 1) readonly buffer b_blob { sfp b_data[]; };
layout(binding = 2) buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter { int W; int H; } p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H) return;
    const int i = row * p.W + col;
    buffer_st1(out_data, i, afp(float(buffer_ld1(a_data, i)) - float(buffer_ld1(b_data, i))));
}
)glsl";

const char kTeaCacheSubP4Glsl[] = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer a_blob { sfpvec4 a_data[]; };
layout(binding = 1) readonly buffer b_blob { sfpvec4 b_data[]; };
layout(binding = 2) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout(push_constant) uniform parameter { int W; int H; } p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H) return;
    const int i = row * p.W + col;
    buffer_st4(out_data, i, afpvec4(vec4(buffer_ld4(a_data, i)) - vec4(buffer_ld4(b_data, i))));
}
)glsl";

const char kTeaCacheSynthP1Glsl[] = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer b0_blob { sfp b0_data[]; };
layout(binding = 1) readonly buffer r1_blob { sfp r1_data[]; };
layout(binding = 2) readonly buffer r2_blob { sfp r2_data[]; };
layout(binding = 3) buffer out_blob { sfp out_data[]; };

layout(push_constant) uniform parameter
{
    int W;
    int H;
    float coef;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H) return;
    const int i = row * p.W + col;
    const float b0 = float(buffer_ld1(b0_data, i));
    const float r1 = float(buffer_ld1(r1_data, i));
    const float r2 = float(buffer_ld1(r2_data, i));
    buffer_st1(out_data, i, afp(b0 + r1 + p.coef * (r1 - r2)));
}
)glsl";

const char kTeaCacheSynthP4Glsl[] = R"glsl(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(binding = 0) readonly buffer b0_blob { sfpvec4 b0_data[]; };
layout(binding = 1) readonly buffer r1_blob { sfpvec4 r1_data[]; };
layout(binding = 2) readonly buffer r2_blob { sfpvec4 r2_data[]; };
layout(binding = 3) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout(push_constant) uniform parameter
{
    int W;
    int H;
    float coef;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H) return;
    const int i = row * p.W + col;
    const vec4 b0 = vec4(buffer_ld4(b0_data, i));
    const vec4 r1 = vec4(buffer_ld4(r1_data, i));
    const vec4 r2 = vec4(buffer_ld4(r2_data, i));
    buffer_st4(out_data, i, afpvec4(b0 + r1 + p.coef * (r1 - r2)));
}
)glsl";

const std::vector<uint32_t>* get_teacache_spirv(int tag, const char* glsl, const ncnn::Option& opt)
{
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::vector<uint32_t>> cache;
    const int dev_idx = opt.vulkan_device_index >= 0 ? opt.vulkan_device_index : ncnn::get_default_gpu_index();
    const uint64_t key = (uint64_t(dev_idx & 0xFFFF) << 24)
        | (uint64_t(tag & 0xFFFF) << 8)
        | (opt.use_fp16_storage ? 1ULL : 0ULL)
        | (opt.use_fp16_packed ? 2ULL : 0ULL)
        | (opt.use_fp16_arithmetic ? 4ULL : 0ULL)
        | (opt.use_bf16_storage ? 8ULL : 0ULL)
        | (opt.use_bf16_packed ? 16ULL : 0ULL);
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end())
        return &it->second;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(glsl, opt, spirv) != 0)
        return nullptr;
    return &cache.emplace(key, std::move(spirv)).first->second;
}

const std::vector<uint32_t>* get_kv_spirv(int tag, const char* glsl, const ncnn::Option& opt)
{
    static std::mutex mu;
    static std::unordered_map<int, std::vector<uint32_t>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(tag);
    if (it != cache.end())
        return &it->second;
    std::vector<uint32_t> spirv;
    ncnn::Option compile_opt = opt;
    compile_opt.use_fp16_storage = false;
    compile_opt.use_fp16_packed = false;
    compile_opt.use_fp16_arithmetic = false;
    compile_opt.use_bf16_storage = false;
    compile_opt.use_bf16_packed = false;
    if (ncnn::compile_spirv_module(glsl, compile_opt, spirv) != 0)
        return nullptr;
    return &cache.emplace(tag, std::move(spirv)).first->second;
}

bool download_vk_1d(const ncnn::VkMat& src, ncnn::Mat& dst, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    if (src.empty() || src.dims != 1)
        return false;
    if (src.allocator->mappable)
    {
        if (!src.data->mapped_ptr)
            return false;
        cmd.record_clone(src, dst, opt);
    }
    else
    {
        if (!opt.staging_vkallocator || !opt.staging_vkallocator->mappable)
            return false;
        ncnn::Option staging_opt = opt;
        staging_opt.blob_vkallocator = opt.staging_vkallocator;
        ncnn::VkMat staging;
        cmd.record_clone(src, staging, staging_opt);
        if (staging.empty() || !staging.data->mapped_ptr)
            return false;
        cmd.record_clone(staging, dst, opt);
    }
    return !dst.empty();
}

} // namespace

bool QwenTransformer::ensure_kv_int8_pipelines(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    if (!vkdev)
        return false;
    if (kv_quant_pipeline_ && kv_dequant_pipeline_ && kv_key_quant_pipeline_ && kv_key_dequant_pipeline_)
        return true;

    const std::vector<uint32_t>* q_spirv = get_kv_spirv(1, kKvQuantizeBf16ToInt8Glsl, opt);
    const std::vector<uint32_t>* dq_spirv = get_kv_spirv(2, kKvDequantizeInt8ToBf16Glsl, opt);
    const std::vector<uint32_t>* kq_spirv = get_kv_spirv(3, kKvKeyQuantizePerChannelGlsl, opt);
    const std::vector<uint32_t>* kdq_spirv = get_kv_spirv(4, kKvKeyDequantizePerChannelGlsl, opt);
    if (!q_spirv || !dq_spirv || !kq_spirv || !kdq_spirv)
        return false;

    std::vector<ncnn::vk_specialization_type> specs;
    std::unique_ptr<ncnn::Pipeline> qp(new ncnn::Pipeline(vkdev));
    qp->set_local_size_xyz(32, 1, 1);
    if (qp->create(q_spirv->data(), q_spirv->size() * sizeof(uint32_t), specs) != 0)
        return false;

    std::unique_ptr<ncnn::Pipeline> dqp(new ncnn::Pipeline(vkdev));
    dqp->set_local_size_xyz(32, 1, 1);
    if (dqp->create(dq_spirv->data(), dq_spirv->size() * sizeof(uint32_t), specs) != 0)
        return false;

    std::unique_ptr<ncnn::Pipeline> kqp(new ncnn::Pipeline(vkdev));
    kqp->set_local_size_xyz(64, 1, 1);
    if (kqp->create(kq_spirv->data(), kq_spirv->size() * sizeof(uint32_t), specs) != 0)
        return false;

    std::unique_ptr<ncnn::Pipeline> kdqp(new ncnn::Pipeline(vkdev));
    kdqp->set_local_size_xyz(32, 1, 1);
    if (kdqp->create(kdq_spirv->data(), kdq_spirv->size() * sizeof(uint32_t), specs) != 0)
        return false;

    kv_quant_pipeline_ = std::move(qp);
    kv_dequant_pipeline_ = std::move(dqp);
    kv_key_quant_pipeline_ = std::move(kqp);
    kv_key_dequant_pipeline_ = std::move(kdqp);
    return true;
}

bool QwenTransformer::quantize_cache_vulkan(const ncnn::VkMat& source, bool per_channel, ncnn::VkMat& q_vk, ncnn::VkMat& scale_vk, CacheLayout& layout, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc)
{
    const ncnn::Pipeline* pipe = per_channel ? kv_key_quant_pipeline_.get() : kv_quant_pipeline_.get();
    if (!pipe || !alloc || source.empty() || source.dims != 3 || source.n != 1
        || source.offset != 0 || source.elempack != 1 || source.elemsize != 2
        || (source.w % 4) != 0 || (source.cstep % 2) != 0)
        return false;

    layout.w = source.w;
    layout.h = source.h;
    layout.c = source.c;
    layout.cstep = source.cstep;
    layout.quantized_int8 = true;
    layout.per_channel = per_channel;

    const size_t total_rows = (size_t)source.h * (size_t)source.c;
    const size_t q_u32_count = total_rows * (size_t)(source.w / 4);
    const size_t scale_count = per_channel ? ((size_t)source.c * (size_t)source.w) : total_rows;
    if (q_u32_count > (size_t)INT_MAX || scale_count > (size_t)INT_MAX)
        return false;

    q_vk.create((int)q_u32_count, (size_t)4u, 1, alloc);
    scale_vk.create((int)scale_count, (size_t)4u, 1, alloc);
    if (q_vk.empty() || scale_vk.empty())
        return false;

    std::vector<ncnn::VkMat> bindings(3);
    bindings[0] = source;
    bindings[1] = q_vk;
    bindings[2] = scale_vk;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = source.w;
    constants[1].i = source.h;
    constants[2].i = source.c;
    constants[3].i = (int)(source.cstep / 2);

    ncnn::VkMat dispatcher;
    if (per_channel)
    {
        dispatcher.w = (source.w / 4) * 64;
        dispatcher.h = source.c;
        dispatcher.c = 1;
    }
    else
    {
        dispatcher.w = source.h * 32;
        dispatcher.h = source.c;
        dispatcher.c = 1;
    }

    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
    return true;
}

bool QwenTransformer::dequantize_cache_vulkan(const ncnn::VkMat& q_vk, const ncnn::VkMat& scale_vk, const CacheLayout& layout, ncnn::VkMat& dst_bf16, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc)
{
    const ncnn::Pipeline* pipe = layout.per_channel ? kv_key_dequant_pipeline_.get() : kv_dequant_pipeline_.get();
    if (!pipe || !alloc || !layout.quantized_int8 || q_vk.empty() || scale_vk.empty()
        || layout.w <= 0 || layout.h <= 0 || layout.c <= 0 || (layout.w % 4) != 0)
        return false;

    dst_bf16.create(layout.w, layout.h, layout.c, (size_t)2u, 1, alloc);
    if (dst_bf16.empty() || (dst_bf16.cstep % 2) != 0)
        return false;

    std::vector<ncnn::VkMat> bindings(3);
    bindings[0] = q_vk;
    bindings[1] = scale_vk;
    bindings[2] = dst_bf16;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = layout.w;
    constants[1].i = layout.h;
    constants[2].i = layout.c;
    constants[3].i = (int)(dst_bf16.cstep / 2);

    ncnn::VkMat dispatcher;
    dispatcher.w = layout.h * 32;
    dispatcher.h = layout.c;
    dispatcher.c = 1;

    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
    return true;
}

bool QwenTransformer::ensure_teacache_pipelines(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    if (!vkdev)
        return false;
    if (tc_l1_p1_pipeline_ && tc_l1_p4_pipeline_ && tc_sub_p1_pipeline_ && tc_sub_p4_pipeline_
        && tc_synth_p1_pipeline_ && tc_synth_p4_pipeline_)
        return true;

    auto make_pipe = [&](int tag, const char* glsl, std::unique_ptr<ncnn::Pipeline>& dst) -> bool {
        const std::vector<uint32_t>* spv = get_teacache_spirv(tag, glsl, opt);
        if (!spv)
        {
            fprintf(stderr, "[TeaCache] shader %d compile failed\n", tag);
            return false;
        }
        std::unique_ptr<ncnn::Pipeline> p(new ncnn::Pipeline(vkdev));
        p->set_local_size_xyz(256, 1, 1);
        if (p->create(spv->data(), spv->size() * sizeof(uint32_t), std::vector<ncnn::vk_specialization_type>()) != 0)
        {
            fprintf(stderr, "[TeaCache] pipeline %d create failed\n", tag);
            return false;
        }
        dst = std::move(p);
        return true;
    };

    return make_pipe(1, kTeaCacheRelL1P1Glsl, tc_l1_p1_pipeline_)
        && make_pipe(2, kTeaCacheRelL1P4Glsl, tc_l1_p4_pipeline_)
        && make_pipe(3, kTeaCacheSubP1Glsl, tc_sub_p1_pipeline_)
        && make_pipe(4, kTeaCacheSubP4Glsl, tc_sub_p4_pipeline_)
        && make_pipe(5, kTeaCacheSynthP1Glsl, tc_synth_p1_pipeline_)
        && make_pipe(6, kTeaCacheSynthP4Glsl, tc_synth_p4_pipeline_);
}

bool QwenTransformer::teacache_rel_l1_vulkan(const ncnn::VkMat& cur, const ncnn::VkMat& prev, float& out_rel_l1, const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    if (!vkdev || cur.empty() || prev.empty() || cur.w != prev.w || cur.h != prev.h
        || cur.elempack != prev.elempack || cur.elemsize != prev.elemsize
        || (cur.elempack != 1 && cur.elempack != 4))
        return false;
    const ncnn::Pipeline* pipe = (cur.elempack == 4) ? tc_l1_p4_pipeline_.get() : tc_l1_p1_pipeline_.get();
    if (!pipe)
        return false;

    constexpr int kNumWg = 64;
    ncnn::VkAllocator* alloc = opt.blob_vkallocator ? opt.blob_vkallocator : prefix_kvcache_vkallocator_.get();
    if (!alloc)
        return false;
    ncnn::VkMat partials_vk;
    partials_vk.create(kNumWg * 2, (size_t)4u, 1, alloc);
    if (partials_vk.empty())
        return false;

    ncnn::VkCompute cmd(vkdev);
    std::vector<ncnn::VkMat> bindings = {cur, prev, partials_vk};
    std::vector<ncnn::vk_constant_type> constants(1);
    constants[0].i = cur.w * cur.h;
    ncnn::VkMat dispatcher;
    dispatcher.w = kNumWg * 256;
    dispatcher.h = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipe, bindings, constants, dispatcher);

    ncnn::Option dl_opt = opt;
    dl_opt.blob_vkallocator = alloc;
    dl_opt.use_fp16_storage = false;
    dl_opt.use_fp16_packed = false;
    dl_opt.use_bf16_storage = false;
    dl_opt.use_bf16_packed = false;
    dl_opt.use_packing_layout = false;
    ncnn::Mat partials_cpu;
    cmd.record_download(partials_vk, partials_cpu, dl_opt);
    if (cmd.submit_and_wait() != 0 || partials_cpu.empty() || partials_cpu.w < kNumWg * 2)
        return false;

    const float* p = partials_cpu;
    double sum_diff = 0.0;
    double sum_ref = 0.0;
    for (int i = 0; i < kNumWg; ++i)
    {
        sum_diff += p[i * 2 + 0];
        sum_ref += p[i * 2 + 1];
    }
    out_rel_l1 = static_cast<float>(sum_diff / std::max(sum_ref, 1e-6));
    return true;
}

bool QwenTransformer::teacache_sub_vulkan(const ncnn::VkMat& a, const ncnn::VkMat& b, ncnn::VkMat& out, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc)
{
    if (!alloc || a.empty() || b.empty() || a.w != b.w || a.h != b.h
        || a.elempack != b.elempack || a.elemsize != b.elemsize
        || (a.elempack != 1 && a.elempack != 4))
        return false;
    const ncnn::Pipeline* pipe = (a.elempack == 4) ? tc_sub_p4_pipeline_.get() : tc_sub_p1_pipeline_.get();
    if (!pipe)
        return false;
    out.create(a.w, a.h, a.elemsize, a.elempack, alloc);
    if (out.empty())
        return false;
    std::vector<ncnn::VkMat> bindings = {a, b, out};
    std::vector<ncnn::vk_constant_type> constants(2);
    constants[0].i = a.w;
    constants[1].i = a.h;
    ncnn::VkMat dispatcher;
    dispatcher.w = a.w;
    dispatcher.h = a.h;
    dispatcher.c = 1;
    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
    return true;
}

bool QwenTransformer::teacache_synth_vulkan(const ncnn::VkMat& b0, const ncnn::VkMat& prev_res, const ncnn::VkMat& prev2_res, float taylor_coef, ncnn::VkMat& out, ncnn::VkCompute& cmd, ncnn::VkAllocator* alloc)
{
    if (!alloc || b0.empty() || prev_res.empty() || prev2_res.empty()
        || b0.w != prev_res.w || b0.h != prev_res.h || b0.elempack != prev_res.elempack || b0.elemsize != prev_res.elemsize
        || b0.w != prev2_res.w || b0.h != prev2_res.h || b0.elempack != prev2_res.elempack || b0.elemsize != prev2_res.elemsize
        || (b0.elempack != 1 && b0.elempack != 4))
        return false;
    const ncnn::Pipeline* pipe = (b0.elempack == 4) ? tc_synth_p4_pipeline_.get() : tc_synth_p1_pipeline_.get();
    if (!pipe)
        return false;
    out.create(b0.w, b0.h, b0.elemsize, b0.elempack, alloc);
    if (out.empty())
        return false;
    std::vector<ncnn::VkMat> bindings = {b0, prev_res, prev2_res, out};
    std::vector<ncnn::vk_constant_type> constants(3);
    constants[0].i = b0.w;
    constants[1].i = b0.h;
    constants[2].f = taylor_coef;
    ncnn::VkMat dispatcher;
    dispatcher.w = b0.w;
    dispatcher.h = b0.h;
    dispatcher.c = 1;
    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
    return true;
}

bool QwenTransformer::run_blocks_vulkan(ncnn::VkMat hidden, const std::array<ncnn::Mat, 4>& modulation, const ncnn::Mat& cos, const ncnn::Mat& sin, const ncnn::Mat& mask, bool prefill, ncnn::VkMat& output)
{
    const ncnn::Net& net = *models_.transformer_blocks;
    const int sequence = hidden.h * hidden.elempack;
    const bool valid_mask = (!prefill && mask.dims == 1 && mask.w == 1 && mask.elempack == 1 && mask.elembits() == 32)
        || (mask.dims == 2 && mask.h == sequence && mask.elempack == 1 && mask.elembits() == 32);
    if (hidden.empty() || hidden.dims != 2 || hidden.w != kHiddenDim || sequence <= 0
        || !is_matrix(cos, kRopeDim, sequence) || !is_matrix(sin, kRopeDim, sequence)
        || !valid_mask)
        return false;

    std::array<ncnn::VkMat, 4> modulation_vk;
    ncnn::VkMat cos_vk;
    ncnn::VkMat sin_vk;
    ncnn::VkMat mask_vk;
    {
        ncnn::VkCompute upload_cmd(net.vulkan_device());
        for (int i = 0; i < 4; i++)
        {
            if (!is_matrix(modulation[i], kHiddenDim, sequence) && !is_matrix(modulation[i], kHiddenDim, 1))
                return false;
            upload_cmd.record_upload(modulation[i], modulation_vk[i], net.opt);
            if (modulation_vk[i].empty())
                return false;
        }
        // Reuse static target RoPE & attention mask across all denoising steps instead of
        // re-casting 788 MB FP32 -> 394 MB BF16 and re-uploading over PCIe every step.
        const bool reuse_target_static = !prefill && !target_cos_vk_.empty()
            && !target_sin_vk_.empty() && !target_mask_vk_.empty();
        if (reuse_target_static)
        {
            cos_vk = target_cos_vk_;
            sin_vk = target_sin_vk_;
            mask_vk = target_mask_vk_;
        }
        else
        {
            upload_cmd.record_upload(cos, cos_vk, net.opt);
            upload_cmd.record_upload(sin, sin_vk, net.opt);
            // sdpa consumes pack1 masks; avoid retaining a second packed copy
            ncnn::Mat mask_storage;
            if (!cast_mask_to_storage(mask, mask_storage, net.opt))
                return false;
            if (mask_storage.empty())
                return false;
            upload_cmd.record_clone(mask_storage, mask_vk, net.opt);
        }
        if (cos_vk.empty() || sin_vk.empty() || mask_vk.empty() || upload_cmd.submit_and_wait() != 0)
            return false;
        if (!prefill && !reuse_target_static)
        {
            target_cos_vk_ = cos_vk;
            target_sin_vk_ = sin_vk;
            target_mask_vk_ = mask_vk;
        }
    }
    // release large prefill transfer buffers before retaining host kv caches
    if (prefill && config_.use_kvcache_in_host_memory && net.opt.staging_vkallocator)
        net.opt.staging_vkallocator->clear();

    ncnn::Option cache_opt = net.opt;
    cache_opt.blob_allocator = prefix_kvcache_allocator_.get();
    cache_opt.blob_vkallocator = prefix_kvcache_vkallocator_.get();

    // Default to KIVI-style INT8 KV (Key per-channel, Value per-token) on native BF16-storage
    // GPUs whenever prefix KV exceeds VRAM, paired with async Transfer Queue double-buffered
    // prefetch. Set QWENIMAGE_KIVI_KV=0 to force raw BF16 KV.
    const char* kivi_env = std::getenv("QWENIMAGE_KIVI_KV");
    const bool use_int8_kv = config_.use_kvcache_in_host_memory
        && !(kivi_env && kivi_env[0] == '0')
        && net.opt.use_bf16_storage
        && ensure_kv_int8_pipelines(net.vulkan_device(), net.opt);

    auto is_layer_in_host = [&](int blk) {
        return config_.use_kvcache_in_host_memory
            && (config_.kvcache_gpu_layers < 0 || blk >= config_.kvcache_gpu_layers);
    };

    // Async double-buffered prefetch state for host-spilled KV layers during decode.
    // Uploads block+1's compact INT8 (or BF16) KV on the GPU Transfer Queue while the
    // main thread executes block's Compute Queue work.
    struct PrefetchSlot
    {
        int block = -1;
        bool ok = false;
        ncnn::VkMat key_q_vk;
        ncnn::VkMat key_scale_vk;
        ncnn::VkMat value_q_vk;
        ncnn::VkMat value_scale_vk;
        std::thread worker;

        void join()
        {
            if (worker.joinable())
                worker.join();
        }
        ~PrefetchSlot() { join(); }
    };

    ncnn::Option prefetch_opt = net.opt;
    prefetch_opt.use_fp16_storage = false;
    prefetch_opt.use_fp16_packed = false;
    prefetch_opt.use_fp16_arithmetic = false;
    prefetch_opt.use_bf16_storage = false;
    prefetch_opt.use_bf16_packed = false;
    prefetch_opt.blob_vkallocator = prefetch_blob_vkallocator_ ? prefetch_blob_vkallocator_.get() : prefix_kvcache_vkallocator_.get();
    prefetch_opt.staging_vkallocator = prefetch_staging_vkallocator_ ? prefetch_staging_vkallocator_.get() : net.opt.staging_vkallocator;

    auto start_prefetch = [&](PrefetchSlot& slot, int blk) {
        slot.join();
        slot.block = blk;
        slot.ok = false;
        slot.key_q_vk.release();
        slot.key_scale_vk.release();
        slot.value_q_vk.release();
        slot.value_scale_vk.release();
        if (blk < 0 || blk >= kTransformerBlocks || !is_layer_in_host(blk))
            return;
        const LayerCache& src = prefix_cache_[blk];
        const bool is_q = src.key_layout.quantized_int8 && src.value_layout.quantized_int8;
        if (!is_q && (src.key.empty() || src.value.empty()))
            return;
        const ncnn::VulkanDevice* vkdev = net.vulkan_device();
        slot.worker = std::thread([vkdev, &src, &slot, prefetch_opt, is_q]() {
            ncnn::VkTransfer xfer(vkdev);
            if (is_q)
            {
                xfer.record_upload(src.key, slot.key_q_vk, prefetch_opt, true);
                xfer.record_upload(src.key_scale, slot.key_scale_vk, prefetch_opt, true);
                xfer.record_upload(src.value, slot.value_q_vk, prefetch_opt, true);
                xfer.record_upload(src.value_scale, slot.value_scale_vk, prefetch_opt, true);
                slot.ok = (xfer.submit_and_wait() == 0)
                    && !slot.key_q_vk.empty() && !slot.key_scale_vk.empty()
                    && !slot.value_q_vk.empty() && !slot.value_scale_vk.empty();
            }
            else
            {
                xfer.record_upload(src.key, slot.key_q_vk, prefetch_opt, true);
                xfer.record_upload(src.value, slot.value_q_vk, prefetch_opt, true);
                slot.ok = (xfer.submit_and_wait() == 0)
                    && !slot.key_q_vk.empty() && !slot.value_q_vk.empty();
                if (slot.ok)
                {
                    slot.key_q_vk.dims = 3;
                    slot.key_q_vk.w = src.key_layout.w;
                    slot.key_q_vk.h = src.key_layout.h;
                    slot.key_q_vk.d = 1;
                    slot.key_q_vk.c = src.key_layout.c;
                    slot.key_q_vk.cstep = src.key_layout.cstep;
                    slot.value_q_vk.dims = 3;
                    slot.value_q_vk.w = src.value_layout.w;
                    slot.value_q_vk.h = src.value_layout.h;
                    slot.value_q_vk.d = 1;
                    slot.value_q_vk.c = src.value_layout.c;
                    slot.value_q_vk.cstep = src.value_layout.cstep;
                }
            }
        });
    };

    PrefetchSlot prefetch_slots[2];
    int cur_slot = 0;
    if (!prefill && config_.use_kvcache_in_host_memory)
    {
        for (int b = 0; b < kTransformerBlocks; b++)
        {
            if (is_layer_in_host(b))
            {
                start_prefetch(prefetch_slots[cur_slot], b);
                break;
            }
        }
    }

    // Dynamically sense live free VRAM to pick safe decode batching depth:
    // batch 4 blocks per VkCompute when ample VRAM headroom (>= 2 GiB) is available to cut
    // CPU-GPU sync bubbles by 4x, and fall back to 1-block flush under tight VRAM pressure
    // so intermediate slabs recycle immediately without tripping WDDM PCIe paging.
    uint64_t live_free_vram = 0;
    const bool has_ample_headroom = !get_gpu_live_free_memory(net.vulkan_device(), live_free_vram)
        || live_free_vram >= (2048ULL * 1024 * 1024);
    const bool batch_submit = !prefill && !config_.use_kvcache_in_host_memory
        && !config_.use_weights_in_host_memory && has_ample_headroom;
    constexpr int kBatchBlocks = 4;
    std::unique_ptr<ncnn::VkCompute> cmd_holder;

    const bool teacache_active = !prefill && teacache_enabled_ && teacache_total_steps_ >= 4
        && ensure_teacache_pipelines(net.vulkan_device(), net.opt);
    const bool can_skip_step = teacache_active
        && teacache_has_prev_
        && teacache_step_idx_ >= (teacache_total_steps_ >= 8 ? 2 : 1)
        && teacache_step_idx_ < (teacache_total_steps_ >= 12 ? (teacache_total_steps_ - 2) : (teacache_total_steps_ - 1))
        && teacache_consec_skipped_ < 2;
    ncnn::VkMat b0_out_vk;

    // release each block's temporary activations after its command completes
    for (int block = 0; block < kTransformerBlocks; block++)
    {
        const BlockBlobs& b = block_blobs_[block];
        LayerCache& cache = prefix_cache_[block];
        const bool layer_in_host = is_layer_in_host(block);
        if (!cmd_holder)
            cmd_holder.reset(new ncnn::VkCompute(net.vulkan_device()));
        ncnn::VkCompute& cmd = *cmd_holder;
        ncnn::Extractor ex = net.create_extractor();
        // Under INT8 prefix KV, prefill's BF16 KV output is transient (quantized immediately),
        // so allocate it from decode_kvcache_vkallocator_ for single-layer slab reuse.
        ex.set_kvcache_vkallocator((prefill && !use_int8_kv) ? prefix_kvcache_vkallocator_.get() : decode_kvcache_vkallocator_.get());
        ex.set_kvcache_max_seqlen_hint(prefill ? prefix_tokens_ : prefix_tokens_ + image_tokens_);
        if (ex.input(b.residual, hidden) != 0 || ex.input(b.normalized, hidden) != 0)
            return false;
        for (int i = 0; i < 4; i++)
            if (ex.input(b.modulation[i], modulation_vk[i]) != 0)
                return false;
        if (ex.input(b.cos_q, cos_vk) != 0 || ex.input(b.cos_k, cos_vk) != 0 || ex.input(b.sin_q, sin_vk) != 0 || ex.input(b.sin_k, sin_vk) != 0 || ex.input(b.mask, mask_vk) != 0)
            return false;

        ncnn::VkMat key_cache;
        ncnn::VkMat value_cache;
        // Keep prefetched INT8 buffers alive until cmd.submit_and_wait() finishes.
        ncnn::VkMat hold_kq, hold_ks, hold_vq, hold_vs;
        if (!prefill)
        {
            if (cache.key_layout.quantized_int8 && cache.value_layout.quantized_int8)
            {
                if (layer_in_host)
                {
                    PrefetchSlot& ready = prefetch_slots[cur_slot];
                    if (ready.block != block)
                        start_prefetch(ready, block);
                    ready.join();
                    if (!ready.ok)
                        return false;
                    hold_kq = ready.key_q_vk;
                    hold_ks = ready.key_scale_vk;
                    hold_vq = ready.value_q_vk;
                    hold_vs = ready.value_scale_vk;
                    ready.key_q_vk.release();
                    ready.key_scale_vk.release();
                    ready.value_q_vk.release();
                    ready.value_scale_vk.release();
                    ready.block = -1;

                    // Kick off async transfer for the next host-spilled layer into the ping-pong slot
                    cur_slot ^= 1;
                    if (block + 1 < kTransformerBlocks && is_layer_in_host(block + 1))
                        start_prefetch(prefetch_slots[cur_slot], block + 1);

                    if (!dequantize_cache_vulkan(hold_kq, hold_ks, cache.key_layout, key_cache, cmd, decode_kvcache_vkallocator_.get())
                        || !dequantize_cache_vulkan(hold_vq, hold_vs, cache.value_layout, value_cache, cmd, decode_kvcache_vkallocator_.get()))
                        return false;
                }
                else
                {
                    if (!dequantize_cache_vulkan(cache.key_vk, cache.key_scale_vk, cache.key_layout, key_cache, cmd, decode_kvcache_vkallocator_.get())
                        || !dequantize_cache_vulkan(cache.value_vk, cache.value_scale_vk, cache.value_layout, value_cache, cmd, decode_kvcache_vkallocator_.get()))
                        return false;
                }
            }
            else if (layer_in_host)
            {
                PrefetchSlot& ready = prefetch_slots[cur_slot];
                if (ready.block != block)
                    start_prefetch(ready, block);
                ready.join();
                if (!ready.ok)
                    return false;
                key_cache = ready.key_q_vk;
                value_cache = ready.value_q_vk;
                ready.key_q_vk.release();
                ready.value_q_vk.release();
                ready.block = -1;

                cur_slot ^= 1;
                if (block + 1 < kTransformerBlocks && is_layer_in_host(block + 1))
                    start_prefetch(prefetch_slots[cur_slot], block + 1);
            }
            else
            {
                key_cache = cache.key_vk;
                value_cache = cache.value_vk;
            }
        }
        if (ex.input(b.cache_k_in, key_cache) != 0 || ex.input(b.cache_v_in, value_cache) != 0)
            return false;
        ncnn::VkMat next;
        if (ex.extract(b.output, next, cmd) != 0 || next.empty() || next.dims != 2 || next.w != kHiddenDim || next.h * next.elempack != sequence)
            return false;
        if (prefill)
        {
            if (ex.extract(b.cache_k_out, key_cache, cmd) != 0 || ex.extract(b.cache_v_out, value_cache, cmd) != 0 || key_cache.empty() || value_cache.empty() || key_cache.h != prefix_tokens_ || value_cache.h != prefix_tokens_)
                return false;
            if (use_int8_kv)
            {
                ncnn::VkAllocator* q_alloc = layer_in_host ? decode_kvcache_vkallocator_.get() : prefix_kvcache_vkallocator_.get();
                ncnn::VkMat kq_vk, ks_vk, vq_vk, vs_vk;
                // KIVI standard: Key per-channel (immune to channel outliers), Value per-token.
                if (!quantize_cache_vulkan(key_cache, true, kq_vk, ks_vk, cache.key_layout, cmd, q_alloc)
                    || !quantize_cache_vulkan(value_cache, false, vq_vk, vs_vk, cache.value_layout, cmd, q_alloc))
                    return false;
                if (layer_in_host)
                {
                    if (!download_vk_1d(kq_vk, cache.key, cmd, cache_opt)
                        || !download_vk_1d(ks_vk, cache.key_scale, cmd, cache_opt)
                        || !download_vk_1d(vq_vk, cache.value, cmd, cache_opt)
                        || !download_vk_1d(vs_vk, cache.value_scale, cmd, cache_opt))
                        return false;
                }
                else
                {
                    cache.key_vk = kq_vk;
                    cache.key_scale_vk = ks_vk;
                    cache.value_vk = vq_vk;
                    cache.value_scale_vk = vs_vk;
                }
            }
            else if (layer_in_host)
            {
                if (!download_cache(key_cache, cache.key, cache.key_layout, cmd, cache_opt) || !download_cache(value_cache, cache.value, cache.value_layout, cmd, cache_opt))
                    return false;
            }
            else
            {
                cache.key_vk = key_cache;
                cache.value_vk = value_cache;
            }
        }
        const bool flush = !batch_submit
            || (teacache_active && block == 0)
            || ((block + 1) % kBatchBlocks == 0)
            || (block + 1 == kTransformerBlocks);
        if (flush)
        {
            if (cmd.submit_and_wait() != 0)
                return false;
            cmd_holder.reset();
        }
        hidden = next;

        if (teacache_active && block == 0)
        {
            const bool tc_debug = (std::getenv("QWEN_TEACACHE_DEBUG") != nullptr);
            if (teacache_has_prev_)
            {
                const bool prev_shape_ok = !teacache_prev_b0_vk_.empty()
                    && !teacache_prev_res_vk_.empty()
                    && teacache_prev_b0_vk_.w == hidden.w && teacache_prev_b0_vk_.h == hidden.h
                    && teacache_prev_b0_vk_.elempack == hidden.elempack && teacache_prev_b0_vk_.elemsize == hidden.elemsize
                    && teacache_prev_res_vk_.w == hidden.w && teacache_prev_res_vk_.h == hidden.h
                    && teacache_prev_res_vk_.elempack == hidden.elempack && teacache_prev_res_vk_.elemsize == hidden.elemsize;
                if (!prev_shape_ok)
                {
                    teacache_has_prev_ = false;
                    teacache_has_prev2_ = false;
                    teacache_prev_step_idx_ = -1;
                    teacache_prev2_step_idx_ = -1;
                    teacache_prev_b0_vk_.release();
                    teacache_prev_res_vk_.release();
                    teacache_prev2_res_vk_.release();
                }
            }
            if (teacache_has_prev_)
            {
                float rel_l1 = 1.0f;
                if (teacache_rel_l1_vulkan(hidden, teacache_prev_b0_vk_, rel_l1, net.vulkan_device(), net.opt))
                {
                    teacache_accum_l1_ = rel_l1;
                    const bool do_skip = can_skip_step && (teacache_accum_l1_ < teacache_thresh_);
                    if (tc_debug)
                    {
                        fprintf(stderr, "[TeaCache] step=%d/%d rel_l1=%.5f accum=%.5f thresh=%.4f can_skip=%d -> %s\n",
                            teacache_step_idx_, teacache_total_steps_, rel_l1, teacache_accum_l1_, teacache_thresh_,
                            can_skip_step ? 1 : 0, do_skip ? "SKIP" : "COMPUTE");
                    }
                    if (do_skip)
                    {
                        ncnn::VkCompute synth_cmd(net.vulkan_device());
                        const bool prev2_ok = teacache_taylor_ && teacache_has_prev2_
                            && !teacache_prev2_res_vk_.empty()
                            && teacache_prev2_res_vk_.w == hidden.w && teacache_prev2_res_vk_.h == hidden.h
                            && teacache_prev2_res_vk_.elempack == hidden.elempack
                            && teacache_prev2_res_vk_.elemsize == hidden.elemsize;
                        const float dt_prev = static_cast<float>(std::max(1, teacache_prev_step_idx_ - teacache_prev2_step_idx_));
                        const float dt_cur = static_cast<float>(std::max(1, teacache_step_idx_ - teacache_prev_step_idx_));
                        const float coef = prev2_ok ? std::min(0.7f, 0.35f * (dt_cur / dt_prev)) : 0.0f;
                        const ncnn::VkMat& r2 = prev2_ok ? teacache_prev2_res_vk_ : teacache_prev_res_vk_;
                        if (teacache_synth_vulkan(hidden, teacache_prev_res_vk_, r2, coef, output, synth_cmd, net.opt.blob_vkallocator)
                            && synth_cmd.submit_and_wait() == 0)
                        {
                            teacache_skipped_++;
                            teacache_consec_skipped_++;
                            teacache_step_idx_++;
                            return true;
                        }
                    }
                }
            }
            else if (tc_debug)
            {
                fprintf(stderr, "[TeaCache] step=%d/%d (init baseline)\n", teacache_step_idx_, teacache_total_steps_);
            }
            b0_out_vk = hidden;
        }
    }
    output = hidden;
    if (teacache_active && !b0_out_vk.empty())
    {
        // Use a dedicated VkBlobAllocator for TeaCache tensors so reset_step_cache() can clear()
        // and immediately return 170-805 MB of VRAM slabs to Vulkan before VAE decode.
        if (!teacache_vkallocator_)
            teacache_vkallocator_.reset(new ncnn::VkBlobAllocator(net.vulkan_device()));
        // Release obsolete cache tensors BEFORE allocating replacements so VkBlobAllocator
        // recycles the exact same VRAM slabs without growing peak footprint on 12GB GPUs.
        teacache_prev_b0_vk_.release();
        if (teacache_has_prev_ && teacache_prev_res_vk_.w == output.w && teacache_prev_res_vk_.h == output.h
            && teacache_prev_res_vk_.elempack == output.elempack && teacache_prev_res_vk_.elemsize == output.elemsize)
        {
            teacache_prev2_res_vk_ = teacache_prev_res_vk_;
            teacache_prev2_step_idx_ = teacache_prev_step_idx_;
            teacache_has_prev2_ = true;
            teacache_prev_res_vk_.release();
        }
        else
        {
            teacache_prev2_res_vk_.release();
            teacache_prev_res_vk_.release();
            teacache_prev2_step_idx_ = -1;
            teacache_has_prev2_ = false;
        }
        ncnn::VkAllocator* tc_alloc = teacache_vkallocator_.get();
        ncnn::Option tc_clone_opt = net.opt;
        tc_clone_opt.blob_vkallocator = tc_alloc;
        ncnn::VkMat new_res_vk;
        ncnn::VkMat new_b0_vk;
        ncnn::VkCompute tc_cmd(net.vulkan_device());
        tc_cmd.record_clone(b0_out_vk, new_b0_vk, tc_clone_opt);
        if (!new_b0_vk.empty()
            && teacache_sub_vulkan(output, b0_out_vk, new_res_vk, tc_cmd, tc_alloc)
            && tc_cmd.submit_and_wait() == 0)
        {
            teacache_prev_res_vk_ = new_res_vk;
            teacache_prev_b0_vk_ = new_b0_vk;
            teacache_prev_step_idx_ = teacache_step_idx_;
            teacache_has_prev_ = true;
        }
        else
        {
            teacache_has_prev_ = false;
            teacache_has_prev2_ = false;
            teacache_prev_step_idx_ = -1;
            teacache_prev2_step_idx_ = -1;
            teacache_prev2_res_vk_.release();
        }
        teacache_accum_l1_ = 0.0f;
        teacache_consec_skipped_ = 0;
        teacache_step_idx_++;
    }
    return true;
}
#endif

void QwenTransformer::configure_step_cache(int total_steps)
{
    teacache_total_steps_ = total_steps;
    teacache_enabled_ = false;
    teacache_thresh_ = 0.0f;
    teacache_taylor_ = true;

    // Never skip steps when ControlNet or per-step PDD LoRA is active.
    if (models_.transformer_controlnet != nullptr
        || (models_.transformer_lora && models_.transformer_lora->has_pdd_output()))
        return;

    if (const char* tenv = std::getenv("QWEN_TEACACHE_TAYLOR"))
    {
        if (tenv[0] == '0')
            teacache_taylor_ = false;
    }
    if (const char* env = std::getenv("QWEN_TEACACHE_THRESH"))
    {
        const float v = std::strtof(env, nullptr);
        if (std::isfinite(v) && v > 0.0f && total_steps >= 4)
        {
            teacache_enabled_ = true;
            teacache_thresh_ = v;
        }
        return;
    }
    // Auto-enable conservatively ONLY for multi-step base schedules (>= 12 steps);
    // 4-step / 8-step distilled models stay bit-exact untouched unless explicitly opted in.
    // Calibrated on Qwen-Image-2.1 Block-0 rel_l1 (~0.11-0.14 at 12 steps, ~0.04-0.08 at 20-40 steps):
    // 0.16 yields ~33% DiT speedup at 12 steps (SSIM 0.963 / PSNR 31.0 dB with TaylorSeer) and ~40-50% at 20-40 steps.
    if (total_steps >= 12)
    {
        teacache_enabled_ = true;
        teacache_thresh_ = 0.16f;
    }
}

void QwenTransformer::reset_step_cache()
{
    teacache_step_idx_ = 0;
    teacache_prev_step_idx_ = -1;
    teacache_prev2_step_idx_ = -1;
    teacache_skipped_ = 0;
    teacache_consec_skipped_ = 0;
    teacache_accum_l1_ = 0.0f;
    teacache_has_prev_ = false;
    teacache_has_prev2_ = false;
    teacache_prev_b0_cpu_.release();
    teacache_prev_res_cpu_.release();
    teacache_prev2_res_cpu_.release();
#if NCNN_VULKAN
    teacache_prev_b0_vk_.release();
    teacache_prev_res_vk_.release();
    teacache_prev2_res_vk_.release();
    if (teacache_vkallocator_)
        teacache_vkallocator_->clear();
#endif
}

bool QwenTransformer::run(const ncnn::Mat& latents, float timestep, ncnn::Mat& noise)
{
    return !edit_ready_ && run_target(latents, timestep, noise);
}

bool QwenTransformer::run_edit(const ncnn::Mat& latents, float timestep, ncnn::Mat& noise)
{
    return edit_ready_ && run_target(latents, timestep, noise);
}

bool QwenTransformer::run_target(const ncnn::Mat& latents, float timestep, ncnn::Mat& noise)
{
    if (!prefix_ready_ || !is_matrix(latents, kLatentDim, image_tokens_))
        return false;
    if (models_.transformer_controlnet)
    {
        ncnn::Mat modulation;
        ncnn::Mat temb;
        if (!run_time_condition(timestep, modulation, temb))
            return false;
        return run_control_target(latents, modulation, temb, noise);
    }
    ncnn::Mat modulation;
    ncnn::Mat temb;
    std::array<ncnn::Mat, 4> target_modulation;
    ncnn::Mat target_temb;
    if (!run_time_condition(timestep, modulation, temb)
        || !make_modulation_rows(modulation, 0, image_tokens_, target_modulation, can_broadcast_modulation(models_))
        || !expand_temb_row(temb, 0, image_tokens_, target_temb))
        return false;

#if NCNN_VULKAN
    if (config_.use_vulkan_compute)
    {
        ncnn::VkMat hidden;
        if (!project_latents_vulkan(latents, hidden))
            return false;
        ncnn::VkMat final_hidden;
        if (!run_blocks_vulkan(hidden, target_modulation, target_cos_, target_sin_, target_mask_, false, final_hidden))
            return false;
        ncnn::Extractor output = models_.transformer_output->create_extractor();
        if (output.input("in0", final_hidden) != 0 || output.input("in1", target_temb) != 0)
            return false;
        return output.extract("out0", noise) == 0 && is_matrix(noise, kLatentDim, image_tokens_);
    }
#endif
    ncnn::Mat hidden;
    if (!project_latents(latents, hidden))
        return false;
    ncnn::Mat final_hidden;
    if (!run_blocks_cpu(hidden, target_modulation, target_cos_, target_sin_, target_mask_, false, final_hidden))
        return false;
    ncnn::Extractor output = models_.transformer_output->create_extractor();
    if (output.input("in0", final_hidden) != 0 || output.input("in1", target_temb) != 0)
        return false;
    return output.extract("out0", noise) == 0 && is_matrix(noise, kLatentDim, image_tokens_);
}

bool QwenTransformer::run_control_target(const ncnn::Mat& latents, const ncnn::Mat& timestep_modulation, const ncnn::Mat& temb, ncnn::Mat& noise)
{
    if (!control_ready_
        || !is_matrix(timestep_modulation, kModulationDim, 2)
        || !is_matrix(temb, kHiddenDim, 2))
        return false;
    std::array<ncnn::Mat, 4> target_modulation;
    ncnn::Mat target_temb;
    ncnn::Mat target_hidden;
    if (!make_modulation_rows(timestep_modulation, 0, image_tokens_, target_modulation)
        || !expand_temb_row(temb, 0, image_tokens_, target_temb)
        || !project_latents(latents, target_hidden, 0))
        return false;

    ncnn::Mat final_hidden;
#if NCNN_VULKAN
    if (config_.use_vulkan_compute)
    {
        const ncnn::Net& net = *models_.transformer_blocks;
        ncnn::VkMat hidden_vk;
        std::array<ncnn::VkMat, 4> modulation_vk;
        {
            ncnn::VkCompute upload_cmd(net.vulkan_device());
            upload_cmd.record_upload(target_hidden, hidden_vk, net.opt);
            for (int i = 0; i < 4; i++)
                upload_cmd.record_upload(target_modulation[i], modulation_vk[i], net.opt);
            if (hidden_vk.empty())
                return false;
            for (int i = 0; i < 4; i++)
                if (modulation_vk[i].empty())
                    return false;
            if (upload_cmd.submit_and_wait() != 0)
                return false;
        }
        ncnn::VkMat final_hidden_vk;
        if (!run_control_blocks_vulkan(hidden_vk, control_before_target_vk_, modulation_vk, target_cos_vk_, target_sin_vk_, target_mask_vk_, false, final_hidden_vk))
            return false;
        ncnn::VkCompute download_cmd(net.vulkan_device());
        download_cmd.record_download(final_hidden_vk, final_hidden, net.opt);
        if (final_hidden.empty() || download_cmd.submit_and_wait() != 0)
            return false;
        if (final_hidden.elempack != 1)
        {
            ncnn::Mat unpacked;
            ncnn::convert_packing(final_hidden, unpacked, 1, net.opt);
            if (unpacked.empty())
                return false;
            final_hidden = unpacked;
        }
        if (final_hidden.elembits() == 16)
        {
            ncnn::Mat fp32;
            ncnn::cast_bfloat16_to_float32(final_hidden, fp32, net.opt);
            if (fp32.empty())
                return false;
            final_hidden = fp32;
        }
        if (!valid_hidden(final_hidden, image_tokens_) || final_hidden.elembits() != 32)
            return false;
    }
    else
#endif
    {
        if (!run_control_blocks_cpu(target_hidden, control_before_target_, target_modulation, target_cos_, target_sin_, target_mask_, false, final_hidden))
            return false;
    }

    ncnn::Extractor output = models_.transformer_output->create_extractor();
    if (output.input("in0", final_hidden) != 0 || output.input("in1", target_temb) != 0)
        return false;
    return output.extract("out0", noise) == 0 && is_matrix(noise, kLatentDim, image_tokens_);
}

bool QwenTransformer::prepare_edit(const ncnn::Mat& condition_latents, const ncnn::Mat& text, const std::vector<unsigned char>& text_image_slots, const std::vector<TransformerImageShape>& image_shapes, float first_timestep, const ncnn::Mat& control_context)
{
    edit_ready_ = false;
    prefix_ready_ = false;
    control_ready_ = false;
    if (!models_.transformer_input || !is_matrix(condition_latents, kLatentDim, condition_latents.h) || !is_matrix(text, kHiddenDim, text_tokens_))
        return false;
    int condition_tokens = 0;
    std::vector<int> image_ids;
    std::vector<unsigned char> target_mask;
    if (!build_edit_layout(text_tokens_, text_image_slots, image_shapes, image_tokens_, image_ids, target_mask, condition_tokens) || condition_tokens != condition_latents.h)
        return false;
    const int sequence = (int)image_ids.size();
    const int prefix_tokens = sequence - image_tokens_;
    ncnn::Mat edit_cos;
    ncnn::Mat edit_sin;
    ncnn::Mat prefix_mask;
    if (prefix_tokens <= 0 || !make_edit_rope(image_ids, image_shapes, edit_cos, edit_sin) || !make_edit_attention_mask(image_ids, prefix_tokens, prefix_mask))
        return false;

    joint_rows_.clear();
    joint_rows_.reserve(sequence);
    int image_row = text_tokens_;
    for (int i = 0; i < text_tokens_; i++)
    {
        if (!text_image_slots[i])
            joint_rows_.push_back(i);
        else
            for (int j = 0; j < 4; j++)
                joint_rows_.push_back(image_row++);
    }
    while (image_row < text_tokens_ + condition_tokens + image_tokens_)
        joint_rows_.push_back(image_row++);
    if ((int)joint_rows_.size() != sequence)
        return false;

    ncnn::Mat combined_hidden;
    {
        ncnn::Extractor input = models_.transformer_input->create_extractor();
        if (input.input("in0", condition_latents) != 0 || input.input("in1", text) != 0 || input.extract("out0", combined_hidden) != 0 || !is_matrix(combined_hidden, kHiddenDim, text_tokens_ + condition_tokens))
            return false;
    }
    ncnn::Mat prefix_hidden(kHiddenDim, prefix_tokens);
    if (prefix_hidden.empty())
        return false;
    for (int row = 0; row < prefix_tokens; row++)
    {
        if (joint_rows_[row] < 0 || joint_rows_[row] >= combined_hidden.h)
            return false;
        std::memcpy(prefix_hidden.row(row), combined_hidden.row(joint_rows_[row]), (size_t)kHiddenDim * sizeof(float));
    }

    ncnn::Mat modulation;
    ncnn::Mat temb;
    ncnn::Mat prefix_cos;
    ncnn::Mat prefix_sin;
    if (!run_time_condition(first_timestep, modulation, temb)
        || !copy_rows(edit_cos, 0, prefix_tokens, kRopeDim, prefix_cos)
        || !copy_rows(edit_sin, 0, prefix_tokens, kRopeDim, prefix_sin)
        || !copy_rows(edit_cos, prefix_tokens, image_tokens_, kRopeDim, target_cos_)
        || !copy_rows(edit_sin, prefix_tokens, image_tokens_, kRopeDim, target_sin_)
        || !make_target_mask(prefix_tokens, image_tokens_, target_mask_, use_sage_target_mask_sentinel(models_, config_)))
        return false;

    combined_hidden.release();
    prefix_tokens_ = prefix_tokens;
    target_row_begin_ = prefix_tokens;
    joint_tokens_ = sequence;
    edit_cos.release();
    edit_sin.release();
    if (models_.transformer_controlnet)
    {
        if (!prepare_controlnet(control_context, prefix_hidden, modulation, prefix_cos, prefix_sin, prefix_mask))
            return false;
        edit_ready_ = true;
        return true;
    }
    if (!prepare_prefix(prefix_hidden, modulation, prefix_cos, prefix_sin, prefix_mask))
        return false;
    edit_ready_ = true;
    return true;
}
}
