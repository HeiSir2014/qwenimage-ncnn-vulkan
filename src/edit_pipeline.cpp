// qwen-image implemented with ncnn library

#include "edit_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <climits>
#include <filesystem>
#include <random>
#include <cstdio>
#include <vector>

#include "image_io.h"
#include "controlnet.h"
#include "scheduler.h"
#include "text_encoder.h"
#include "transformer.h"
#include "vae.h"
#include "vision.h"

namespace qwenimage {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int kHidden = 4096;
constexpr int kLatent = 64;
constexpr int kTextRope = 64;


double elapsed_ms(const Clock::time_point& start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}


bool valid_matrix(const ncnn::Mat& value, int width, int height)
{
    return !value.empty() && value.refcount && value.dims == 2 && value.w == width && value.h == height && value.elempack == 1 && value.elembits() == 32;
}

bool read_tensor(const std::string& path, int width, int height, ncnn::Mat& data)
{
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp)
        return false;
    if (fseek(fp, 0, SEEK_END) != 0)
    {
        fclose(fp);
        return false;
    }
    const long bytes = ftell(fp);
    if (bytes <= 0 || bytes % sizeof(float) || height <= 0 || fseek(fp, 0, SEEK_SET) != 0)
    {
        fclose(fp);
        return false;
    }
    if (width == 0)
        width = (int)(bytes / sizeof(float) / height);
    if ((size_t)bytes != (size_t)width * height * sizeof(float))
    {
        fclose(fp);
        return false;
    }
    data.create(width, height);
    const bool ok = !data.empty() && fread(data.data, 1, bytes, fp) == (size_t)bytes;
    return fclose(fp) == 0 && ok;
}

bool read_rope(const std::string& path, int width, int height, bool channels, ncnn::Mat& data)
{
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp)
        return false;
    if (width <= 0 || height <= 0 || fseek(fp, 0, SEEK_END) != 0 || ftell(fp) != (long)((size_t)width * height * 2 * sizeof(float)) || fseek(fp, 0, SEEK_SET) != 0)
    {
        fclose(fp);
        return false;
    }
    if (channels)
        data.create(width, height, 1);
    else
        data.create(width, height);
    bool ok = !data.empty();
    for (int i = 0; i < height && ok; i++)
    {
        ok = fread(data.row(i), sizeof(float), width, fp) == (size_t)width;
        ok = fseek(fp, (long)width * sizeof(float), SEEK_CUR) == 0 && ok;
    }
    ok = fgetc(fp) == EOF && ok;
    return fclose(fp) == 0 && ok;
}

bool drop_rows(const ncnn::Mat& source, int drop, ncnn::Mat& target)
{
    if (source.empty() || source.dims != 2 || drop < 0 || drop >= source.h)
        return false;
    ncnn::copy_cut_border(source, target, drop, 0, 0, 0);
    return !target.empty() && target.refcount;
}

bool make_multimodal_feature_rows(const VisionFeatures& vision, const ncnn::Mat& full_mask, int tokens, ncnn::Mat& image_embeds, std::vector<ncnn::Mat>& deepstack, std::vector<unsigned char>& slot_mask)
{
    if (!valid_matrix(full_mask, 1, tokens) || vision.tokens <= 0 || !valid_matrix(vision.image, kHidden, vision.tokens) || !valid_matrix(vision.deep0, kHidden, vision.tokens) || !valid_matrix(vision.deep1, kHidden, vision.tokens) || !valid_matrix(vision.deep2, kHidden, vision.tokens))
        return false;
    image_embeds.create(kHidden, tokens);
    if (image_embeds.empty())
        return false;
    image_embeds.fill(0.f);
    deepstack.resize(3);
    for (ncnn::Mat& value : deepstack)
    {
        value.create(kHidden, tokens);
        if (value.empty())
            return false;
        value.fill(0.f);
    }
    slot_mask.assign(tokens, 0);
    int row = 0;
    for (int i = 0; i < tokens; i++)
        if (full_mask[i] > 0.5f)
        {
            if (row >= vision.tokens)
                return false;
            slot_mask[i] = 1;
            std::memcpy(image_embeds.row(i), vision.image.row(row), (size_t)kHidden * sizeof(float));
            for (int level = 0; level < 3; level++)
            {
                const ncnn::Mat& source = level == 0 ? vision.deep0 : level == 1 ? vision.deep1 : vision.deep2;
                std::memcpy(deepstack[level].row(i), source.row(row), (size_t)kHidden * sizeof(float));
            }
            row++;
        }
    return row == vision.tokens;
}

void pack_edit_condition_meta(
    int prefix_tokens,
    int negative_prefix_tokens,
    int text_tokens,
    int negative_text_tokens,
    const std::vector<unsigned char>& text_slots,
    const std::vector<unsigned char>& negative_text_slots,
    const std::vector<TransformerImageShape>& image_shapes,
    std::vector<uint8_t>& meta)
{
    meta.clear();
    auto push_i32 = [&](int32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        meta.insert(meta.end(), p, p + sizeof(int32_t));
    };
    push_i32(prefix_tokens);
    push_i32(negative_prefix_tokens);
    push_i32(text_tokens);
    push_i32(negative_text_tokens);
    push_i32(static_cast<int32_t>(text_slots.size()));
    push_i32(static_cast<int32_t>(negative_text_slots.size()));
    push_i32(static_cast<int32_t>(image_shapes.size()));
    meta.insert(meta.end(), text_slots.begin(), text_slots.end());
    meta.insert(meta.end(), negative_text_slots.begin(), negative_text_slots.end());
    for (const auto& s : image_shapes)
    {
        push_i32(s.height);
        push_i32(s.width);
    }
}

// Domain-separate Edit initial noise from T2I and prior Edit passes.
// In Rectified Flow, starting an Edit pass at the same resolution with the exact same
// Gaussian noise x_1 that originally generated the reference image x_0 locks the velocity
// field onto the original (x_1 -> x_0) trajectory, deep-frying x_0 and ignoring the edit
// prompt. Mixing a fixed Edit domain constant with a coarse spatial-channel sign fingerprint
// of condition_latents keeps Edit 100% deterministic for a given (reference, seed, batch_idx)
// while guaranteeing independent initial noise across both T2I->Edit and chained Edit->Edit.
uint32_t derive_edit_noise_seed(uint64_t seed, int batch_index, const ncnn::Mat& condition_latents)
{
    uint64_t h = (seed + static_cast<uint64_t>(batch_index)) ^ 0x9E3779B97F4A7C15ULL;
    if (!condition_latents.empty() && condition_latents.dims == 2
        && condition_latents.w > 0 && condition_latents.h > 0
        && condition_latents.elempack == 1 && condition_latents.elembits() == 32)
    {
        const int rows = condition_latents.h;
        const int cols = condition_latents.w;
        const int buckets = std::min(16, rows);
        const int ch_groups = std::min(16, cols);
        uint64_t fp = 0xCBF29CE484222325ULL;
        for (int bi = 0; bi < buckets; bi++)
        {
            const int r0 = static_cast<int>((static_cast<int64_t>(bi) * rows) / buckets);
            const int r1 = std::max(r0 + 1, static_cast<int>((static_cast<int64_t>(bi + 1) * rows) / buckets));
            uint32_t bits = 0;
            for (int cg = 0; cg < ch_groups; cg++)
            {
                const int c0 = static_cast<int>((static_cast<int64_t>(cg) * cols) / ch_groups);
                const int c1 = std::max(c0 + 1, static_cast<int>((static_cast<int64_t>(cg + 1) * cols) / ch_groups));
                double acc = 0.0;
                for (int r = r0; r < r1; r++)
                {
                    const float* row = condition_latents.row(r);
                    for (int c = c0; c < c1; c++)
                        acc += static_cast<double>(row[c]);
                }
                if (acc >= 0.0)
                    bits |= (1u << cg);
            }
            fp ^= static_cast<uint64_t>(bits);
            fp *= 0x100000001B3ULL;
        }
        fp ^= static_cast<uint64_t>(rows) * 0xBF58476D1CE4E5B9ULL;
        h ^= fp;
    }
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    h = h ^ (h >> 31);
    return static_cast<uint32_t>(h ^ (h >> 32));
}
}

bool QwenImageEditPipeline::load(const std::string& model_dir, RuntimeConfig config, std::string* error)
{
    if (models_ptr_.use_count() == 1)
        models().unload_all();
    models().on_before_unload_transformer = [this]() { cached_prefill_.reset(); };
    clear_condition_cache();
    loaded_ = false;
    model_dir_ = model_dir;
    turbo_ = is_turbo_model_dir(model_dir);
    config_ = normalize_runtime_config(config);
    paths_ = make_model_paths(model_dir);
    if (!validate_edit_model_paths(paths_, error))
        return false;
    disk_cache_.configure(model_dir_);
    auto model_fp = [](const ModelFiles& mf) -> std::string {
        auto one = [](const std::string& p) -> std::string {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(p, ec);
            const std::string name = std::filesystem::path(p).filename().string();
            return name + "#" + std::to_string(ec ? 0ULL : static_cast<unsigned long long>(sz));
        };
        return one(mf.param) + "|" + one(mf.bin);
    };
    vision_fp_ = model_fp(paths_.vision_encoder);
    vae_fp_ = model_fp(paths_.vae_encoder);
    text_fp_ = model_fp(paths_.text_encoder_edit);
    if (disk_cache_.enabled())
    {
        log_message(LogLevel::Info, "cache", "disk LRU cache enabled dir=%s", disk_cache_.dir().c_str());
    }
    loaded_ = true;
    return true;
}

bool QwenImageEditPipeline::prepare_cached_condition(const std::string& key)
{
    if (key.empty())
        return false;
    if (condition_cache_.find(key) != condition_cache_.end())
        return true;
    if (!disk_cache_.enabled())
        return false;

    const std::string disk_key = make_l2_disk_key(key);
    std::vector<uint8_t> meta;
    std::vector<ncnn::Mat> mats;
    if (!disk_cache_.load_entry(DiskCacheKind::EditCondition, disk_key, meta, mats))
        return false;

    auto reject_corrupt = [&]() -> bool {
        disk_cache_.remove_entry(DiskCacheKind::EditCondition, disk_key);
        return false;
    };

    if (mats.size() != 3 || mats[0].empty() || mats[2].empty() || meta.size() < sizeof(int32_t) * 7)
        return reject_corrupt();

    size_t off = 0;
    auto read_i32 = [&](int32_t& v) -> bool {
        if (off + sizeof(int32_t) > meta.size()) return false;
        std::memcpy(&v, meta.data() + off, sizeof(int32_t));
        off += sizeof(int32_t);
        return true;
    };
    int32_t p_tok = 0, np_tok = 0, t_tok = 0, nt_tok = 0, ts_len = 0, nts_len = 0, shp_len = 0;
    bool ok = read_i32(p_tok) && read_i32(np_tok) && read_i32(t_tok) && read_i32(nt_tok)
        && read_i32(ts_len) && read_i32(nts_len) && read_i32(shp_len);
    if (!ok || p_tok <= 0 || t_tok <= 0 || np_tok < 0 || nt_tok < 0
        || ts_len < 0 || nts_len < 0 || shp_len <= 0 || shp_len > 10)
    {
        return reject_corrupt();
    }
    const size_t need = off + static_cast<size_t>(ts_len) + static_cast<size_t>(nts_len)
        + static_cast<size_t>(shp_len) * sizeof(int32_t) * 2;
    if (need != meta.size())
        return reject_corrupt();

    CachedEditCondition loaded;
    loaded.prefix_tokens = p_tok;
    loaded.negative_prefix_tokens = np_tok;
    loaded.text_tokens = t_tok;
    loaded.negative_text_tokens = nt_tok;
    loaded.text = std::move(mats[0]);
    loaded.negative_text = std::move(mats[1]);
    loaded.condition_latents = std::move(mats[2]);
    loaded.text_slots.assign(meta.begin() + off, meta.begin() + off + ts_len);
    off += static_cast<size_t>(ts_len);
    loaded.negative_text_slots.assign(meta.begin() + off, meta.begin() + off + nts_len);
    off += static_cast<size_t>(nts_len);
    loaded.image_shapes.resize(static_cast<size_t>(shp_len));
    for (int32_t si = 0; si < shp_len; si++)
    {
        int32_t sh = 0, sw = 0;
        read_i32(sh);
        read_i32(sw);
        if (sh <= 0 || sw <= 0)
            return reject_corrupt();
        loaded.image_shapes[si] = {sh, sw};
    }

    constexpr size_t kMaxEditConditionCache = 8;
    auto existing_pos = std::find(condition_cache_order_.begin(), condition_cache_order_.end(), key);
    if (existing_pos != condition_cache_order_.end())
        condition_cache_order_.erase(existing_pos);
    while (condition_cache_.size() >= kMaxEditConditionCache && !condition_cache_order_.empty())
    {
        condition_cache_.erase(condition_cache_order_.front());
        condition_cache_order_.pop_front();
    }
    condition_cache_[key] = std::move(loaded);
    condition_cache_order_.push_back(key);
    last_l2_disk_hit_key_ = key;
    return true;
}

bool QwenImageEditPipeline::inject_condition(const std::string& key, const uint8_t* blob, size_t blob_size)
{
    if (key.empty() || !blob || blob_size == 0)
        return false;

    std::vector<uint8_t> meta;
    std::vector<ncnn::Mat> mats;
    if (!deserialize_cache_blob(blob, blob_size, DiskCacheKind::EditCondition, meta, mats))
        return false;
    if (mats.size() != 3 || mats[0].empty() || mats[2].empty() || meta.size() < sizeof(int32_t) * 7)
        return false;

    size_t off = 0;
    auto read_i32 = [&](int32_t& v) -> bool {
        if (off + sizeof(int32_t) > meta.size()) return false;
        std::memcpy(&v, meta.data() + off, sizeof(int32_t));
        off += sizeof(int32_t);
        return true;
    };
    int32_t p_tok = 0, np_tok = 0, t_tok = 0, nt_tok = 0, ts_len = 0, nts_len = 0, shp_len = 0;
    bool ok = read_i32(p_tok) && read_i32(np_tok) && read_i32(t_tok) && read_i32(nt_tok)
        && read_i32(ts_len) && read_i32(nts_len) && read_i32(shp_len);
    if (!ok || p_tok <= 0 || t_tok <= 0 || np_tok < 0 || nt_tok < 0
        || ts_len < 0 || nts_len < 0 || shp_len <= 0 || shp_len > 10)
    {
        return false;
    }
    const size_t need = off + static_cast<size_t>(ts_len) + static_cast<size_t>(nts_len)
        + static_cast<size_t>(shp_len) * sizeof(int32_t) * 2;
    if (need != meta.size())
        return false;

    CachedEditCondition loaded;
    loaded.prefix_tokens = p_tok;
    loaded.negative_prefix_tokens = np_tok;
    loaded.text_tokens = t_tok;
    loaded.negative_text_tokens = nt_tok;
    loaded.text = std::move(mats[0]);
    loaded.negative_text = std::move(mats[1]);
    loaded.condition_latents = std::move(mats[2]);
    loaded.text_slots.assign(meta.begin() + off, meta.begin() + off + ts_len);
    off += static_cast<size_t>(ts_len);
    loaded.negative_text_slots.assign(meta.begin() + off, meta.begin() + off + nts_len);
    off += static_cast<size_t>(nts_len);
    loaded.image_shapes.resize(static_cast<size_t>(shp_len));
    for (int32_t si = 0; si < shp_len; si++)
    {
        int32_t sh = 0, sw = 0;
        read_i32(sh);
        read_i32(sw);
        if (sh <= 0 || sw <= 0)
            return false;
        loaded.image_shapes[si] = {sh, sw};
    }

    constexpr size_t kMaxEditConditionCache = 8;
    auto existing_pos = std::find(condition_cache_order_.begin(), condition_cache_order_.end(), key);
    if (existing_pos != condition_cache_order_.end())
        condition_cache_order_.erase(existing_pos);
    while (condition_cache_.size() >= kMaxEditConditionCache && !condition_cache_order_.empty())
    {
        condition_cache_.erase(condition_cache_order_.front());
        condition_cache_order_.pop_front();
    }
    condition_cache_[key] = std::move(loaded);
    condition_cache_order_.push_back(key);
    if (last_l2_disk_hit_key_ == key)
        last_l2_disk_hit_key_.clear();
    return true;
}

bool QwenImageEditPipeline::generate(const EditRequest& request, EditTimings* timings)
{
    if (!loaded_ || request.drop_system_tokens < 0)
        return false;
    if (request.encode_only)
    {
        if (!request.output_condition_blob)
            return false;
    }
    else if ((request.output.empty() && !request.output_encoded) || request.steps <= 0
        || request.batch <= 0 || request.width <= 0 || request.height <= 0
        || request.width % 32 || request.height % 32)
    {
        return false;
    }
    const int steps = turbo_ ? QwenScheduler::turbo_steps : request.steps;
    if (!request.encode_only && turbo_ && request.steps_explicit && request.steps != steps)
    {
        fprintf(stderr, "Turbo requires exactly %d steps\n", steps);
        return false;
    }

    if (!config_.keep_resident)
        models().unload_all();
    if (config_.gpu_memory_budget == UINT64_MAX || !models().has_loaded_models())
    {
        if (!initialize_memory_budget(config_))
            return false;
    }
    const uint64_t target_token_count = (uint64_t)(request.width / 16) * (request.height / 16);
    if (target_token_count > INT_MAX)
        return false;

    if (request.batch > 1 && !request.output.empty())
    {
        const std::string first = make_batch_output_path(request.output, 0, request.batch);
        const std::string second = make_batch_output_path(request.output, 1, request.batch);
        const std::string third = make_batch_output_path(request.output, 2, request.batch);
        fprintf(stderr, "batch generation enabled. output-path will be %s %s %s ...\n",
                first.c_str(), second.c_str(), third.c_str());
    }

    // Qwen-Image-2.1 accepts one flat set of up to ten condition images.  Keep
    // the old singular request fields as a compatibility fallback.
    const bool native_inputs = request.native_inputs;
    const bool has_negative_prompt = request.has_negative_prompt || !request.negative_prompt.empty();
    const bool do_true_cfg = request.guidance_scale > 1.f && has_negative_prompt;

    const Clock::time_point pipeline_begin = Clock::now();
    const auto is_cancelled = [&]() -> bool {
        return request.cancel_flag && request.cancel_flag->load(std::memory_order_acquire);
    };
    if (is_cancelled())
    {
        log_message(LogLevel::Info, "edit", "cancelled before conditioning");
        return false;
    }
    int prefix_tokens = 0;
    int negative_prefix_tokens = 0;
    int text_tokens = 0;
    int negative_text_tokens = 0;
    ncnn::Mat text;
    std::vector<unsigned char> text_slots;
    ncnn::Mat negative_text;
    std::vector<unsigned char> negative_text_slots;
    ncnn::Mat condition_latents;
    std::vector<TransformerImageShape> image_shapes;
    ncnn::Mat control_context;

    const bool can_use_cond_cache = request.use_cached_condition
        && !request.cache_key.empty() && request.controlnet_path.empty();
    auto cached_cond_it = can_use_cond_cache
        ? condition_cache_.find(request.cache_key)
        : condition_cache_.end();
    bool condition_cache_hit = cached_cond_it != condition_cache_.end();
    const char* cond_cache_label = "miss";
    if (condition_cache_hit)
    {
        if (last_l2_disk_hit_key_ == request.cache_key)
        {
            cond_cache_label = "disk_hit";
            last_l2_disk_hit_key_.clear();
        }
        else
        {
            cond_cache_label = "mem_hit";
        }
    }
    else if (can_use_cond_cache && prepare_cached_condition(request.cache_key))
    {
        cached_cond_it = condition_cache_.find(request.cache_key);
        condition_cache_hit = cached_cond_it != condition_cache_.end();
        if (condition_cache_hit)
        {
            cond_cache_label = "disk_hit";
            last_l2_disk_hit_key_.clear();
        }
    }
    bool vision_disk_hit = false;
    int vae_disk_hits = 0;
    int vae_total_refs = 0;

    if (condition_cache_hit)
    {
        const CachedEditCondition& cached = cached_cond_it->second;
        prefix_tokens = cached.prefix_tokens;
        negative_prefix_tokens = cached.negative_prefix_tokens;
        text_tokens = cached.text_tokens;
        negative_text_tokens = cached.negative_text_tokens;
        text = cached.text;
        text_slots = cached.text_slots;
        negative_text = cached.negative_text;
        negative_text_slots = cached.negative_text_slots;
        condition_latents = cached.condition_latents;
        image_shapes = cached.image_shapes;
        if (timings)
        {
            timings->vision_ms = 0.0;
            timings->text_encoder_ms = 0.0;
            timings->vae_encoder_ms = 0.0;
        }
        if (!request.encode_only)
        {
            models().unload_transformer_if_config_changed(
                paths_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale);
            const bool transformer_already_in_vram = models().has_resident_transformer_in_vram(
                paths_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale);
            uint64_t transformer_weights = 0;
            if (!get_transformer_weight_size(paths_, transformer_weights, request.controlnet_path, request.lora_path)
                || !configure_auto_low_vram(config_, request.width, request.height, prefix_tokens, negative_prefix_tokens, transformer_weights, true, request.controlnet_path.empty() ? 32 : 48, transformer_already_in_vram))
                return false;
        }
    }
    else
    {
    if (do_true_cfg && !native_inputs)
    {
        fprintf(stderr, "negative prompt requires native image input preparation\n");
        return false;
    }
    if (request.guidance_scale > 1.f && !has_negative_prompt)
        fprintf(stderr, "true_cfg_scale requires a negative prompt; CFG disabled\n");
    if (has_negative_prompt && !do_true_cfg)
        fprintf(stderr, "negative prompt ignored because true_cfg_scale <= 1\n");
    if (do_true_cfg)
        fprintf(stderr, "true_cfg_scale = %g\n", request.guidance_scale);

    std::vector<std::string> vae_files = request.vae_rgba_files;
    if (vae_files.empty() && !request.vae_rgba.empty())
        vae_files.push_back(request.vae_rgba);
    std::vector<int> condition_widths = request.condition_widths;
    std::vector<int> condition_heights = request.condition_heights;
    if (condition_widths.empty() && request.condition_width > 0)
        condition_widths.push_back(request.condition_width);
    if (condition_heights.empty() && request.condition_height > 0)
        condition_heights.push_back(request.condition_height);
    const size_t image_count = native_inputs
        ? request.prepared_images.size() : vae_files.size();
    if (image_count == 0 || image_count > 10
        || condition_widths.size() != image_count
        || condition_heights.size() != image_count)
        return false;
    if (native_inputs
        && (request.input_ids_values.empty()
            || request.text_cos_values.empty()
            || request.text_sin_values.empty()
            || request.text_attention_values.empty()
            || request.image_mask_values.empty()
            || request.vision_patch_values.empty()
            || request.vision_pos_values.empty()
            || request.vision_cos_values.empty()
            || request.vision_sin_values.empty()))
        return false;
    for (size_t i = 0; i < image_count; i++)
        if (condition_widths[i] <= 0 || condition_heights[i] <= 0
            || condition_widths[i] % 16 || condition_heights[i] % 16)
            return false;

    ncnn::Mat ids;
    ncnn::Mat negative_ids;
    ncnn::Mat text_cos, text_sin, text_attention, full_image_mask;
    ncnn::Mat negative_text_cos, negative_text_sin;
    ncnn::Mat negative_text_attention, negative_image_mask;
    ncnn::Mat patch, position, vision_cos, vision_sin;
    std::vector<ncnn::Mat> rgba_images(image_count);
    if (native_inputs)
    {
        ids = request.input_ids_values;
        text_cos = request.text_cos_values;
        text_sin = request.text_sin_values;
        text_attention = request.text_attention_values;
        full_image_mask = request.image_mask_values;
        patch = request.vision_patch_values;
        position = request.vision_pos_values;
        vision_cos = request.vision_cos_values;
        vision_sin = request.vision_sin_values;
        if (do_true_cfg)
        {
            negative_ids = request.negative_input_ids_values;
            negative_text_cos = request.negative_text_cos_values;
            negative_text_sin = request.negative_text_sin_values;
            negative_text_attention = request.negative_text_attention_values;
            negative_image_mask = request.negative_image_mask_values;
        }
        for (size_t i = 0; i < image_count; i++)
        {
            rgba_images[i] = request.prepared_images[i].rgba;
            if (rgba_images[i].w != condition_widths[i] || rgba_images[i].h != condition_heights[i])
                return false;
        }
    }
    else
    {
        if (!read_tensor(request.input_ids, 0, 1, ids)
            || !read_rope(request.text_cos, kTextRope, ids.w, true, text_cos)
            || !read_rope(request.text_sin, kTextRope, ids.w, true, text_sin)
            || !read_tensor(request.text_attention, ids.w, ids.w, text_attention)
            || !read_tensor(request.image_mask, 1, ids.w, full_image_mask)
            || !read_tensor(request.vision_patch, 1536, request.vision_patch_tokens, patch)
            || !read_tensor(request.vision_pos, 1152, request.vision_patch_tokens, position)
            || !read_rope(request.vision_cos, 36, request.vision_patch_tokens, false, vision_cos)
            || !read_rope(request.vision_sin, 36, request.vision_patch_tokens, false, vision_sin))
            return false;
        for (size_t i = 0; i < image_count; i++)
        {
            ncnn::Mat rgba;
            if (!read_tensor(vae_files[i], condition_widths[i], condition_heights[i] * 4, rgba))
                return false;
            rgba_images[i] = rgba.reshape(condition_widths[i], condition_heights[i], 4);
            if (rgba_images[i].empty())
                return false;
        }
    }

    const int full_tokens = ids.w;
    const int negative_full_tokens = negative_ids.w;
    if (full_tokens <= request.drop_system_tokens || !valid_matrix(ids, full_tokens, 1)
        || text_cos.dims != 3 || text_cos.w != kTextRope || text_cos.h != full_tokens || text_cos.c != 1
        || text_sin.dims != 3 || text_sin.w != kTextRope || text_sin.h != full_tokens || text_sin.c != 1
        || !valid_matrix(text_attention, full_tokens, full_tokens) || !valid_matrix(full_image_mask, 1, full_tokens)
        || request.vision_patch_tokens <= 0 || !valid_matrix(patch, 1536, request.vision_patch_tokens)
        || !valid_matrix(position, 1152, request.vision_patch_tokens) || !valid_matrix(vision_cos, 36, request.vision_patch_tokens) || !valid_matrix(vision_sin, 36, request.vision_patch_tokens))
        return false;
    if (do_true_cfg && (negative_full_tokens <= request.drop_system_tokens || !valid_matrix(negative_ids, negative_full_tokens, 1)
        || negative_text_cos.dims != 3 || negative_text_cos.w != kTextRope || negative_text_cos.h != negative_full_tokens || negative_text_cos.c != 1
        || negative_text_sin.dims != 3 || negative_text_sin.w != kTextRope || negative_text_sin.h != negative_full_tokens || negative_text_sin.c != 1
        || !valid_matrix(negative_text_attention, negative_full_tokens, negative_full_tokens) || !valid_matrix(negative_image_mask, 1, negative_full_tokens)))
        return false;

    uint64_t condition_token_count = 0;
    for (size_t i = 0; i < image_count; i++)
        condition_token_count += (uint64_t)(condition_widths[i] / 16) * (condition_heights[i] / 16);
    if (condition_token_count > (uint64_t)INT_MAX - std::max(full_tokens, negative_full_tokens))
        return false;
    const int condition_tokens = (int)condition_token_count;
    prefix_tokens = condition_tokens;
    for (int i = request.drop_system_tokens; i < full_tokens; i++)
        if (full_image_mask[i] == 0.f)
            prefix_tokens++;
    negative_prefix_tokens = 0;
    if (do_true_cfg)
    {
        negative_prefix_tokens = condition_tokens;
        for (int i = request.drop_system_tokens; i < negative_full_tokens; i++)
            if (negative_image_mask[i] == 0.f)
                negative_prefix_tokens++;
    }
    uint64_t transformer_weights = 0;
    if (!request.encode_only)
    {
        models().unload_transformer_if_config_changed(
            paths_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale);
        const bool transformer_already_in_vram = models().has_resident_transformer_in_vram(
            paths_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale);
        if (!get_transformer_weight_size(paths_, transformer_weights, request.controlnet_path, request.lora_path)
            || !configure_auto_low_vram(config_, request.width, request.height, prefix_tokens, negative_prefix_tokens, transformer_weights, true, request.controlnet_path.empty() ? 32 : 48, transformer_already_in_vram))
            return false;
    }

    VisionFeatures vision_features;
    const Clock::time_point vision_begin = Clock::now();
    bool vision_ok = false;

    // L1-A: Prompt-independent Vision Features Disk LRU Cache (keyed by image patch tensors)
    std::string vis_cache_key;
    if (disk_cache_.enabled())
    {
        ContentHasher vh;
        vh.update_str(vision_fp_);
        vh.update_pod(request.vision_patch_tokens);
        vh.update_mat(patch);
        vh.update_mat(position);
        vh.update_mat(vision_cos);
        vh.update_mat(vision_sin);
        vis_cache_key = vh.hex();

        std::vector<uint8_t> meta;
        std::vector<ncnn::Mat> mats;
        if (disk_cache_.load_entry(DiskCacheKind::VisionFeatures, vis_cache_key, meta, mats)
            && meta.size() == sizeof(int32_t) && mats.size() == 4)
        {
            int32_t tok = 0;
            std::memcpy(&tok, meta.data(), sizeof(int32_t));
            vision_features.tokens = tok;
            vision_features.image = mats[0];
            vision_features.deep0 = mats[1];
            vision_features.deep1 = mats[2];
            vision_features.deep2 = mats[3];
            vision_ok = !vision_features.image.empty();
            vision_disk_hit = vision_ok;
        }
    }

    if (!vision_ok)
    {
        // Condition cache missed so any previous prefix KV cache is obsolete; release it
        // before loading vision_encoder to avoid VRAM pressure when transformer is resident.
        clear_prefill_cache();
        if (!models().load_vision_encoder(paths_, config_))
        {
            fprintf(stderr, "edit vision encoder graph load failed\n");
            return false;
        }
        {
            QwenVisionEncoder vision(*models().vision_encoder, config_);
            vision_ok = vision.encode(patch, position, vision_cos, vision_sin, request.vision_patch_tokens, vision_features);
        }
        if (!config_.keep_resident)
            models().unload_vision_encoder();
        if (!vision_ok)
        {
            fprintf(stderr, "edit vision encoder failed\n");
            return false;
        }
        if (disk_cache_.enabled() && !vis_cache_key.empty())
        {
            std::vector<uint8_t> meta(sizeof(int32_t));
            const int32_t tok = vision_features.tokens;
            std::memcpy(meta.data(), &tok, sizeof(int32_t));
            disk_cache_.save_entry(
                DiskCacheKind::VisionFeatures,
                vis_cache_key,
                meta,
                {vision_features.image, vision_features.deep0, vision_features.deep1, vision_features.deep2});
        }
    }
    if (timings) timings->vision_ms = elapsed_ms(vision_begin);

    ncnn::Mat image_embeds;
    std::vector<ncnn::Mat> deepstack;
    std::vector<unsigned char> full_slots;
    if (!make_multimodal_feature_rows(vision_features, full_image_mask, full_tokens, image_embeds, deepstack, full_slots))
        return false;

    ncnn::Mat negative_image_embeds;
    std::vector<ncnn::Mat> negative_deepstack;
    std::vector<unsigned char> negative_full_slots;
    if (do_true_cfg
        && !make_multimodal_feature_rows(vision_features, negative_image_mask, negative_full_tokens, negative_image_embeds, negative_deepstack, negative_full_slots))
        return false;

    // Release any previous edit prefix KV cache before loading the edit text encoder
    // so GPUs never hold text_encoder + transformer + old KV cache simultaneously.
    clear_prefill_cache();
    uint64_t text_weights = 0;
    {
        std::error_code ec_param;
        std::error_code ec_bin;
        const bool has_edit_te = !paths_.text_encoder_edit.param.empty()
            && !paths_.text_encoder_edit.bin.empty()
            && std::filesystem::exists(paths_.text_encoder_edit.param, ec_param)
            && !ec_param
            && std::filesystem::exists(paths_.text_encoder_edit.bin, ec_bin)
            && !ec_bin;
        const std::string& te_bin = has_edit_te ? paths_.text_encoder_edit.bin : paths_.text_encoder.bin;
        std::error_code ec_size;
        const uint64_t sz = std::filesystem::file_size(te_bin, ec_size);
        if (!ec_size)
            text_weights = sz;
    }
    // Evict resident transformer/vision/vae whenever transformer + edit text_encoder + runtime
    // headroom would exceed VRAM (e.g. 16GB GPU with Q8_SQ: ~6.9GB transformer + ~8.2GB text_encoder),
    // as well as on <=12GB cards (<14 GiB budget) or ControlNet edits.
    // In encode_only mode (dedicated encoder node), keep vision/text/vae resident and never unload.
    constexpr uint64_t kEditTextVramHeadroom = 2560ULL * 1024 * 1024;
    const bool text_transformer_exceeds_vram = transformer_weights > 0 && text_weights > 0
        && (transformer_weights + text_weights + kEditTextVramHeadroom > config_.gpu_memory_budget);
    const bool evict_before_edit_text = !request.encode_only
        && (!request.controlnet_path.empty()
            || config_.gpu_memory_budget < (14ULL * 1024 * 1024 * 1024)
            || text_transformer_exceeds_vram);
    if (evict_before_edit_text)
    {
        cached_prefill_.reset();
        models().unload_transformer();
        models().unload_vision_encoder();
        models().unload_vae_decoder();
    }
#if NCNN_VULKAN
    else if (config_.use_vulkan_compute && ncnn::get_gpu_count() > 0 && cached_prefill_)
    {
        int dev = config_.vulkan_device_index;
        if (dev < 0 || dev >= ncnn::get_gpu_count())
            dev = ncnn::get_default_gpu_index();
        const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(dev);
        uint64_t live_free = 0;
        const uint64_t need_bytes = text_weights + (1024ULL * 1024 * 1024);
        if (vkdev && get_gpu_live_free_memory(vkdev, live_free) && live_free < need_bytes)
        {
            log_message(LogLevel::Info, "edit",
                        "releasing GPU prefill_cache before text_encoder load (live_free=%lluMB < need=%lluMB)",
                        static_cast<unsigned long long>(live_free / (1024ULL * 1024)),
                        static_cast<unsigned long long>(need_bytes / (1024ULL * 1024)));
            cached_prefill_.reset();
        }
    }
#endif
    if (!models().load_text_encoder(paths_, config_, true))
    {
        fprintf(stderr, "edit text encoder graph load failed\n");
        return false;
    }
    ncnn::Mat full_text;
    ncnn::Mat negative_full_text;
    const Clock::time_point text_begin = Clock::now();
    bool text_ok = false;
    {
        QwenTextEncoder text_encoder(models(), config_);
        text_ok = text_encoder.encode_edit(ids, text_cos, text_sin, text_attention, image_embeds, full_image_mask, deepstack, full_text);
        if (text_ok && do_true_cfg)
            text_ok = text_encoder.encode_edit(negative_ids, negative_text_cos, negative_text_sin, negative_text_attention, negative_image_embeds, negative_image_mask, negative_deepstack, negative_full_text);
    }
    // Keep text_encoder resident when it lives in host RAM or fits alongside transformer + KV cache
    // (e.g. Q4_SQ ~4.6GB TE + Q4_SQ ~4.1GB DiT + 1-ref KV on 16GB GPU).
    const bool te_in_host = models().text_encoder && models().text_encoder->opt.use_weights_in_host_memory;
    const uint64_t prefix_kv_est = static_cast<uint64_t>(prefix_tokens + (do_true_cfg ? negative_prefix_tokens : 0))
        * 4096ULL * 2ULL * 2ULL * 32ULL;
    const bool te_fits_with_kv = te_in_host
        || (transformer_weights > 0 && text_weights > 0
            && (transformer_weights + text_weights + prefix_kv_est + kEditTextVramHeadroom <= config_.gpu_memory_budget));
    if (!config_.keep_resident || (!request.encode_only && (evict_before_edit_text || !te_fits_with_kv)))
        models().unload_text_encoder();
    if (!text_ok)
    {
        fprintf(stderr, "edit text encoder failed\n");
        return false;
    }
    if (timings) timings->text_encoder_ms = elapsed_ms(text_begin);

    const int drop = request.drop_system_tokens;
    text_tokens = full_tokens - drop;
    if (!drop_rows(full_text, drop, text))
        return false;
    text_slots.resize(text_tokens);
    for (int i = 0; i < text_tokens; i++)
        text_slots[i] = full_slots[drop + i];

    negative_text_tokens = do_true_cfg
        ? negative_full_tokens - drop : text_tokens;
    if (do_true_cfg)
    {
        if (!drop_rows(negative_full_text, drop, negative_text))
            return false;
        negative_text_slots.resize(negative_text_tokens);
        for (int i = 0; i < negative_text_tokens; i++)
            negative_text_slots[i] = negative_full_slots[drop + i];
    }

    condition_latents.create(kLatent, condition_tokens);
    if (condition_latents.empty())
        return false;

    // L1-B: Per-image VAE Condition Latent Disk LRU Cache (keyed by individual image hash + dims)
    vae_total_refs = static_cast<int>(rgba_images.size());
    std::vector<ncnn::Mat> per_image_latents(rgba_images.size());
    std::vector<std::string> vae_cache_keys(rgba_images.size());
    bool need_vae_encoder = !request.controlnet_path.empty();

    const Clock::time_point vae_encode_begin = Clock::now();
    for (size_t i = 0; i < rgba_images.size(); i++)
    {
        const int image_h = condition_heights[i] / 16;
        const int image_w = condition_widths[i] / 16;
        bool hit = false;
        if (disk_cache_.enabled())
        {
            ContentHasher lh;
            lh.update_str(vae_fp_);
            lh.update_pod(condition_widths[i]);
            lh.update_pod(condition_heights[i]);
            lh.update_mat(rgba_images[i]);
            vae_cache_keys[i] = lh.hex();

            std::vector<uint8_t> meta;
            std::vector<ncnn::Mat> mats;
            if (disk_cache_.load_entry(DiskCacheKind::VaeLatent, vae_cache_keys[i], meta, mats)
                && mats.size() == 1 && valid_matrix(mats[0], kLatent, image_h * image_w))
            {
                per_image_latents[i] = std::move(mats[0]);
                hit = true;
                vae_disk_hits++;
            }
        }
        if (!hit)
            need_vae_encoder = true;
    }

    bool vae_encode_ok = true;
    if (need_vae_encoder)
    {
        if (!models().load_vae_encoder(paths_, config_))
        {
            fprintf(stderr, "edit VAE encoder graph load failed\n");
            return false;
        }
        {
            QwenVaeEncoder encoder(*models().vae_encoder, config_);
            for (size_t i = 0; i < rgba_images.size(); i++)
            {
                if (!per_image_latents[i].empty())
                    continue;
                ncnn::Mat image_latents;
                if (!encoder.encode(rgba_images[i], image_latents))
                {
                    fprintf(stderr, "edit VAE encoder failed for reference image %zu\n", i);
                    vae_encode_ok = false;
                    break;
                }
                const int image_h = condition_heights[i] / 16;
                const int image_w = condition_widths[i] / 16;
                if (!valid_matrix(image_latents, kLatent, image_h * image_w))
                {
                    vae_encode_ok = false;
                    break;
                }
                if (disk_cache_.enabled() && !vae_cache_keys[i].empty())
                {
                    disk_cache_.save_entry(DiskCacheKind::VaeLatent, vae_cache_keys[i], {}, {image_latents});
                }
                per_image_latents[i] = std::move(image_latents);
            }
            if (vae_encode_ok && !request.controlnet_path.empty())
                vae_encode_ok = encode_control_context(encoder, request.control_image_path, request.width, request.height, control_context);
        }
        if (!config_.keep_resident
            || (!request.encode_only && config_.use_kvcache_in_host_memory
                && config_.gpu_memory_budget < (14ULL * 1024 * 1024 * 1024)))
            models().unload_vae_encoder();
    }

    // Only evict resident vision/vae encoders on <=12GB cards (<14 GiB budget) when spilling KV to host;
    // on >=16GB cards hybrid KV allocation reserves 1280 MiB margin for resident vision/vae encoders
    // (~1.25 GB combined), avoiding 3-6s reload overhead per request without risking Vulkan OOM.
    if (!request.encode_only && config_.keep_resident && config_.use_kvcache_in_host_memory
        && config_.gpu_memory_budget < (14ULL * 1024 * 1024 * 1024))
    {
        models().unload_vision_encoder();
        models().unload_vae_encoder();
    }

    if (!vae_encode_ok)
        return false;

    int condition_offset = 0;
    for (size_t i = 0; i < rgba_images.size(); i++)
    {
        const int image_h = condition_heights[i] / 16;
        const int image_w = condition_widths[i] / 16;
        std::memcpy(condition_latents.row(condition_offset), per_image_latents[i].data, (size_t)image_h * image_w * kLatent * sizeof(float));
        condition_offset += image_h * image_w;
        image_shapes.push_back({image_h, image_w});
    }
    if (timings) timings->vae_encoder_ms = elapsed_ms(vae_encode_begin);

    int expected_image_slots = 0;
    for (const TransformerImageShape& shape : image_shapes)
        expected_image_slots += shape.height * shape.width / 4;
    if ((int)std::count(text_slots.begin(), text_slots.end(), 1)
        != expected_image_slots)
        return false;

    if (config_.keep_resident && !request.cache_key.empty() && request.controlnet_path.empty())
    {
        constexpr size_t kMaxEditConditionCache = 8;
        auto existing_pos = std::find(condition_cache_order_.begin(), condition_cache_order_.end(), request.cache_key);
        if (existing_pos != condition_cache_order_.end())
            condition_cache_order_.erase(existing_pos);
        while (condition_cache_.size() >= kMaxEditConditionCache && !condition_cache_order_.empty())
        {
            condition_cache_.erase(condition_cache_order_.front());
            condition_cache_order_.pop_front();
        }
        CachedEditCondition entry;
        entry.prefix_tokens = prefix_tokens;
        entry.negative_prefix_tokens = negative_prefix_tokens;
        entry.text_tokens = text_tokens;
        entry.negative_text_tokens = negative_text_tokens;
        entry.text = text;
        entry.text_slots = text_slots;
        entry.negative_text = negative_text;
        entry.negative_text_slots = negative_text_slots;
        entry.condition_latents = condition_latents;
        entry.image_shapes = image_shapes;
        condition_cache_[request.cache_key] = std::move(entry);
        condition_cache_order_.push_back(request.cache_key);

        // Persist L2 Condition entry to Disk LRU Cache
        if (disk_cache_.enabled())
        {
            std::vector<uint8_t> meta;
            pack_edit_condition_meta(
                prefix_tokens, negative_prefix_tokens, text_tokens, negative_text_tokens,
                text_slots, negative_text_slots, image_shapes, meta);
            disk_cache_.save_entry(
                DiskCacheKind::EditCondition,
                make_l2_disk_key(request.cache_key),
                meta,
                {text, negative_text, condition_latents});
        }
    }
    }

    if (request.encode_only)
    {
        std::vector<uint8_t> meta;
        pack_edit_condition_meta(
            prefix_tokens, negative_prefix_tokens, text_tokens, negative_text_tokens,
            text_slots, negative_text_slots, image_shapes, meta);
        if (!serialize_cache_blob(
                DiskCacheKind::EditCondition,
                meta,
                {text, negative_text, condition_latents},
                *request.output_condition_blob))
        {
            return false;
        }
        const double total_ms = elapsed_ms(pipeline_begin);
        if (timings) timings->total_ms = total_ms;
        log_message(
            LogLevel::Info,
            "edit",
            "encode_condition cond_cache=%s vision_cache=%s vae_cache=%d/%d bytes=%zu total_ms=%.1f",
            cond_cache_label,
            condition_cache_hit ? "skip" : (vision_disk_hit ? "disk_hit" : "miss"),
            vae_disk_hits,
            vae_total_refs,
            request.output_condition_blob->size(),
            total_ms);
        return true;
    }

    const int target_h = request.height / 16;
    const int target_w = request.width / 16;
    const int target_tokens = (int)target_token_count;

    image_shapes.push_back({target_h, target_w});

    // Build prefill compatibility prefix before loading transformer so incompatible
    // cached KV pools (up to 3.5 GiB) are freed before any transformer reload.
    const std::string prefill_base_key = (config_.keep_resident && !request.cache_key.empty() && request.controlnet_path.empty())
        ? (request.cache_key + "|" + std::to_string(request.width) + "x" + std::to_string(request.height)
           + "|" + request.lora_path + "|" + std::to_string(request.lora_scale)
           + "|" + (do_true_cfg ? "1" : "0")
           + "|" + (config_.use_weights_in_host_memory ? "1" : "0")
           + "|" + (config_.use_kvcache_in_host_memory ? "1" : "0")
           + "|" + std::to_string(config_.kvcache_gpu_layers))
        : std::string();
    if (cached_prefill_ && (prefill_base_key.empty() || cached_prefill_->key.compare(0, prefill_base_key.size(), prefill_base_key) != 0))
    {
        clear_prefill_cache();
    }

    if (!models().load_transformer(paths_, config_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale))
    {
        clear_prefill_cache();
        log_message(LogLevel::Error, "edit", "transformer graph load failed");
        return false;
    }
    std::vector<float> sigmas;
    if (models().transformer_lora && models().transformer_lora->has_pdd_output())
    {
        if (steps != models().transformer_lora->required_steps())
        {
            fprintf(stderr, "PDD LoRA requires exactly %d steps\n", models().transformer_lora->required_steps());
            if (config_.keep_resident)
                models().clear_transformer_workspace();
            else
                models().unload_transformer();
            return false;
        }
        sigmas.resize(steps + 1);
        for (int i = 0; i <= steps; i++)
            sigmas[i] = models().transformer_lora->sigma(i);
    }
    else if (turbo_)
        sigmas = QwenScheduler::make_turbo_sigmas();
    else
        sigmas = QwenScheduler::make_sigmas(steps, target_tokens, false);
    std::vector<ncnn::Mat> batch_latents(request.batch);
    const Clock::time_point transformer_begin = Clock::now();
    bool transformer_ok = true;
    double prefill_ms = 0.0;
    double denoise_ms = 0.0;
    bool prefill_cache_hit = false;

    const std::string prefill_key = !prefill_base_key.empty()
        ? (prefill_base_key + "|" + std::to_string(sigmas[0]))
        : std::string();

    {
        std::unique_ptr<QwenTransformer> local_pos;
        std::unique_ptr<QwenTransformer> local_neg;
        QwenTransformer* pos_tr = nullptr;
        QwenTransformer* neg_tr = nullptr;

        if (!prefill_key.empty() && cached_prefill_ && cached_prefill_->key == prefill_key
            && cached_prefill_->positive && (!do_true_cfg || cached_prefill_->negative))
        {
            prefill_cache_hit = true;
            pos_tr = cached_prefill_->positive.get();
            neg_tr = cached_prefill_->negative.get();
        }
        else
        {
            clear_prefill_cache();
            const Clock::time_point prefill_begin = Clock::now();
            local_pos.reset(new QwenTransformer(models(), config_, text_tokens, target_tokens));
            transformer_ok = local_pos->prepare_edit(condition_latents, text, text_slots, image_shapes, sigmas[0], control_context);
            if (!transformer_ok)
                log_message(LogLevel::Error, "edit", "positive transformer prefix prefill failed");
            if (transformer_ok && do_true_cfg)
            {
                local_neg.reset(new QwenTransformer(models(), config_, negative_text_tokens, target_tokens));
                transformer_ok = local_neg->prepare_edit(condition_latents, negative_text, negative_text_slots, image_shapes, sigmas[0], control_context);
                if (!transformer_ok)
                    log_message(LogLevel::Error, "edit", "negative transformer prefix prefill failed");
            }
            prefill_ms = elapsed_ms(prefill_begin);
            pos_tr = local_pos.get();
            neg_tr = local_neg.get();
        }

        const Clock::time_point denoise_begin = Clock::now();
        for (int b = 0; b < request.batch && transformer_ok; b++)
        {
            ncnn::Mat target_latents(kLatent, target_tokens);
            if (target_latents.empty())
            {
                transformer_ok = false;
                break;
            }
            std::mt19937 gen(derive_edit_noise_seed(request.seed, b, condition_latents));
            std::normal_distribution<float> dist(0.f, 1.f);
            float* values = target_latents;
            for (size_t i = 0; i < (size_t)target_tokens * kLatent; i++)
                values[i] = dist(gen);

            pos_tr->configure_step_cache(steps);
            pos_tr->reset_step_cache();
            if (do_true_cfg && neg_tr)
            {
                neg_tr->configure_step_cache(steps);
                neg_tr->reset_step_cache();
            }

            for (int z = 0; z < steps; z++)
            {
                if (is_cancelled())
                {
                    log_message(LogLevel::Info, "edit", "cancelled at step %d/%d img=%d/%d", z + 1, steps, b + 1, request.batch);
                    transformer_ok = false;
                    break;
                }
                const Clock::time_point step_begin = Clock::now();
                if (models().transformer_lora)
                    models().transformer_lora->set_step(z);
                ncnn::Mat noise;
                if (!pos_tr->run_edit(target_latents, sigmas[z], noise))
                {
                    log_message(LogLevel::Error, "edit", "transformer failed at step %d of image %d", z, b);
                    transformer_ok = false;
                    break;
                }
                if (do_true_cfg)
                {
                    ncnn::Mat negative_noise;
                    if (!neg_tr->run_edit(target_latents, sigmas[z], negative_noise) || negative_noise.w != noise.w || negative_noise.h != noise.h)
                    {
                        log_message(LogLevel::Error, "edit", "negative transformer failed at step %d of image %d", z, b);
                        transformer_ok = false;
                        break;
                    }
                    for (size_t i = 0; i < (size_t)noise.w * noise.h; i++)
                        noise[i] = negative_noise[i] + request.guidance_scale * (noise[i] - negative_noise[i]);
                }

                const float dt = sigmas[z + 1] - sigmas[z];
                for (size_t i = 0; i < (size_t)target_latents.w * target_latents.h; i++)
                    target_latents[i] += dt * noise[i];
                log_message(LogLevel::Info, "edit", "step %d/%d img=%d/%d ms=%.1f", z + 1, steps, b + 1, request.batch, elapsed_ms(step_begin));
            }
            if (transformer_ok)
            {
                if (pos_tr->step_cache_skipped() > 0 || (do_true_cfg && neg_tr && neg_tr->step_cache_skipped() > 0))
                {
                    fprintf(stderr, "[TeaCache] edit img=%d/%d pos_skipped=%d/%d neg_skipped=%d/%d (thresh=%.3f)\n",
                        b + 1, request.batch,
                        pos_tr->step_cache_skipped(), steps,
                        (do_true_cfg && neg_tr) ? neg_tr->step_cache_skipped() : 0, steps,
                        pos_tr->step_cache_threshold());
                }
                batch_latents[b] = std::move(target_latents);
            }
        }
        if (pos_tr) pos_tr->reset_step_cache();
        if (neg_tr) neg_tr->reset_step_cache();
        denoise_ms = elapsed_ms(denoise_begin);

        // Adaptively retain prefix KV cache across repeated requests based on live GPU + host memory budget:
        // keep transformer weights + GPU KV layers + 3.0 GiB headroom (VAE decoder + tiled workspace),
        // and cap retained host KV layers on <=32 GiB RAM hosts to 4 GiB (allows 3-ref hybrid multi-draw
        // cache hits while still blocking 15GB+ monster host caches from thrashing OS page cache).
        const uint64_t total_kv_layers = request.controlnet_path.empty() ? 32ULL : 48ULL;
        const uint64_t kv_per_layer = (uint64_t)(prefix_tokens + negative_prefix_tokens) * (4096ULL * 4ULL);
        const uint64_t gpu_kv_layers = config_.use_kvcache_in_host_memory
            ? static_cast<uint64_t>(std::max(0, std::min<int>((int)total_kv_layers, config_.kvcache_gpu_layers)))
            : total_kv_layers;
        const uint64_t host_kv_layers = total_kv_layers - gpu_kv_layers;
        const uint64_t est_gpu_kv_bytes = kv_per_layer * gpu_kv_layers;
        const uint64_t est_host_kv_bytes = kv_per_layer * host_kv_layers;
        // Reserve headroom for VAE decoder weights + tiles + retained transformer blob pool
        // (isolated from workspace clear) so caching large GPU prefix KV never starves VAE decode.
        const uint64_t vae_headroom = 4608ULL * 1024 * 1024;
        uint64_t max_gpu_cached_bytes = 0;
        {
            uint64_t tr_weights = 0;
            get_transformer_weight_size(paths_, tr_weights, request.controlnet_path, request.lora_path);
            const uint64_t reserved = tr_weights + vae_headroom;
            if (config_.gpu_memory_budget > reserved)
                max_gpu_cached_bytes = config_.gpu_memory_budget - reserved;
        }
        const uint64_t total_ram = get_system_memory_bytes();
        const bool tight_host_ram = total_ram > 0 && total_ram <= (32ULL * 1024 * 1024 * 1024);
        const uint64_t max_host_cached_bytes = tight_host_ram
            ? (4096ULL * 1024 * 1024)
            : (8192ULL * 1024 * 1024);
        if (transformer_ok && !prefill_cache_hit && !prefill_key.empty()
            && est_gpu_kv_bytes <= max_gpu_cached_bytes
            && est_host_kv_bytes <= max_host_cached_bytes)
        {
            std::unique_ptr<CachedEditPrefill> entry(new CachedEditPrefill());
            entry->key = prefill_key;
            entry->positive = std::move(local_pos);
            entry->negative = std::move(local_neg);
            cached_prefill_ = std::move(entry);
        }
    }
    log_message(
        LogLevel::Info,
        "edit",
        "size=%dx%d steps=%d batch=%d cfg=%.2f cond_cache=%s vision_cache=%s vae_cache=%d/%d prefill_cache=%s prefill_ms=%.1f denoise_ms=%.1f (%.1f ms/step)",
        request.width,
        request.height,
        steps,
        request.batch,
        do_true_cfg ? request.guidance_scale : 1.0f,
        cond_cache_label,
        condition_cache_hit ? "skip" : (vision_disk_hit ? "disk_hit" : "miss"),
        vae_disk_hits,
        vae_total_refs,
        prefill_cache_hit ? "hit" : "miss",
        prefill_ms,
        denoise_ms,
        steps > 0 && request.batch > 0 ? denoise_ms / (steps * request.batch) : 0.0);
    if (config_.keep_resident)
        models().clear_transformer_workspace();
    else
        models().unload_transformer();
    if (!transformer_ok)
        return false;
    if (timings) timings->transformer_ms = elapsed_ms(transformer_begin);

    if (is_cancelled())
    {
        log_message(LogLevel::Info, "edit", "cancelled before VAE decode");
        return false;
    }

    // Dynamically sense live free DEVICE_LOCAL VRAM before VAE decode: if current free VRAM
    // cannot fit the decoder weights + full-frame feature maps for this output resolution,
    // proactively release GPU-resident prefix KV cache so the driver avoids WDDM PCIe paging
    // and excessive micro-tiling across any GPU size (8GB/12GB/16GB/24GB).
#if NCNN_VULKAN
    if (cached_prefill_ && !config_.use_kvcache_in_host_memory && config_.use_vulkan_compute && models().transformer_blocks)
    {
        uint64_t live_free = 0;
        if (get_gpu_live_free_memory(models().transformer_blocks->vulkan_device(), live_free))
        {
            const uint64_t output_pixels = static_cast<uint64_t>(std::max(0, request.width))
                * static_cast<uint64_t>(std::max(0, request.height));
            // ~640 MiB decoder weights/headroom + ~1,400 B/px peak decode working set
            const uint64_t vae_full_need = (640ULL * 1024 * 1024) + output_pixels * 1400ULL;
            if (live_free < vae_full_need)
            {
                log_message(LogLevel::Info, "edit",
                    "releasing GPU prefill_cache before %dx%d VAE decode (live_free=%lluMB < need=%lluMB)",
                    request.width, request.height,
                    (unsigned long long)(live_free / (1024 * 1024)),
                    (unsigned long long)(vae_full_need / (1024 * 1024)));
                clear_prefill_cache();
            }
        }
    }
#endif

    if (!models().load_vae_decoder(paths_, config_))
    {
        fprintf(stderr, "edit VAE decoder graph load failed\n");
        return false;
    }
    double vae_decoder_ms = 0.0;
    bool vae_decode_ok = true;
    {
        QwenVaeDecoder decoder(*models().vae_decoder, config_);
        for (int b = 0; b < request.batch; b++)
        {
            ncnn::Mat image;
            const Clock::time_point decode_begin = Clock::now();
            bool decoded = decoder.decode(batch_latents[b], request.width, request.height, image);
            if (!decoded && cached_prefill_)
            {
                clear_prefill_cache();
                decoded = decoder.decode(batch_latents[b], request.width, request.height, image);
            }
            if (!decoded && config_.keep_resident && models().transformer_blocks)
            {
                models().unload_transformer();
                decoded = decoder.decode(batch_latents[b], request.width, request.height, image);
            }
            if (!decoded)
            {
                fprintf(stderr, "edit VAE decoder failed for image %d\n", b);
                vae_decode_ok = false;
                break;
            }
            vae_decoder_ms += elapsed_ms(decode_begin);
            if (request.output_encoded)
            {
                std::vector<uint8_t> encoded;
                if (!encode_rgba_float_to_memory(image, request.output_format, encoded))
                {
                    fprintf(stderr, "failed to encode edit output %d to memory\n", b);
                    vae_decode_ok = false;
                    break;
                }
                request.output_encoded->push_back(std::move(encoded));
            }
            else if (!request.output.empty())
            {
                const std::string output_path = make_batch_output_path(request.output, b, request.batch);
                if (!save_rgba_float_png(output_path, image))
                {
                    fprintf(stderr, "failed to save output %s\n", output_path.c_str());
                    vae_decode_ok = false;
                    break;
                }
            }
            if (request.batch > 1 && !request.output.empty())
                fprintf(stderr, "vae of image %d/%d done\n", b + 1, request.batch);
            else
                fprintf(stderr, "vae done\n");
        }
    }
    if (!config_.keep_resident)
        models().unload_vae_decoder();
    if (!vae_decode_ok)
        return false;
    if (timings) timings->vae_decoder_ms = vae_decoder_ms;
    const double total_ms = elapsed_ms(pipeline_begin);
    if (timings) timings->total_ms = total_ms;
    log_message(
        LogLevel::Info,
        "edit",
        "done vae_dec_ms=%.1f total_ms=%.1f",
        vae_decoder_ms,
        total_ms);
    return true;
}
}

