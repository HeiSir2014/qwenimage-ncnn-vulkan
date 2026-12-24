// qwen-image implemented with ncnn library

#include "pipeline.h"

#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <cstdio>
#include <climits>

#include "disk_cache.h"
#include "image_io.h"
#include "controlnet.h"
#include "scheduler.h"
#include "text_encoder.h"
#include "tokenizer.h"
#include "transformer.h"
#include "vae.h"

namespace qwenimage {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int kLatentDim = 64;
constexpr int kTextDim = 4096;

constexpr float kQwenLatentRgb[64][3] = {
    { -0.0158f, -0.0115f, -0.0174f }, {  0.0030f,  0.0120f,  0.0027f }, {  0.0637f,  0.0470f, -0.0127f }, {  0.0360f,  0.0661f, -0.0030f },
    {  0.0159f,  0.0181f,  0.0082f }, {  0.0132f,  0.0326f,  0.0169f }, {  0.0191f,  0.0261f,  0.0136f }, { -0.0146f, -0.0276f, -0.0361f },
    {  0.0187f, -0.0024f, -0.0072f }, { -0.1059f, -0.0090f,  0.0350f }, { -0.0195f, -0.0226f, -0.0138f }, { -0.0295f,  0.0024f, -0.0215f },
    {  0.0191f, -0.0393f, -0.0001f }, { -0.0144f, -0.0166f, -0.0272f }, {  0.0389f,  0.0430f,  0.0445f }, { -0.0153f, -0.0336f,  0.0031f },
    {  0.0339f,  0.0122f,  0.0220f }, { -0.0136f, -0.0078f, -0.0120f }, { -0.0340f, -0.0282f, -0.0245f }, { -0.0133f, -0.0176f, -0.0133f },
    {  0.0109f, -0.0087f,  0.0096f }, { -0.0010f,  0.0044f,  0.0016f }, {  0.0301f,  0.0053f,  0.0361f }, { -0.0281f, -0.0205f, -0.0032f },
    { -0.0725f,  0.0002f,  0.0160f }, { -0.0036f,  0.0158f,  0.0807f }, {  0.0087f,  0.0040f, -0.0053f }, { -0.0260f,  0.0183f, -0.0077f },
    { -0.0039f, -0.0035f, -0.0107f }, { -0.0026f,  0.0172f,  0.0237f }, {  0.0088f,  0.0078f,  0.0078f }, { -0.0087f, -0.0310f, -0.0122f },
    { -0.0027f,  0.0018f,  0.0094f }, { -0.0064f,  0.0292f, -0.0256f }, {  0.0594f,  0.1049f,  0.1180f }, {  0.0103f, -0.0103f, -0.0026f },
    { -0.0091f,  0.0025f, -0.0015f }, {  0.0178f,  0.0243f,  0.0292f }, { -0.0063f, -0.0012f,  0.0202f }, {  0.0452f,  0.0246f,  0.0143f },
    {  0.0149f,  0.0270f,  0.0052f }, {  0.1484f,  0.0801f,  0.0804f }, { -0.0120f,  0.0040f,  0.0010f }, {  0.0181f,  0.0051f, -0.0021f },
    {  0.0132f,  0.0050f,  0.0019f }, {  0.0291f,  0.0020f,  0.0092f }, {  0.0066f, -0.0410f, -0.1314f }, { -0.1153f, -0.0629f, -0.0802f },
    {  0.0258f,  0.0378f,  0.0298f }, {  0.0375f,  0.1139f,  0.0468f }, { -0.0142f, -0.0126f, -0.0276f }, {  0.0339f,  0.0153f,  0.0138f },
    {  0.0346f,  0.0211f,  0.0267f }, {  0.0369f, -0.0431f, -0.0993f }, { -0.0052f, -0.0092f,  0.0056f }, { -0.0279f,  0.0410f, -0.0357f },
    {  0.0036f,  0.0017f, -0.0083f }, { -0.0441f, -0.0367f, -0.0454f }, { -0.0001f, -0.0092f, -0.0001f }, { -0.0222f, -0.0183f, -0.0051f },
    {  0.0039f,  0.0053f, -0.0184f }, { -0.0094f, -0.0075f, -0.0143f }, { -0.0066f, -0.0088f, -0.0063f }, {  0.0220f,  0.0074f,  0.0100f },
};
constexpr float kQwenLatentRgbBias[3] = { -0.1228f, -0.1869f, -0.3083f };

void write_qwen_preview(int step_idx, int total_steps, float sigma_next, const ncnn::Mat& latents,
    const ncnn::Mat& noise, int latent_w, int latent_h)
{
    const char* env = std::getenv("QI_PREVIEW_DIR");
    if (!env || !env[0])
        env = std::getenv("NCNN_PREVIEW_DIR");
    if (!env || !env[0] || latent_w <= 0 || latent_h <= 0 || latents.w != kLatentDim || latents.h < latent_w * latent_h)
        return;
    std::error_code ec;
    std::filesystem::create_directories(env, ec);
    std::vector<float> low(size_t(latent_w) * latent_h * 3);
    for (int y = 0; y < latent_h; y++)
        for (int x = 0; x < latent_w; x++)
        {
            const float* xr = latents.row(y * latent_w + x);
            const float* nr = noise.row(y * latent_w + x);
            float r = kQwenLatentRgbBias[0], g = kQwenLatentRgbBias[1], b = kQwenLatentRgbBias[2];
            for (int c = 0; c < kLatentDim; c++)
            {
                const float x0 = xr[c] - sigma_next * nr[c];
                r += x0 * kQwenLatentRgb[c][0];
                g += x0 * kQwenLatentRgb[c][1];
                b += x0 * kQwenLatentRgb[c][2];
            }
            float* dst = &low[(size_t(y) * latent_w + x) * 3];
            dst[0] = std::clamp(r * 0.5f + 0.5f, 0.f, 1.f);
            dst[1] = std::clamp(g * 0.5f + 0.5f, 0.f, 1.f);
            dst[2] = std::clamp(b * 0.5f + 0.5f, 0.f, 1.f);
        }
    constexpr int kScale = 4;
    QwenRgbImage img;
    img.width = latent_w * kScale;
    img.height = latent_h * kScale;
    img.rgb.resize(size_t(img.width) * img.height * 3);
    for (int dy = 0; dy < img.height; dy++)
    {
        const float sy = std::clamp((dy + 0.5f) / kScale - 0.5f, 0.f, float(latent_h - 1));
        const int y0 = int(std::floor(sy)), y1 = std::min(y0 + 1, latent_h - 1);
        const float wy = sy - y0;
        for (int dx = 0; dx < img.width; dx++)
        {
            const float sx = std::clamp((dx + 0.5f) / kScale - 0.5f, 0.f, float(latent_w - 1));
            const int x0 = int(std::floor(sx)), x1 = std::min(x0 + 1, latent_w - 1);
            const float wx = sx - x0;
            const float* c00 = &low[(size_t(y0) * latent_w + x0) * 3];
            const float* c10 = &low[(size_t(y0) * latent_w + x1) * 3];
            const float* c01 = &low[(size_t(y1) * latent_w + x0) * 3];
            const float* c11 = &low[(size_t(y1) * latent_w + x1) * 3];
            uint8_t* out = &img.rgb[(size_t(dy) * img.width + dx) * 3];
            for (int ch = 0; ch < 3; ch++)
            {
                const float top = c00[ch] + wx * (c10[ch] - c00[ch]);
                const float bot = c01[ch] + wx * (c11[ch] - c01[ch]);
                out[ch] = static_cast<uint8_t>(std::lround(std::clamp(top + wy * (bot - top), 0.f, 1.f) * 255.f));
            }
        }
    }
    char fname[64];
    std::snprintf(fname, sizeof(fname), "step_%02d.png", step_idx);
    const auto step_p = std::filesystem::path(env) / fname;
    const auto tmp_p = std::filesystem::path(env) / "latest.tmp.png";
    const auto latest_p = std::filesystem::path(env) / "latest.png";
    if (save_rgb_png(step_p.string(), img))
    {
        if (save_rgb_png(tmp_p.string(), img))
            std::filesystem::rename(tmp_p, latest_p, ec);
        fprintf(stderr, "[PREVIEW] step=%d/%d path=%s\n", step_idx, total_steps, step_p.string().c_str());
    }
}

double ms_since(const Clock::time_point& begin)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}
bool read_f32(const std::string& path, int width, int height, ncnn::Mat& data)
{
    data.create(width, height);
    if (data.empty())
        return false;
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp)
        return false;
    const size_t count = (size_t)width * height;
    const bool ok = fread(data.data, sizeof(float), count, fp) == count && fgetc(fp) == EOF;
    return fclose(fp) == 0 && ok;
}
bool write_f32(const std::string& path, const ncnn::Mat& data)
{
    FILE* fp = fopen(path.c_str(), "wb");
    if (!fp)
        return false;
    bool ok = true;
    const size_t count = (size_t)data.w * data.h * data.d;
    for (int c = 0; c < data.c; c++)
        ok = fwrite(data.channel(c), sizeof(float), count, fp) == count && ok;
    return fclose(fp) == 0 && ok;
}
bool make_tokenizer(const std::string& root, QwenBpeTokenizer& tokenizer)
{
    SpecialTokensConfig spec;
    spec.eos_token = "<|im_end|>";
    spec.pad_token = "<|endoftext|>";
    tokenizer = QwenBpeTokenizer::LoadFromFiles(resolve_model_file(root, "processor/vocab.txt"), resolve_model_file(root, "processor/merges.txt"), spec, false, false, true);
    if (tokenizer.vocab_size() == 0) return false;
    const char* specials[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
        "<|video_pad|>", "<|vision_pad|>",
    };
    for (const char* token : specials)
        tokenizer.AddAdditionalSpecialToken(token, true);
    return true;
}
}
bool QwenImagePipeline::load(const std::string& model_dir, RuntimeConfig config, std::string* error)
{
    if (models_ptr_.use_count() == 1)
        models().unload_all();
    clear_text_cache();
    tokenizer_.reset();
    loaded_ = false;
    config_ = normalize_runtime_config(config);
    model_dir_ = model_dir;
    turbo_ = is_turbo_model_dir(model_dir);
    paths_ = make_model_paths(model_dir);
    if (!validate_model_paths(paths_, error))
        return false;

    auto tok = std::make_unique<QwenBpeTokenizer>(QwenBpeTokenizer::LoadFromFiles(paths_.processor_vocab, paths_.processor_merges, SpecialTokensConfig(), false, false, true));
    if (tok->vocab_size() > 0)
    {
        const char* specials[] = {
            "<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
            "<|video_pad|>", "<|vision_pad|>",
        };
        for (const char* token : specials)
            tok->AddAdditionalSpecialToken(token, true);
        tokenizer_ = std::move(tok);
    }

    // Qwen-Image-2.1 has one dynamic ncnn package.  The runtime graph
    // contract is intentionally kept in code so the model folder contains
    // only the weights and the tokenizer data it actually consumes.
    constexpr int kModelWidth = 1024;
    constexpr int kModelHeight = 1024;
    constexpr int kTextCapacity = 512;
    constexpr int kDropSystemTokens = 14;
    width_ = kModelWidth;
    height_ = kModelHeight;
    static_shape_ = false;
    latent_width_ = width_ / 16;
    latent_height_ = height_ / 16;
    text_tokens_ = kTextCapacity - kDropSystemTokens;
    text_config_.max_input_tokens = kTextCapacity;
    text_config_.dynamic_sequence = true;
    text_config_.multimodal_graph = true;
    drop_system_tokens_ = kDropSystemTokens;
    text_config_.drop_system_tokens = drop_system_tokens_;
    pad_token_id_ = 151643;

    loaded_ = true;
    return true;
}
bool QwenImagePipeline::generate(const GenerateRequest& request, GenerateTimings* timings)
{
    if (!loaded_ || request.prompt.empty() || request.steps <= 0
        || request.batch <= 0)
        return false;
    const int steps = turbo_ ? QwenScheduler::turbo_steps : request.steps;
    if (turbo_ && request.steps_explicit && request.steps != steps)
    {
        fprintf(stderr, "Turbo requires exactly %d steps\n", steps);
        return false;
    }
    const int width = request.width > 0 ? request.width : width_;
    const int height = request.height > 0 ? request.height : height_;
    if (width <= 0 || height <= 0 || width % 16 || height % 16)
    {
        fprintf(stderr, "requested size must be positive multiples of 16: %dx%d\n", width, height);
        return false;
    }
    if (static_shape_ && (width != width_ || height != height_))
    {
        fprintf(stderr, "this static export is for %dx%d, requested %dx%d\n", width_, height_, width, height);
        return false;
    }
    const int latent_width = width / 16;
    const int latent_height = height / 16;
    if (!config_.keep_resident)
        models().unload_all();
    if (config_.gpu_memory_budget == UINT64_MAX || !models().has_loaded_models())
    {
        if (!initialize_memory_budget(config_))
            return false;
    }
    const uint64_t image_token_count = (uint64_t)latent_width * latent_height;
    if (image_token_count > INT_MAX)
        return false;
    const int image_tokens = (int)image_token_count;

    if (request.batch > 1 && !request.output.empty())
    {
        const std::string first = make_batch_output_path(request.output, 0, request.batch);
        const std::string second = make_batch_output_path(request.output, 1, request.batch);
        const std::string third = make_batch_output_path(request.output, 2, request.batch);
        fprintf(stderr, "batch generation enabled. output-path will be %s %s %s ...\n",
                first.c_str(), second.c_str(), third.c_str());
    }

    if (!tokenizer_)
    {
        auto tok = std::make_unique<QwenBpeTokenizer>(QwenBpeTokenizer::LoadFromFiles(paths_.processor_vocab, paths_.processor_merges, SpecialTokensConfig(), false, false, true));
        if (tok->vocab_size() == 0) return false;
        const char* specials[] = {
            "<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
            "<|video_pad|>", "<|vision_pad|>",
        };
        for (const char* token : specials)
            tok->AddAdditionalSpecialToken(token, true);
        tokenizer_ = std::move(tok);
    }
    QwenBpeTokenizer& tokenizer = *tokenizer_;

    auto format_prompt = [](const std::string& value) {
        return std::string("<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n") + value + "<|im_end|>\n<|im_start|>assistant\n";
    };

    auto encode_prompt = [&](const std::vector<int>& actual_ids, ncnn::Mat& embeds, int& valid_tokens) -> bool
    {
        if (actual_ids.empty())
        {
            fprintf(stderr, "prompt tokenization failed\n");
            return false;
        }
        if (!text_config_.dynamic_sequence && actual_ids.size() > (size_t)text_config_.max_input_tokens)
        {
            fprintf(stderr, "prompt is longer than the exported text capacity\n");
            return false;
        }

        ncnn::Mat encoder_ids(text_config_.dynamic_sequence ? (int)actual_ids.size() : text_config_.max_input_tokens, 1);
        if (encoder_ids.empty())
            return false;
        int* ids = encoder_ids;
        std::copy(actual_ids.begin(), actual_ids.end(), ids);
        std::fill(ids + actual_ids.size(), ids + encoder_ids.w, pad_token_id_);

        QwenTextEncoder text_encoder(models(), config_);
        return text_encoder.encode(encoder_ids, (int)actual_ids.size(), text_config_, embeds, valid_tokens);
    };

    const bool has_negative_prompt = request.has_negative_prompt || !request.negative_prompt.empty();
    const bool do_true_cfg = request.guidance_scale > 1.f && has_negative_prompt;
    if (request.guidance_scale > 1.f && !has_negative_prompt)
        fprintf(stderr, "true_cfg_scale requires a negative prompt; CFG disabled\n");
    if (has_negative_prompt && !do_true_cfg)
        fprintf(stderr, "negative prompt ignored because true_cfg_scale <= 1\n");
    if (do_true_cfg)
        fprintf(stderr, "true_cfg_scale = %g\n", request.guidance_scale);

    const std::string text_cache_key = !request.cache_key.empty()
        ? request.cache_key
        : (config_.keep_resident
            ? (request.prompt + "\x1f" + (do_true_cfg ? request.negative_prompt : std::string()) + "\x1f" + (do_true_cfg ? "1" : "0"))
            : std::string());
    auto cached_it = !text_cache_key.empty() ? text_cache_.find(text_cache_key) : text_cache_.end();
    const bool text_cache_hit = cached_it != text_cache_.end();

    std::vector<int> positive_ids;
    std::vector<int> negative_ids;
    int prefix_tokens = 0;
    int negative_prefix_tokens = 0;
    if (text_cache_hit)
    {
        prefix_tokens = text_config_.dynamic_sequence ? cached_it->second.valid_output_tokens : text_tokens_;
        negative_prefix_tokens = do_true_cfg
            ? (text_config_.dynamic_sequence ? cached_it->second.negative_valid_output_tokens : text_tokens_)
            : 0;
    }
    else
    {
        positive_ids = tokenizer.encode(format_prompt(request.prompt));
        negative_ids = do_true_cfg ? tokenizer.encode(format_prompt(request.negative_prompt)) : std::vector<int>();
        if (positive_ids.size() <= (size_t)drop_system_tokens_ || positive_ids.size() > INT_MAX || (do_true_cfg && (negative_ids.size() <= (size_t)drop_system_tokens_ || negative_ids.size() > INT_MAX)))
            return false;
        prefix_tokens = text_config_.dynamic_sequence ? (int)positive_ids.size() - drop_system_tokens_ : text_tokens_;
        negative_prefix_tokens = do_true_cfg ? (text_config_.dynamic_sequence ? (int)negative_ids.size() - drop_system_tokens_ : text_tokens_) : 0;
    }
    // Release any stale resident transformer (e.g. previous LoRA/ControlNet) before
    // querying live Vulkan heap budget so WDDM reports clean available VRAM.
    models().unload_transformer_if_config_changed(
        paths_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale);
    const bool transformer_already_in_vram = models().has_resident_transformer_in_vram(
        paths_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale);
    uint64_t transformer_weights = 0;
    if (!get_transformer_weight_size(paths_, transformer_weights, request.controlnet_path, request.lora_path)
        || !configure_auto_low_vram(config_, width, height, prefix_tokens, negative_prefix_tokens, transformer_weights, true, request.controlnet_path.empty() ? 32 : 48, transformer_already_in_vram))
        return false;

    const auto is_cancelled = [&]() -> bool {
        return request.cancel_flag && request.cancel_flag->load(std::memory_order_acquire);
    };
    if (is_cancelled())
    {
        log_message(LogLevel::Info, "t2i", "cancelled before text encoding");
        return false;
    }

    ncnn::Mat text_embeds;
    ncnn::Mat negative_text_embeds;
    int valid_output_tokens = 0;
    int negative_valid_output_tokens = 0;
    const Clock::time_point text_begin = Clock::now();
    if (text_cache_hit)
    {
        text_embeds = cached_it->second.text_embeds;
        negative_text_embeds = cached_it->second.negative_text_embeds;
        valid_output_tokens = cached_it->second.valid_output_tokens;
        negative_valid_output_tokens = cached_it->second.negative_valid_output_tokens;
        if (timings) timings->text_encoder_ms = 0.0;
    }
    else
    {
        if (!models().load_text_encoder(paths_, config_))
        {
            fprintf(stderr, "pipeline text encoder graph load failed\n");
            return false;
        }
        const Clock::time_point encode_begin = Clock::now();
        bool text_ok = encode_prompt(positive_ids, text_embeds, valid_output_tokens);
        if (text_ok && do_true_cfg)
            text_ok = encode_prompt(negative_ids, negative_text_embeds, negative_valid_output_tokens);
        // Keep text_encoder resident when its weights live in host RAM (0 VRAM), or for standard
        // T2I sizes (<= 1.2M px) on 16GB cards; only unload VRAM weights when tight.
        const bool te_in_host = models().text_encoder && models().text_encoder->opt.use_weights_in_host_memory;
        const bool t2i_tight_vram = !te_in_host
            && config_.gpu_memory_budget < (18ULL * 1024 * 1024 * 1024)
            && (image_tokens > 4608 || do_true_cfg);
        if (!config_.keep_resident || t2i_tight_vram)
            models().unload_text_encoder();
        if (!text_ok)
        {
            log_message(LogLevel::Error, "t2i", "text encoding failed");
            return false;
        }
        if (timings) timings->text_encoder_ms = ms_since(encode_begin);
        if (!text_cache_key.empty())
        {
            constexpr size_t kMaxTextCache = 16;
            auto existing_pos = std::find(text_cache_order_.begin(), text_cache_order_.end(), text_cache_key);
            if (existing_pos != text_cache_order_.end())
                text_cache_order_.erase(existing_pos);
            while (text_cache_.size() >= kMaxTextCache && !text_cache_order_.empty())
            {
                text_cache_.erase(text_cache_order_.front());
                text_cache_order_.pop_front();
            }
            CachedTextCondition entry;
            entry.text_embeds = text_embeds;
            entry.negative_text_embeds = negative_text_embeds;
            entry.valid_output_tokens = valid_output_tokens;
            entry.negative_valid_output_tokens = negative_valid_output_tokens;
            text_cache_[text_cache_key] = std::move(entry);
            text_cache_order_.push_back(text_cache_key);
        }
    }
    if (!request.dump_prefix.empty())
    {
        write_f32(request.dump_prefix + ".text.f32", text_embeds);
        if (do_true_cfg)
            write_f32(request.dump_prefix + ".negative_text.f32",
                      negative_text_embeds);
    }

    const int transformer_text_tokens = text_config_.dynamic_sequence
        ? valid_output_tokens : text_tokens_;
    const int negative_transformer_text_tokens = do_true_cfg
        ? (text_config_.dynamic_sequence ? negative_valid_output_tokens
                                         : text_tokens_)
        : transformer_text_tokens;
    if (transformer_text_tokens != prefix_tokens
        || (do_true_cfg && negative_transformer_text_tokens != negative_prefix_tokens)
        || ((size_t)text_embeds.w * text_embeds.h) !=
           (size_t)transformer_text_tokens * kTextDim
        || (do_true_cfg
            && (negative_transformer_text_tokens <= 0
                || ((size_t)negative_text_embeds.w * negative_text_embeds.h) !=
                   (size_t)negative_transformer_text_tokens * kTextDim)))
    {
        fprintf(stderr,
                "text encoder output capacity failed: pos_tokens=%d "
                "pos_size=%zu neg_tokens=%d neg_size=%zu\n",
                transformer_text_tokens, ((size_t)text_embeds.w * text_embeds.h),
                negative_transformer_text_tokens, ((size_t)negative_text_embeds.w * negative_text_embeds.h));
        return false;
    }

    ncnn::Mat initial_latents;
    if (!request.rng_mat_path.empty())
    {
        if (!read_f32(request.rng_mat_path, kLatentDim, image_tokens, initial_latents))
        {
            fprintf(stderr, "failed to read rng mat %s expected %zu floats\n",
                    request.rng_mat_path.c_str(),
                    (size_t)image_tokens * kLatentDim);
            return false;
        }
    }

    ncnn::Mat cos;
    ncnn::Mat sin;
    ncnn::Mat mask;
    if (!QwenTransformer::make_rope(transformer_text_tokens, transformer_text_tokens, latent_height, latent_width, cos, sin) || !QwenTransformer::make_attention_mask(transformer_text_tokens, transformer_text_tokens, image_tokens, mask))
        return false;

    ncnn::Mat negative_cos;
    ncnn::Mat negative_sin;
    ncnn::Mat negative_mask;
    if (do_true_cfg)
    {
        if (!QwenTransformer::make_rope(negative_transformer_text_tokens, negative_transformer_text_tokens, latent_height, latent_width, negative_cos, negative_sin) || !QwenTransformer::make_attention_mask(negative_transformer_text_tokens, negative_transformer_text_tokens, image_tokens, negative_mask))
            return false;
    }
    ncnn::Mat control_context;
    if (!request.controlnet_path.empty())
    {
        if (!models().load_vae_encoder(paths_, config_))
        {
            fprintf(stderr, "pipeline ControlNet VAE encoder graph load failed\n");
            return false;
        }
        bool control_ok = false;
        {
            QwenVaeEncoder encoder(*models().vae_encoder, config_);
            control_ok = encode_control_context(encoder, request.control_image_path, width, height, control_context);
        }
        if (!config_.keep_resident)
            models().unload_vae_encoder();
        if (!control_ok)
            return false;
    }

    if (is_cancelled())
    {
        log_message(LogLevel::Info, "t2i", "cancelled before transformer");
        return false;
    }

    if (!models().load_transformer(paths_, config_, request.lora_path, request.lora_scale, request.controlnet_path, request.control_scale))
    {
        fprintf(stderr, "pipeline transformer graph load failed\n");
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
        sigmas = QwenScheduler::make_sigmas(steps, image_tokens, false);
    std::vector<ncnn::Mat> batch_latents(request.batch);
    const Clock::time_point transformer_begin = Clock::now();
    bool transformer_ok = true;
    {
        QwenTransformer positive_transformer(models(), config_, transformer_text_tokens, image_tokens);
        QwenTransformer negative_transformer(models(), config_, negative_transformer_text_tokens, image_tokens);
        transformer_ok = positive_transformer.prepare_text_to_image(text_embeds, cos, sin, mask, sigmas[0], control_context);
        if (!transformer_ok)
            fprintf(stderr, "pipeline positive transformer prefix prefill failed\n");
        if (transformer_ok && do_true_cfg)
        {
            transformer_ok = negative_transformer.prepare_text_to_image(negative_text_embeds, negative_cos, negative_sin, negative_mask, sigmas[0], control_context);
            if (!transformer_ok)
                fprintf(stderr, "pipeline negative transformer prefix prefill failed\n");
        }
        for (int b = 0; b < request.batch && transformer_ok; b++)
        {
            ncnn::Mat latents;
            if (!initial_latents.empty())
            {
                latents = initial_latents.clone();
                if (latents.empty())
                {
                    transformer_ok = false;
                    break;
                }
            }
            else
            {
                latents.create(kLatentDim, image_tokens);
                if (latents.empty())
                {
                    transformer_ok = false;
                    break;
                }
                std::mt19937 gen(static_cast<unsigned int>(request.seed + (uint64_t)b));
                std::normal_distribution<float> dist(0.f, 1.f);
                float* values = latents;
                for (size_t i = 0; i < (size_t)image_tokens * kLatentDim; i++)
                    values[i] = dist(gen);
            }

            const std::string dump_prefix = request.dump_prefix.empty()
                ? std::string()
                : request.dump_prefix + (request.batch > 1 ? "-" + std::to_string(b) : "");
            if (!dump_prefix.empty())
                write_f32(dump_prefix + ".rng_initial.f32", latents);

            positive_transformer.configure_step_cache(steps);
            positive_transformer.reset_step_cache();
            if (do_true_cfg)
            {
                negative_transformer.configure_step_cache(steps);
                negative_transformer.reset_step_cache();
            }

            for (int z = 0; z < steps; z++)
            {
                if (is_cancelled())
                {
                    log_message(LogLevel::Info, "t2i", "cancelled at step %d/%d img=%d/%d", z + 1, steps, b + 1, request.batch);
                    transformer_ok = false;
                    break;
                }
                const Clock::time_point step_begin = Clock::now();
                if (models().transformer_lora)
                    models().transformer_lora->set_step(z);
                ncnn::Mat noise;
                if (!positive_transformer.run(latents, sigmas[z], noise))
                {
                    log_message(LogLevel::Error, "t2i", "transformer failed at step %d of image %d", z, b);
                    transformer_ok = false;
                    break;
                }
                if (do_true_cfg)
                {
                    ncnn::Mat negative_noise;
                    if (!negative_transformer.run(latents, sigmas[z], negative_noise) || negative_noise.w != noise.w || negative_noise.h != noise.h)
                    {
                        log_message(LogLevel::Error, "t2i", "negative transformer failed at step %d of image %d", z, b);
                        transformer_ok = false;
                        break;
                    }
                    for (size_t i = 0; i < (size_t)noise.w * noise.h; i++)
                        noise[i] = negative_noise[i] + request.guidance_scale * (noise[i] - negative_noise[i]);
                }

                const float dt = sigmas[z + 1] - sigmas[z];
                for (size_t i = 0; i < (size_t)latents.w * latents.h; i++)
                    latents[i] += dt * noise[i];
                write_qwen_preview(z + 1, steps, sigmas[z + 1], latents, noise, latent_width, latent_height);
                if (!dump_prefix.empty())
                {
                    write_f32(dump_prefix + ".noise_step_" + std::to_string(z) + ".f32", noise);
                    if (z == 0)
                    {
                        write_f32(dump_prefix + ".initial_latent.f32", latents);
                        write_f32(dump_prefix + ".noise.f32", noise);
                    }
                }
                log_message(LogLevel::Info, "t2i", "step %d/%d img=%d/%d ms=%.1f", z + 1, steps, b + 1, request.batch, ms_since(step_begin));
            }
            if (transformer_ok)
            {
                if (positive_transformer.step_cache_skipped() > 0 || (do_true_cfg && negative_transformer.step_cache_skipped() > 0))
                {
                    fprintf(stderr, "[TeaCache] img=%d/%d pos_skipped=%d/%d neg_skipped=%d/%d (thresh=%.3f)\n",
                        b + 1, request.batch,
                        positive_transformer.step_cache_skipped(), steps,
                        do_true_cfg ? negative_transformer.step_cache_skipped() : 0, steps,
                        positive_transformer.step_cache_threshold());
                }
                if (!dump_prefix.empty())
                    write_f32(dump_prefix + ".final_latent.f32", latents);
                batch_latents[b] = std::move(latents);
            }
        }
    }
    if (config_.keep_resident)
        models().clear_transformer_workspace();
    else
        models().unload_transformer();
    if (!transformer_ok)
        return false;
    if (timings) timings->transformer_ms = ms_since(transformer_begin);
    log_message(
        LogLevel::Info,
        "t2i",
        "size=%dx%d steps=%d batch=%d cfg=%.2f text_cache=%s transformer_ms=%.1f (%.1f ms/step)",
        width,
        height,
        steps,
        request.batch,
        do_true_cfg ? request.guidance_scale : 1.0f,
        text_cache_hit ? "hit" : "miss",
        ms_since(transformer_begin),
        steps > 0 && request.batch > 0 ? ms_since(transformer_begin) / (steps * request.batch) : 0.0);

    if (is_cancelled())
    {
        log_message(LogLevel::Info, "t2i", "cancelled before VAE decode");
        return false;
    }

    if (!models().load_vae_decoder(paths_, config_))
    {
        fprintf(stderr, "pipeline VAE decoder graph load failed\n");
        return false;
    }
    double vae_decoder_ms = 0.0;
    bool vae_ok = true;
    {
        QwenVaeDecoder decoder(*models().vae_decoder, config_);
        for (int b = 0; b < request.batch; b++)
        {
            ncnn::Mat image;
            const Clock::time_point decode_begin = Clock::now();
            if (!decoder.decode(batch_latents[b], width, height, image))
            {
                fprintf(stderr, "pipeline VAE decoder failed for image %d\n", b);
                vae_ok = false;
                break;
            }
            vae_decoder_ms += ms_since(decode_begin);

            const std::string dump_prefix = request.dump_prefix.empty()
                ? std::string()
                : request.dump_prefix + (request.batch > 1 ? "-" + std::to_string(b) : "");
            if (!dump_prefix.empty())
                write_f32(dump_prefix + ".image.f32", image);
            if (request.output_encoded)
            {
                std::vector<uint8_t> encoded;
                if (!encode_rgba_float_to_memory(image, request.output_format, encoded))
                {
                    fprintf(stderr, "failed to encode output image %d to memory\n", b);
                    vae_ok = false;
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
                    vae_ok = false;
                    break;
                }
            }
            if (request.batch > 1)
                fprintf(stderr, "vae of image %d/%d done\n", b + 1, request.batch);
            else
                fprintf(stderr, "vae done\n");
        }
    }
    if (!config_.keep_resident)
        models().unload_vae_decoder();
    if (!vae_ok)
        return false;
    if (timings) timings->vae_decoder_ms = vae_decoder_ms;
    const double total_ms = ms_since(text_begin);
    if (timings) timings->total_ms = total_ms;
    log_message(LogLevel::Info, "t2i", "done vae_dec_ms=%.1f total_ms=%.1f", vae_decoder_ms, total_ms);
    return true;
}

bool QwenImagePipeline::encode_condition(
    const GenerateRequest& request,
    std::vector<uint8_t>& out_blob,
    std::string& out_cache_key,
    GenerateTimings* timings)
{
    out_blob.clear();
    out_cache_key.clear();
    if (!loaded_)
        return false;
    if (config_.gpu_memory_budget == UINT64_MAX || !models().has_loaded_models())
    {
        if (!initialize_memory_budget(config_))
            return false;
    }

    const Clock::time_point begin = Clock::now();
    const bool has_negative_prompt = request.has_negative_prompt || !request.negative_prompt.empty();
    const bool do_true_cfg = request.guidance_scale > 1.f && has_negative_prompt;

    const std::string cache_key = !request.cache_key.empty()
        ? request.cache_key
        : (request.prompt + "\x1f" + (do_true_cfg ? request.negative_prompt : std::string()) + "\x1f" + (do_true_cfg ? "1" : "0"));
    out_cache_key = cache_key;

    auto cached_it = text_cache_.find(cache_key);
    ncnn::Mat text_embeds;
    ncnn::Mat negative_text_embeds;
    int valid_output_tokens = 0;
    int negative_valid_output_tokens = 0;

    if (cached_it != text_cache_.end())
    {
        text_embeds = cached_it->second.text_embeds;
        negative_text_embeds = cached_it->second.negative_text_embeds;
        valid_output_tokens = cached_it->second.valid_output_tokens;
        negative_valid_output_tokens = cached_it->second.negative_valid_output_tokens;
        if (timings) timings->text_encoder_ms = 0.0;
        log_message(LogLevel::Info, "t2i", "encode_condition cache=hit tokens=%d", valid_output_tokens);
    }
    else
    {
        if (!tokenizer_)
        {
            auto tok = std::make_unique<QwenBpeTokenizer>(QwenBpeTokenizer::LoadFromFiles(paths_.processor_vocab, paths_.processor_merges, SpecialTokensConfig(), false, false, true));
            if (tok->vocab_size() == 0) return false;
            const char* specials[] = {
                "<|endoftext|>", "<|im_start|>", "<|im_end|>",
                "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                "<|video_pad|>", "<|vision_pad|>",
            };
            for (const char* token : specials)
                tok->AddAdditionalSpecialToken(token, true);
            tokenizer_ = std::move(tok);
        }
        auto format_prompt = [](const std::string& value) {
            return std::string("<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n") + value + "<|im_end|>\n<|im_start|>assistant\n";
        };
        const std::vector<int> positive_ids = tokenizer_->encode(format_prompt(request.prompt));
        const std::vector<int> negative_ids = do_true_cfg ? tokenizer_->encode(format_prompt(request.negative_prompt)) : std::vector<int>();
        if (positive_ids.size() <= (size_t)drop_system_tokens_ || positive_ids.size() > INT_MAX
            || (do_true_cfg && (negative_ids.size() <= (size_t)drop_system_tokens_ || negative_ids.size() > INT_MAX)))
            return false;

        if (request.cancel_flag && request.cancel_flag->load(std::memory_order_acquire))
            return false;

        // Dedicated encoder node keeps text_encoder resident in VRAM/unified memory.
        RuntimeConfig enc_cfg = config_;
        enc_cfg.use_weights_in_host_memory = false;
        if (!models().load_text_encoder(paths_, enc_cfg, false))
            return false;

        auto encode_prompt = [&](const std::vector<int>& actual_ids, ncnn::Mat& embeds, int& valid_tokens) -> bool {
            if (actual_ids.empty())
                return false;
            if (!text_config_.dynamic_sequence && actual_ids.size() > (size_t)text_config_.max_input_tokens)
                return false;
            ncnn::Mat encoder_ids(text_config_.dynamic_sequence ? (int)actual_ids.size() : text_config_.max_input_tokens, 1);
            if (encoder_ids.empty())
                return false;
            int* ids = encoder_ids;
            std::copy(actual_ids.begin(), actual_ids.end(), ids);
            std::fill(ids + actual_ids.size(), ids + encoder_ids.w, pad_token_id_);
            QwenTextEncoder text_encoder(models(), enc_cfg);
            return text_encoder.encode(encoder_ids, (int)actual_ids.size(), text_config_, embeds, valid_tokens);
        };

        const Clock::time_point enc_begin = Clock::now();
        bool ok = encode_prompt(positive_ids, text_embeds, valid_output_tokens);
        if (ok && do_true_cfg)
            ok = encode_prompt(negative_ids, negative_text_embeds, negative_valid_output_tokens);
        if (!config_.keep_resident)
            models().unload_text_encoder();
        if (!ok)
            return false;

        const double enc_ms = ms_since(enc_begin);
        if (timings) timings->text_encoder_ms = enc_ms;
        log_message(LogLevel::Info, "t2i", "encode_condition cache=miss tokens=%d ms=%.1f", valid_output_tokens, enc_ms);

        if (config_.keep_resident)
        {
            constexpr size_t kMaxTextCache = 16;
            auto existing_pos = std::find(text_cache_order_.begin(), text_cache_order_.end(), cache_key);
            if (existing_pos != text_cache_order_.end())
                text_cache_order_.erase(existing_pos);
            while (text_cache_.size() >= kMaxTextCache && !text_cache_order_.empty())
            {
                text_cache_.erase(text_cache_order_.front());
                text_cache_order_.pop_front();
            }
            CachedTextCondition entry;
            entry.text_embeds = text_embeds;
            entry.negative_text_embeds = negative_text_embeds;
            entry.valid_output_tokens = valid_output_tokens;
            entry.negative_valid_output_tokens = negative_valid_output_tokens;
            text_cache_[cache_key] = std::move(entry);
            text_cache_order_.push_back(cache_key);
        }
    }

    std::vector<uint8_t> meta(sizeof(int32_t) * 3);
    const int32_t hdr_vals[3] = {
        valid_output_tokens,
        negative_valid_output_tokens,
        do_true_cfg ? 1 : 0,
    };
    std::memcpy(meta.data(), hdr_vals, sizeof(hdr_vals));
    if (!serialize_cache_blob(DiskCacheKind::TextCondition, meta, {text_embeds, negative_text_embeds}, out_blob))
        return false;

    if (timings) timings->total_ms = ms_since(begin);
    return true;
}

bool QwenImagePipeline::inject_condition(const std::string& cache_key, const uint8_t* blob, size_t blob_size)
{
    if (cache_key.empty() || !blob || blob_size == 0)
        return false;
    std::vector<uint8_t> meta;
    std::vector<ncnn::Mat> mats;
    if (!deserialize_cache_blob(blob, blob_size, DiskCacheKind::TextCondition, meta, mats))
        return false;
    if (mats.size() != 2 || mats[0].empty() || meta.size() != sizeof(int32_t) * 3)
        return false;

    int32_t hdr_vals[3] = {0, 0, 0};
    std::memcpy(hdr_vals, meta.data(), sizeof(hdr_vals));
    if (hdr_vals[0] <= 0 || hdr_vals[1] < 0)
        return false;
    if (hdr_vals[2] != 0 && mats[1].empty())
        return false;

    constexpr size_t kMaxTextCache = 16;
    auto existing_pos = std::find(text_cache_order_.begin(), text_cache_order_.end(), cache_key);
    if (existing_pos != text_cache_order_.end())
        text_cache_order_.erase(existing_pos);
    while (text_cache_.size() >= kMaxTextCache && !text_cache_order_.empty())
    {
        text_cache_.erase(text_cache_order_.front());
        text_cache_order_.pop_front();
    }
    CachedTextCondition entry;
    entry.text_embeds = std::move(mats[0]);
    entry.negative_text_embeds = std::move(mats[1]);
    entry.valid_output_tokens = hdr_vals[0];
    entry.negative_valid_output_tokens = hdr_vals[1];
    text_cache_[cache_key] = std::move(entry);
    text_cache_order_.push_back(cache_key);
    return true;
}
}
