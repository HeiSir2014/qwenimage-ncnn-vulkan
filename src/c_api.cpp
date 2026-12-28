// C ABI implementation for qwenimage-ncnn-vulkan persistent engine (qwenimage_c.dll).

#ifndef QWENIMAGE_C_API_EXPORTS
#define QWENIMAGE_C_API_EXPORTS
#endif
#include "c_api.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "gpu.h"
#include "birefnet.h"
#include "face_engine.h"
#include "edit_input.h"
#include "quant_gemm.h"
#include "qwen_ops.h"
#include "vae_ops.h"
#include "edit_pipeline.h"
#include "image_io.h"
#include "pipeline.h"
#include "runtime.h"

using namespace qwenimage;

namespace {

std::mutex g_gpu_mutex;
int g_gpu_refcount = 0;

void retain_gpu()
{
    std::lock_guard<std::mutex> lock(g_gpu_mutex);
#if NCNN_VULKAN
    if (g_gpu_refcount == 0)
        ncnn::create_gpu_instance();
#endif
    g_gpu_refcount++;
}

void release_gpu()
{
    std::lock_guard<std::mutex> lock(g_gpu_mutex);
    if (g_gpu_refcount <= 0)
        return;
    g_gpu_refcount--;
#if NCNN_VULKAN
    if (g_gpu_refcount == 0)
    {
        qwenimage::clear_quant_gemm_pipeline_cache();
        qwenimage::clear_qwen_ops_pipeline_cache();
        qwenimage::clear_vae_ops_pipeline_cache();
        ncnn::destroy_gpu_instance();
    }
#endif
}

char* dup_cstr(const std::string& s)
{
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p)
    {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

const char* sniff_ext(const uint8_t* data, size_t size)
{
    if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF)
        return "jpg";
    if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0)
        return "webp";
    if (size >= 8 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0)
        return "png";
    return "png";
}

struct TempDirGuard
{
    std::filesystem::path dir;
    ~TempDirGuard()
    {
        if (!dir.empty())
        {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

std::filesystem::path make_job_dir()
{
    static std::atomic<uint64_t> counter{0};
    const uint64_t id = counter.fetch_add(1);
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    std::error_code ec;
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec || base.empty())
        base = std::filesystem::current_path(ec);
    auto dir = base / ("qi_capi_" + std::to_string(now) + "_" + std::to_string(id));
    std::filesystem::create_directories(dir, ec);
    return dir;
}

void fnv1a_update(uint64_t& h, const void* data, size_t len)
{
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; i++)
    {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
}

void fnv1a_update_str(uint64_t& h, const std::string& s)
{
    const uint64_t len = static_cast<uint64_t>(s.size());
    fnv1a_update(h, &len, sizeof(len));
    if (!s.empty())
        fnv1a_update(h, s.data(), s.size());
}

std::string build_edit_cache_key(
    const qi_generate_request_t* req,
    int condition_resolution,
    bool do_true_cfg)
{
    uint64_t h = 14695981039346656037ULL;
    fnv1a_update(h, &condition_resolution, sizeof(condition_resolution));
    const uint8_t cfg_flag = do_true_cfg ? 1 : 0;
    fnv1a_update(h, &cfg_flag, sizeof(cfg_flag));
    fnv1a_update_str(h, req->prompt ? req->prompt : "");
    if (do_true_cfg)
        fnv1a_update_str(h, req->negative_prompt ? req->negative_prompt : "");

    const int32_t file_count = (req->ref_images && req->ref_image_count > 0) ? req->ref_image_count : 0;
    const char file_tag = 'F';
    fnv1a_update(h, &file_tag, 1);
    fnv1a_update(h, &file_count, sizeof(file_count));
    for (int i = 0; i < file_count; i++)
    {
        if (!req->ref_images[i] || !*req->ref_images[i])
            continue;
        const std::string p(req->ref_images[i]);
        fnv1a_update_str(h, p);
        std::error_code ec;
        const auto sz = std::filesystem::file_size(p, ec);
        if (!ec)
            fnv1a_update(h, &sz, sizeof(sz));
        const auto mt = std::filesystem::last_write_time(p, ec);
        if (!ec)
        {
            const auto cnt = mt.time_since_epoch().count();
            fnv1a_update(h, &cnt, sizeof(cnt));
        }
    }
    const int32_t buf_count = (req->ref_image_buffers && req->ref_image_buffer_count > 0) ? req->ref_image_buffer_count : 0;
    const char buf_tag = 'B';
    fnv1a_update(h, &buf_tag, 1);
    fnv1a_update(h, &buf_count, sizeof(buf_count));
    for (int i = 0; i < buf_count; i++)
    {
        const auto& bv = req->ref_image_buffers[i];
        if (!bv.data || bv.size == 0)
            continue;
        const uint64_t sz = static_cast<uint64_t>(bv.size);
        fnv1a_update(h, &sz, sizeof(sz));
        fnv1a_update(h, bv.data, bv.size);
    }

    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

} // namespace

struct qi_engine
{
    std::mutex mu;
    std::atomic<bool> cancel_requested{false};
    std::string model_dir;
    RuntimeConfig config;
    std::shared_ptr<QwenModelSet> shared_models = std::make_shared<QwenModelSet>();
    QwenImagePipeline t2i_pipeline;
    QwenImageEditPipeline edit_pipeline;
    bool edit_ready = false;
    bool keep_resident = true;
};

extern "C" {

QI_API void qi_set_log_callback(qi_log_cb cb, void* user_data)
{
    qwenimage::set_log_sink(cb, user_data);
}

QI_API qi_engine_t* qi_engine_create(const qi_engine_config_t* cfg, char* err_buf, size_t err_buf_size)
{
    auto set_err = [&](const std::string& msg) {
        if (err_buf && err_buf_size > 0)
        {
            std::snprintf(err_buf, err_buf_size, "%s", msg.c_str());
        }
    };

    if (!cfg || !cfg->model_dir || !*cfg->model_dir)
    {
        set_err("model_dir is required");
        return nullptr;
    }

    retain_gpu();

    auto engine = std::unique_ptr<qi_engine>(new qi_engine());
    engine->model_dir = cfg->model_dir;
    engine->keep_resident = cfg->keep_resident != 0;

    RuntimeConfig rc;
    rc.low_vram = cfg->low_vram;
    rc.keep_resident = cfg->keep_resident != 0;
    if (cfg->num_threads > 0)
        rc.num_threads = cfg->num_threads;

    if (cfg->gpu_id == -1)
    {
        rc.use_vulkan_compute = false;
        rc.vulkan_device_index = -1;
    }
    else
    {
        rc.use_vulkan_compute = true;
        rc.vulkan_device_index = (cfg->gpu_id == 233) ? -1 : cfg->gpu_id;
    }

    if (!initialize_memory_budget(rc))
    {
        set_err("failed to initialize Vulkan GPU memory budget");
        release_gpu();
        return nullptr;
    }
    engine->config = rc;

    engine->t2i_pipeline.set_shared_models(engine->shared_models);
    engine->edit_pipeline.set_shared_models(engine->shared_models);

    std::string err;
    if (!engine->t2i_pipeline.load(engine->model_dir, engine->config, &err))
    {
        set_err(err.empty() ? "failed to load text-to-image pipeline" : err);
        release_gpu();
        return nullptr;
    }

    std::string edit_err;
    engine->edit_ready = engine->edit_pipeline.load(engine->model_dir, engine->config, &edit_err);
    return engine.release();
}

QI_API void qi_engine_destroy(qi_engine_t* engine)
{
    if (!engine)
        return;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        engine->t2i_pipeline.clear_text_cache();
        engine->edit_pipeline.clear_condition_cache();
        engine->shared_models->unload_all();
    }
    delete engine;
    release_gpu();
}

QI_API void qi_engine_unload(qi_engine_t* engine)
{
    if (!engine)
        return;
    std::lock_guard<std::mutex> lock(engine->mu);
    engine->t2i_pipeline.clear_text_cache();
    engine->edit_pipeline.clear_condition_cache();
    engine->shared_models->unload_all();
}

QI_API int32_t qi_engine_is_loaded(qi_engine_t* engine)
{
    if (!engine)
        return 0;
    std::lock_guard<std::mutex> lock(engine->mu);
    return engine->shared_models->has_loaded_models() ? 1 : 0;
}

QI_API void qi_engine_cancel(qi_engine_t* engine)
{
    if (!engine)
        return;
    engine->cancel_requested.store(true, std::memory_order_release);
}

QI_API int32_t qi_engine_generate(
    qi_engine_t* engine,
    const qi_generate_request_t* req,
    qi_progress_cb /*progress_cb*/,
    void* /*user_data*/,
    qi_generate_result_t* out_result
)
{
    if (!out_result)
        return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    auto fail = [&](int32_t code, const std::string& msg) -> int32_t {
        out_result->status_code = code;
        out_result->error_message = dup_cstr(msg);
        return code;
    };

#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try
    {
#endif
    const bool has_precomputed_blob = req && req->precomputed_condition_data && req->precomputed_condition_size > 0
        && req->precomputed_condition_key && *req->precomputed_condition_key;
    const bool has_precomputed_key_only = req && (!req->precomputed_condition_data || req->precomputed_condition_size == 0)
        && req->precomputed_condition_key && *req->precomputed_condition_key;
    const bool has_precomputed = has_precomputed_blob || has_precomputed_key_only;

    if (!engine || !req || (!has_precomputed && (!req->prompt || !*req->prompt)))
        return fail(-1, "invalid engine or empty prompt");

    std::lock_guard<std::mutex> lock(engine->mu);
    engine->cancel_requested.store(false, std::memory_order_release);

    const std::string ext = (req->output_format && *req->output_format)
        ? ((std::strcmp(req->output_format, "jpeg") == 0 || std::strcmp(req->output_format, "jpg") == 0) ? "jpg"
           : (std::strcmp(req->output_format, "webp") == 0 ? "webp" : "png"))
        : "png";

    TempDirGuard job_guard;

    uint64_t seed = req->seed;
    if (seed == 0)
    {
        std::random_device rd;
        // Keep auto-generated seeds within positive 31-bit range so they match mt19937 (uint32)
        // and round-trip losslessly through JSON / JS Number / SQLite / HTML inputs.
        seed = static_cast<uint64_t>(rd() & 0x7fffffffU);
        if (seed == 0) seed = 42;
    }

    if (req->width < 0 || req->height < 0)
        return fail(-1, "width and height must be non-negative");
    const int width = req->width > 0 ? req->width : 1024;
    const int height = req->height > 0 ? req->height : 1024;
    const int batch = req->batch > 0 ? std::min(req->batch, 64) : 1;

    bool has_refs = false;
    if (req->ref_images && req->ref_image_count > 0)
    {
        for (int i = 0; i < req->ref_image_count; i++)
        {
            if (req->ref_images[i] && *req->ref_images[i])
            {
                has_refs = true;
                break;
            }
        }
    }
    if (!has_refs && req->ref_image_buffers && req->ref_image_buffer_count > 0)
    {
        for (int i = 0; i < req->ref_image_buffer_count; i++)
        {
            if (req->ref_image_buffers[i].data && req->ref_image_buffers[i].size > 0)
            {
                has_refs = true;
                break;
            }
        }
    }

    std::vector<std::vector<uint8_t>> encoded_images;
    encoded_images.reserve(static_cast<size_t>(batch));

    const bool is_edit_mode = has_precomputed ? (req->precomputed_condition_is_edit != 0) : has_refs;

    if (is_edit_mode)
    {
        if (!engine->edit_ready)
            return fail(-3, "edit pipeline is not available for this model directory");

        EditRequest ereq;
        std::string prep_err;
        const bool has_neg = req->negative_prompt && *req->negative_prompt;
        const float guidance_scale = req->guidance_scale > 0.f ? req->guidance_scale : 1.f;
        const bool do_true_cfg = guidance_scale > 1.f && has_neg;
        const bool has_controlnet = req->control_image && *req->control_image;
        const int steps = req->steps > 0 ? req->steps : (is_turbo_model_dir(engine->model_dir) ? 8 : 40);
        // Compute condition resolution from output pixel area (sqrt(W*H)), capped at 1024 (1M px)
        // so wide/tall outputs like 1920x1080 never inflate reference images to 1920x1920 / 2560x1440.
        const int area_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(width) * static_cast<double>(height))));
        const int condition_resolution = std::min(1024, std::max(32, area_side));

        std::string cache_key;
        bool cache_hit = false;
        if (has_precomputed_blob)
        {
            cache_key = req->precomputed_condition_key;
            if (!engine->edit_pipeline.inject_condition(cache_key, req->precomputed_condition_data, req->precomputed_condition_size))
                return fail(-4, "failed to inject precomputed edit condition blob");
            cache_hit = true;
        }
        else if (has_precomputed_key_only)
        {
            cache_key = req->precomputed_condition_key;
            cache_hit = engine->edit_pipeline.prepare_cached_condition(cache_key);
            if (!cache_hit)
                return fail(-4, "precomputed edit condition key not found in local cache");
        }
        else
        {
            cache_key = (engine->keep_resident && !has_controlnet)
                ? build_edit_cache_key(req, condition_resolution, do_true_cfg)
                : std::string();
            cache_hit = !cache_key.empty() && engine->edit_pipeline.prepare_cached_condition(cache_key);
        }

        if (cache_hit)
        {
            ereq.width = width;
            ereq.height = height;
            ereq.steps = steps;
            ereq.seed = seed;
            ereq.negative_prompt = has_neg ? req->negative_prompt : "";
            ereq.has_negative_prompt = has_neg;
            ereq.cache_key = cache_key;
            ereq.use_cached_condition = true;
        }
        else
        {
            // Materialize reference images only on cache miss.
            std::vector<std::string> ref_paths;
            if (req->ref_images && req->ref_image_count > 0)
            {
                for (int i = 0; i < req->ref_image_count; i++)
                {
                    if (req->ref_images[i] && *req->ref_images[i])
                        ref_paths.emplace_back(req->ref_images[i]);
                }
            }
            if (req->ref_image_buffers && req->ref_image_buffer_count > 0)
            {
                for (int i = 0; i < req->ref_image_buffer_count; i++)
                {
                    const auto& bv = req->ref_image_buffers[i];
                    if (!bv.data || bv.size == 0)
                        continue;
                    if (job_guard.dir.empty())
                        job_guard.dir = make_job_dir();
                    const std::string ref_ext = sniff_ext(bv.data, bv.size);
                    const std::string p = (job_guard.dir / ("ref_" + std::to_string(i) + "." + ref_ext)).string();
                    std::ofstream ofs(p, std::ios::binary);
                    if (!ofs || !ofs.write(reinterpret_cast<const char*>(bv.data), static_cast<std::streamsize>(bv.size)))
                        return fail(-2, "failed to write in-memory reference image");
                    ref_paths.push_back(p);
                }
            }
            const auto prep_begin = std::chrono::steady_clock::now();
            if (!prepare_native_edit_request(
                    engine->model_dir,
                    ref_paths,
                    req->prompt,
                    has_neg ? req->negative_prompt : "",
                    do_true_cfg,
                    condition_resolution,
                    width,
                    height,
                    steps,
                    static_cast<unsigned long long>(seed),
                    "",
                    ereq,
                    &prep_err))
            {
                return fail(-4, prep_err.empty() ? "failed to prepare edit request" : prep_err);
            }
            const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prep_begin).count();
            log_message(LogLevel::Info, "edit", "prepare_native_edit refs=%zu cond_res=%d ms=%.1f", ref_paths.size(), condition_resolution, prep_ms);
            ereq.cache_key = cache_key;
        }
        ereq.output.clear();
        ereq.output_format = ext;
        ereq.output_encoded = &encoded_images;
        ereq.steps_explicit = req->steps > 0;
        ereq.guidance_scale = guidance_scale;
        ereq.batch = batch;
        if (req->lora_path && *req->lora_path)
        {
            ereq.lora_path = req->lora_path;
            ereq.lora_scale = req->lora_scale > 0.f ? req->lora_scale : 1.f;
        }
        if (req->control_image && *req->control_image)
        {
            ereq.control_image_path = req->control_image;
            ereq.controlnet_path = (req->controlnet_path && *req->controlnet_path)
                ? req->controlnet_path
                : make_model_paths(engine->model_dir).controlnet.param;
            ereq.control_scale = req->control_scale > 0.f ? req->control_scale : 1.f;
        }

        ereq.cancel_flag = &engine->cancel_requested;
        EditTimings et;
        if (!engine->edit_pipeline.generate(ereq, &et))
        {
            if (engine->cancel_requested.load(std::memory_order_acquire))
                return fail(-10, "cancelled");
            return fail(-5, "edit generation failed");
        }

        out_result->timings.vision_ms = et.vision_ms;
        out_result->timings.text_encoder_ms = et.text_encoder_ms;
        out_result->timings.vae_encoder_ms = et.vae_encoder_ms;
        out_result->timings.transformer_ms = et.transformer_ms;
        out_result->timings.vae_decoder_ms = et.vae_decoder_ms;
        out_result->timings.total_ms = et.total_ms;
    }
    else
    {
        // Release edit prefix KV cache before T2I so VRAM stays free for text_encoder/transformer.
        engine->edit_pipeline.clear_prefill_cache();
        GenerateRequest greq;
        greq.prompt = req->prompt ? req->prompt : "";
        if (req->negative_prompt && *req->negative_prompt)
        {
            greq.negative_prompt = req->negative_prompt;
            greq.has_negative_prompt = true;
        }
        greq.guidance_scale = req->guidance_scale > 0.f ? req->guidance_scale : 1.f;
        if (has_precomputed_blob)
        {
            greq.cache_key = req->precomputed_condition_key;
            if (!engine->t2i_pipeline.inject_condition(greq.cache_key, req->precomputed_condition_data, req->precomputed_condition_size))
                return fail(-4, "failed to inject precomputed text condition blob");
        }
        else if (has_precomputed_key_only)
        {
            greq.cache_key = req->precomputed_condition_key;
            if (!engine->t2i_pipeline.has_cached_text(greq.cache_key))
                return fail(-4, "precomputed text condition key not found in local cache");
        }
        greq.output.clear();
        greq.output_format = ext;
        greq.output_encoded = &encoded_images;
        greq.width = width;
        greq.height = height;
        greq.steps = req->steps > 0 ? req->steps : (is_turbo_model_dir(engine->model_dir) ? 8 : 40);
        greq.steps_explicit = req->steps > 0;
        greq.batch = batch;
        greq.seed = seed;
        if (req->lora_path && *req->lora_path)
        {
            greq.lora_path = req->lora_path;
            greq.lora_scale = req->lora_scale > 0.f ? req->lora_scale : 1.f;
        }
        if (req->control_image && *req->control_image)
        {
            greq.control_image_path = req->control_image;
            greq.controlnet_path = (req->controlnet_path && *req->controlnet_path)
                ? req->controlnet_path
                : make_model_paths(engine->model_dir).controlnet.param;
            greq.control_scale = req->control_scale > 0.f ? req->control_scale : 1.f;
        }

        greq.cancel_flag = &engine->cancel_requested;
        GenerateTimings gt;
        if (!engine->t2i_pipeline.generate(greq, &gt))
        {
            if (engine->cancel_requested.load(std::memory_order_acquire))
                return fail(-10, "cancelled");
            return fail(-5, "text-to-image generation failed");
        }

        out_result->timings.text_encoder_ms = gt.text_encoder_ms;
        out_result->timings.transformer_ms = gt.transformer_ms;
        out_result->timings.vae_decoder_ms = gt.vae_decoder_ms;
        out_result->timings.total_ms = gt.total_ms;
    }

    // Move in-memory encoded image bytes directly into qi_generate_result_t (ZERO temp files!)
    const int count = static_cast<int>(encoded_images.size());
    auto* items = static_cast<qi_image_item_t*>(std::calloc(static_cast<size_t>(count > 0 ? count : 1), sizeof(qi_image_item_t)));
    if (!items)
        return fail(-6, "out of memory allocating result items");

    for (int i = 0; i < count; i++)
    {
        const auto& bytes = encoded_images[static_cast<size_t>(i)];
        if (bytes.empty())
        {
            out_result->images = items;
            out_result->image_count = i;
            qi_result_free(out_result);
            return fail(-6, "encoded image buffer is empty");
        }
        uint8_t* buf = static_cast<uint8_t*>(std::malloc(bytes.size()));
        if (!buf)
        {
            out_result->images = items;
            out_result->image_count = i;
            qi_result_free(out_result);
            return fail(-6, "out of memory allocating image buffer");
        }
        std::memcpy(buf, bytes.data(), bytes.size());
        items[i].data = buf;
        items[i].size = bytes.size();
        items[i].width = width;
        items[i].height = height;
        items[i].seed = seed + static_cast<uint64_t>(i);
    }

    out_result->status_code = 0;
    out_result->images = items;
    out_result->image_count = count;
    return 0;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    }
    catch (const std::exception& e)
    {
        return fail(-99, std::string("unhandled C++ exception: ") + e.what());
    }
    catch (...)
    {
        return fail(-99, "unhandled unknown C++ exception");
    }
#endif
}

QI_API void qi_result_free(qi_generate_result_t* result)
{
    if (!result)
        return;
    if (result->error_message)
    {
        std::free(result->error_message);
        result->error_message = nullptr;
    }
    if (result->images)
    {
        for (int i = 0; i < result->image_count; i++)
        {
            if (result->images[i].data)
                std::free(result->images[i].data);
        }
        std::free(result->images);
        result->images = nullptr;
    }
    result->image_count = 0;
}

QI_API int32_t qi_engine_encode_condition(
    qi_engine_t* engine,
    const qi_generate_request_t* req,
    qi_encode_result_t* out_result
)
{
    if (!out_result)
        return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    auto fail = [&](int32_t code, const std::string& msg) -> int32_t {
        out_result->status_code = code;
        out_result->error_message = dup_cstr(msg);
        return code;
    };

#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try
    {
#endif
    if (!engine || !req || !req->prompt || !*req->prompt)
        return fail(-1, "invalid engine or empty prompt");

    std::lock_guard<std::mutex> lock(engine->mu);
    engine->cancel_requested.store(false, std::memory_order_release);

    TempDirGuard job_guard;
    const int width = req->width > 0 ? req->width : 1024;
    const int height = req->height > 0 ? req->height : 1024;

    bool has_refs = false;
    if (req->ref_images && req->ref_image_count > 0)
    {
        for (int i = 0; i < req->ref_image_count; i++)
        {
            if (req->ref_images[i] && *req->ref_images[i])
            {
                has_refs = true;
                break;
            }
        }
    }
    if (!has_refs && req->ref_image_buffers && req->ref_image_buffer_count > 0)
    {
        for (int i = 0; i < req->ref_image_buffer_count; i++)
        {
            if (req->ref_image_buffers[i].data && req->ref_image_buffers[i].size > 0)
            {
                has_refs = true;
                break;
            }
        }
    }

    std::vector<uint8_t> blob;
    std::string cond_key;

    if (has_refs)
    {
        if (!engine->edit_ready)
            return fail(-3, "edit pipeline is not available for this model directory");

        EditRequest ereq;
        std::string prep_err;
        const bool has_neg = req->negative_prompt && *req->negative_prompt;
        const float guidance_scale = req->guidance_scale > 0.f ? req->guidance_scale : 1.f;
        const bool do_true_cfg = guidance_scale > 1.f && has_neg;
        const int area_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(width) * static_cast<double>(height))));
        const int condition_resolution = std::min(1024, std::max(32, area_side));

        cond_key = (req->precomputed_condition_key && *req->precomputed_condition_key)
            ? std::string(req->precomputed_condition_key)
            : build_edit_cache_key(req, condition_resolution, do_true_cfg);
        const bool cache_hit = !cond_key.empty() && engine->edit_pipeline.prepare_cached_condition(cond_key);

        if (cache_hit)
        {
            ereq.width = width;
            ereq.height = height;
            ereq.steps = req->steps > 0 ? req->steps : 4;
            ereq.negative_prompt = has_neg ? req->negative_prompt : "";
            ereq.has_negative_prompt = has_neg;
            ereq.cache_key = cond_key;
            ereq.use_cached_condition = true;
        }
        else
        {
            std::vector<std::string> ref_paths;
            if (req->ref_images && req->ref_image_count > 0)
            {
                for (int i = 0; i < req->ref_image_count; i++)
                {
                    if (req->ref_images[i] && *req->ref_images[i])
                        ref_paths.emplace_back(req->ref_images[i]);
                }
            }
            if (req->ref_image_buffers && req->ref_image_buffer_count > 0)
            {
                for (int i = 0; i < req->ref_image_buffer_count; i++)
                {
                    const auto& bv = req->ref_image_buffers[i];
                    if (!bv.data || bv.size == 0)
                        continue;
                    if (job_guard.dir.empty())
                        job_guard.dir = make_job_dir();
                    const std::string ref_ext = sniff_ext(bv.data, bv.size);
                    const std::string p = (job_guard.dir / ("ref_" + std::to_string(i) + "." + ref_ext)).string();
                    std::ofstream ofs(p, std::ios::binary);
                    if (!ofs || !ofs.write(reinterpret_cast<const char*>(bv.data), static_cast<std::streamsize>(bv.size)))
                        return fail(-2, "failed to write in-memory reference image");
                    ref_paths.push_back(p);
                }
            }
            const auto prep_begin = std::chrono::steady_clock::now();
            if (!prepare_native_edit_request(
                    engine->model_dir,
                    ref_paths,
                    req->prompt,
                    has_neg ? req->negative_prompt : "",
                    do_true_cfg,
                    condition_resolution,
                    width,
                    height,
                    req->steps > 0 ? req->steps : 4,
                    req->seed ? static_cast<unsigned long long>(req->seed) : 42ULL,
                    "",
                    ereq,
                    &prep_err))
            {
                return fail(-4, prep_err.empty() ? "failed to prepare edit request" : prep_err);
            }
            const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prep_begin).count();
            log_message(LogLevel::Info, "edit", "prepare_native_edit (encode_only) refs=%zu cond_res=%d ms=%.1f", ref_paths.size(), condition_resolution, prep_ms);
            ereq.cache_key = cond_key;
        }
        ereq.guidance_scale = guidance_scale;
        ereq.encode_only = true;
        ereq.output_condition_blob = &blob;
        ereq.cancel_flag = &engine->cancel_requested;

        EditTimings et;
        if (!engine->edit_pipeline.generate(ereq, &et))
        {
            if (engine->cancel_requested.load(std::memory_order_acquire))
                return fail(-10, "cancelled");
            return fail(-5, "edit condition encoding failed");
        }
        out_result->is_edit = 1;
        out_result->timings.vision_ms = et.vision_ms;
        out_result->timings.text_encoder_ms = et.text_encoder_ms;
        out_result->timings.vae_encoder_ms = et.vae_encoder_ms;
        out_result->timings.total_ms = et.total_ms;
    }
    else
    {
        GenerateRequest greq;
        greq.prompt = req->prompt;
        if (req->negative_prompt && *req->negative_prompt)
        {
            greq.negative_prompt = req->negative_prompt;
            greq.has_negative_prompt = true;
        }
        greq.guidance_scale = req->guidance_scale > 0.f ? req->guidance_scale : 1.f;
        if (req->precomputed_condition_key && *req->precomputed_condition_key)
            greq.cache_key = req->precomputed_condition_key;
        greq.cancel_flag = &engine->cancel_requested;

        GenerateTimings gt;
        if (!engine->t2i_pipeline.encode_condition(greq, blob, cond_key, &gt))
        {
            if (engine->cancel_requested.load(std::memory_order_acquire))
                return fail(-10, "cancelled");
            return fail(-5, "text condition encoding failed");
        }
        out_result->is_edit = 0;
        out_result->timings.text_encoder_ms = gt.text_encoder_ms;
        out_result->timings.total_ms = gt.total_ms;
    }

    if (blob.empty())
        return fail(-6, "encoded condition blob is empty");

    uint8_t* buf = static_cast<uint8_t*>(std::malloc(blob.size()));
    if (!buf)
        return fail(-6, "out of memory allocating condition blob");
    std::memcpy(buf, blob.data(), blob.size());
    out_result->condition_data = buf;
    out_result->condition_size = blob.size();
    out_result->condition_key = dup_cstr(cond_key);
    out_result->status_code = 0;
    return 0;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    }
    catch (const std::exception& e)
    {
        return fail(-99, std::string("unhandled C++ exception: ") + e.what());
    }
    catch (...)
    {
        return fail(-99, "unhandled unknown C++ exception");
    }
#endif
}

QI_API void qi_encode_result_free(qi_encode_result_t* result)
{
    if (!result)
        return;
    if (result->error_message)
    {
        std::free(result->error_message);
        result->error_message = nullptr;
    }
    if (result->condition_data)
    {
        std::free(result->condition_data);
        result->condition_data = nullptr;
    }
    if (result->condition_key)
    {
        std::free(result->condition_key);
        result->condition_key = nullptr;
    }
    result->condition_size = 0;
}

QI_API int32_t qi_engine_has_condition(
    qi_engine_t* engine,
    const char* condition_key,
    int32_t is_edit
)
{
    if (!engine || !condition_key || !*condition_key)
        return 0;
    std::lock_guard<std::mutex> lock(engine->mu);
    if (is_edit != 0)
        return engine->edit_pipeline.has_cached_condition(condition_key) ? 1 : 0;
    return engine->t2i_pipeline.has_cached_text(condition_key) ? 1 : 0;
}

/* ── BiRefNet_dynamic Cutout Engine C ABI ────────────────────────────────── */

struct qi_cutout_engine
{
    std::mutex mu;
    std::unique_ptr<BiRefNetEngine> impl;
};

QI_API qi_cutout_engine_t* qi_cutout_create(const qi_cutout_config_t* config, char* err_buf, size_t err_buf_size)
{
    auto write_err = [&](const std::string& msg) {
        if (err_buf && err_buf_size > 0)
        {
            std::snprintf(err_buf, err_buf_size, "%s", msg.c_str());
        }
    };

    if (!config || !config->model_dir || !*config->model_dir)
    {
        write_err("qi_cutout_create: model_dir is required");
        return nullptr;
    }

    retain_gpu();

    BiRefNetConfig cfg;
    cfg.model_dir = config->model_dir;
    cfg.gpu_id = config->gpu_id;
    cfg.num_threads = config->num_threads;
    cfg.keep_resident = config->keep_resident != 0;

    auto eng = std::make_unique<qi_cutout_engine>();
    eng->impl = std::make_unique<BiRefNetEngine>(cfg);

    std::string err;
    if (!eng->impl->validate_files(err))
    {
        eng->impl.reset();
        release_gpu();
        write_err(err);
        return nullptr;
    }

    return eng.release();
}

QI_API void qi_cutout_destroy(qi_cutout_engine_t* engine)
{
    if (!engine)
        return;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (engine->impl)
        {
            engine->impl->unload();
            engine->impl.reset();
        }
    }
    delete engine;
    release_gpu();
}

QI_API void qi_cutout_unload(qi_cutout_engine_t* engine)
{
    if (!engine)
        return;
    std::lock_guard<std::mutex> lock(engine->mu);
    if (engine->impl)
        engine->impl->unload();
}

QI_API int32_t qi_cutout_is_loaded(qi_cutout_engine_t* engine)
{
    if (!engine)
        return 0;
    std::lock_guard<std::mutex> lock(engine->mu);
    return (engine->impl && engine->impl->is_loaded()) ? 1 : 0;
}

QI_API int32_t qi_cutout_run(
    qi_cutout_engine_t* engine,
    const qi_cutout_request_t* request,
    qi_cutout_result_t* out_result
)
{
    if (!out_result)
        return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    auto fail = [&](int32_t code, const std::string& msg) -> int32_t {
        out_result->status_code = code;
        out_result->error_message = dup_cstr(msg);
        return code;
    };

    if (!engine || !request)
        return fail(-1, "qi_cutout_run: invalid null engine or request");
    if (!request->image_data || request->image_size == 0)
        return fail(-2, "qi_cutout_run: empty image_data");

#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try
    {
#endif
    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->impl)
        return fail(-3, "qi_cutout_run: engine not initialized");

    BiRefNetRequest breq;
    breq.image_data = request->image_data;
    breq.image_size = request->image_size;
    breq.bg = (request->bg && *request->bg) ? request->bg : "white";
    breq.output_format = (request->output_format && *request->output_format) ? request->output_format : "";
    breq.return_mask = request->return_mask != 0;

    BiRefNetOutput bout;
    std::string err;
    if (!engine->impl->run(breq, bout, err))
        return fail(-4, err.empty() ? "cutout inference failed" : err);

    uint8_t* img_buf = static_cast<uint8_t*>(std::malloc(bout.image_bytes.size()));
    if (!img_buf)
        return fail(-5, "out of memory allocating cutout image buffer");
    std::memcpy(img_buf, bout.image_bytes.data(), bout.image_bytes.size());

    uint8_t* mask_buf = nullptr;
    if (!bout.mask_bytes.empty())
    {
        mask_buf = static_cast<uint8_t*>(std::malloc(bout.mask_bytes.size()));
        if (!mask_buf)
        {
            std::free(img_buf);
            return fail(-5, "out of memory allocating cutout mask buffer");
        }
        std::memcpy(mask_buf, bout.mask_bytes.data(), bout.mask_bytes.size());
    }

    out_result->status_code = 0;
    out_result->image_data = img_buf;
    out_result->image_size = bout.image_bytes.size();
    out_result->content_type = dup_cstr(bout.content_type);
    out_result->mask_data = mask_buf;
    out_result->mask_size = bout.mask_bytes.size();
    out_result->width = bout.width;
    out_result->height = bout.height;
    out_result->foreground_ratio = bout.foreground_ratio;
    out_result->timings.load_ms = bout.timings.load_ms;
    out_result->timings.preprocess_ms = bout.timings.preprocess_ms;
    out_result->timings.bb_full_ms = bout.timings.bb_full_ms;
    out_result->timings.bb_half_ms = bout.timings.bb_half_ms;
    out_result->timings.decoder_ms = bout.timings.decoder_ms;
    out_result->timings.postprocess_ms = bout.timings.postprocess_ms;
    out_result->timings.total_ms = bout.timings.total_ms;
    return 0;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    }
    catch (const std::exception& e)
    {
        return fail(-99, std::string("unhandled C++ exception: ") + e.what());
    }
    catch (...)
    {
        return fail(-99, "unhandled unknown C++ exception");
    }
#endif
}

QI_API void qi_cutout_result_free(qi_cutout_result_t* result)
{
    if (!result)
        return;
    if (result->error_message)
    {
        std::free(result->error_message);
        result->error_message = nullptr;
    }
    if (result->image_data)
    {
        std::free(result->image_data);
        result->image_data = nullptr;
    }
    if (result->content_type)
    {
        std::free(result->content_type);
        result->content_type = nullptr;
    }
    if (result->mask_data)
    {
        std::free(result->mask_data);
        result->mask_data = nullptr;
    }
    result->image_size = 0;
    result->mask_size = 0;
}

/* ── Dual-Core Face Engine C ABI ────────────────────────────────────────── */

struct qi_face_engine
{
    std::mutex mu;
    bool uses_gpu = false;
    std::unique_ptr<FaceEngine> impl;
};

QI_API qi_face_engine_t* qi_face_create(const qi_face_config_t* config, char* err_buf, size_t err_buf_size)
{
    auto write_err = [&](const std::string& msg) {
        if (err_buf && err_buf_size > 0)
        {
            std::snprintf(err_buf, err_buf_size, "%s", msg.c_str());
        }
    };

    if (!config || !config->model_dir || !*config->model_dir)
    {
        write_err("qi_face_create: model_dir is required");
        return nullptr;
    }

    const bool uses_gpu = config->gpu_id >= 0;
    if (uses_gpu)
        retain_gpu();

    FaceEngineConfig cfg;
    cfg.model_dir = config->model_dir;
    cfg.gpu_id = config->gpu_id;
    cfg.num_threads = config->num_threads;
    cfg.keep_resident = config->keep_resident != 0;

    auto eng = std::make_unique<qi_face_engine>();
    eng->uses_gpu = uses_gpu;
    eng->impl = std::make_unique<FaceEngine>(cfg);

    std::string err;
    if (!eng->impl->validate_files(err))
    {
        eng->impl.reset();
        if (uses_gpu)
            release_gpu();
        write_err(err);
        return nullptr;
    }

    return eng.release();
}

QI_API void qi_face_destroy(qi_face_engine_t* engine)
{
    if (!engine)
        return;
    const bool uses_gpu = engine->uses_gpu;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (engine->impl)
        {
            engine->impl->unload();
            engine->impl.reset();
        }
    }
    delete engine;
    if (uses_gpu)
        release_gpu();
}

QI_API void qi_face_unload(qi_face_engine_t* engine)
{
    if (!engine)
        return;
    std::lock_guard<std::mutex> lock(engine->mu);
    if (engine->impl)
        engine->impl->unload();
}

QI_API int32_t qi_face_is_loaded(qi_face_engine_t* engine)
{
    if (!engine)
        return 0;
    std::lock_guard<std::mutex> lock(engine->mu);
    return (engine->impl && engine->impl->is_loaded()) ? 1 : 0;
}

QI_API int32_t qi_face_detect(
    qi_face_engine_t* engine,
    const qi_face_request_t* request,
    qi_face_result_t* out_result
)
{
    if (!out_result)
        return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    auto fail = [&](int32_t code, const std::string& msg) -> int32_t {
        out_result->status_code = code;
        out_result->error_message = dup_cstr(msg);
        return code;
    };

    if (!engine || !request)
        return fail(-1, "qi_face_detect: invalid null engine or request");
    if (!request->image_data || request->image_size == 0)
        return fail(-2, "qi_face_detect: empty image_data");

#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try
    {
#endif
    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->impl)
        return fail(-3, "qi_face_detect: engine not initialized");

    FaceDetectRequest freq;
    freq.image_data = request->image_data;
    freq.image_size = request->image_size;
    freq.score_threshold = request->score_threshold > 0.0f ? request->score_threshold : 0.5f;
    freq.nms_threshold = request->nms_threshold > 0.0f ? request->nms_threshold : 0.4f;
    freq.max_faces = request->max_faces > 0 ? request->max_faces : 16;
    freq.extract_embeddings = request->extract_embeddings != 0;

    FaceDetectOutput fout;
    std::string err;
    if (!engine->impl->detect_and_embed(freq, fout, err))
        return fail(-4, err.empty() ? "face detection failed" : err);

    const size_t nfaces = fout.faces.size();
    qi_face_item_t* items = nullptr;
    if (nfaces > 0)
    {
        items = static_cast<qi_face_item_t*>(std::calloc(nfaces, sizeof(qi_face_item_t)));
        if (!items)
            return fail(-5, "out of memory allocating face items");
        for (size_t i = 0; i < nfaces; ++i)
        {
            const auto& src = fout.faces[i];
            auto& dst = items[i];
            dst.x1 = src.x1;
            dst.y1 = src.y1;
            dst.x2 = src.x2;
            dst.y2 = src.y2;
            dst.det_score = src.det_score;
            dst.face_height_ratio = src.face_height_ratio;
            std::memcpy(dst.landmarks, src.landmarks.data(), sizeof(dst.landmarks));
            dst.vit_raw_norm = src.vit_raw_norm;
            dst.cnn_raw_norm = src.cnn_raw_norm;

            if (!src.vit_embedding.empty())
            {
                dst.vit_embedding = static_cast<float*>(std::malloc(src.vit_embedding.size() * sizeof(float)));
                if (dst.vit_embedding)
                {
                    std::memcpy(dst.vit_embedding, src.vit_embedding.data(), src.vit_embedding.size() * sizeof(float));
                    dst.vit_dim = static_cast<int32_t>(src.vit_embedding.size());
                }
            }
            if (!src.cnn_embedding.empty())
            {
                dst.cnn_embedding = static_cast<float*>(std::malloc(src.cnn_embedding.size() * sizeof(float)));
                if (dst.cnn_embedding)
                {
                    std::memcpy(dst.cnn_embedding, src.cnn_embedding.data(), src.cnn_embedding.size() * sizeof(float));
                    dst.cnn_dim = static_cast<int32_t>(src.cnn_embedding.size());
                }
            }
        }
    }

    out_result->status_code = 0;
    out_result->pack_id = dup_cstr(fout.pack_id);
    out_result->width = fout.width;
    out_result->height = fout.height;
    out_result->has_vit = fout.has_vit ? 1 : 0;
    out_result->has_cnn = fout.has_cnn ? 1 : 0;
    out_result->faces = items;
    out_result->face_count = static_cast<int32_t>(nfaces);
    out_result->timings.load_ms = fout.timings.load_ms;
    out_result->timings.decode_ms = fout.timings.decode_ms;
    out_result->timings.detect_ms = fout.timings.detect_ms;
    out_result->timings.vit_ms = fout.timings.vit_ms;
    out_result->timings.cnn_ms = fout.timings.cnn_ms;
    out_result->timings.total_ms = fout.timings.total_ms;
    return 0;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    }
    catch (const std::exception& e)
    {
        return fail(-99, std::string("unhandled C++ exception: ") + e.what());
    }
    catch (...)
    {
        return fail(-99, "unhandled unknown C++ exception");
    }
#endif
}

QI_API void qi_face_result_free(qi_face_result_t* result)
{
    if (!result)
        return;
    if (result->error_message)
    {
        std::free(result->error_message);
        result->error_message = nullptr;
    }
    if (result->pack_id)
    {
        std::free(result->pack_id);
        result->pack_id = nullptr;
    }
    if (result->faces)
    {
        for (int32_t i = 0; i < result->face_count; ++i)
        {
            if (result->faces[i].vit_embedding)
                std::free(result->faces[i].vit_embedding);
            if (result->faces[i].cnn_embedding)
                std::free(result->faces[i].cnn_embedding);
        }
        std::free(result->faces);
        result->faces = nullptr;
    }
    result->face_count = 0;
}

} // extern "C"
