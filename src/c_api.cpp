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
#include <random>
#include <string>
#include <vector>

#include "gpu.h"
#include "edit_input.h"
#include "edit_pipeline.h"
#include "image_io.h"
#include "pipeline.h"
#include "runtime.h"

using namespace qwenimage;

namespace {

std::atomic<int> g_gpu_refcount{0};

void retain_gpu()
{
#if NCNN_VULKAN
    if (g_gpu_refcount.fetch_add(1) == 0)
        ncnn::create_gpu_instance();
#endif
}

void release_gpu()
{
#if NCNN_VULKAN
    if (g_gpu_refcount.fetch_sub(1) == 1)
        ncnn::destroy_gpu_instance();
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
    auto dir = std::filesystem::temp_directory_path() / ("qi_capi_" + std::to_string(now) + "_" + std::to_string(id));
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        return false;
    const std::streamsize sz = f.tellg();
    if (sz < 0)
        return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return sz == 0 || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

} // namespace

struct qi_engine
{
    std::string model_dir;
    RuntimeConfig config;
    QwenImagePipeline t2i_pipeline;
    QwenImageEditPipeline edit_pipeline;
    bool edit_ready = false;
    bool keep_resident = true;
};

extern "C" {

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
    delete engine;
    release_gpu();
}

QI_API void qi_engine_unload(qi_engine_t* engine)
{
    if (!engine)
        return;
    engine->t2i_pipeline.unload();
    engine->edit_pipeline.unload();
}

QI_API int32_t qi_engine_is_loaded(qi_engine_t* engine)
{
    if (!engine)
        return 0;
    return (engine->t2i_pipeline.has_loaded_models() || engine->edit_pipeline.has_loaded_models()) ? 1 : 0;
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

    if (!engine || !req || !req->prompt || !*req->prompt)
        return fail(-1, "invalid engine or empty prompt");

    const std::string ext = (req->output_format && *req->output_format)
        ? ((std::strcmp(req->output_format, "jpeg") == 0 || std::strcmp(req->output_format, "jpg") == 0) ? "jpg"
           : (std::strcmp(req->output_format, "webp") == 0 ? "webp" : "png"))
        : "png";

    TempDirGuard job_guard;

    uint64_t seed = req->seed;
    if (seed == 0)
    {
        std::random_device rd;
        seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        if (seed == 0) seed = 42;
    }

    const int width = req->width > 0 ? req->width : 1024;
    const int height = req->height > 0 ? req->height : 1024;
    const int batch = req->batch > 0 ? req->batch : 1;

    // Collect reference images (file paths + in-memory buffers; temp dir created ONLY if inline ref buffers exist)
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

    std::vector<std::vector<uint8_t>> encoded_images;
    encoded_images.reserve(static_cast<size_t>(batch));

    const bool is_edit = !ref_paths.empty();
    if (is_edit)
    {
        if (!engine->edit_ready)
            return fail(-3, "edit pipeline is not available for this model directory");
        // Avoid holding duplicate transformers across T2I and Edit pipelines
        if (engine->t2i_pipeline.has_loaded_models())
            engine->t2i_pipeline.unload();

        EditRequest ereq;
        std::string prep_err;
        const bool has_neg = req->negative_prompt && *req->negative_prompt;
        const float guidance_scale = req->guidance_scale > 0.f ? req->guidance_scale : 1.f;
        const int steps = req->steps > 0 ? req->steps : (is_turbo_model_dir(engine->model_dir) ? 8 : 40);
        // Compute condition resolution from output pixel area (sqrt(W*H)), capped at 1024 (1M px)
        // so wide/tall outputs like 1920x1080 never inflate reference images to 1920x1920 / 2560x1440.
        const int area_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(width) * static_cast<double>(height))));
        const int condition_resolution = std::min(1024, std::max(32, area_side));
        if (!prepare_native_edit_request(
                engine->model_dir,
                ref_paths,
                req->prompt,
                has_neg ? req->negative_prompt : "",
                guidance_scale > 1.f && has_neg,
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
            if (req->controlnet_path && *req->controlnet_path)
                ereq.controlnet_path = req->controlnet_path;
            ereq.control_scale = req->control_scale > 0.f ? req->control_scale : 1.f;
        }

        EditTimings et;
        if (!engine->edit_pipeline.generate(ereq, &et))
            return fail(-5, "edit generation failed");

        out_result->timings.vision_ms = et.vision_ms;
        out_result->timings.text_encoder_ms = et.text_encoder_ms;
        out_result->timings.vae_encoder_ms = et.vae_encoder_ms;
        out_result->timings.transformer_ms = et.transformer_ms;
        out_result->timings.vae_decoder_ms = et.vae_decoder_ms;
        out_result->timings.total_ms = et.total_ms;
    }
    else
    {
        if (engine->edit_pipeline.has_loaded_models())
            engine->edit_pipeline.unload();
        GenerateRequest greq;
        greq.prompt = req->prompt;
        if (req->negative_prompt && *req->negative_prompt)
        {
            greq.negative_prompt = req->negative_prompt;
            greq.has_negative_prompt = true;
        }
        greq.guidance_scale = req->guidance_scale > 0.f ? req->guidance_scale : 1.f;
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
            if (req->controlnet_path && *req->controlnet_path)
                greq.controlnet_path = req->controlnet_path;
            greq.control_scale = req->control_scale > 0.f ? req->control_scale : 1.f;
        }

        GenerateTimings gt;
        if (!engine->t2i_pipeline.generate(greq, &gt))
            return fail(-5, "text-to-image generation failed");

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

} // extern "C"
