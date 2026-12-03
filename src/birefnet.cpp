// BiRefNet_dynamic shared-backbone FP16 cutout engine implemented with ncnn Vulkan.

#include "birefnet.h"
#include "birefnet_vulkan_ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

#include "gpu.h"
#include "image_io.h"
#include "runtime.h"

namespace qwenimage {

namespace {

#if defined(__aarch64__) || defined(__arm__)
// Application-level fast DeformableConv2D override for ARM64 (upstream ncnn has x86/riscv/loongarch but no arm backend).
// Uses Apple Accelerate AMX cblas_sgemm on macOS and OpenMP 4-way unrolled SGEMM on Linux/Android ARM64.
class FastDeformableConv2D : public ncnn::Layer
{
public:
    FastDeformableConv2D()
    {
        one_blob_only = false;
        support_inplace = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        num_output = pd.get(0, 0);
        kernel_w = pd.get(1, 0);
        kernel_h = pd.get(11, kernel_w);
        dilation_w = pd.get(2, 1);
        dilation_h = pd.get(12, dilation_w);
        stride_w = pd.get(3, 1);
        stride_h = pd.get(13, stride_w);
        pad_left = pd.get(4, 0);
        pad_right = pd.get(15, pad_left);
        pad_top = pd.get(14, pad_left);
        pad_bottom = pd.get(16, pad_top);
        bias_term = pd.get(5, 0);
        weight_data_size = pd.get(6, 0);
        activation_type = pd.get(9, 0);
        activation_params = pd.get(10, ncnn::Mat());
        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        weight_data = mb.load(weight_data_size, 0);
        if (weight_data.empty())
            return -100;
        if (bias_term)
        {
            bias_data = mb.load(num_output, 1);
            if (bias_data.empty())
                return -100;
        }
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs,
                std::vector<ncnn::Mat>& top_blobs,
                const ncnn::Option& opt) const override
    {
        const ncnn::Mat& bottom_blob = bottom_blobs[0];
        const ncnn::Mat& offset = bottom_blobs[1];
        const bool has_mask = (bottom_blobs.size() == 3);

        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int in_c = bottom_blob.c;

        const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
        const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;
        const int out_w = (w + pad_left + pad_right - kernel_extent_w) / stride_w + 1;
        const int out_h = (h + pad_top + pad_bottom - kernel_extent_h) / stride_h + 1;

        ncnn::Mat& output = top_blobs[0];
        output.create(out_w, out_h, num_output, static_cast<size_t>(4u), opt.blob_allocator);
        if (output.empty())
            return -100;

        const float* weight_ptr = weight_data;
        const float* bias_ptr = bias_term ? static_cast<const float*>(bias_data) : nullptr;

        const int kernel_size = kernel_h * kernel_w;
        const int K = in_c * kernel_size;
        const int N = out_h * out_w;
        const int tile_n = N < 1024 ? N : 1024;

        ncnn::Mat col(tile_n, K, static_cast<size_t>(4u), opt.workspace_allocator);
        if (col.empty())
            return -100;

        for (int n0 = 0; n0 < N; n0 += tile_n)
        {
            const int cur_n = (n0 + tile_n <= N) ? tile_n : (N - n0);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < cur_n; p++)
            {
                const int idx = n0 + p;
                const int h_col = idx / out_w;
                const int w_col = idx % out_w;
                const int h_in = h_col * stride_h - pad_top;
                const int w_in = w_col * stride_w - pad_left;

                for (int i = 0; i < kernel_h; i++)
                {
                    for (int j = 0; j < kernel_w; j++)
                    {
                        const int kj = i * kernel_w + j;
                        const float offset_h = offset.channel(kj * 2).row(h_col)[w_col];
                        const float offset_w = offset.channel(kj * 2 + 1).row(h_col)[w_col];
                        const float mask_ = has_mask ? bottom_blobs[2].channel(kj).row(h_col)[w_col] : 1.f;
                        const float h_im = h_in + i * dilation_h + offset_h;
                        const float w_im = w_in + j * dilation_w + offset_w;

                        if (!(h_im > -1.f && w_im > -1.f && h_im < static_cast<float>(h) && w_im < static_cast<float>(w)))
                        {
                            for (int c_im = 0; c_im < in_c; c_im++)
                                col.row(c_im * kernel_size + kj)[p] = 0.f;
                            continue;
                        }

                        const int h_low = static_cast<int>(std::floor(h_im));
                        const int w_low = static_cast<int>(std::floor(w_im));
                        const int h_high = h_low + 1;
                        const int w_high = w_low + 1;

                        const float lh = h_im - static_cast<float>(h_low);
                        const float lw = w_im - static_cast<float>(w_low);
                        const float hh = 1.f - lh;
                        const float hw = 1.f - lw;

                        const bool v1_ok = (h_low >= 0 && w_low >= 0);
                        const bool v2_ok = (h_low >= 0 && w_high <= w - 1);
                        const bool v3_ok = (h_high <= h - 1 && w_low >= 0);
                        const bool v4_ok = (h_high <= h - 1 && w_high <= w - 1);

                        const float w1 = hh * hw * mask_;
                        const float w2 = hh * lw * mask_;
                        const float w3 = lh * hw * mask_;
                        const float w4 = lh * lw * mask_;

                        for (int c_im = 0; c_im < in_c; c_im++)
                        {
                            const ncnn::Mat ch = bottom_blob.channel(c_im);
                            float val = 0.f;
                            if (v1_ok) val += w1 * ch.row(h_low)[w_low];
                            if (v2_ok) val += w2 * ch.row(h_low)[w_high];
                            if (v3_ok) val += w3 * ch.row(h_high)[w_low];
                            if (v4_ok) val += w4 * ch.row(h_high)[w_high];
                            col.row(c_im * kernel_size + kj)[p] = val;
                        }
                    }
                }
            }

#ifdef __APPLE__
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        num_output, cur_n, K,
                        1.0f, weight_ptr, K,
                        static_cast<const float*>(col.data), tile_n,
                        0.0f, static_cast<float*>(output.data) + n0, static_cast<int>(output.cstep));
            if (bias_term || activation_type != 0)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int oc = 0; oc < num_output; oc++)
                {
                    float* outptr = static_cast<float*>(output.channel(oc)) + n0;
                    const float bv = bias_term ? bias_ptr[oc] : 0.f;
                    for (int p = 0; p < cur_n; p++)
                    {
                        float v = outptr[p] + bv;
                        if (activation_type == 1 && v < 0.f) v = 0.f;
                        outptr[p] = v;
                    }
                }
            }
#else
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int oc = 0; oc < num_output; oc++)
            {
                float* outptr = static_cast<float*>(output.channel(oc)) + n0;
                const float bv = bias_term ? bias_ptr[oc] : 0.f;
                for (int p = 0; p < cur_n; p++) outptr[p] = bv;
                const float* wptr = weight_ptr + static_cast<size_t>(oc) * K;
                int k = 0;
                for (; k + 3 < K; k += 4)
                {
                    const float w0 = wptr[k], w1 = wptr[k + 1], w2 = wptr[k + 2], w3 = wptr[k + 3];
                    const float* b0 = col.row(k);
                    const float* b1 = col.row(k + 1);
                    const float* b2 = col.row(k + 2);
                    const float* b3 = col.row(k + 3);
                    for (int p = 0; p < cur_n; p++)
                        outptr[p] += w0 * b0[p] + w1 * b1[p] + w2 * b2[p] + w3 * b3[p];
                }
                for (; k < K; k++)
                {
                    const float w0 = wptr[k];
                    const float* b0 = col.row(k);
                    for (int p = 0; p < cur_n; p++) outptr[p] += w0 * b0[p];
                }
                if (activation_type == 1)
                {
                    for (int p = 0; p < cur_n; p++)
                    {
                        if (outptr[p] < 0.f) outptr[p] = 0.f;
                    }
                }
            }
#endif
        }
        return 0;
    }

private:
    int num_output = 0, kernel_w = 0, kernel_h = 0;
    int dilation_w = 1, dilation_h = 1, stride_w = 1, stride_h = 1;
    int pad_left = 0, pad_right = 0, pad_top = 0, pad_bottom = 0;
    int bias_term = 0, weight_data_size = 0, activation_type = 0;
    ncnn::Mat activation_params, weight_data, bias_data;
};

ncnn::Layer* FastDeformableConv2D_layer_creator(void*)
{
    return new FastDeformableConv2D();
}
#endif

std::vector<unsigned char> read_binary_file(const std::string& path)
{
    std::ifstream ifs(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!ifs)
        return {};
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0)
        return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<unsigned char> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz))
        return {};
    return buf;
}

std::string to_lower_ascii(std::string s)
{
    for (char& c : s)
    {
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1)
{
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

} // namespace

ncnn::Mat BiRefNetEngine::make_swin_mask(int h, int w, int ws)
{
    const int shift = ws / 2;
    const int Hp = ((h + ws - 1) / ws) * ws;
    const int Wp = ((w + ws - 1) / ws) * ws;
    std::vector<int> img_mask(static_cast<size_t>(Hp) * Wp, 0);

    const int h_bounds[4] = {0, Hp - ws, Hp - shift, Hp};
    const int w_bounds[4] = {0, Wp - ws, Wp - shift, Wp};
    int cnt = 0;
    for (int hi = 0; hi < 3; hi++)
    {
        for (int wi = 0; wi < 3; wi++)
        {
            for (int r = h_bounds[hi]; r < h_bounds[hi + 1]; r++)
            {
                for (int c = w_bounds[wi]; c < w_bounds[wi + 1]; c++)
                {
                    img_mask[static_cast<size_t>(r) * Wp + c] = cnt;
                }
            }
            cnt++;
        }
    }

    const int nH = Hp / ws;
    const int nW = Wp / ws;
    const int num_win = nH * nW;
    const int area = ws * ws;

    ncnn::Mat out(area, area, num_win, static_cast<size_t>(4u));
    std::vector<int> win(static_cast<size_t>(area));
    for (int wy = 0; wy < nH; wy++)
    {
        for (int wx = 0; wx < nW; wx++)
        {
            for (int r = 0; r < ws; r++)
            {
                for (int c = 0; c < ws; c++)
                {
                    win[static_cast<size_t>(r) * ws + c] =
                        img_mask[static_cast<size_t>(wy * ws + r) * Wp + (wx * ws + c)];
                }
            }
            ncnn::Mat ch = out.channel(wy * nW + wx);
            for (int i = 0; i < area; i++)
            {
                float* row = ch.row(i);
                const int vi = win[static_cast<size_t>(i)];
                for (int j = 0; j < area; j++)
                {
                    row[j] = (vi != win[static_cast<size_t>(j)]) ? -100.f : 0.f;
                }
            }
        }
    }
    return out;
}

ncnn::Mat BiRefNetEngine::resize_bilinear_align_corners(const ncnn::Mat& src, int dst_w, int dst_h)
{
    ncnn::Mat dst(dst_w, dst_h, src.c, static_cast<size_t>(4u));
    const float scale_y = (dst_h > 1) ? static_cast<float>(src.h - 1) / static_cast<float>(dst_h - 1) : 0.f;
    const float scale_x = (dst_w > 1) ? static_cast<float>(src.w - 1) / static_cast<float>(dst_w - 1) : 0.f;

    for (int c = 0; c < src.c; c++)
    {
        const ncnn::Mat sc = src.channel(c);
        ncnn::Mat dc = dst.channel(c);
        for (int y = 0; y < dst_h; y++)
        {
            const float fy = y * scale_y;
            const int y0 = static_cast<int>(fy);
            const int y1 = (y0 + 1 < src.h) ? (y0 + 1) : (src.h - 1);
            const float ly = fy - static_cast<float>(y0);
            const float* r0 = sc.row(y0);
            const float* r1 = sc.row(y1);
            float* out_row = dc.row(y);
            for (int x = 0; x < dst_w; x++)
            {
                const float fx = x * scale_x;
                const int x0 = static_cast<int>(fx);
                const int x1 = (x0 + 1 < src.w) ? (x0 + 1) : (src.w - 1);
                const float lx = fx - static_cast<float>(x0);
                const float v0 = r0[x0] * (1.f - lx) + r0[x1] * lx;
                const float v1 = r1[x0] * (1.f - lx) + r1[x1] * lx;
                out_row[x] = v0 * (1.f - ly) + v1 * ly;
            }
        }
    }
    return dst;
}

BiRefNetEngine::BiRefNetEngine(const BiRefNetConfig& config)
    : config_(config)
{
    const std::filesystem::path dir = std::filesystem::u8path(config_.model_dir);
    bb_full_param_ = (dir / "dyn_bb_full.ncnn.param").u8string();
    bb_half_param_ = (dir / "dyn_bb_half.ncnn.param").u8string();
    bb_shared_bin_ = (dir / "dyn_bb_shared_fp16.bin").u8string();
    dec_param_ = (dir / "dyn_dec_native_fp32.param").u8string();
    dec_bin_ = (dir / "dyn_dec_native_fp32.bin").u8string();

    num_threads_ = config_.num_threads > 0 ? config_.num_threads : 8;

#if NCNN_VULKAN
    const int gpu_count = ncnn::get_gpu_count();
    if (config_.gpu_id >= 0 && gpu_count > 0)
    {
        if (config_.gpu_id == 233)
        {
            vulkan_device_index_ = ncnn::get_default_gpu_index();
            use_vulkan_ = true;
        }
        else if (config_.gpu_id < gpu_count)
        {
            vulkan_device_index_ = config_.gpu_id;
            use_vulkan_ = true;
        }
        else
        {
            vulkan_device_index_ = ncnn::get_default_gpu_index();
            use_vulkan_ = true;
        }
    }
#endif

    // Precompute Swin attention masks for full (512x768) and half (256x384) scales
    mf0_ = make_swin_mask(128, 192);
    mf1_ = make_swin_mask(64, 96);
    mf2_ = make_swin_mask(32, 48);
    mf3_ = make_swin_mask(16, 24);
    mh0_ = make_swin_mask(64, 96);
    mh1_ = make_swin_mask(32, 48);
    mh2_ = make_swin_mask(16, 24);
    mh3_ = make_swin_mask(8, 12);
}

BiRefNetEngine::~BiRefNetEngine()
{
    unload();
}

bool BiRefNetEngine::validate_files(std::string& err) const
{
    const char* names[5] = {
        "dyn_bb_full.ncnn.param",
        "dyn_bb_half.ncnn.param",
        "dyn_bb_shared_fp16.bin",
        "dyn_dec_native_fp32.param",
        "dyn_dec_native_fp32.bin",
    };
    const std::string paths[5] = {
        bb_full_param_, bb_half_param_, bb_shared_bin_, dec_param_, dec_bin_,
    };
    for (int i = 0; i < 5; i++)
    {
        std::error_code ec;
        if (!std::filesystem::exists(std::filesystem::u8path(paths[i]), ec))
        {
            err = std::string("missing BiRefNet model file: ") + names[i] + " in " + config_.model_dir;
            return false;
        }
    }
    return true;
}

bool BiRefNetEngine::ensure_loaded(std::string& err, double* load_ms_out)
{
    if (loaded_)
    {
        if (load_ms_out)
            *load_ms_out = 0.0;
        return true;
    }

    if (!validate_files(err))
        return false;

    const auto t0 = std::chrono::steady_clock::now();
    bb_bytes_ = read_binary_file(bb_shared_bin_);
    if (bb_bytes_.empty())
    {
        err = "failed to read shared backbone weights: " + bb_shared_bin_;
        return false;
    }

    auto configure = [this](ncnn::Net& net, bool is_decoder) {
#if NCNN_VULKAN
        bool has_bf16 = false;
        if (use_vulkan_)
        {
            net.set_vulkan_device(vulkan_device_index_);
            has_bf16 = ncnn::get_gpu_info(vulkan_device_index_).support_bf16_storage() != 0;
        }
#endif
        net.opt.use_vulkan_compute = use_vulkan_;
        net.opt.num_threads = num_threads_;
#ifdef __APPLE__
        // MoltenVK on Apple Silicon: FP16 storage/packed/arithmetic is lossless (fg_vk=0.48828 vs fg_cpu=0.48829) and faster.
        net.opt.use_fp16_packed = use_vulkan_;
        net.opt.use_fp16_storage = use_vulkan_;
        net.opt.use_fp16_arithmetic = use_vulkan_;
#else
        if (use_vulkan_ && is_decoder)
        {
            // Decoder (CNN + DeformableConv2D): FP16 storage + CoopMat Tensor Cores
            net.opt.use_fp16_packed = true;
            net.opt.use_fp16_storage = true;
            net.opt.use_fp16_arithmetic = false;
            net.opt.use_bf16_packed = false;
            net.opt.use_bf16_storage = false;
            net.opt.use_cooperative_matrix = true;
        }
        else if (use_vulkan_ && has_bf16)
        {
            // Swin-Large backbone: BF16 storage + CoopMat Tensor Cores (FP32 dynamic range, 0 overflow, 2x bandwidth + Tensor Cores!)
            net.opt.use_fp16_packed = false;
            net.opt.use_fp16_storage = false;
            net.opt.use_fp16_arithmetic = false;
            net.opt.use_bf16_packed = true;
            net.opt.use_bf16_storage = true;
            net.opt.use_cooperative_matrix = true;
        }
        else
        {
            net.opt.use_fp16_packed = false;
            net.opt.use_fp16_storage = false;
            net.opt.use_fp16_arithmetic = false;
            net.opt.use_bf16_packed = false;
            net.opt.use_bf16_storage = false;
            net.opt.use_cooperative_matrix = false;
        }
#endif
    };

    configure(net_bb_full_, false);
    configure(net_bb_half_, false);
    configure(net_dec_, true);
    if (use_vulkan_)
    {
        register_birefnet_backbone_vulkan_ops(net_bb_full_);
        register_birefnet_backbone_vulkan_ops(net_bb_half_);
        register_birefnet_decoder_vulkan_ops(net_dec_);
    }
#if defined(__aarch64__) || defined(__arm__)
    else
    {
        net_dec_.register_custom_layer("DeformableConv2D", FastDeformableConv2D_layer_creator);
    }
#endif

    const int r1 = net_bb_full_.load_param(bb_full_param_.c_str());
    const int r2 = net_bb_full_.load_model(bb_bytes_.data());
    const int r3 = net_bb_half_.load_param(bb_half_param_.c_str());
    const int r4 = net_bb_half_.load_model(bb_bytes_.data());
    const int r5 = net_dec_.load_param(dec_param_.c_str());
    const int r6 = net_dec_.load_model(dec_bin_.c_str());

    if (r1 != 0 || r2 <= 0 || r3 != 0 || r4 <= 0 || r5 != 0 || r6 != 0)
    {
        unload();
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "failed to load BiRefNet ncnn nets (r1=%d, r2=%d, r3=%d, r4=%d, r5=%d, r6=%d)",
                      r1, r2, r3, r4, r5, r6);
        err = buf;
        return false;
    }

    loaded_ = true;
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = elapsed_ms(t0, t1);
    if (load_ms_out)
        *load_ms_out = ms;

#if NCNN_VULKAN
    const char* dev_name = use_vulkan_ ? ncnn::get_gpu_info(vulkan_device_index_).device_name() : "CPU";
#else
    const char* dev_name = "CPU";
#endif
    log_message(LogLevel::Info, "cutout",
                "BiRefNet_dynamic loaded on %s (%s) in %.1f ms (shared bb=%.1f MB, threads=%d)",
                dev_name, use_vulkan_ ? "Vulkan FP16" : "CPU", ms,
                static_cast<double>(bb_bytes_.size()) / (1024.0 * 1024.0), num_threads_);
    return true;
}

void BiRefNetEngine::unload()
{
    net_bb_full_.clear();
    net_bb_half_.clear();
    net_dec_.clear();
    std::vector<unsigned char>().swap(bb_bytes_);
    loaded_ = false;
}

bool BiRefNetEngine::run(const BiRefNetRequest& req, BiRefNetOutput& out, std::string& err)
{
    out = BiRefNetOutput{};
    const auto t_total0 = std::chrono::steady_clock::now();

    if (!req.image_data || req.image_size == 0)
    {
        err = "empty input image buffer";
        return false;
    }

    double load_ms = 0.0;
    if (!ensure_loaded(err, &load_ms))
        return false;
    out.timings.load_ms = load_ms;

    // 1. Decode input RGB image and prepare dual-scale normalized inputs
    const auto t_pre0 = std::chrono::steady_clock::now();
    QwenRgbImage src_rgb;
    if (!decode_rgb_from_memory(req.image_data, req.image_size, src_rgb) || src_rgb.width <= 0 || src_rgb.height <= 0)
    {
        err = "failed to decode input image (expected JPEG/PNG/WebP)";
        return false;
    }

    constexpr int W = 768;
    constexpr int H = 512;
    ncnn::Mat x_full = ncnn::Mat::from_pixels_resize(
        src_rgb.rgb.data(), ncnn::Mat::PIXEL_RGB, src_rgb.width, src_rgb.height, W, H);
    const float mean_vals[3] = {123.675f, 116.28f, 103.53f};
    const float norm_vals[3] = {1.f / 58.395f, 1.f / 57.12f, 1.f / 57.375f};
    x_full.substract_mean_normalize(mean_vals, norm_vals);
    ncnn::Mat x_half = resize_bilinear_align_corners(x_full, W / 2, H / 2);
    const auto t_pre1 = std::chrono::steady_clock::now();
    out.timings.preprocess_ms = elapsed_ms(t_pre0, t_pre1);

    // 2. Three-stage forward pass: bb_full -> bb_half -> decoder
    ncnn::Mat f1, f2, f3, f4, h1, h2, h3, h4, logits;
    {
        ncnn::Extractor ex = net_bb_full_.create_extractor();
        ex.input("in0", x_full);
        ex.input("in1", mf0_);
        ex.input("in2", mf1_);
        ex.input("in3", mf2_);
        ex.input("in4", mf3_);
        if (ex.extract("out0", f1) != 0 || ex.extract("out1", f2) != 0
            || ex.extract("out2", f3) != 0 || ex.extract("out3", f4) != 0)
        {
            err = "BiRefNet bb_full inference failed";
            return false;
        }
    }
    const auto t_bb1 = std::chrono::steady_clock::now();
    out.timings.bb_full_ms = elapsed_ms(t_pre1, t_bb1);

    {
        ncnn::Extractor ex = net_bb_half_.create_extractor();
        ex.input("in0", x_half);
        ex.input("in1", mh0_);
        ex.input("in2", mh1_);
        ex.input("in3", mh2_);
        ex.input("in4", mh3_);
        if (ex.extract("out0", h1) != 0 || ex.extract("out1", h2) != 0
            || ex.extract("out2", h3) != 0 || ex.extract("out3", h4) != 0)
        {
            err = "BiRefNet bb_half inference failed";
            return false;
        }
    }
    const auto t_bb2 = std::chrono::steady_clock::now();
    out.timings.bb_half_ms = elapsed_ms(t_bb1, t_bb2);

    {
        ncnn::Extractor ex = net_dec_.create_extractor();
        ex.input("in0", x_full);
        ex.input("in1", f1);
        ex.input("in2", f2);
        ex.input("in3", f3);
        ex.input("in4", f4);
        ex.input("in5", h1);
        ex.input("in6", h2);
        ex.input("in7", h3);
        ex.input("in8", h4);
        if (ex.extract("out0", logits) != 0 || logits.empty())
        {
            err = "BiRefNet decoder inference failed";
            return false;
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    out.timings.decoder_ms = elapsed_ms(t_bb2, t_dec1);

    // 3. Postprocess: sigmoid -> bilinear resize to original resolution -> composite & encode
    ncnn::Mat alpha_small(logits.w, logits.h, 1, static_cast<size_t>(4u));
    double fg_sum = 0.0;
    const int n_small = logits.w * logits.h;
    const float* logit_ptr = logits.channel(0);
    float* alpha_small_ptr = alpha_small.channel(0);
    for (int i = 0; i < n_small; i++)
    {
        const float a = 1.f / (1.f + std::exp(-logit_ptr[i]));
        alpha_small_ptr[i] = a;
        fg_sum += static_cast<double>(a);
    }
    out.foreground_ratio = n_small > 0 ? static_cast<float>(fg_sum / static_cast<double>(n_small)) : 0.0f;

    ncnn::Mat alpha_orig = (src_rgb.width == alpha_small.w && src_rgb.height == alpha_small.h)
        ? alpha_small
        : resize_bilinear_align_corners(alpha_small, src_rgb.width, src_rgb.height);

    const int orig_w = src_rgb.width;
    const int orig_h = src_rgb.height;
    const size_t npix = static_cast<size_t>(orig_w) * static_cast<size_t>(orig_h);
    const float* alpha_ptr = alpha_orig.channel(0);

    const std::string bg = to_lower_ascii(req.bg.empty() ? std::string("white") : req.bg);
    const bool transparent = (bg == "transparent");
    std::string fmt = to_lower_ascii(req.output_format);
    if (fmt.empty())
        fmt = transparent ? "png" : "jpeg";
    if (transparent && (fmt == "jpg" || fmt == "jpeg"))
        fmt = "png";

    if (transparent)
    {
        std::vector<uint8_t> rgba(npix * 4);
        for (size_t i = 0; i < npix; i++)
        {
            const float a = std::max(0.f, std::min(1.f, alpha_ptr[i]));
            rgba[i * 4 + 0] = src_rgb.rgb[i * 3 + 0];
            rgba[i * 4 + 1] = src_rgb.rgb[i * 3 + 1];
            rgba[i * 4 + 2] = src_rgb.rgb[i * 3 + 2];
            rgba[i * 4 + 3] = static_cast<uint8_t>(std::lround(a * 255.f));
        }
        if (!encode_pixels_to_memory(rgba.data(), orig_w, orig_h, 4, fmt, out.image_bytes))
        {
            err = "failed to encode transparent cutout image";
            return false;
        }
        out.content_type = (fmt == "webp") ? "image/webp" : "image/png";
    }
    else
    {
        std::vector<uint8_t> rgb_out(npix * 3);
        for (size_t i = 0; i < npix; i++)
        {
            const float a = std::max(0.f, std::min(1.f, alpha_ptr[i]));
            const float inv = 255.f * (1.f - a);
            for (int c = 0; c < 3; c++)
            {
                const float v = static_cast<float>(src_rgb.rgb[i * 3 + c]) * a + inv;
                rgb_out[i * 3 + c] = static_cast<uint8_t>(std::max(0, std::min(255, static_cast<int>(std::lround(v)))));
            }
        }
        if (!encode_pixels_to_memory(rgb_out.data(), orig_w, orig_h, 3, fmt, out.image_bytes))
        {
            err = "failed to encode white-background cutout image";
            return false;
        }
        out.content_type = (fmt == "png") ? "image/png" : "image/jpeg";
    }

    if (req.return_mask)
    {
        std::vector<uint8_t> mask_u8(npix);
        for (size_t i = 0; i < npix; i++)
        {
            const float a = std::max(0.f, std::min(1.f, alpha_ptr[i]));
            mask_u8[i] = static_cast<uint8_t>(std::lround(a * 255.f));
        }
        if (!encode_pixels_to_memory(mask_u8.data(), orig_w, orig_h, 1, "png", out.mask_bytes))
        {
            err = "failed to encode grayscale mask PNG";
            return false;
        }
    }

    out.width = orig_w;
    out.height = orig_h;
    const auto t_post1 = std::chrono::steady_clock::now();
    out.timings.postprocess_ms = elapsed_ms(t_dec1, t_post1);
    out.timings.total_ms = elapsed_ms(t_total0, t_post1);

    if (!config_.keep_resident)
        unload();

    log_message(LogLevel::Info, "cutout",
                "cutout %dx%d (%s, fg=%.4f) total=%.1fms (load=%.1f, pre=%.1f, bb_full=%.1f, bb_half=%.1f, dec=%.1f, post=%.1f)",
                orig_w, orig_h, out.content_type.c_str(), out.foreground_ratio,
                out.timings.total_ms, out.timings.load_ms, out.timings.preprocess_ms,
                out.timings.bb_full_ms, out.timings.bb_half_ms, out.timings.decoder_ms, out.timings.postprocess_ms);
    return true;
}

} // namespace qwenimage
