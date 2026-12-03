// High-performance Vulkan GPU custom layers for BiRefNet_dynamic:
//   1. VulkanMatMul           - 16x16 shared-memory tiled batched MatMul (2D/3D/4D, broadcast, transB)
//   2. VulkanExpandDims       - zero-copy 3D->4D VkMat unsqueeze
//   3. VulkanDeformableConv2D - 2-pass GPU deformable im2col + 16x16 shared-memory tiled GEMM

#include "birefnet_vulkan_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#if NCNN_VULKAN
#include "gpu.h"
#include "pipeline.h"
#endif

namespace qwenimage {

#if NCNN_VULKAN

namespace {

// Thread-safe SPIR-V compilation cache keyed by (shader_tag, fp16_storage, fp16_arithmetic)
// so 96 MatMul layers and 20 DeformableConv2D layers compile GLSL -> SPIR-V only once.
const std::vector<uint32_t>* get_cached_spirv(int tag, const char* glsl, const ncnn::Option& opt)
{
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::vector<uint32_t>> cache;

    const uint64_t key = (static_cast<uint64_t>(tag) << 8)
        | (opt.use_fp16_storage ? 1ULL : 0ULL)
        | (opt.use_fp16_arithmetic ? 2ULL : 0ULL)
        | (opt.use_bf16_storage ? 4ULL : 0ULL);

    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end())
        return &it->second;

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(glsl, opt, spirv) != 0)
        return nullptr;

    auto inserted = cache.emplace(key, std::move(spirv));
    return &inserted.first->second;
}

// ============================================================================
// 1. VulkanMatMul: 16x16 shared-memory tiled batched MatMul (2D/3D/4D)
// ============================================================================

static const char k_matmul_tiled_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer a_blob
{
    sfp a_data[];
};

layout(binding = 1) readonly buffer b_blob
{
    sfp b_data[];
};

layout(binding = 2) writeonly buffer top_blob
{
    sfp top_data[];
};

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int transB;
    int a_c;
    int a_d;
    int a_cstep;
    int b_c;
    int b_d;
    int b_cstep;
    int out_c;
    int out_d;
    int out_cstep;
} p;

shared float As[16][17];
shared float Bs[16][17];

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int gx = int(gl_GlobalInvocationID.x); // 0..N-1
    const int gy = int(gl_GlobalInvocationID.y); // 0..M-1
    const int batch = int(gl_WorkGroupID.z);     // 0..(out_c * out_d - 1)

    if (batch >= p.out_c * p.out_d)
        return;

    const int q = batch / p.out_d;
    const int z = batch - q * p.out_d;

    const int aq = (p.a_c == 1) ? 0 : q;
    const int az = (p.a_d == 1) ? 0 : z;
    const int bq = (p.b_c == 1) ? 0 : q;
    const int bz = (p.b_d == 1) ? 0 : z;

    const int a_base = aq * p.a_cstep + az * (p.M * p.K);
    const int b_base = bq * p.b_cstep + bz * (p.K * p.N);

    float sum = 0.0;

    for (int t = 0; t < p.K; t += 16)
    {
        const int a_col = t + lx;
        if (gy < p.M && a_col < p.K)
            As[ly][lx] = float(buffer_ld1(a_data, a_base + gy * p.K + a_col));
        else
            As[ly][lx] = 0.0;

        const int b_k = t + ly;
        if (b_k < p.K && gx < p.N)
        {
            const int b_off = (p.transB != 0) ? (gx * p.K + b_k) : (b_k * p.N + gx);
            Bs[ly][lx] = float(buffer_ld1(b_data, b_base + b_off));
        }
        else
        {
            Bs[ly][lx] = 0.0;
        }

        barrier();

        for (int k = 0; k < 16; k++)
        {
            sum += As[ly][k] * Bs[k][lx];
        }

        barrier();
    }

    if (gy < p.M && gx < p.N)
    {
        const int out_idx = q * p.out_cstep + z * (p.M * p.N) + gy * p.N + gx;
        buffer_st1(top_data, out_idx, afp(sum));
    }
}
)glsl";

class VulkanMatMul : public ncnn::Layer
{
public:
    VulkanMatMul()
        : transB_(0), pipeline_(nullptr)
    {
        one_blob_only = false;
        support_inplace = false;

        support_packing = false;
        support_bf16_storage = false;
        support_fp16_storage = false;
        support_int8_storage = false;

        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        transB_ = pd.get(0, 0);
        return 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;

        const auto* spirv = get_cached_spirv(1, k_matmul_tiled_shader, opt);
        if (!spirv)
            return -1;

        pipeline_ = new ncnn::Pipeline(vkdev);
        pipeline_->set_local_size_xyz(16, 16, 1);

        const int ret = pipeline_->create(
            spirv->data(), spirv->size() * sizeof(uint32_t),
            std::vector<ncnn::vk_specialization_type>());
        if (ret != 0)
        {
            delete pipeline_;
            pipeline_ = nullptr;
            return ret;
        }
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs,
                std::vector<ncnn::VkMat>& top_blobs,
                ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 2 || !pipeline_)
            return -1;

        const ncnn::VkMat& A = bottom_blobs[0];
        const ncnn::VkMat& B = bottom_blobs[1];
        if (A.elempack != 1 || B.elempack != 1)
            return -1;
        if (A.dims < 2 || B.dims < 2 || A.dims > 4 || B.dims > 4)
            return -1;

        const int M = A.h;
        const int K = A.w;
        const int N = transB_ ? B.h : B.w;
        const int BK = transB_ ? B.w : B.h;
        if (K != BK)
            return -1;

        const int a_d = (A.dims == 4) ? A.d : 1;
        const int a_c = (A.dims >= 3) ? A.c : 1;
        const int b_d = (B.dims == 4) ? B.d : 1;
        const int b_c = (B.dims >= 3) ? B.c : 1;

        const int out_dims = std::max(A.dims, B.dims);
        const int out_d = std::max(a_d, b_d);
        const int out_c = std::max(a_c, b_c);
        const size_t elemsize = A.elemsize;

        ncnn::VkMat& top_blob = top_blobs[0];
        if (out_dims == 2)
            top_blob.create(N, M, elemsize, 1, opt.blob_vkallocator);
        else if (out_dims == 3)
            top_blob.create(N, M, out_c, elemsize, 1, opt.blob_vkallocator);
        else
            top_blob.create(N, M, out_d, out_c, elemsize, 1, opt.blob_vkallocator);

        if (top_blob.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = A;
        bindings[1] = B;
        bindings[2] = top_blob;

        std::vector<ncnn::vk_constant_type> constants(13);
        constants[0].i = M;
        constants[1].i = N;
        constants[2].i = K;
        constants[3].i = transB_;
        constants[4].i = a_c;
        constants[5].i = a_d;
        constants[6].i = (A.dims >= 3) ? static_cast<int>(A.cstep) : 0;
        constants[7].i = b_c;
        constants[8].i = b_d;
        constants[9].i = (B.dims >= 3) ? static_cast<int>(B.cstep) : 0;
        constants[10].i = out_c;
        constants[11].i = out_d;
        constants[12].i = (out_dims >= 3) ? static_cast<int>(top_blob.cstep) : 0;

        ncnn::VkMat dispatcher;
        dispatcher.dims = 3;
        dispatcher.w = N;
        dispatcher.h = M;
        dispatcher.c = out_c * out_d;

        cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
        return 0;
    }

private:
    int transB_;
    ncnn::Pipeline* pipeline_;
};

// ============================================================================
// 2. VulkanExpandDims: zero-copy 3D->4D VkMat metadata reshape
// ============================================================================

class VulkanExpandDims : public ncnn::Layer
{
public:
    VulkanExpandDims()
    {
        one_blob_only = true;
        support_inplace = false;

        support_packing = false;
        support_bf16_storage = false;
        support_fp16_storage = false;
        support_int8_storage = false;

        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        axes_ = pd.get(3, ncnn::Mat());
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob,
                ncnn::VkMat& top_blob,
                ncnn::VkCompute&,
                const ncnn::Option&) const override
    {
        const int dims = bottom_blob.dims;
        const int outdims = dims + axes_.w;

        bool expand_w = false;
        bool expand_h = false;
        bool expand_d = false;
        bool expand_c = false;

        const int* axes_ptr = axes_;
        for (int i = 0; i < axes_.w; i++)
        {
            int axis = axes_ptr[i];
            if (axis < 0)
                axis = outdims + axis;

            if (outdims == 2)
            {
                if (axis == 0) expand_h = true;
                if (axis == 1) expand_w = true;
            }
            else if (outdims == 3)
            {
                if (axis == 0) expand_c = true;
                if (axis == 1) expand_h = true;
                if (axis == 2) expand_w = true;
            }
            else if (outdims == 4)
            {
                if (axis == 0) expand_c = true;
                if (axis == 1) expand_d = true;
                if (axis == 2) expand_h = true;
                if (axis == 3) expand_w = true;
            }
        }

        // Fast zero-copy path for BiRefNet's 3D [c, h, w] -> 4D [c, 1, h, w] (axes=[1])
        if (dims == 3 && outdims == 4 && expand_d && !expand_c && !expand_h && !expand_w)
        {
            top_blob = bottom_blob;
            top_blob.dims = 4;
            top_blob.d = 1;
            return 0;
        }

        if (dims == 2 && outdims == 3 && expand_c && !expand_h && !expand_w)
        {
            top_blob = bottom_blob;
            top_blob.dims = 3;
            top_blob.c = 1;
            top_blob.cstep = static_cast<size_t>(bottom_blob.w) * bottom_blob.h;
            return 0;
        }

        return -1;
    }

private:
    ncnn::Mat axes_;
};

// ============================================================================
// 3. VulkanDeformableConv2D: 2-pass GPU Deformable im2col + 16x16 tiled GEMM
// ============================================================================

// Pass 1: Each thread handles (p, kj) and loops over all in_c channels,
// computing offset/mask/bilinear weights ONCE per (p, kj) instead of in_c times.
static const char k_deform_im2col_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer bottom_blob
{
    sfp bottom_data[];
};

layout(binding = 1) readonly buffer offset_blob
{
    sfp offset_data[];
};

layout(binding = 2) readonly buffer mask_blob
{
    sfp mask_data[];
};

layout(binding = 3) writeonly buffer col_blob
{
    sfp col_data[];
};

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int in_c;
    int in_cstep;
    int out_w;
    int out_h;
    int off_cstep;
    int mask_cstep;
    int kernel_w;
    int kernel_h;
    int stride_w;
    int stride_h;
    int dilation_w;
    int dilation_h;
    int pad_left;
    int pad_top;
    int has_mask;
    int n0;
    int cur_n;
} p;

void main()
{
    const int pi = int(gl_GlobalInvocationID.x);
    const int kj = int(gl_GlobalInvocationID.y);
    const int kernel_size = p.kernel_w * p.kernel_h;

    if (pi >= p.cur_n || kj >= kernel_size)
        return;

    const int idx = p.n0 + pi;
    const int h_col = idx / p.out_w;
    const int w_col = idx - h_col * p.out_w;

    const int ki = kj / p.kernel_w;
    const int kjj = kj - ki * p.kernel_w;

    const int off_pos = h_col * p.out_w + w_col;
    const float offset_h = float(buffer_ld1(offset_data, (kj * 2) * p.off_cstep + off_pos));
    const float offset_w = float(buffer_ld1(offset_data, (kj * 2 + 1) * p.off_cstep + off_pos));
    const float mask_val = (p.has_mask != 0)
        ? float(buffer_ld1(mask_data, kj * p.mask_cstep + off_pos))
        : 1.0;

    const float h_im = float(h_col * p.stride_h - p.pad_top + ki * p.dilation_h) + offset_h;
    const float w_im = float(w_col * p.stride_w - p.pad_left + kjj * p.dilation_w) + offset_w;

    if (!(h_im > -1.0 && w_im > -1.0 && h_im < float(p.h) && w_im < float(p.w)))
    {
        for (int c_im = 0; c_im < p.in_c; c_im++)
        {
            const int col_idx = (c_im * kernel_size + kj) * p.cur_n + pi;
            buffer_st1(col_data, col_idx, afp(0.0));
        }
        return;
    }

    const int h_low = int(floor(h_im));
    const int w_low = int(floor(w_im));
    const int h_high = h_low + 1;
    const int w_high = w_low + 1;

    const float lh = h_im - float(h_low);
    const float lw = w_im - float(w_low);
    const float hh = 1.0 - lh;
    const float hw = 1.0 - lw;

    const bool v1_ok = (h_low >= 0 && w_low >= 0);
    const bool v2_ok = (h_low >= 0 && w_high <= p.w - 1);
    const bool v3_ok = (h_high <= p.h - 1 && w_low >= 0);
    const bool v4_ok = (h_high <= p.h - 1 && w_high <= p.w - 1);

    const float w1 = hh * hw * mask_val;
    const float w2 = hh * lw * mask_val;
    const float w3 = lh * hw * mask_val;
    const float w4 = lh * lw * mask_val;

    const int off1 = h_low * p.w + w_low;
    const int off2 = h_low * p.w + w_high;
    const int off3 = h_high * p.w + w_low;
    const int off4 = h_high * p.w + w_high;

    for (int c_im = 0; c_im < p.in_c; c_im++)
    {
        const int base = c_im * p.in_cstep;
        float val = 0.0;
        if (v1_ok) val += w1 * float(buffer_ld1(bottom_data, base + off1));
        if (v2_ok) val += w2 * float(buffer_ld1(bottom_data, base + off2));
        if (v3_ok) val += w3 * float(buffer_ld1(bottom_data, base + off3));
        if (v4_ok) val += w4 * float(buffer_ld1(bottom_data, base + off4));

        const int col_idx = (c_im * kernel_size + kj) * p.cur_n + pi;
        buffer_st1(col_data, col_idx, afp(val));
    }
}
)glsl";

// Pass 2: 16x16 shared-memory tiled GEMM: out[oc, n0 + pi] = sum_k W[oc, k] * col[k, pi] (+ bias)
static const char k_deform_gemm_shader[] = R"glsl(
#version 450

layout(binding = 0) readonly buffer weight_blob
{
    sfp weight_data[];
};

layout(binding = 1) readonly buffer col_blob
{
    sfp col_data[];
};

layout(binding = 2) readonly buffer bias_blob
{
    sfp bias_data[];
};

layout(binding = 3) writeonly buffer top_blob
{
    sfp top_data[];
};

layout(push_constant) uniform parameter
{
    int M;          // num_output
    int cur_n;      // tile width
    int K;          // in_c * kernel_h * kernel_w
    int n0;         // output pixel offset
    int out_cstep;
    int bias_term;
    int activation_type;
    float act_p0;
    float act_p1;
} p;

shared float Ws[16][17];
shared float Cs[16][17];

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int pi = int(gl_GlobalInvocationID.x); // 0..cur_n-1
    const int oc = int(gl_GlobalInvocationID.y); // 0..M-1

    float sum = (p.bias_term != 0 && oc < p.M)
        ? float(buffer_ld1(bias_data, oc))
        : 0.0;

    for (int t = 0; t < p.K; t += 16)
    {
        const int wk = t + lx;
        if (oc < p.M && wk < p.K)
            Ws[ly][lx] = float(buffer_ld1(weight_data, oc * p.K + wk));
        else
            Ws[ly][lx] = 0.0;

        const int ck = t + ly;
        if (ck < p.K && pi < p.cur_n)
            Cs[ly][lx] = float(buffer_ld1(col_data, ck * p.cur_n + pi));
        else
            Cs[ly][lx] = 0.0;

        barrier();

        for (int k = 0; k < 16; k++)
        {
            sum += Ws[ly][k] * Cs[k][lx];
        }

        barrier();
    }

    if (oc < p.M && pi < p.cur_n)
    {
        if (p.activation_type == 1)
            sum = max(sum, 0.0);
        else if (p.activation_type == 2)
            sum = sum > 0.0 ? sum : sum * p.act_p0;
        else if (p.activation_type == 3)
            sum = clamp(sum, p.act_p0, p.act_p1);
        else if (p.activation_type == 4)
            sum = 1.0 / (1.0 + exp(-sum));
        else if (p.activation_type == 5)
            sum = sum * tanh(log(1.0 + exp(sum)));
        else if (p.activation_type == 6)
            sum = sum * clamp(sum * p.act_p0 + p.act_p1, 0.0, 1.0);

        buffer_st1(top_data, oc * p.out_cstep + p.n0 + pi, afp(sum));
    }
}
)glsl";

class VulkanDeformableConv2D : public ncnn::Layer
{
public:
    VulkanDeformableConv2D()
        : pipeline_im2col_(nullptr), pipeline_gemm_(nullptr)
    {
        one_blob_only = false;
        support_inplace = false;

        support_packing = false;
        support_bf16_storage = false;
        support_fp16_storage = false;
        support_int8_storage = false;

        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        num_output_ = pd.get(0, 0);
        kernel_w_ = pd.get(1, 0);
        kernel_h_ = pd.get(11, kernel_w_);
        dilation_w_ = pd.get(2, 1);
        dilation_h_ = pd.get(12, dilation_w_);
        stride_w_ = pd.get(3, 1);
        stride_h_ = pd.get(13, stride_w_);
        pad_left_ = pd.get(4, 0);
        pad_right_ = pd.get(15, pad_left_);
        pad_top_ = pd.get(14, pad_left_);
        pad_bottom_ = pd.get(16, pad_top_);
        bias_term_ = pd.get(5, 0);
        weight_data_size_ = pd.get(6, 0);
        activation_type_ = pd.get(9, 0);
        activation_params_ = pd.get(10, ncnn::Mat());
        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        weight_data_ = mb.load(weight_data_size_, 0);
        if (weight_data_.empty())
            return -100;
        if (bias_term_)
        {
            bias_data_ = mb.load(num_output_, 1);
            if (bias_data_.empty())
                return -100;
        }
        return 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;

        const auto* spv_im2col = get_cached_spirv(2, k_deform_im2col_shader, opt);
        const auto* spv_gemm = get_cached_spirv(3, k_deform_gemm_shader, opt);
        if (!spv_im2col || !spv_gemm)
            return -1;

        pipeline_im2col_ = new ncnn::Pipeline(vkdev);
        pipeline_im2col_->set_local_size_xyz(16, 4, 1);
        if (pipeline_im2col_->create(
                spv_im2col->data(), spv_im2col->size() * sizeof(uint32_t),
                std::vector<ncnn::vk_specialization_type>()) != 0)
        {
            destroy_pipeline(opt);
            return -1;
        }

        pipeline_gemm_ = new ncnn::Pipeline(vkdev);
        pipeline_gemm_->set_local_size_xyz(16, 16, 1);
        if (pipeline_gemm_->create(
                spv_gemm->data(), spv_gemm->size() * sizeof(uint32_t),
                std::vector<ncnn::vk_specialization_type>()) != 0)
        {
            destroy_pipeline(opt);
            return -1;
        }

        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_im2col_;
        pipeline_im2col_ = nullptr;
        delete pipeline_gemm_;
        pipeline_gemm_ = nullptr;
        weight_data_gpu_.release();
        bias_data_gpu_.release();
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        ncnn::Option upload_opt = opt;
        upload_opt.use_packing_layout = false;
        upload_opt.use_fp16_packed = false;
        upload_opt.use_bf16_storage = false;
        upload_opt.use_bf16_packed = false;

        cmd.record_upload(weight_data_, weight_data_gpu_, upload_opt);
        if (weight_data_gpu_.empty())
            return -100;

        if (bias_term_)
        {
            cmd.record_upload(bias_data_, bias_data_gpu_, upload_opt);
        }
        else
        {
            ncnn::Mat dummy(1, static_cast<size_t>(4u));
            dummy[0] = 0.f;
            cmd.record_upload(dummy, bias_data_gpu_, upload_opt);
        }
        if (bias_data_gpu_.empty())
            return -100;

        if (opt.lightmode)
        {
            weight_data_.release();
            bias_data_.release();
        }
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs,
                std::vector<ncnn::VkMat>& top_blobs,
                ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() < 2 || !pipeline_im2col_ || !pipeline_gemm_)
            return -1;

        const ncnn::VkMat& bottom_blob = bottom_blobs[0];
        const ncnn::VkMat& offset = bottom_blobs[1];
        const bool has_mask = (bottom_blobs.size() == 3);
        const ncnn::VkMat& mask = has_mask ? bottom_blobs[2] : offset;

        if (bottom_blob.elempack != 1 || offset.elempack != 1 || mask.elempack != 1)
            return -1;

        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int in_c = bottom_blob.c;

        const int kernel_extent_w = dilation_w_ * (kernel_w_ - 1) + 1;
        const int kernel_extent_h = dilation_h_ * (kernel_h_ - 1) + 1;
        const int out_w = (w + pad_left_ + pad_right_ - kernel_extent_w) / stride_w_ + 1;
        const int out_h = (h + pad_top_ + pad_bottom_ - kernel_extent_h) / stride_h_ + 1;
        const int kernel_size = kernel_w_ * kernel_h_;
        const int K = in_c * kernel_size;
        const int N = out_w * out_h;
        const size_t elemsize = bottom_blob.elemsize;

        ncnn::VkMat& top_blob = top_blobs[0];
        top_blob.create(out_w, out_h, num_output_, elemsize, 1, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        // Tile N so workspace col stays bounded (~32-50 MB max even for 7x7 @ 128x192)
        const int tile_n = std::min(N, 4096);
        ncnn::VkMat col;
        col.create(tile_n, K, elemsize, 1, opt.workspace_vkallocator);
        if (col.empty())
            return -100;

        const float act_p0 = (activation_params_.w >= 1) ? activation_params_[0] : 0.f;
        const float act_p1 = (activation_params_.w >= 2) ? activation_params_[1] : 0.f;

        for (int n0 = 0; n0 < N; n0 += tile_n)
        {
            const int cur_n = std::min(tile_n, N - n0);

            // Pass 1: deformable im2col
            {
                std::vector<ncnn::VkMat> bindings(4);
                bindings[0] = bottom_blob;
                bindings[1] = offset;
                bindings[2] = mask;
                bindings[3] = col;

                std::vector<ncnn::vk_constant_type> constants(19);
                constants[0].i = w;
                constants[1].i = h;
                constants[2].i = in_c;
                constants[3].i = static_cast<int>(bottom_blob.cstep);
                constants[4].i = out_w;
                constants[5].i = out_h;
                constants[6].i = static_cast<int>(offset.cstep);
                constants[7].i = static_cast<int>(mask.cstep);
                constants[8].i = kernel_w_;
                constants[9].i = kernel_h_;
                constants[10].i = stride_w_;
                constants[11].i = stride_h_;
                constants[12].i = dilation_w_;
                constants[13].i = dilation_h_;
                constants[14].i = pad_left_;
                constants[15].i = pad_top_;
                constants[16].i = has_mask ? 1 : 0;
                constants[17].i = n0;
                constants[18].i = cur_n;

                ncnn::VkMat dispatcher;
                dispatcher.dims = 3;
                dispatcher.w = cur_n;
                dispatcher.h = kernel_size;
                dispatcher.c = 1;
                cmd.record_pipeline(pipeline_im2col_, bindings, constants, dispatcher);
            }

            // Pass 2: tiled GEMM
            {
                std::vector<ncnn::VkMat> bindings(4);
                bindings[0] = weight_data_gpu_;
                bindings[1] = col;
                bindings[2] = bias_data_gpu_;
                bindings[3] = top_blob;

                std::vector<ncnn::vk_constant_type> constants(9);
                constants[0].i = num_output_;
                constants[1].i = cur_n;
                constants[2].i = K;
                constants[3].i = n0;
                constants[4].i = static_cast<int>(top_blob.cstep);
                constants[5].i = bias_term_;
                constants[6].i = activation_type_;
                constants[7].f = act_p0;
                constants[8].f = act_p1;

                ncnn::VkMat dispatcher;
                dispatcher.dims = 3;
                dispatcher.w = cur_n;
                dispatcher.h = num_output_;
                dispatcher.c = 1;
                cmd.record_pipeline(pipeline_gemm_, bindings, constants, dispatcher);
            }
        }

        return 0;
    }

private:
    int num_output_ = 0;
    int kernel_w_ = 0;
    int kernel_h_ = 0;
    int dilation_w_ = 1;
    int dilation_h_ = 1;
    int stride_w_ = 1;
    int stride_h_ = 1;
    int pad_left_ = 0;
    int pad_right_ = 0;
    int pad_top_ = 0;
    int pad_bottom_ = 0;
    int bias_term_ = 0;
    int weight_data_size_ = 0;
    int activation_type_ = 0;
    ncnn::Mat activation_params_;
    ncnn::Mat weight_data_;
    ncnn::Mat bias_data_;

    ncnn::VkMat weight_data_gpu_;
    ncnn::VkMat bias_data_gpu_;
    ncnn::Pipeline* pipeline_im2col_;
    ncnn::Pipeline* pipeline_gemm_;
};

ncnn::Layer* vulkan_matmul_creator(void*) { return new VulkanMatMul; }
ncnn::Layer* vulkan_expanddims_creator(void*) { return new VulkanExpandDims; }
ncnn::Layer* vulkan_deformableconv2d_creator(void*) { return new VulkanDeformableConv2D; }

} // namespace

void register_birefnet_backbone_vulkan_ops(ncnn::Net& net)
{
    net.register_custom_layer("MatMul", vulkan_matmul_creator);
    net.register_custom_layer("ExpandDims", vulkan_expanddims_creator);
}

void register_birefnet_decoder_vulkan_ops(ncnn::Net& net)
{
    net.register_custom_layer("DeformableConv2D", vulkan_deformableconv2d_creator);
}

#else

void register_birefnet_backbone_vulkan_ops(ncnn::Net&) {}
void register_birefnet_decoder_vulkan_ops(ncnn::Net&) {}

#endif // NCNN_VULKAN

} // namespace qwenimage
