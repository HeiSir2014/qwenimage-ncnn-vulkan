#include "qwen_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "layer.h"
#include "layer_type.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace qwenimage {

bool qwen_sage_attention_enabled()
{
    const char* env = std::getenv("QWEN_NO_SAGE");
    if (env && env[0] != '\0' && std::strcmp(env, "0") != 0)
        return false;
    return true;
}

#if NCNN_VULKAN

static bool qwen_sage_prefill_enabled()
{
    const char* env = std::getenv("QWEN_NO_SAGE_PREFILL");
    if (env && env[0] != '\0' && std::strcmp(env, "0") != 0)
        return false;
    return true;
}

static std::mutex g_qwen_ops_pipe_mu;
static std::unordered_map<std::string, ncnn::Pipeline*> g_qwen_ops_pipe_cache;

static ncnn::Pipeline* get_or_build_qwen_pipe(
    const ncnn::VulkanDevice* vkdev,
    const ncnn::Option& opt,
    const char* tag,
    const char* glsl_src,
    const std::string& defs,
    int lx, int ly, int lz,
    const std::vector<ncnn::vk_specialization_type>& specs = {})
{
    char key_buf[256];
    std::snprintf(key_buf, sizeof(key_buf), "%p|%s|%s|%d|%d|%d|%d|%d|%d|%d|%d|%d",
        (const void*)vkdev, tag, defs.c_str(),
        int(opt.use_bf16_storage), int(opt.use_bf16_packed),
        int(opt.use_fp16_storage), int(opt.use_fp16_packed), int(opt.use_fp16_arithmetic),
        int(opt.use_int8_storage), lx, ly, lz);
    const std::string key(key_buf);

    {
        std::lock_guard<std::mutex> lock(g_qwen_ops_pipe_mu);
        auto it = g_qwen_ops_pipe_cache.find(key);
        if (it != g_qwen_ops_pipe_cache.end())
            return it->second;
    }

    std::string src(glsl_src);
    if (!defs.empty())
    {
        const size_t pos = src.find('\n');
        if (pos != std::string::npos)
            src.insert(pos + 1, defs);
    }

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(src.c_str(), opt, spirv) != 0)
        return nullptr;

    ncnn::Pipeline* pipe = new ncnn::Pipeline(vkdev);
    pipe->set_local_size_xyz(lx, ly, lz);
    if (pipe->create(spirv.data(), spirv.size() * 4, specs) != 0)
    {
        delete pipe;
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_qwen_ops_pipe_mu);
    auto [it, inserted] = g_qwen_ops_pipe_cache.emplace(key, pipe);
    if (!inserted)
    {
        delete pipe;
        return it->second;
    }
    return pipe;
}

void clear_qwen_ops_pipeline_cache()
{
    std::lock_guard<std::mutex> lock(g_qwen_ops_pipe_mu);
    for (auto& kv : g_qwen_ops_pipe_cache)
        delete kv.second;
    g_qwen_ops_pipe_cache.clear();
}

bool qwen_sage_attention_available(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    if (!vkdev || !opt.use_vulkan_compute || !qwen_sage_attention_enabled())
        return false;

    const bool int8_cm_ok = opt.use_cooperative_matrix
        && opt.use_bf16_storage
        && vkdev->info.support_VK_KHR_cooperative_matrix()
        && vkdev->info.support_cooperative_matrix()
        && vkdev->info.support_int8_storage()
        && vkdev->info.support_int8_arithmetic()
        && vkdev->info.support_bf16_storage()
        && vkdev->info.subgroup_size() == 32
        && (vkdev->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
        && (vkdev->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)
        && (vkdev->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_VOTE_BIT)
        && vkdev->info.max_shared_memory_size() >= 22528;

    if (!int8_cm_ok)
        return false;

    int cm_M = 0, cm_N = 0, cm_K = 0, cm_sg = 0;
    vkdev->info.get_optimal_cooperative_matrix_mnk(64, 128, 32,
        VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR,
        VK_SCOPE_SUBGROUP_KHR, cm_M, cm_N, cm_K, cm_sg);
    return cm_M == 16 && cm_N == 16 && cm_K == 32;
}

// ============================================================================
// 1. QwenAdaLNAffine: LayerNorm(no affine, eps=1e-6) * (1.0 + scale)
//    Inputs:  [0] x (W x H_packed, pack1 or pack4)
//             [1] scale (W x 1 broadcast pack1, OR W x H_packed matching x)
//    Output:  [0] out (same shape & elempack as x)
// ============================================================================

static const char* k_qwen_adaln_affine_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 1) readonly buffer s_blob { sfp s_data[]; };
layout (binding = 2) buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
    int scale_broadcast;
    float eps;
} p;

shared float sh_sum[256];
shared float sh_sq[256];

void main()
{
    const int row = int(gl_WorkGroupID.x);
    if (row >= p.H)
        return;

    const int tid = int(gl_LocalInvocationID.x); // 0..255
    const int base = row * p.W;

    float sum = 0.0;
    float sq = 0.0;
    for (int col = tid; col < p.W; col += 256)
    {
        const float v = float(buffer_ld1(x_data, base + col));
        sum += v;
        sq += v * v;
    }

    sh_sum[tid] = sum;
    sh_sq[tid] = sq;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            sh_sum[tid] += sh_sum[tid + stride];
            sh_sq[tid] += sh_sq[tid + stride];
        }
        barrier();
    }

    const float inv_w = 1.0 / float(p.W);
    const float mean = sh_sum[0] * inv_w;
    const float var = max(sh_sq[0] * inv_w - mean * mean, 0.0);
    const float inv_std = inversesqrt(var + p.eps);

    const int s_base = (p.scale_broadcast != 0) ? 0 : base;
    for (int col = tid; col < p.W; col += 256)
    {
        const float v = float(buffer_ld1(x_data, base + col));
        const float sc = float(buffer_ld1(s_data, s_base + col));
        const float y = ((v - mean) * inv_std) * (1.0 + sc);
        buffer_st1(out_data, base + col, afp(y));
    }
}
)GLSL";

static const char* k_qwen_adaln_affine_p4_bcast_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 1) readonly buffer s_blob { sfp s_data[]; };
layout (binding = 2) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
    int scale_broadcast;
    float eps;
} p;

shared vec4 sh_sum[256];
shared vec4 sh_sq[256];

void main()
{
    const int row = int(gl_WorkGroupID.x);
    if (row >= p.H)
        return;

    const int tid = int(gl_LocalInvocationID.x); // 0..255
    const int base = row * p.W;

    vec4 sum = vec4(0.0);
    vec4 sq = vec4(0.0);
    for (int col = tid; col < p.W; col += 256)
    {
        const vec4 v = vec4(buffer_ld4(x_data, base + col));
        sum += v;
        sq += v * v;
    }

    sh_sum[tid] = sum;
    sh_sq[tid] = sq;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            sh_sum[tid] += sh_sum[tid + stride];
            sh_sq[tid] += sh_sq[tid + stride];
        }
        barrier();
    }

    const float inv_w = 1.0 / float(p.W);
    const vec4 mean = sh_sum[0] * inv_w;
    const vec4 var = max(sh_sq[0] * inv_w - mean * mean, vec4(0.0));
    const vec4 inv_std = inversesqrt(var + vec4(p.eps));

    for (int col = tid; col < p.W; col += 256)
    {
        const vec4 v = vec4(buffer_ld4(x_data, base + col));
        const float sc = 1.0 + float(buffer_ld1(s_data, col));
        const vec4 y = ((v - mean) * inv_std) * sc;
        buffer_st4(out_data, base + col, afpvec4(y));
    }
}
)GLSL";

static const char* k_qwen_adaln_affine_p4_full_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 1) readonly buffer s_blob { sfpvec4 s_data[]; };
layout (binding = 2) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
    int scale_broadcast;
    float eps;
} p;

shared vec4 sh_sum[256];
shared vec4 sh_sq[256];

void main()
{
    const int row = int(gl_WorkGroupID.x);
    if (row >= p.H)
        return;

    const int tid = int(gl_LocalInvocationID.x);
    const int base = row * p.W;

    vec4 sum = vec4(0.0);
    vec4 sq = vec4(0.0);
    for (int col = tid; col < p.W; col += 256)
    {
        const vec4 v = vec4(buffer_ld4(x_data, base + col));
        sum += v;
        sq += v * v;
    }

    sh_sum[tid] = sum;
    sh_sq[tid] = sq;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            sh_sum[tid] += sh_sum[tid + stride];
            sh_sq[tid] += sh_sq[tid + stride];
        }
        barrier();
    }

    const float inv_w = 1.0 / float(p.W);
    const vec4 mean = sh_sum[0] * inv_w;
    const vec4 var = max(sh_sq[0] * inv_w - mean * mean, vec4(0.0));
    const vec4 inv_std = inversesqrt(var + vec4(p.eps));

    for (int col = tid; col < p.W; col += 256)
    {
        const vec4 v = vec4(buffer_ld4(x_data, base + col));
        const vec4 sc = vec4(1.0) + vec4(buffer_ld4(s_data, base + col));
        const vec4 y = ((v - mean) * inv_std) * sc;
        buffer_st4(out_data, base + col, afpvec4(y));
    }
}
)GLSL";

// ============================================================================
// 2. QwenAdaLNGate: residual + tanh(gate) * x
//    Inputs:  [0] residual, [1] x, [2] gate (W x 1 broadcast pack1, OR full)
// ============================================================================

static const char* k_qwen_adaln_gate_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer r_blob { sfp r_data[]; };
layout (binding = 1) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 2) readonly buffer g_blob { sfp g_data[]; };
layout (binding = 3) buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
    int gate_broadcast;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H)
        return;

    const int idx = row * p.W + col;
    const int gidx = (p.gate_broadcast != 0) ? col : idx;
    const float r = float(buffer_ld1(r_data, idx));
    const float x = float(buffer_ld1(x_data, idx));
    const float g = tanh(float(buffer_ld1(g_data, gidx)));
    buffer_st1(out_data, idx, afp(r + g * x));
}
)GLSL";

static const char* k_qwen_adaln_gate_p4_bcast_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer r_blob { sfpvec4 r_data[]; };
layout (binding = 1) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 2) readonly buffer g_blob { sfp g_data[]; };
layout (binding = 3) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
    int gate_broadcast;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H)
        return;

    const int idx = row * p.W + col;
    const vec4 r = vec4(buffer_ld4(r_data, idx));
    const vec4 x = vec4(buffer_ld4(x_data, idx));
    const float g = tanh(float(buffer_ld1(g_data, col)));
    buffer_st4(out_data, idx, afpvec4(r + g * x));
}
)GLSL";

static const char* k_qwen_adaln_gate_p4_full_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer r_blob { sfpvec4 r_data[]; };
layout (binding = 1) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 2) readonly buffer g_blob { sfpvec4 g_data[]; };
layout (binding = 3) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
    int gate_broadcast;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H)
        return;

    const int idx = row * p.W + col;
    const vec4 r = vec4(buffer_ld4(r_data, idx));
    const vec4 x = vec4(buffer_ld4(x_data, idx));
    const vec4 g = tanh(vec4(buffer_ld4(g_data, idx)));
    buffer_st4(out_data, idx, afpvec4(r + g * x));
}
)GLSL";

// ============================================================================
// 3. QwenSwiGLU: silu(gate) * up
// ============================================================================

static const char* k_qwen_swiglu_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer g_blob { sfp g_data[]; };
layout (binding = 1) readonly buffer u_blob { sfp u_data[]; };
layout (binding = 2) buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H)
        return;

    const int idx = row * p.W + col;
    const float g = float(buffer_ld1(g_data, idx));
    const float u = float(buffer_ld1(u_data, idx));
    const float s = (g < -88.0) ? 0.0 : (g / (1.0 + exp(-g)));
    buffer_st1(out_data, idx, afp(s * u));
}
)GLSL";

static const char* k_qwen_swiglu_p4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer g_blob { sfpvec4 g_data[]; };
layout (binding = 1) readonly buffer u_blob { sfpvec4 u_data[]; };
layout (binding = 2) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int W;
    int H;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int row = int(gl_GlobalInvocationID.y);
    if (col >= p.W || row >= p.H)
        return;

    const int idx = row * p.W + col;
    const vec4 g = vec4(buffer_ld4(g_data, idx));
    const vec4 u = vec4(buffer_ld4(u_data, idx));
    const vec4 s = g / (vec4(1.0) + exp(min(-g, vec4(88.0))));
    buffer_st4(out_data, idx, afpvec4(s * u));
}
)GLSL";

// ============================================================================
// 4. QwenSageAttention: Full INT8 16x16x32 Q@K^T + Smooth-K + P@V (kv_tile=64)
//    Supports arbitrary num_heads (32), head_dim=128, S_q != S_kv, and zero-copy
//    two-segment Prefix KV Cache (cache_k/v [S_p] + cur_k/v [S_q]).
// ============================================================================

static const char* k_qwen_sage_stats_kv_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer kc_blob { sfp kc_in[]; };
layout (binding = 1) readonly buffer vc_blob { sfp vc_in[]; };
layout (binding = 2) readonly buffer k_blob  { sfp k_in[]; };
layout (binding = 3) readonly buffer v_blob  { sfp v_in[]; };
layout (binding = 4) writeonly buffer k_mean_blob { float k_mean[]; };
layout (binding = 5) writeonly buffer v_sc_blob   { float v_sc[]; };

layout (push_constant) uniform parameter
{
    int H;
    int S_p;
    int S_q;
    int kc_cstep;
    int vc_cstep;
    int k_cstep;
    int v_cstep;
} p;

shared float sh_k[8][32];
shared float sh_v[8][32];

void main()
{
    const int head = int(gl_WorkGroupID.x);
    const int d_grp = int(gl_WorkGroupID.y); // 0..3 (32 channels per WG)
    const int lx = int(gl_LocalInvocationID.x); // 0..31
    const int ly = int(gl_LocalInvocationID.y); // 0..7
    const int d = d_grp * 32 + lx;
    if (head >= p.H || d >= 128)
        return;

    const int kcb = head * p.kc_cstep + d;
    const int vcb = head * p.vc_cstep + d;
    const int kb  = head * p.k_cstep  + d;
    const int vb  = head * p.v_cstep  + d;

    float ksum = 0.0;
    float vamax = 0.0;
    int r = ly;
    for (; r + 24 < p.S_p; r += 32)
    {
        ksum += float(buffer_ld1(kc_in, kcb + (r + 0) * 128));
        ksum += float(buffer_ld1(kc_in, kcb + (r + 8) * 128));
        ksum += float(buffer_ld1(kc_in, kcb + (r + 16) * 128));
        ksum += float(buffer_ld1(kc_in, kcb + (r + 24) * 128));
        vamax = max(vamax, abs(float(buffer_ld1(vc_in, vcb + (r + 0) * 128))));
        vamax = max(vamax, abs(float(buffer_ld1(vc_in, vcb + (r + 8) * 128))));
        vamax = max(vamax, abs(float(buffer_ld1(vc_in, vcb + (r + 16) * 128))));
        vamax = max(vamax, abs(float(buffer_ld1(vc_in, vcb + (r + 24) * 128))));
    }
    for (; r < p.S_p; r += 8)
    {
        ksum += float(buffer_ld1(kc_in, kcb + r * 128));
        vamax = max(vamax, abs(float(buffer_ld1(vc_in, vcb + r * 128))));
    }
    r = ly;
    for (; r + 24 < p.S_q; r += 32)
    {
        ksum += float(buffer_ld1(k_in, kb + (r + 0) * 128));
        ksum += float(buffer_ld1(k_in, kb + (r + 8) * 128));
        ksum += float(buffer_ld1(k_in, kb + (r + 16) * 128));
        ksum += float(buffer_ld1(k_in, kb + (r + 24) * 128));
        vamax = max(vamax, abs(float(buffer_ld1(v_in, vb + (r + 0) * 128))));
        vamax = max(vamax, abs(float(buffer_ld1(v_in, vb + (r + 8) * 128))));
        vamax = max(vamax, abs(float(buffer_ld1(v_in, vb + (r + 16) * 128))));
        vamax = max(vamax, abs(float(buffer_ld1(v_in, vb + (r + 24) * 128))));
    }
    for (; r < p.S_q; r += 8)
    {
        ksum += float(buffer_ld1(k_in, kb + r * 128));
        vamax = max(vamax, abs(float(buffer_ld1(v_in, vb + r * 128))));
    }

    sh_k[ly][lx] = ksum;
    sh_v[ly][lx] = vamax;
    barrier();

    if (ly == 0)
    {
        float tk = sh_k[0][lx] + sh_k[1][lx] + sh_k[2][lx] + sh_k[3][lx]
                 + sh_k[4][lx] + sh_k[5][lx] + sh_k[6][lx] + sh_k[7][lx];
        float tv = max(max(max(sh_v[0][lx], sh_v[1][lx]), max(sh_v[2][lx], sh_v[3][lx])),
                       max(max(sh_v[4][lx], sh_v[5][lx]), max(sh_v[6][lx], sh_v[7][lx])));
        const int out_idx = head * 128 + d;
        const float S_kv = max(float(p.S_p + p.S_q), 1.0);
        k_mean[out_idx] = tk / S_kv;
        v_sc[out_idx] = max(tv / 127.0, 1e-8);
    }
}
)GLSL";

static const char* k_qwen_sage_quant_q_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

// BF16 storage only (guarded by sage_ready_ / shape_ok with opt.use_bf16_storage):
// one 64-bit uvec2 load fetches 4 consecutive BF16 values and unpacks them exactly.
layout (binding = 0) readonly buffer q_in_blob { uvec2 q_in_v2[]; };
layout (binding = 1) writeonly buffer q_i8_blob { uint q_i8[]; };
layout (binding = 2) writeonly buffer q_sc_blob { float q_sc[]; };

layout (push_constant) uniform parameter
{
    int H;
    int S_q;
    int q_cstep;
    float attn_scale_log2e;
} p;

vec4 unpack_bf16x4(uvec2 u)
{
    return vec4(uintBitsToFloat((u.x & 0xFFFFu) << 16),
                uintBitsToFloat(u.x & 0xFFFF0000u),
                uintBitsToFloat((u.y & 0xFFFFu) << 16),
                uintBitsToFloat(u.y & 0xFFFF0000u));
}

void main()
{
    const int r = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    const int t = int(gl_LocalInvocationID.x); // 0..31 (4 dims per thread)
    if (r >= p.S_q || head >= p.H)
        return;

    const int d0 = t * 4;
    const int out_tok = head * p.S_q + r;
    const int qb = head * p.q_cstep + r * 128 + d0;

    const vec4 qv = unpack_bf16x4(q_in_v2[qb >> 2]);
    const float v0 = qv.x;
    const float v1 = qv.y;
    const float v2 = qv.z;
    const float v3 = qv.w;
    const float amax = subgroupMax(max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
    const float sc = max(amax / 127.0, 1e-8);
    const float inv = 1.0 / sc;
    const int q0 = clamp(int(round(v0 * inv)), -127, 127);
    const int q1 = clamp(int(round(v1 * inv)), -127, 127);
    const int q2 = clamp(int(round(v2 * inv)), -127, 127);
    const int q3 = clamp(int(round(v3 * inv)), -127, 127);
    q_i8[out_tok * 32 + t] = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8)
                           | ((uint(q2) & 0xFFu) << 16) | ((uint(q3) & 0xFFu) << 24);
    if (t == 0)
        q_sc[out_tok] = sc * p.attn_scale_log2e;
}
)GLSL";

static const char* k_qwen_sage_quant_kv_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

// BF16 storage only (guarded by sage_ready_ / shape_ok with opt.use_bf16_storage):
// one 64-bit uvec2 load fetches 4 consecutive BF16 values and unpacks them exactly.
layout (binding = 0) readonly buffer kc_blob { uvec2 kc_in_v2[]; };
layout (binding = 1) readonly buffer vc_blob { uvec2 vc_in_v2[]; };
layout (binding = 2) readonly buffer k_blob  { uvec2 k_in_v2[]; };
layout (binding = 3) readonly buffer v_blob  { uvec2 v_in_v2[]; };
layout (binding = 4) readonly buffer k_mean_blob { float k_mean[]; };
layout (binding = 5) readonly buffer v_sc_blob   { float v_sc[]; };
layout (binding = 6) writeonly buffer k_i8_blob  { uint k_i8[]; };
layout (binding = 7) writeonly buffer k_sc_blob  { float k_sc[]; };
layout (binding = 8) writeonly buffer v_i8_blob  { uint v_i8[]; };

layout (push_constant) uniform parameter
{
    int H;
    int S_p;
    int S_kv;
    int kc_cstep;
    int vc_cstep;
    int k_cstep;
    int v_cstep;
} p;

vec4 unpack_bf16x4(uvec2 u)
{
    return vec4(uintBitsToFloat((u.x & 0xFFFFu) << 16),
                uintBitsToFloat(u.x & 0xFFFF0000u),
                uintBitsToFloat((u.y & 0xFFFFu) << 16),
                uintBitsToFloat(u.y & 0xFFFF0000u));
}

void main()
{
    const int r = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    const int t = int(gl_LocalInvocationID.x); // 0..31
    if (r >= p.S_kv || head >= p.H)
        return;

    const int d0 = t * 4;
    const int out_tok = head * p.S_kv + r;
    const int stat_base = head * 128 + d0;
    const bool from_cache = (r < p.S_p);
    const int src_r = from_cache ? r : (r - p.S_p);

    // 1. Smooth-K + Quantize K token
    {
        float k0, k1, k2, k3;
        if (from_cache)
        {
            const int kb = head * p.kc_cstep + src_r * 128 + d0;
            const vec4 kv = unpack_bf16x4(kc_in_v2[kb >> 2]);
            k0 = kv.x;
            k1 = kv.y;
            k2 = kv.z;
            k3 = kv.w;
        }
        else
        {
            const int kb = head * p.k_cstep + src_r * 128 + d0;
            const vec4 kv = unpack_bf16x4(k_in_v2[kb >> 2]);
            k0 = kv.x;
            k1 = kv.y;
            k2 = kv.z;
            k3 = kv.w;
        }
        k0 -= k_mean[stat_base + 0];
        k1 -= k_mean[stat_base + 1];
        k2 -= k_mean[stat_base + 2];
        k3 -= k_mean[stat_base + 3];
        const float amax = subgroupMax(max(max(abs(k0), abs(k1)), max(abs(k2), abs(k3))));
        const float sc = max(amax / 127.0, 1e-8);
        const float inv = 1.0 / sc;
        const int q0 = clamp(int(round(k0 * inv)), -127, 127);
        const int q1 = clamp(int(round(k1 * inv)), -127, 127);
        const int q2 = clamp(int(round(k2 * inv)), -127, 127);
        const int q3 = clamp(int(round(k3 * inv)), -127, 127);
        k_i8[out_tok * 32 + t] = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8)
                               | ((uint(q2) & 0xFFu) << 16) | ((uint(q3) & 0xFFu) << 24);
        if (t == 0)
            k_sc[out_tok] = sc;
    }

    // 2. Per-channel INT8 Quantize V token
    {
        float v0, v1, v2, v3;
        if (from_cache)
        {
            const int vb = head * p.vc_cstep + src_r * 128 + d0;
            const vec4 vv = unpack_bf16x4(vc_in_v2[vb >> 2]);
            v0 = vv.x;
            v1 = vv.y;
            v2 = vv.z;
            v3 = vv.w;
        }
        else
        {
            const int vb = head * p.v_cstep + src_r * 128 + d0;
            const vec4 vv = unpack_bf16x4(v_in_v2[vb >> 2]);
            v0 = vv.x;
            v1 = vv.y;
            v2 = vv.z;
            v3 = vv.w;
        }
        const int vi0 = clamp(int(round(v0 / v_sc[stat_base + 0])), -127, 127);
        const int vi1 = clamp(int(round(v1 / v_sc[stat_base + 1])), -127, 127);
        const int vi2 = clamp(int(round(v2 / v_sc[stat_base + 2])), -127, 127);
        const int vi3 = clamp(int(round(v3 / v_sc[stat_base + 3])), -127, 127);
        v_i8[out_tok * 32 + t] = (uint(vi0) & 0xFFu) | ((uint(vi1) & 0xFFu) << 8)
                               | ((uint(vi2) & 0xFFu) << 16) | ((uint(vi3) & 0xFFu) << 24);
    }
}
)GLSL";

static const char* k_qwen_sage_fa_shader = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_bfloat16 : require

layout (binding = 0) readonly buffer q_i8_blob { uvec4 q_i8_v4[]; };
layout (binding = 1) readonly buffer q_sc_blob { float q_sc[]; };
layout (binding = 2) readonly buffer k_i8_blob { uvec4 k_i8_v4[]; };
layout (binding = 3) readonly buffer k_sc_blob { float k_sc[]; };
layout (binding = 4) readonly buffer v_i8_blob { uvec4 v_i8_v4[]; };
layout (binding = 5) readonly buffer v_sc_blob { float v_sc[]; };
layout (binding = 6) writeonly buffer o_blob { bfloat16_t o_data[]; };

layout (push_constant) uniform parameter
{
    int H;
    int S_q;
    int S_kv;
    int o_cstep;
    float sparse_tau;
} p;

shared uint KV_smem[64 * 32];
shared int S_i_smem[4 * 256];
shared float O_f_smem[4 * 256];
shared uint P_smem[4 * 16 * 16];
shared float Ks_smem[64];
shared float alpha_smem[4 * 16];
shared uint sg_active[4];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int q_block = int(gl_WorkGroupID.x) * 64;
    const int head = int(gl_WorkGroupID.y);
    if (q_block >= p.S_q || head >= p.H)
        return;

    const int q_sg_base = q_block + sg_id * 16;
    const int q_head_tok_base = head * p.S_q;
    const int kv_head_tok_base = head * p.S_kv;

    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q0;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q1;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q2;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q3;

    for (int i = 0; i < 4; ++i)
    {
        const int idx = tid + i * 128;
        const int r = idx >> 3;
        const int vc = idx & 7;
        const int gr = q_block + r;
        const uvec4 v = (gr < p.S_q) ? q_i8_v4[(q_head_tok_base + gr) * 8 + vc] : uvec4(0u);
        const int dst = r * 32 + vc * 4;
        KV_smem[dst + 0] = v.x;
        KV_smem[dst + 1] = v.y;
        KV_smem[dst + 2] = v.z;
        KV_smem[dst + 3] = v.w;
    }
    barrier();
    {
        const int local_r = sg_id * 16;
        coopMatLoad(q0, KV_smem, local_r * 32 + 0,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q1, KV_smem, local_r * 32 + 8,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q2, KV_smem, local_r * 32 + 16, 32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q3, KV_smem, local_r * 32 + 24, 32, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o0 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o1 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o2 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o3 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o4 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o5 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o6 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o7 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int my_row = lane >> 1;
    const int my_half = lane & 1;
    const int my_gr = q_sg_base + my_row;
    const float my_qsc = (my_gr < p.S_q) ? q_sc[q_head_tok_base + my_gr] : 0.0;
    float m_i = -1e30;
    float l_i = 0.0;

    const int sg_s_base = sg_id * 256;
    const int sg_p_base = sg_id * 256;
    const int sg_a_base = sg_id * 16;

    for (int kv_base = 0; kv_base < p.S_kv; kv_base += 64)
    {
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 kv = (gr < p.S_kv) ? k_i8_v4[(kv_head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = kv.x;
            KV_smem[dst + 1] = kv.y;
            KV_smem[dst + 2] = kv.z;
            KV_smem[dst + 3] = kv.w;
        }
        if (tid < 64)
        {
            const int gr = kv_base + tid;
            Ks_smem[tid] = (gr < p.S_kv) ? k_sc[kv_head_tok_base + gr] : 0.0;
        }
        barrier();

        float sc[32];
        for (int kh = 0; kh < 2; ++kh)
        {
            const int k_row0 = kh * 32;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s0 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s1 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> kb0, kb1;

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q0, kb0, s0);
            s1 = coopMatMulAdd(q0, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q1, kb0, s0);
            s1 = coopMatMulAdd(q1, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q2, kb0, s0);
            s1 = coopMatMulAdd(q2, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q3, kb0, s0);
            s1 = coopMatMulAdd(q3, kb1, s1);

            const int sc_off = kh * 16;
            coopMatStore(s0, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 0)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + c;
                    sc[sc_off + c] = (gc < p.S_kv) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + c]) : -1e30;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatStore(s1, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 1)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + 16 + c;
                    sc[sc_off + c] = (gc < p.S_kv) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + 16 + c]) : -1e30;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }

        float rmax = sc[0];
        for (int c = 1; c < 32; ++c) rmax = max(rmax, sc[c]);
        rmax = max(rmax, subgroupShuffleXor(rmax, 1));
        // Level 1 exact V-skip: when every valid row in this 64-row Q block satisfies
        // rmax < m_i - sparse_tau (log2 domain), exp2(S - m_i) < 2^-tau -> P_i8 is identically 0.
        if (p.sparse_tau > 0.0)
        {
            const bool row_act = (my_gr < p.S_q) && (m_i <= -1e20 || rmax >= m_i - p.sparse_tau);
            const uint sg_act = subgroupAny(row_act) ? 1u : 0u;
            if (lane == 0)
                sg_active[sg_id] = sg_act;
            barrier();
            if ((sg_active[0] | sg_active[1] | sg_active[2] | sg_active[3]) == 0u)
            {
                barrier();
                continue;
            }
        }
        const float m_new = max(m_i, rmax);
        const float alpha = exp2(m_i - m_new);
        float rsum = 0.0;
        const int p_row0 = sg_p_base + my_row * 16 + my_half * 4;
        for (int kh = 0; kh < 2; ++kh)
        {
            const int sc_off = kh * 16;
            const int p_u_base = p_row0 + kh * 8;
            for (int g = 0; g < 4; ++g)
            {
                const float p0 = exp2(sc[sc_off + g * 4 + 0] - m_new);
                const float p1 = exp2(sc[sc_off + g * 4 + 1] - m_new);
                const float p2 = exp2(sc[sc_off + g * 4 + 2] - m_new);
                const float p3 = exp2(sc[sc_off + g * 4 + 3] - m_new);
                rsum += (p0 + p1) + (p2 + p3);
                const uint q0 = uint(clamp(int(round(p0 * 127.0)), 0, 127));
                const uint q1 = uint(clamp(int(round(p1 * 127.0)), 0, 127));
                const uint q2 = uint(clamp(int(round(p2 * 127.0)), 0, 127));
                const uint q3 = uint(clamp(int(round(p3 * 127.0)), 0, 127));
                P_smem[p_u_base + g] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        rsum += subgroupShuffleXor(rsum, 1);
        l_i = l_i * alpha + rsum;
        m_i = m_new;
        if (my_half == 0)
            alpha_smem[sg_a_base + my_row] = alpha;
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

        if (subgroupAny(alpha < 0.999999))
        {
            #define RESCALE_O(O_MAT) \
                coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                for (int e = 0; e < 8; ++e) { \
                    const int li = lane + e * 32; \
                    O_f_smem[sg_s_base + li] *= alpha_smem[sg_a_base + (li >> 4)]; \
                } \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                coopMatLoad(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            RESCALE_O(o0) RESCALE_O(o1) RESCALE_O(o2) RESCALE_O(o3)
            RESCALE_O(o4) RESCALE_O(o5) RESCALE_O(o6) RESCALE_O(o7)
            #undef RESCALE_O
        }

        barrier();
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 vv = (gr < p.S_kv) ? v_i8_v4[(kv_head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = vv.x;
            KV_smem[dst + 1] = vv.y;
            KV_smem[dst + 2] = vv.z;
            KV_smem[dst + 3] = vv.w;
        }
        barrier();

        {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> pm0, pm1;
            coopMatLoad(pm0, P_smem, sg_p_base + 0, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(pm1, P_smem, sg_p_base + 8, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> vm;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
            #define PV_TILE(O_MAT, VOFF) \
                coopMatLoad(vm, KV_smem, (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm0, vm, coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0)); \
                coopMatLoad(vm, KV_smem, 32 * 32 + (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm1, vm, acc); \
                for (int e = 0; e < O_MAT.length(); ++e) O_MAT[e] += float(acc[e]);
            PV_TILE(o0, 0)  PV_TILE(o1, 4)  PV_TILE(o2, 8)  PV_TILE(o3, 12)
            PV_TILE(o4, 16) PV_TILE(o5, 20) PV_TILE(o6, 24) PV_TILE(o7, 28)
            #undef PV_TILE
        }
        barrier();
    }

    if (my_half == 0)
        alpha_smem[sg_a_base + my_row] = (l_i > 0.0) ? (1.0 / (127.0 * l_i)) : 0.0;
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    const int o_head_base = head * p.o_cstep;
    const int vsc_head_base = head * 128;
    #define STORE_O(O_MAT, DOFF) \
        coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; ++e) { \
            const int li = lane + e * 32; \
            const int r = li >> 4; \
            const int c = li & 15; \
            const int gr = q_sg_base + r; \
            if (gr < p.S_q) { \
                o_data[o_head_base + gr * 128 + (DOFF) + c] = bfloat16_t(O_f_smem[sg_s_base + li] * alpha_smem[sg_a_base + r] * v_sc[vsc_head_base + (DOFF) + c]); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    STORE_O(o0, 0) STORE_O(o1, 16) STORE_O(o2, 32) STORE_O(o3, 48)
    STORE_O(o4, 64) STORE_O(o5, 80) STORE_O(o6, 96) STORE_O(o7, 112)
    #undef STORE_O
}
)GLSL";

static const char* k_qwen_sage_fa_mask_shader = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_bfloat16 : require

layout (binding = 0) readonly buffer q_i8_blob { uvec4 q_i8_v4[]; };
layout (binding = 1) readonly buffer q_sc_blob { float q_sc[]; };
layout (binding = 2) readonly buffer k_i8_blob { uvec4 k_i8_v4[]; };
layout (binding = 3) readonly buffer k_sc_blob { float k_sc[]; };
layout (binding = 4) readonly buffer v_i8_blob { uvec4 v_i8_v4[]; };
layout (binding = 5) readonly buffer v_sc_blob { float v_sc[]; };
layout (binding = 6) writeonly buffer o_blob { bfloat16_t o_data[]; };
layout (binding = 7) readonly buffer mask_blob { sfp mask_data[]; };

layout (push_constant) uniform parameter
{
    int H;
    int S_q;
    int S_kv;
    int o_cstep;
    int mask_stride;
    float sparse_tau;
} p;

shared uint KV_smem[64 * 32];
shared int S_i_smem[4 * 256];
shared float O_f_smem[4 * 256];
shared uint P_smem[4 * 16 * 16];
shared float Ks_smem[64];
shared float alpha_smem[4 * 16];
shared uint sg_active[4];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int q_block = int(gl_WorkGroupID.x) * 64;
    const int head = int(gl_WorkGroupID.y);
    if (q_block >= p.S_q || head >= p.H)
        return;

    const int q_sg_base = q_block + sg_id * 16;
    const int q_head_tok_base = head * p.S_q;
    const int kv_head_tok_base = head * p.S_kv;

    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q0;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q1;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q2;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q3;

    for (int i = 0; i < 4; ++i)
    {
        const int idx = tid + i * 128;
        const int r = idx >> 3;
        const int vc = idx & 7;
        const int gr = q_block + r;
        const uvec4 v = (gr < p.S_q) ? q_i8_v4[(q_head_tok_base + gr) * 8 + vc] : uvec4(0u);
        const int dst = r * 32 + vc * 4;
        KV_smem[dst + 0] = v.x;
        KV_smem[dst + 1] = v.y;
        KV_smem[dst + 2] = v.z;
        KV_smem[dst + 3] = v.w;
    }
    barrier();
    {
        const int local_r = sg_id * 16;
        coopMatLoad(q0, KV_smem, local_r * 32 + 0,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q1, KV_smem, local_r * 32 + 8,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q2, KV_smem, local_r * 32 + 16, 32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q3, KV_smem, local_r * 32 + 24, 32, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o0 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o1 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o2 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o3 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o4 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o5 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o6 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o7 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int my_row = lane >> 1;
    const int my_half = lane & 1;
    const int my_gr = q_sg_base + my_row;
    const float my_qsc = (my_gr < p.S_q) ? q_sc[q_head_tok_base + my_gr] : 0.0;
    float m_i = -1e30;
    float l_i = 0.0;

    const int sg_s_base = sg_id * 256;
    const int sg_p_base = sg_id * 256;
    const int sg_a_base = sg_id * 16;

    for (int kv_base = 0; kv_base < p.S_kv; kv_base += 64)
    {
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 kv = (gr < p.S_kv) ? k_i8_v4[(kv_head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = kv.x;
            KV_smem[dst + 1] = kv.y;
            KV_smem[dst + 2] = kv.z;
            KV_smem[dst + 3] = kv.w;
        }
        if (tid < 64)
        {
            const int gr = kv_base + tid;
            Ks_smem[tid] = (gr < p.S_kv) ? k_sc[kv_head_tok_base + gr] : 0.0;
        }
        barrier();

        float sc[32];
        for (int kh = 0; kh < 2; ++kh)
        {
            const int k_row0 = kh * 32;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s0 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s1 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> kb0, kb1;

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q0, kb0, s0);
            s1 = coopMatMulAdd(q0, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q1, kb0, s0);
            s1 = coopMatMulAdd(q1, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q2, kb0, s0);
            s1 = coopMatMulAdd(q2, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q3, kb0, s0);
            s1 = coopMatMulAdd(q3, kb1, s1);

            const int sc_off = kh * 16;
            coopMatStore(s0, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 0)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + c;
                    float s = (gc < p.S_kv) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + c]) : -1e30;
                    if (gc < p.S_kv && my_gr < p.S_q)
                    {
                        const float mv = float(buffer_ld1(mask_data, my_gr * p.mask_stride + gc));
                        s += (mv < -1e4) ? -1e30 : (mv * 1.44269504);
                    }
                    sc[sc_off + c] = s;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatStore(s1, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 1)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + 16 + c;
                    float s = (gc < p.S_kv) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + 16 + c]) : -1e30;
                    if (gc < p.S_kv && my_gr < p.S_q)
                    {
                        const float mv = float(buffer_ld1(mask_data, my_gr * p.mask_stride + gc));
                        s += (mv < -1e4) ? -1e30 : (mv * 1.44269504);
                    }
                    sc[sc_off + c] = s;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }

        float rmax = sc[0];
        for (int c = 1; c < 32; ++c) rmax = max(rmax, sc[c]);
        rmax = max(rmax, subgroupShuffleXor(rmax, 1));
        // Level 1 exact V-skip: when every valid row in this 64-row Q block satisfies
        // rmax < m_i - sparse_tau (log2 domain), exp2(S - m_i) < 2^-tau -> P_i8 is identically 0.
        if (p.sparse_tau > 0.0)
        {
            const bool row_act = (my_gr < p.S_q) && (m_i <= -1e20 || rmax >= m_i - p.sparse_tau);
            const uint sg_act = subgroupAny(row_act) ? 1u : 0u;
            if (lane == 0)
                sg_active[sg_id] = sg_act;
            barrier();
            if ((sg_active[0] | sg_active[1] | sg_active[2] | sg_active[3]) == 0u)
            {
                barrier();
                continue;
            }
        }
        const float m_new = max(m_i, rmax);
        const float alpha = exp2(m_i - m_new);
        float rsum = 0.0;
        const int p_row0 = sg_p_base + my_row * 16 + my_half * 4;
        for (int kh = 0; kh < 2; ++kh)
        {
            const int sc_off = kh * 16;
            const int p_u_base = p_row0 + kh * 8;
            for (int g = 0; g < 4; ++g)
            {
                const float p0 = exp2(sc[sc_off + g * 4 + 0] - m_new);
                const float p1 = exp2(sc[sc_off + g * 4 + 1] - m_new);
                const float p2 = exp2(sc[sc_off + g * 4 + 2] - m_new);
                const float p3 = exp2(sc[sc_off + g * 4 + 3] - m_new);
                rsum += (p0 + p1) + (p2 + p3);
                const uint q0 = uint(clamp(int(round(p0 * 127.0)), 0, 127));
                const uint q1 = uint(clamp(int(round(p1 * 127.0)), 0, 127));
                const uint q2 = uint(clamp(int(round(p2 * 127.0)), 0, 127));
                const uint q3 = uint(clamp(int(round(p3 * 127.0)), 0, 127));
                P_smem[p_u_base + g] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        rsum += subgroupShuffleXor(rsum, 1);
        l_i = l_i * alpha + rsum;
        m_i = m_new;
        if (my_half == 0)
            alpha_smem[sg_a_base + my_row] = alpha;
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

        if (subgroupAny(alpha < 0.999999))
        {
            #define RESCALE_O(O_MAT) \
                coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                for (int e = 0; e < 8; ++e) { \
                    const int li = lane + e * 32; \
                    O_f_smem[sg_s_base + li] *= alpha_smem[sg_a_base + (li >> 4)]; \
                } \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                coopMatLoad(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            RESCALE_O(o0) RESCALE_O(o1) RESCALE_O(o2) RESCALE_O(o3)
            RESCALE_O(o4) RESCALE_O(o5) RESCALE_O(o6) RESCALE_O(o7)
            #undef RESCALE_O
        }

        barrier();
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 vv = (gr < p.S_kv) ? v_i8_v4[(kv_head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = vv.x;
            KV_smem[dst + 1] = vv.y;
            KV_smem[dst + 2] = vv.z;
            KV_smem[dst + 3] = vv.w;
        }
        barrier();

        {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> pm0, pm1;
            coopMatLoad(pm0, P_smem, sg_p_base + 0, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(pm1, P_smem, sg_p_base + 8, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> vm;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
            #define PV_TILE(O_MAT, VOFF) \
                coopMatLoad(vm, KV_smem, (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm0, vm, coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0)); \
                coopMatLoad(vm, KV_smem, 32 * 32 + (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm1, vm, acc); \
                for (int e = 0; e < O_MAT.length(); ++e) O_MAT[e] += float(acc[e]);
            PV_TILE(o0, 0)  PV_TILE(o1, 4)  PV_TILE(o2, 8)  PV_TILE(o3, 12)
            PV_TILE(o4, 16) PV_TILE(o5, 20) PV_TILE(o6, 24) PV_TILE(o7, 28)
            #undef PV_TILE
        }
        barrier();
    }

    if (my_half == 0)
        alpha_smem[sg_a_base + my_row] = (l_i > 0.0) ? (1.0 / (127.0 * l_i)) : 0.0;
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    const int o_head_base = head * p.o_cstep;
    const int vsc_head_base = head * 128;
    #define STORE_O(O_MAT, DOFF) \
        coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; ++e) { \
            const int li = lane + e * 32; \
            const int r = li >> 4; \
            const int c = li & 15; \
            const int gr = q_sg_base + r; \
            if (gr < p.S_q) { \
                o_data[o_head_base + gr * 128 + (DOFF) + c] = bfloat16_t(O_f_smem[sg_s_base + li] * alpha_smem[sg_a_base + r] * v_sc[vsc_head_base + (DOFF) + c]); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    STORE_O(o0, 0) STORE_O(o1, 16) STORE_O(o2, 32) STORE_O(o3, 48)
    STORE_O(o4, 64) STORE_O(o5, 80) STORE_O(o6, 96) STORE_O(o7, 112)
    #undef STORE_O
}
)GLSL";

// P2-3 Level 2: Per-64-token block mean vector & Cauchy-Schwarz bounding sphere (mean[128], norm, radius)
static const char* k_qwen_sage_block_bounds_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

layout (binding = 0) readonly buffer tok_i8_blob { uint tok_i8[]; };
layout (binding = 1) readonly buffer tok_sc_blob { float tok_sc[]; };
layout (binding = 2) writeonly buffer blk_mean_blob { float blk_mean[]; };
layout (binding = 3) writeonly buffer blk_meta_blob { float blk_meta[]; };

layout (push_constant) uniform parameter
{
    int H;
    int S;
    int num_blocks;
} p;

void main()
{
    const int blk = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    const int t = int(gl_LocalInvocationID.x); // 0..31 (4 dims per lane)
    if (blk >= p.num_blocks || head >= p.H)
        return;

    const int tok_start = blk * 64;
    const int tok_end = min(tok_start + 64, p.S);
    const int count = max(tok_end - tok_start, 1);
    const int head_tok_base = head * p.S;

    vec4 sum_v = vec4(0.0);
    for (int r = tok_start; r < tok_end; ++r)
    {
        const int gtok = head_tok_base + r;
        const float sc = tok_sc[gtok];
        const int w = int(tok_i8[gtok * 32 + t]);
        sum_v += vec4(
            float(bitfieldExtract(w, 0, 8)),
            float(bitfieldExtract(w, 8, 8)),
            float(bitfieldExtract(w, 16, 8)),
            float(bitfieldExtract(w, 24, 8))
        ) * sc;
    }
    const vec4 mu = sum_v * (1.0 / float(count));
    const int out_blk = head * p.num_blocks + blk;
    const int mbase = out_blk * 128 + t * 4;
    blk_mean[mbase + 0] = mu.x;
    blk_mean[mbase + 1] = mu.y;
    blk_mean[mbase + 2] = mu.z;
    blk_mean[mbase + 3] = mu.w;

    const float mu_norm2 = subgroupAdd(dot(mu, mu));
    const float mu_norm = sqrt(max(mu_norm2, 0.0));

    float max_rad2 = 0.0;
    for (int r = tok_start; r < tok_end; ++r)
    {
        const int gtok = head_tok_base + r;
        const float sc = tok_sc[gtok];
        const int w = int(tok_i8[gtok * 32 + t]);
        const vec4 v = vec4(
            float(bitfieldExtract(w, 0, 8)),
            float(bitfieldExtract(w, 8, 8)),
            float(bitfieldExtract(w, 16, 8)),
            float(bitfieldExtract(w, 24, 8))
        ) * sc;
        const vec4 dv = v - mu;
        const float d2 = subgroupAdd(dot(dv, dv));
        max_rad2 = max(max_rad2, d2);
    }

    if (t == 0)
    {
        blk_meta[out_blk * 2 + 0] = mu_norm;
        blk_meta[out_blk * 2 + 1] = sqrt(max(max_rad2, 0.0));
    }
}
)GLSL";

// P2-3 Level 2: Block-Sparse Full INT8 SageAttention with provable Cauchy-Schwarz pre-QK pruning
// Visits diagonal block first (then prefix + remaining blocks) so m_i peaks immediately;
// skips entire K-tiles before loading K or running Q@K^T when U(B_q, B_k) < min(m_i) - sparse_tau.
static const char* k_qwen_sage_fa_sparse_shader_p1 = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_bfloat16 : require

layout (binding = 0) readonly buffer q_i8_blob { uvec4 q_i8_v4[]; };
layout (binding = 1) readonly buffer q_sc_blob { float q_sc[]; };
layout (binding = 2) readonly buffer k_i8_blob { uvec4 k_i8_v4[]; };
layout (binding = 3) readonly buffer k_sc_blob { float k_sc[]; };
layout (binding = 4) readonly buffer v_i8_blob { uvec4 v_i8_v4[]; };
layout (binding = 5) readonly buffer v_sc_blob { float v_sc[]; };
layout (binding = 6) writeonly buffer o_blob { bfloat16_t o_data[]; };
layout (binding = 7) readonly buffer q_mean_blob { float q_mean[]; };
layout (binding = 8) readonly buffer q_meta_blob { float q_meta[]; };
layout (binding = 9) readonly buffer k_mean_blob { float k_mean[]; };
layout (binding = 10) readonly buffer k_meta_blob { float k_meta[]; };

layout (push_constant) uniform parameter
{
    int H;
    int S_q;
    int S_kv;
    int o_cstep;
    int S_p;
    int num_q_blocks;
    int num_kv_blocks;
    float sparse_tau;
} p;

shared uint KV_smem[64 * 32];
shared int S_i_smem[4 * 256];
shared float O_f_smem[4 * 256];
shared uint P_smem[4 * 16 * 16];
shared float Ks_smem[64];
shared float alpha_smem[4 * 16];
shared float Q_mu_smem[128];
shared float sg_dot[4];
shared float sg_min_m[4];
shared uint sg_active[4];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int q_blk_idx = int(gl_WorkGroupID.x);
    const int q_block = q_blk_idx * 64;
    const int head = int(gl_WorkGroupID.y);
    if (q_block >= p.S_q || head >= p.H)
        return;

    const int q_sg_base = q_block + sg_id * 16;
    const int q_head_tok_base = head * p.S_q;
    const int kv_head_tok_base = head * p.S_kv;
    const int q_blk_global = head * p.num_q_blocks + q_blk_idx;
    const int k_blk_head_base = head * p.num_kv_blocks;

    // Cache Q block mean vector [128] & bounding sphere in SMEM/registers
    Q_mu_smem[tid] = q_mean[q_blk_global * 128 + tid];
    const float q_mu_norm = q_meta[q_blk_global * 2 + 0];
    const float q_rad = q_meta[q_blk_global * 2 + 1];

    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q0;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q1;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q2;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q3;

    for (int i = 0; i < 4; ++i)
    {
        const int idx = tid + i * 128;
        const int r = idx >> 3;
        const int vc = idx & 7;
        const int gr = q_block + r;
        const uvec4 v = (gr < p.S_q) ? q_i8_v4[(q_head_tok_base + gr) * 8 + vc] : uvec4(0u);
        const int dst = r * 32 + vc * 4;
        KV_smem[dst + 0] = v.x;
        KV_smem[dst + 1] = v.y;
        KV_smem[dst + 2] = v.z;
        KV_smem[dst + 3] = v.w;
    }
    barrier();
    {
        const int local_r = sg_id * 16;
        coopMatLoad(q0, KV_smem, local_r * 32 + 0,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q1, KV_smem, local_r * 32 + 8,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q2, KV_smem, local_r * 32 + 16, 32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q3, KV_smem, local_r * 32 + 24, 32, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o0 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o1 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o2 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o3 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o4 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o5 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o6 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o7 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int my_row = lane >> 1;
    const int my_half = lane & 1;
    const int my_gr = q_sg_base + my_row;
    const float my_qsc = (my_gr < p.S_q) ? q_sc[q_head_tok_base + my_gr] : 0.0;
    float m_i = -1e30;
    float l_i = 0.0;

    const int sg_s_base = sg_id * 256;
    const int sg_p_base = sg_id * 256;
    const int sg_a_base = sg_id * 16;

    // Visit diagonal self-attention block first so m_i reaches its peak before distant blocks
    const int diag_blk = clamp((p.S_p + q_block) >> 6, 0, max(p.num_kv_blocks - 1, 0));

    for (int step = 0; step < p.num_kv_blocks; ++step)
    {
        const int kv_blk = (step == 0) ? diag_blk : ((step <= diag_blk) ? (step - 1) : step);
        const int kv_base = kv_blk * 64;

        // Level 2 Pre-QK Cauchy-Schwarz pruning (after diagonal block establishes m_i)
        if (step > 0 && p.sparse_tau > 0.0)
        {
            const int k_blk_global = k_blk_head_base + kv_blk;
            const float prod = Q_mu_smem[tid] * k_mean[k_blk_global * 128 + tid];
            const float sg_d = subgroupAdd(prod);
            const float row_m = (my_gr < p.S_q) ? m_i : 1e30;
            const float sg_m = subgroupMin(row_m);
            if (lane == 0)
            {
                sg_dot[sg_id] = sg_d;
                sg_min_m[sg_id] = sg_m;
            }
            barrier();
            const float mu_dot = (sg_dot[0] + sg_dot[1]) + (sg_dot[2] + sg_dot[3]);
            const float min_m_wg = min(min(sg_min_m[0], sg_min_m[1]), min(sg_min_m[2], sg_min_m[3]));
            const float k_mu_norm = k_meta[k_blk_global * 2 + 0];
            const float k_rad = k_meta[k_blk_global * 2 + 1];
            const float ub = mu_dot + q_mu_norm * k_rad + q_rad * k_mu_norm + q_rad * k_rad;
            if (min_m_wg > -1e20 && ub < min_m_wg - p.sparse_tau)
            {
                barrier();
                continue;
            }
            barrier();
        }
)GLSL";

static const char* k_qwen_sage_fa_sparse_shader_p2 = R"GLSL(
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 kv = (gr < p.S_kv) ? k_i8_v4[(kv_head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = kv.x;
            KV_smem[dst + 1] = kv.y;
            KV_smem[dst + 2] = kv.z;
            KV_smem[dst + 3] = kv.w;
        }
        if (tid < 64)
        {
            const int gr = kv_base + tid;
            Ks_smem[tid] = (gr < p.S_kv) ? k_sc[kv_head_tok_base + gr] : 0.0;
        }
        barrier();

        float sc[32];
        for (int kh = 0; kh < 2; ++kh)
        {
            const int k_row0 = kh * 32;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s0 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s1 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> kb0, kb1;

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q0, kb0, s0);
            s1 = coopMatMulAdd(q0, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q1, kb0, s0);
            s1 = coopMatMulAdd(q1, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q2, kb0, s0);
            s1 = coopMatMulAdd(q2, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q3, kb0, s0);
            s1 = coopMatMulAdd(q3, kb1, s1);

            const int sc_off = kh * 16;
            coopMatStore(s0, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 0)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + c;
                    sc[sc_off + c] = (gc < p.S_kv) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + c]) : -1e30;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatStore(s1, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 1)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + 16 + c;
                    sc[sc_off + c] = (gc < p.S_kv) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + 16 + c]) : -1e30;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }

        float rmax = sc[0];
        for (int c = 1; c < 32; ++c) rmax = max(rmax, sc[c]);
        rmax = max(rmax, subgroupShuffleXor(rmax, 1));
        if (p.sparse_tau > 0.0)
        {
            const bool row_act = (my_gr < p.S_q) && (m_i <= -1e20 || rmax >= m_i - p.sparse_tau);
            const uint sg_act = subgroupAny(row_act) ? 1u : 0u;
            if (lane == 0)
                sg_active[sg_id] = sg_act;
            barrier();
            if ((sg_active[0] | sg_active[1] | sg_active[2] | sg_active[3]) == 0u)
            {
                barrier();
                continue;
            }
        }
        const float m_new = max(m_i, rmax);
        const float alpha = exp2(m_i - m_new);
        float rsum = 0.0;
        const int p_row0 = sg_p_base + my_row * 16 + my_half * 4;
        for (int kh = 0; kh < 2; ++kh)
        {
            const int sc_off = kh * 16;
            const int p_u_base = p_row0 + kh * 8;
            for (int g = 0; g < 4; ++g)
            {
                const float p0 = exp2(sc[sc_off + g * 4 + 0] - m_new);
                const float p1 = exp2(sc[sc_off + g * 4 + 1] - m_new);
                const float p2 = exp2(sc[sc_off + g * 4 + 2] - m_new);
                const float p3 = exp2(sc[sc_off + g * 4 + 3] - m_new);
                rsum += (p0 + p1) + (p2 + p3);
                const uint q0 = uint(clamp(int(round(p0 * 127.0)), 0, 127));
                const uint q1 = uint(clamp(int(round(p1 * 127.0)), 0, 127));
                const uint q2 = uint(clamp(int(round(p2 * 127.0)), 0, 127));
                const uint q3 = uint(clamp(int(round(p3 * 127.0)), 0, 127));
                P_smem[p_u_base + g] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        rsum += subgroupShuffleXor(rsum, 1);
        l_i = l_i * alpha + rsum;
        m_i = m_new;
        if (my_half == 0)
            alpha_smem[sg_a_base + my_row] = alpha;
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

        if (subgroupAny(alpha < 0.999999))
        {
            #define RESCALE_O(O_MAT) \
                coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                for (int e = 0; e < 8; ++e) { \
                    const int li = lane + e * 32; \
                    O_f_smem[sg_s_base + li] *= alpha_smem[sg_a_base + (li >> 4)]; \
                } \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                coopMatLoad(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            RESCALE_O(o0) RESCALE_O(o1) RESCALE_O(o2) RESCALE_O(o3)
            RESCALE_O(o4) RESCALE_O(o5) RESCALE_O(o6) RESCALE_O(o7)
            #undef RESCALE_O
        }

        barrier();
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 vv = (gr < p.S_kv) ? v_i8_v4[(kv_head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = vv.x;
            KV_smem[dst + 1] = vv.y;
            KV_smem[dst + 2] = vv.z;
            KV_smem[dst + 3] = vv.w;
        }
        barrier();

        {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> pm0, pm1;
            coopMatLoad(pm0, P_smem, sg_p_base + 0, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(pm1, P_smem, sg_p_base + 8, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> vm;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
            #define PV_TILE(O_MAT, VOFF) \
                coopMatLoad(vm, KV_smem, (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm0, vm, coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0)); \
                coopMatLoad(vm, KV_smem, 32 * 32 + (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm1, vm, acc); \
                for (int e = 0; e < O_MAT.length(); ++e) O_MAT[e] += float(acc[e]);
            PV_TILE(o0, 0)  PV_TILE(o1, 4)  PV_TILE(o2, 8)  PV_TILE(o3, 12)
            PV_TILE(o4, 16) PV_TILE(o5, 20) PV_TILE(o6, 24) PV_TILE(o7, 28)
            #undef PV_TILE
        }
        barrier();
    }

    if (my_half == 0)
        alpha_smem[sg_a_base + my_row] = (l_i > 0.0) ? (1.0 / (127.0 * l_i)) : 0.0;
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    const int o_head_base = head * p.o_cstep;
    const int vsc_head_base = head * 128;
    #define STORE_O(O_MAT, DOFF) \
        coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; ++e) { \
            const int li = lane + e * 32; \
            const int r = li >> 4; \
            const int c = li & 15; \
            const int gr = q_sg_base + r; \
            if (gr < p.S_q) { \
                o_data[o_head_base + gr * 128 + (DOFF) + c] = bfloat16_t(O_f_smem[sg_s_base + li] * alpha_smem[sg_a_base + r] * v_sc[vsc_head_base + (DOFF) + c]); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    STORE_O(o0, 0) STORE_O(o1, 16) STORE_O(o2, 32) STORE_O(o3, 48)
    STORE_O(o4, 64) STORE_O(o5, 80) STORE_O(o6, 96) STORE_O(o7, 112)
    #undef STORE_O
}
)GLSL";

// ============================================================================
// 5. QwenPrepV: Reshape(128,32,-1) + Permute(0=2)
//    in  2D [w=4096, h=T/4, pack4] or [w=4096, h=T, pack1]
//    out 3D [w=128, h=T, c=32, pack1] (head-major, for SDPA / QwenSageAttention)
// ============================================================================

static const char* k_qwen_prepv_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer in_blob { sfp in_data[]; };
layout (binding = 1) buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int in_pack4;
    int in_w;
    int out_cstep;
    int heads;
} p;

void main()
{
    const int hd = int(gl_GlobalInvocationID.x);
    const int token = int(gl_GlobalInvocationID.y);
    const int head = int(gl_GlobalInvocationID.z);
    if (hd >= 128 || token >= p.T || head >= p.heads)
        return;

    const int feature = head * 128 + hd;
    int in_idx;
    if (p.in_pack4 != 0)
        in_idx = (((token >> 2) * p.in_w + feature) * 4) + (token & 3);
    else
        in_idx = token * p.in_w + feature;

    const int out_idx = head * p.out_cstep + token * 128 + hd;
    buffer_cp1(out_data, out_idx, in_data, in_idx);
}
)GLSL";

// ============================================================================
// 6. QwenAttnUnpack: Permute(0=2) + Reshape(4096,-1)
//    in  3D [w=128, h=T, c=32, pack1]
//    out 2D [w=4096, h=T/4, pack4] (T%4==0 && use_packing_layout)
//        or [w=4096, h=T, pack1]
// ============================================================================

static const char* k_qwen_attn_unpack_p4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer in_blob { sfp in_data[]; };
layout (binding = 1) buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int in_cstep;
    int out_w;
} p;

void main()
{
    const int feature = int(gl_GlobalInvocationID.x);
    const int tg = int(gl_GlobalInvocationID.y);
    if (feature >= 4096 || tg >= (p.T >> 2))
        return;

    const int head = feature >> 7;
    const int hd = feature & 127;
    const int t0 = tg << 2;
    const int base = head * p.in_cstep + hd;
    const ivec4 si = ivec4(base + (t0 + 0) * 128,
                           base + (t0 + 1) * 128,
                           base + (t0 + 2) * 128,
                           base + (t0 + 3) * 128);
    const int out_idx = tg * p.out_w + feature;
    buffer_cp1to4(out_data, out_idx, in_data, si);
}
)GLSL";

static const char* k_qwen_attn_unpack_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer in_blob { sfp in_data[]; };
layout (binding = 1) buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int in_cstep;
    int out_w;
} p;

void main()
{
    const int hd = int(gl_GlobalInvocationID.x);
    const int token = int(gl_GlobalInvocationID.y);
    const int head = int(gl_GlobalInvocationID.z);
    if (hd >= 128 || token >= p.T || head >= 32)
        return;

    const int in_idx = head * p.in_cstep + token * 128 + hd;
    const int out_idx = token * p.out_w + head * 128 + hd;
    buffer_cp1(out_data, out_idx, in_data, in_idx);
}
)GLSL";

// ============================================================================
// 7. QwenPermuteRope: Permute(0=2) + RotaryEmbed(interleaved=1)
//    x   3D [w=128, h=32, c=T/4, pack4] or [w=128, h=32, c=T, pack1]
//    cos/sin 2D [w=64, h=T] pack1 or pack4 (packed along seqlen)
//    out 3D [w=128, h=T, c=32, pack1]
// ============================================================================

static const char* k_qwen_permute_rope_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 1) readonly buffer cos_blob { sfp cos_data[]; };
layout (binding = 2) readonly buffer sin_blob { sfp sin_data[]; };
layout (binding = 3) buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int x_pack4;
    int cos_pack4;
    int x_cstep;
    int out_cstep;
    int cache_w;
    int heads;
    int interleaved;
} p;

void main()
{
    const int pair = int(gl_GlobalInvocationID.x);
    const int token = int(gl_GlobalInvocationID.y);
    const int head = int(gl_GlobalInvocationID.z);
    if (pair >= 64 || token >= p.T || head >= p.heads)
        return;

    const int hd0 = (p.interleaved != 0) ? (pair * 2) : pair;
    const int hd1 = (p.interleaved != 0) ? (hd0 + 1) : (pair + 64);

    int x0_idx;
    int x1_idx;
    if (p.x_pack4 != 0)
    {
        const int base = (token >> 2) * p.x_cstep + head * 128;
        x0_idx = (base + hd0) * 4 + (token & 3);
        x1_idx = (base + hd1) * 4 + (token & 3);
    }
    else
    {
        const int base = token * p.x_cstep + head * 128;
        x0_idx = base + hd0;
        x1_idx = base + hd1;
    }

    const int cw = (p.interleaved == 0 && p.cache_w == 128) ? 64 : 0;
    int cache_idx0;
    int cache_idx1;
    if (p.cos_pack4 != 0)
    {
        const int row_base = (token >> 2) * p.cache_w;
        cache_idx0 = (row_base + pair) * 4 + (token & 3);
        cache_idx1 = (row_base + pair + cw) * 4 + (token & 3);
    }
    else
    {
        const int row_base = token * p.cache_w;
        cache_idx0 = row_base + pair;
        cache_idx1 = row_base + pair + cw;
    }

    const float x0 = float(buffer_ld1(x_data, x0_idx));
    const float x1 = float(buffer_ld1(x_data, x1_idx));
    const float c0 = float(buffer_ld1(cos_data, cache_idx0));
    const float s0 = float(buffer_ld1(sin_data, cache_idx0));
    const float c1 = (cw != 0) ? float(buffer_ld1(cos_data, cache_idx1)) : c0;
    const float s1 = (cw != 0) ? float(buffer_ld1(sin_data, cache_idx1)) : s0;
    const float y0 = x0 * c0 - x1 * s0;
    const float y1 = x0 * s1 + x1 * c1;

    const int out_base = head * p.out_cstep + token * 128;
    buffer_st1(out_data, out_base + hd0, afp(y0));
    buffer_st1(out_data, out_base + hd1, afp(y1));
}
)GLSL";

#endif // NCNN_VULKAN

// ============================================================================
// Layer implementations
// ============================================================================

class QwenAdaLNAffine : public ncnn::Layer
{
public:
    QwenAdaLNAffine()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_packing = false;
        support_vulkan_packing = true;
        support_bf16_storage = false;
        support_fp16_storage = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        eps_ = pd.get(1, 1e-6f);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 2)
            return -1;
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& s = bottom_blobs[1];
        if (x.dims != 2 || s.dims != 2 || x.w <= 0 || x.h <= 0 || s.w != x.w
            || x.elempack != 1 || s.elempack != 1 || x.elemsize != 4u || s.elemsize != 4u
            || (s.h != 1 && s.h != x.h))
            return -1;
        ncnn::Mat& out = top_blobs[0];
        out.create(x.w, x.h, x.elemsize, opt.blob_allocator);
        if (out.empty())
            return -100;
        const bool bcast = (s.h == 1);
        for (int r = 0; r < x.h; ++r)
        {
            const float* xp = x.row(r);
            const float* sp = bcast ? s.row(0) : s.row(r);
            float* op = out.row(r);
            double sum = 0.0;
            for (int c = 0; c < x.w; ++c) sum += xp[c];
            const float mean = static_cast<float>(sum / x.w);
            double sq = 0.0;
            for (int c = 0; c < x.w; ++c) { const double d = xp[c] - mean; sq += d * d; }
            const float inv_std = 1.0f / std::sqrt(static_cast<float>(sq / x.w) + eps_);
            for (int c = 0; c < x.w; ++c) op[c] = (xp[c] - mean) * inv_std * (1.0f + sp[c]);
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        pipe_p1_ = get_or_build_qwen_pipe(vkdev, opt, "adaln_aff_p1_v2", k_qwen_adaln_affine_p1_shader, "", 256, 1, 1);
        pipe_p4_bcast_ = get_or_build_qwen_pipe(vkdev, opt, "adaln_aff_p4b_v2", k_qwen_adaln_affine_p4_bcast_shader, "", 256, 1, 1);
        pipe_p4_full_ = get_or_build_qwen_pipe(vkdev, opt, "adaln_aff_p4f_v2", k_qwen_adaln_affine_p4_full_shader, "", 256, 1, 1);
        return (pipe_p1_ && pipe_p4_bcast_ && pipe_p4_full_) ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_p1_ = nullptr;
        pipe_p4_bcast_ = nullptr;
        pipe_p4_full_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 2)
            return -1;
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& s = bottom_blobs[1];
        if (x.dims != 2 || s.dims != 2 || x.w <= 0 || x.h <= 0 || s.w != x.w
            || (x.elempack != 1 && x.elempack != 4))
            return -1;
        const bool s_bcast = (s.h == 1 && s.elempack == 1);
        if (!s_bcast && (s.h != x.h || s.elempack != x.elempack))
            return -1;
        if ((x.elemsize / x.elempack) != (s.elemsize / s.elempack))
            return -1;

        ncnn::VkMat& out = top_blobs[0];
        out.create(x.w, x.h, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        ncnn::Pipeline* pipe = nullptr;
        if (x.elempack == 4)
            pipe = s_bcast ? pipe_p4_bcast_ : pipe_p4_full_;
        else
            pipe = pipe_p1_;

        std::vector<ncnn::VkMat> bindings = {x, s, out};
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = x.w;
        constants[1].i = x.h;
        constants[2].i = s_bcast ? 1 : 0;
        constants[3].f = eps_;

        ncnn::VkMat dispatcher;
        dispatcher.w = x.h * 256;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }

private:
    ncnn::Pipeline* pipe_p1_ = nullptr;
    ncnn::Pipeline* pipe_p4_bcast_ = nullptr;
    ncnn::Pipeline* pipe_p4_full_ = nullptr;
#endif
    float eps_ = 1e-6f;
};

class QwenAdaLNGate : public ncnn::Layer
{
public:
    QwenAdaLNGate()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_packing = false;
        support_vulkan_packing = true;
        support_bf16_storage = false;
        support_fp16_storage = false;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 3)
            return -1;
        const ncnn::Mat& r = bottom_blobs[0];
        const ncnn::Mat& x = bottom_blobs[1];
        const ncnn::Mat& g = bottom_blobs[2];
        if (r.dims != 2 || x.dims != 2 || g.dims != 2 || x.w <= 0 || x.h <= 0
            || r.w != x.w || r.h != x.h || g.w != x.w
            || r.elempack != 1 || x.elempack != 1 || g.elempack != 1
            || r.elemsize != 4u || x.elemsize != 4u || g.elemsize != 4u
            || (g.h != 1 && g.h != x.h))
            return -1;
        ncnn::Mat& out = top_blobs[0];
        out.create(x.w, x.h, x.elemsize, opt.blob_allocator);
        if (out.empty())
            return -100;
        const bool bcast = (g.h == 1);
        for (int row = 0; row < x.h; ++row)
        {
            const float* rp = r.row(row);
            const float* xp = x.row(row);
            const float* gp = bcast ? g.row(0) : g.row(row);
            float* op = out.row(row);
            for (int c = 0; c < x.w; ++c)
                op[c] = rp[c] + std::tanh(gp[c]) * xp[c];
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        pipe_p1_ = get_or_build_qwen_pipe(vkdev, opt, "adaln_gate_p1_v2", k_qwen_adaln_gate_p1_shader, "", 256, 1, 1);
        pipe_p4_bcast_ = get_or_build_qwen_pipe(vkdev, opt, "adaln_gate_p4b", k_qwen_adaln_gate_p4_bcast_shader, "", 256, 1, 1);
        pipe_p4_full_ = get_or_build_qwen_pipe(vkdev, opt, "adaln_gate_p4f", k_qwen_adaln_gate_p4_full_shader, "", 256, 1, 1);
        return (pipe_p1_ && pipe_p4_bcast_ && pipe_p4_full_) ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_p1_ = nullptr;
        pipe_p4_bcast_ = nullptr;
        pipe_p4_full_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 3)
            return -1;
        const ncnn::VkMat& r = bottom_blobs[0];
        const ncnn::VkMat& x = bottom_blobs[1];
        const ncnn::VkMat& g = bottom_blobs[2];
        if (r.dims != 2 || x.dims != 2 || g.dims != 2 || x.w <= 0 || x.h <= 0
            || r.w != x.w || r.h != x.h || r.elempack != x.elempack || r.elemsize != x.elemsize
            || g.w != x.w || (x.elempack != 1 && x.elempack != 4))
            return -1;
        const bool g_bcast = (g.h == 1 && g.elempack == 1);
        if (!g_bcast && (g.h != x.h || g.elempack != x.elempack))
            return -1;
        if ((x.elemsize / x.elempack) != (g.elemsize / g.elempack))
            return -1;

        ncnn::VkMat& out = top_blobs[0];
        out.create(x.w, x.h, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        ncnn::Pipeline* pipe = nullptr;
        if (x.elempack == 4)
            pipe = g_bcast ? pipe_p4_bcast_ : pipe_p4_full_;
        else
            pipe = pipe_p1_;

        std::vector<ncnn::VkMat> bindings = {r, x, g, out};
        std::vector<ncnn::vk_constant_type> constants(3);
        constants[0].i = x.w;
        constants[1].i = x.h;
        constants[2].i = g_bcast ? 1 : 0;

        ncnn::VkMat dispatcher;
        dispatcher.w = x.w;
        dispatcher.h = x.h;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }

private:
    ncnn::Pipeline* pipe_p1_ = nullptr;
    ncnn::Pipeline* pipe_p4_bcast_ = nullptr;
    ncnn::Pipeline* pipe_p4_full_ = nullptr;
#endif
};

class QwenSwiGLU : public ncnn::Layer
{
public:
    QwenSwiGLU()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_packing = false;
        support_vulkan_packing = true;
        support_bf16_storage = false;
        support_fp16_storage = false;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 2)
            return -1;
        const ncnn::Mat& g = bottom_blobs[0];
        const ncnn::Mat& u = bottom_blobs[1];
        if (g.dims != 2 || u.dims != 2 || g.w <= 0 || g.h <= 0
            || u.w != g.w || u.h != g.h
            || g.elempack != 1 || u.elempack != 1 || g.elemsize != 4u || u.elemsize != 4u)
            return -1;
        ncnn::Mat& out = top_blobs[0];
        out.create(g.w, g.h, g.elemsize, opt.blob_allocator);
        if (out.empty())
            return -100;
        for (int row = 0; row < g.h; ++row)
        {
            const float* gp = g.row(row);
            const float* up = u.row(row);
            float* op = out.row(row);
            for (int c = 0; c < g.w; ++c)
            {
                const float gv = gp[c];
                const float s = (gv < -88.0f) ? 0.0f : (gv / (1.0f + std::exp(-gv)));
                op[c] = s * up[c];
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        pipe_p1_ = get_or_build_qwen_pipe(vkdev, opt, "swiglu_p1_v2", k_qwen_swiglu_p1_shader, "", 256, 1, 1);
        pipe_p4_ = get_or_build_qwen_pipe(vkdev, opt, "swiglu_p4_v2", k_qwen_swiglu_p4_shader, "", 256, 1, 1);
        return (pipe_p1_ && pipe_p4_) ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_p1_ = nullptr;
        pipe_p4_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (bottom_blobs.size() != 2)
            return -1;
        const ncnn::VkMat& g = bottom_blobs[0];
        const ncnn::VkMat& u = bottom_blobs[1];
        if (g.dims != 2 || u.dims != 2 || g.w <= 0 || g.h <= 0
            || u.w != g.w || u.h != g.h
            || (g.elempack != 1 && g.elempack != 4)
            || u.elempack != g.elempack || u.elemsize != g.elemsize)
            return -1;
        ncnn::VkMat& out = top_blobs[0];
        out.create(g.w, g.h, g.elemsize, g.elempack, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        ncnn::Pipeline* pipe = (g.elempack == 4) ? pipe_p4_ : pipe_p1_;
        std::vector<ncnn::VkMat> bindings = {g, u, out};
        std::vector<ncnn::vk_constant_type> constants(2);
        constants[0].i = g.w;
        constants[1].i = g.h;

        ncnn::VkMat dispatcher;
        dispatcher.w = g.w;
        dispatcher.h = g.h;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }

private:
    ncnn::Pipeline* pipe_p1_ = nullptr;
    ncnn::Pipeline* pipe_p4_ = nullptr;
#endif
};

class QwenSageAttention : public ncnn::Layer
{
public:
    QwenSageAttention()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = true;
        fallback_sdpa_ = ncnn::create_layer(ncnn::LayerType::SDPA);
    }

#if NCNN_VULKAN
    bool sage_active() const { return sage_ready_; }
#endif

    ~QwenSageAttention() override
    {
        delete fallback_sdpa_;
        fallback_sdpa_ = nullptr;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        if (fallback_sdpa_)
        {
#if NCNN_VULKAN
            // Layer_final drops its Vulkan impl during load_param when vkdev is unset.
            if (vkdev)
                fallback_sdpa_->vkdev = vkdev;
#endif
            return fallback_sdpa_->load_param(pd);
        }
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        if (fallback_sdpa_)
            return fallback_sdpa_->forward(bottom_blobs, top_blobs, opt);
        return -1;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (fallback_sdpa_)
        {
            fallback_sdpa_->vkdev = vkdev;
            if (fallback_sdpa_->create_pipeline(opt) != 0)
                return -1;
        }
        if (!qwen_sage_attention_available(vkdev, opt))
            return 0;

        pipe_stats_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_sage_stats", k_qwen_sage_stats_kv_shader, "", 32, 8, 1);
        pipe_quant_q_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_sage_qq", k_qwen_sage_quant_q_shader, "", 32, 1, 1);
        pipe_quant_kv_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_sage_qkv", k_qwen_sage_quant_kv_shader, "", 32, 1, 1);
        pipe_fa_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_sage_fa_v2", k_qwen_sage_fa_shader, "", 128, 1, 1);
        pipe_fa_mask_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_sage_fa_mask_v2", k_qwen_sage_fa_mask_shader, "", 128, 1, 1);
        pipe_bounds_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_sage_bounds", k_qwen_sage_block_bounds_shader, "", 32, 1, 1);
        const std::string fa_sparse_src = std::string(k_qwen_sage_fa_sparse_shader_p1) + k_qwen_sage_fa_sparse_shader_p2;
        pipe_fa_sparse_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_sage_fa_sparse", fa_sparse_src.c_str(), "", 128, 1, 1);

        if (pipe_stats_ && pipe_quant_q_ && pipe_quant_kv_ && pipe_fa_ && pipe_fa_mask_)
        {
            sage_ready_ = true;
            static std::once_flag logged_once;
            std::call_once(logged_once, [&]() {
                fprintf(stderr, "[QwenSageAttention] Full INT8 16x16x32 CoopMat (Smooth-K + P@V, kv_tile=64, BlockSparse=%s) ACTIVE\n",
                    (pipe_bounds_ && pipe_fa_sparse_) ? "L1+L2" : "L1");
            });
        }
        return 0;
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        pipe_stats_ = nullptr;
        pipe_quant_q_ = nullptr;
        pipe_quant_kv_ = nullptr;
        pipe_fa_ = nullptr;
        pipe_fa_mask_ = nullptr;
        pipe_bounds_ = nullptr;
        pipe_fa_sparse_ = nullptr;
        sage_ready_ = false;
        if (fallback_sdpa_)
            return fallback_sdpa_->destroy_pipeline(opt);
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        // Fast SageAttention path applies when:
        //  - sage_ready_ is true
        //  - Q/K/V are 3D BF16 [128, S_q, H] (elempack=1)
        //  - mask (bottom_blobs[3]) is either the 1x1 zero-mask sentinel (denoise unmasked)
        //    or a 2D prefill mask [S_kv, S_q] with no prefix cache (S_p == 0, prefill)
        // Other cases (e.g. decode with real 2D mask) fall back cleanly to SDPA.
        const bool has_mask_sentinel = (bottom_blobs.size() >= 4
            && bottom_blobs[3].dims == 1 && bottom_blobs[3].w == 1);
        const ncnn::VkMat& q = bottom_blobs[0];
        const ncnn::VkMat& k = bottom_blobs[1];
        const ncnn::VkMat& v = bottom_blobs[2];

        const bool shape_ok = sage_ready_ && opt.use_bf16_storage
            && q.dims == 3 && k.dims == 3 && v.dims == 3
            && q.w == 128 && k.w == 128 && v.w == 128
            && q.c == k.c && q.c == v.c && q.c > 0
            && q.h == k.h && q.h == v.h && q.h > 0
            && q.elempack == 1 && k.elempack == 1 && v.elempack == 1
            && q.elemsize == 2u && k.elemsize == 2u && v.elemsize == 2u;

        if (!shape_ok)
            return fallback_sdpa_->forward(bottom_blobs, top_blobs, cmd, opt);

        const bool has_cache = (bottom_blobs.size() >= 6
            && !bottom_blobs[4].empty() && !bottom_blobs[5].empty()
            && bottom_blobs[4].dims == 3 && bottom_blobs[5].dims == 3
            && bottom_blobs[4].w == 128 && bottom_blobs[5].w == 128
            && bottom_blobs[4].c == q.c && bottom_blobs[5].c == q.c
            && bottom_blobs[4].h == bottom_blobs[5].h
            && bottom_blobs[4].elempack == 1 && bottom_blobs[5].elempack == 1
            && bottom_blobs[4].elemsize == 2u && bottom_blobs[5].elemsize == 2u);

        const int H = q.c;
        const int S_q = q.h;
        const int S_p = has_cache ? bottom_blobs[4].h : 0;
        const int S_kv = S_p + S_q;

        const bool use_prefill_mask = !has_mask_sentinel && !has_cache
            && pipe_fa_mask_ && qwen_sage_prefill_enabled()
            && bottom_blobs.size() >= 4
            && bottom_blobs[3].dims == 2
            && bottom_blobs[3].w == S_kv && bottom_blobs[3].h == S_q
            && bottom_blobs[3].elempack == 1 && bottom_blobs[3].elemsize == 2u;

        if (!has_mask_sentinel && !use_prefill_mask)
            return fallback_sdpa_->forward(bottom_blobs, top_blobs, cmd, opt);

        const ncnn::VkMat& kc = has_cache ? bottom_blobs[4] : k;
        const ncnn::VkMat& vc = has_cache ? bottom_blobs[5] : v;

        ncnn::VkMat& out = top_blobs[0];
        out.create(128, S_q, H, (size_t)2u, 1, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        // Prefill with kv_cache=1 (S_p == 0): cache_k_out/cache_v_out are exactly K/V.
        // Alias the inputs directly (zero copy, zero extra allocation).
        if (!has_cache && bottom_blobs.size() >= 6 && top_blobs.size() >= 3)
        {
            top_blobs[1] = k;
            top_blobs[2] = v;
        }

        // Allocate lightweight temporary INT8 / scale workspaces in blob_vkallocator
        ncnn::VkMat k_mean, v_sc, q_i8, q_sc, k_i8, k_sc, v_i8;
        k_mean.create(H * 128, (size_t)4u, 1, opt.blob_vkallocator);
        v_sc.create(H * 128, (size_t)4u, 1, opt.blob_vkallocator);
        q_i8.create(H * S_q * 32, (size_t)4u, 1, opt.blob_vkallocator);
        q_sc.create(H * S_q, (size_t)4u, 1, opt.blob_vkallocator);
        k_i8.create(H * S_kv * 32, (size_t)4u, 1, opt.blob_vkallocator);
        k_sc.create(H * S_kv, (size_t)4u, 1, opt.blob_vkallocator);
        v_i8.create(H * S_kv * 32, (size_t)4u, 1, opt.blob_vkallocator);
        if (k_mean.empty() || v_sc.empty() || q_i8.empty() || q_sc.empty()
            || k_i8.empty() || k_sc.empty() || v_i8.empty())
            return -100;

        // Pass 1: Smooth-K mean + per-channel V scale across [S_p + S_q]
        {
            std::vector<ncnn::VkMat> b = {kc, vc, k, v, k_mean, v_sc};
            std::vector<ncnn::vk_constant_type> c(7);
            c[0].i = H;
            c[1].i = S_p;
            c[2].i = S_q;
            c[3].i = (int)kc.cstep;
            c[4].i = (int)vc.cstep;
            c[5].i = (int)k.cstep;
            c[6].i = (int)v.cstep;
            ncnn::VkMat d;
            d.w = H * 32;
            d.h = 4 * 8;
            d.c = 1;
            cmd.record_pipeline(pipe_stats_, b, c, d);
        }

        // Pass 2a: Quantize Q [H, S_q, 128]
        {
            std::vector<ncnn::VkMat> b = {q, q_i8, q_sc};
            std::vector<ncnn::vk_constant_type> c(4);
            c[0].i = H;
            c[1].i = S_q;
            c[2].i = (int)q.cstep;
            // (1 / sqrt(128)) * log2(e) = 0.088388347648 * 1.442695040889
            c[3].f = 0.127517427f;
            ncnn::VkMat d;
            d.w = S_q * 32;
            d.h = H;
            d.c = 1;
            cmd.record_pipeline(pipe_quant_q_, b, c, d);
        }

        // Pass 2b: Zero-copy two-segment Smooth-K & V INT8 quantize [H, S_p + S_q, 128]
        {
            std::vector<ncnn::VkMat> b = {kc, vc, k, v, k_mean, v_sc, k_i8, k_sc, v_i8};
            std::vector<ncnn::vk_constant_type> c(7);
            c[0].i = H;
            c[1].i = S_p;
            c[2].i = S_kv;
            c[3].i = (int)kc.cstep;
            c[4].i = (int)vc.cstep;
            c[5].i = (int)k.cstep;
            c[6].i = (int)v.cstep;
            ncnn::VkMat d;
            d.w = S_kv * 32;
            d.h = H;
            d.c = 1;
            cmd.record_pipeline(pipe_quant_kv_, b, c, d);
        }

        // Pass 3: Full INT8 16x16x32 FlashAttention (kv_tile=64) with opt-in Level 1+2 Block Sparsity.
        // Benchmarked on RTX 3060: 128-D hypersphere radii across 64 tokens make Cauchy-Schwarz
        // bounds conservative at 1K-1.5K, so default sparse_tau=0.0 (zero extra barriers/bounds overhead)
        // and allow opt-in via QWEN_SAGE_SPARSE_TAU=<log2_tau> (e.g. 12-16) for ultra-long sequences.
        float sparse_tau = 0.0f;
        if (const char* env_tau = std::getenv("QWEN_SAGE_SPARSE_TAU"))
        {
            if (env_tau[0] != '\0')
            {
                const float parsed = std::strtof(env_tau, nullptr);
                sparse_tau = (parsed > 0.0f) ? parsed : 0.0f;
            }
        }

        if (use_prefill_mask)
        {
            const ncnn::VkMat& mask = bottom_blobs[3];
            std::vector<ncnn::VkMat> b = {q_i8, q_sc, k_i8, k_sc, v_i8, v_sc, out, mask};
            std::vector<ncnn::vk_constant_type> c(6);
            c[0].i = H;
            c[1].i = S_q;
            c[2].i = S_kv;
            c[3].i = (int)out.cstep;
            c[4].i = mask.w;
            c[5].f = sparse_tau;
            ncnn::VkMat d;
            d.w = ((S_q + 63) / 64) * 128;
            d.h = H;
            d.c = 1;
            cmd.record_pipeline(pipe_fa_mask_, b, c, d);
        }
        else if (S_kv >= 1536 && sparse_tau > 0.0f && pipe_bounds_ && pipe_fa_sparse_)
        {
            const int num_q_blocks = (S_q + 63) / 64;
            const int num_kv_blocks = (S_kv + 63) / 64;
            ncnn::VkMat q_mean, q_meta, k_mean_blk, k_meta;
            q_mean.create(H * num_q_blocks * 128, (size_t)4u, 1, opt.blob_vkallocator);
            q_meta.create(H * num_q_blocks * 2, (size_t)4u, 1, opt.blob_vkallocator);
            k_mean_blk.create(H * num_kv_blocks * 128, (size_t)4u, 1, opt.blob_vkallocator);
            k_meta.create(H * num_kv_blocks * 2, (size_t)4u, 1, opt.blob_vkallocator);
            if (q_mean.empty() || q_meta.empty() || k_mean_blk.empty() || k_meta.empty())
                return -100;

            // Pass 2c: Per-64-token block bounding spheres for Q and K
            {
                std::vector<ncnn::VkMat> bq = {q_i8, q_sc, q_mean, q_meta};
                std::vector<ncnn::vk_constant_type> cq(3);
                cq[0].i = H;
                cq[1].i = S_q;
                cq[2].i = num_q_blocks;
                ncnn::VkMat dq;
                dq.w = num_q_blocks * 32;
                dq.h = H;
                dq.c = 1;
                cmd.record_pipeline(pipe_bounds_, bq, cq, dq);

                std::vector<ncnn::VkMat> bk = {k_i8, k_sc, k_mean_blk, k_meta};
                std::vector<ncnn::vk_constant_type> ck(3);
                ck[0].i = H;
                ck[1].i = S_kv;
                ck[2].i = num_kv_blocks;
                ncnn::VkMat dk;
                dk.w = num_kv_blocks * 32;
                dk.h = H;
                dk.c = 1;
                cmd.record_pipeline(pipe_bounds_, bk, ck, dk);
            }

            std::vector<ncnn::VkMat> b = {q_i8, q_sc, k_i8, k_sc, v_i8, v_sc, out, q_mean, q_meta, k_mean_blk, k_meta};
            std::vector<ncnn::vk_constant_type> c(8);
            c[0].i = H;
            c[1].i = S_q;
            c[2].i = S_kv;
            c[3].i = (int)out.cstep;
            c[4].i = S_p;
            c[5].i = num_q_blocks;
            c[6].i = num_kv_blocks;
            c[7].f = sparse_tau;
            ncnn::VkMat d;
            d.w = num_q_blocks * 128;
            d.h = H;
            d.c = 1;
            cmd.record_pipeline(pipe_fa_sparse_, b, c, d);
        }
        else
        {
            std::vector<ncnn::VkMat> b = {q_i8, q_sc, k_i8, k_sc, v_i8, v_sc, out};
            std::vector<ncnn::vk_constant_type> c(5);
            c[0].i = H;
            c[1].i = S_q;
            c[2].i = S_kv;
            c[3].i = (int)out.cstep;
            c[4].f = sparse_tau;
            ncnn::VkMat d;
            d.w = ((S_q + 63) / 64) * 128;
            d.h = H;
            d.c = 1;
            cmd.record_pipeline(pipe_fa_, b, c, d);
        }

        return 0;
    }

private:
    ncnn::Pipeline* pipe_stats_ = nullptr;
    ncnn::Pipeline* pipe_quant_q_ = nullptr;
    ncnn::Pipeline* pipe_quant_kv_ = nullptr;
    ncnn::Pipeline* pipe_fa_ = nullptr;
    ncnn::Pipeline* pipe_fa_mask_ = nullptr;
    ncnn::Pipeline* pipe_bounds_ = nullptr;
    ncnn::Pipeline* pipe_fa_sparse_ = nullptr;
    bool sage_ready_ = false;
#endif
    ncnn::Layer* fallback_sdpa_ = nullptr;
};

static inline float qwen_load_scalar_f32(const void* data, size_t esize, size_t idx)
{
    if (esize == 4u)
        return reinterpret_cast<const float*>(data)[idx];
    const uint16_t bits16 = reinterpret_cast<const uint16_t*>(data)[idx];
    const uint32_t bits32 = (uint32_t)bits16 << 16;
    float v = 0.f;
    std::memcpy(&v, &bits32, sizeof(v));
    return v;
}

static inline void qwen_store_scalar_f32(void* data, size_t esize, size_t idx, float v)
{
    if (esize == 4u)
    {
        reinterpret_cast<float*>(data)[idx] = v;
        return;
    }
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    reinterpret_cast<uint16_t*>(data)[idx] = (uint16_t)(bits >> 16);
}

class QwenPrepV : public ncnn::Layer
{
public:
    QwenPrepV()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_packing = false;
        support_bf16_storage = false;
        support_fp16_storage = false;
        support_vulkan_packing = true;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& in = bottom_blobs[0];
        if (in.dims != 2 || in.w <= 0 || (in.w % 128) != 0 || (in.elempack != 1 && in.elempack != 4))
            return -1;
        const int heads = in.w / 128;
        const int T = in.h * in.elempack;
        const size_t scalar_esize = in.elemsize / in.elempack;
        ncnn::Mat& out = top_blobs[0];
        out.create(128, T, heads, scalar_esize, 1, opt.blob_allocator);
        if (out.empty())
            return -100;

        const unsigned char* src = static_cast<const unsigned char*>(in.data);
        unsigned char* dst = static_cast<unsigned char*>(out.data);
        for (int token = 0; token < T; ++token)
        {
            for (int head = 0; head < heads; ++head)
            {
                for (int hd = 0; hd < 128; ++hd)
                {
                    const int feature = head * 128 + hd;
                    size_t in_idx;
                    if (in.elempack == 4)
                        in_idx = (((size_t)(token >> 2) * in.w + feature) * 4) + (token & 3);
                    else
                        in_idx = (size_t)token * in.w + feature;
                    const size_t out_idx = (size_t)head * out.cstep + (size_t)token * 128 + hd;
                    std::memcpy(dst + out_idx * scalar_esize, src + in_idx * scalar_esize, scalar_esize);
                }
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        pipe_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_prepv_v2", k_qwen_prepv_shader, "", 8, 8, 1);
        return pipe_ ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& in = bottom_blobs[0];
        if (in.dims != 2 || in.w <= 0 || (in.w % 128) != 0 || (in.elempack != 1 && in.elempack != 4))
            return -1;
        const int heads = in.w / 128;
        const int T = in.h * in.elempack;
        const size_t scalar_esize = in.elemsize / in.elempack;
        ncnn::VkMat& out = top_blobs[0];
        out.create(128, T, heads, scalar_esize, 1, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings = {in, out};
        std::vector<ncnn::vk_constant_type> constants(5);
        constants[0].i = T;
        constants[1].i = (in.elempack == 4) ? 1 : 0;
        constants[2].i = in.w;
        constants[3].i = (int)out.cstep;
        constants[4].i = heads;

        ncnn::VkMat dispatcher;
        dispatcher.w = 128;
        dispatcher.h = T;
        dispatcher.c = heads;
        cmd.record_pipeline(pipe_, bindings, constants, dispatcher);
        return 0;
    }

private:
    ncnn::Pipeline* pipe_ = nullptr;
#endif
};

class QwenAttnUnpack : public ncnn::Layer
{
public:
    QwenAttnUnpack()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_packing = false;
        support_bf16_storage = false;
        support_fp16_storage = false;
        support_vulkan_packing = false;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& in = bottom_blobs[0];
        if (in.dims != 3 || in.w != 128 || in.c != 32 || in.elempack != 1)
            return -1;
        const int T = in.h;
        const size_t scalar_esize = in.elemsize;
        const bool pack4 = (T % 4 == 0) && opt.use_packing_layout;
        ncnn::Mat& out = top_blobs[0];
        if (pack4)
            out.create(4096, T / 4, scalar_esize * 4, 4, opt.blob_allocator);
        else
            out.create(4096, T, scalar_esize, 1, opt.blob_allocator);
        if (out.empty())
            return -100;

        const unsigned char* src = static_cast<const unsigned char*>(in.data);
        unsigned char* dst = static_cast<unsigned char*>(out.data);
        for (int token = 0; token < T; ++token)
        {
            for (int feature = 0; feature < 4096; ++feature)
            {
                const int head = feature >> 7;
                const int hd = feature & 127;
                const size_t in_idx = (size_t)head * in.cstep + (size_t)token * 128 + hd;
                size_t out_idx;
                if (pack4)
                    out_idx = (((size_t)(token >> 2) * 4096 + feature) * 4) + (token & 3);
                else
                    out_idx = (size_t)token * 4096 + feature;
                std::memcpy(dst + out_idx * scalar_esize, src + in_idx * scalar_esize, scalar_esize);
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        pipe_p4_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_attn_unpack_p4", k_qwen_attn_unpack_p4_shader, "", 8, 8, 1);
        pipe_p1_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_attn_unpack_p1", k_qwen_attn_unpack_p1_shader, "", 8, 8, 1);
        return (pipe_p4_ && pipe_p1_) ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_p4_ = nullptr;
        pipe_p1_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& in = bottom_blobs[0];
        if (in.dims != 3 || in.w != 128 || in.c != 32 || in.elempack != 1)
            return -1;
        const int T = in.h;
        const bool pack4 = (T % 4 == 0) && opt.use_packing_layout;
        ncnn::VkMat& out = top_blobs[0];
        if (pack4)
            out.create(4096, T / 4, in.elemsize * 4, 4, opt.blob_vkallocator);
        else
            out.create(4096, T, in.elemsize, 1, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings = {in, out};
        std::vector<ncnn::vk_constant_type> constants(3);
        constants[0].i = T;
        constants[1].i = (int)in.cstep;
        constants[2].i = 4096;

        ncnn::VkMat dispatcher;
        if (pack4)
        {
            dispatcher.w = 4096;
            dispatcher.h = T / 4;
            dispatcher.c = 1;
        }
        else
        {
            dispatcher.w = 128;
            dispatcher.h = T;
            dispatcher.c = 32;
        }
        cmd.record_pipeline(pack4 ? pipe_p4_ : pipe_p1_, bindings, constants, dispatcher);
        return 0;
    }

private:
    ncnn::Pipeline* pipe_p4_ = nullptr;
    ncnn::Pipeline* pipe_p1_ = nullptr;
#endif
};

class QwenPermuteRope : public ncnn::Layer
{
public:
    QwenPermuteRope()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_packing = false;
        support_bf16_storage = false;
        support_fp16_storage = false;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        interleaved_ = pd.get(0, 1);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& cos_cache = bottom_blobs[1];
        const ncnn::Mat& sin_cache = bottom_blobs[2];
        if (x.dims != 3 || x.w != 128 || x.h <= 0 || (x.elempack != 1 && x.elempack != 4))
            return -1;
        const bool cos_valid_dims = (cos_cache.dims == 2 && (cos_cache.elempack == 1 || cos_cache.elempack == 4))
            || (cos_cache.dims == 3 && cos_cache.c == 1 && cos_cache.elempack == 1);
        if (!cos_valid_dims || (cos_cache.w != 64 && cos_cache.w != 128))
            return -1;
        if (sin_cache.dims != cos_cache.dims || sin_cache.w != cos_cache.w
            || sin_cache.elempack != cos_cache.elempack || sin_cache.h != cos_cache.h || sin_cache.c != cos_cache.c)
            return -1;
        const int heads = x.h;
        const int T = x.c * x.elempack;
        const int cos_T = (cos_cache.dims == 2) ? (cos_cache.h * cos_cache.elempack) : cos_cache.h;
        if (cos_T != T)
            return -1;

        const size_t x_esize = x.elemsize / x.elempack;
        const size_t cos_esize = cos_cache.elemsize / cos_cache.elempack;
        const size_t sin_esize = sin_cache.elemsize / sin_cache.elempack;
        ncnn::Mat& out = top_blobs[0];
        out.create(128, T, heads, x_esize, 1, opt.blob_allocator);
        if (out.empty())
            return -100;

        const void* x_data = x.data;
        const void* cos_data = cos_cache.data;
        const void* sin_data = sin_cache.data;
        void* out_data = out.data;
        const bool x_pack4 = (x.elempack == 4);
        const bool cache_pack4 = (cos_cache.dims == 2 && cos_cache.elempack == 4);
        const int cache_w = cos_cache.w;
        const int cw = (interleaved_ == 0 && cache_w == 128) ? 64 : 0;
        for (int token = 0; token < T; ++token)
        {
            for (int head = 0; head < heads; ++head)
            {
                for (int pair = 0; pair < 64; ++pair)
                {
                    const int hd0 = interleaved_ ? (pair * 2) : pair;
                    const int hd1 = interleaved_ ? (hd0 + 1) : (pair + 64);
                    size_t x0_idx;
                    size_t x1_idx;
                    if (x_pack4)
                    {
                        const size_t base = (size_t)(token >> 2) * x.cstep + (size_t)head * 128;
                        x0_idx = (base + hd0) * 4 + (token & 3);
                        x1_idx = (base + hd1) * 4 + (token & 3);
                    }
                    else
                    {
                        const size_t base = (size_t)token * x.cstep + (size_t)head * 128;
                        x0_idx = base + hd0;
                        x1_idx = base + hd1;
                    }
                    size_t cache_idx0;
                    size_t cache_idx1;
                    if (cache_pack4)
                    {
                        const size_t row_base = (size_t)(token >> 2) * cache_w;
                        cache_idx0 = (row_base + pair) * 4 + (token & 3);
                        cache_idx1 = (row_base + pair + cw) * 4 + (token & 3);
                    }
                    else
                    {
                        const size_t row_base = (size_t)token * cache_w;
                        cache_idx0 = row_base + pair;
                        cache_idx1 = row_base + pair + cw;
                    }

                    const float x0 = qwen_load_scalar_f32(x_data, x_esize, x0_idx);
                    const float x1 = qwen_load_scalar_f32(x_data, x_esize, x1_idx);
                    const float c0 = qwen_load_scalar_f32(cos_data, cos_esize, cache_idx0);
                    const float s0 = qwen_load_scalar_f32(sin_data, sin_esize, cache_idx0);
                    const float c1 = cw ? qwen_load_scalar_f32(cos_data, cos_esize, cache_idx1) : c0;
                    const float s1 = cw ? qwen_load_scalar_f32(sin_data, sin_esize, cache_idx1) : s0;
                    const float y0 = x0 * c0 - x1 * s0;
                    const float y1 = x0 * s1 + x1 * c1;
                    const size_t out_base = (size_t)head * out.cstep + (size_t)token * 128;
                    qwen_store_scalar_f32(out_data, x_esize, out_base + hd0, y0);
                    qwen_store_scalar_f32(out_data, x_esize, out_base + hd1, y1);
                }
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        pipe_ = get_or_build_qwen_pipe(vkdev, opt, "qwen_permute_rope_v2", k_qwen_permute_rope_shader, "", 8, 8, 1);
        return pipe_ ? 0 : -1;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& cos_cache = bottom_blobs[1];
        const ncnn::VkMat& sin_cache = bottom_blobs[2];
        if (x.dims != 3 || x.w != 128 || x.h <= 0 || (x.elempack != 1 && x.elempack != 4))
            return -1;
        const bool cos_valid_dims = (cos_cache.dims == 2 && (cos_cache.elempack == 1 || cos_cache.elempack == 4))
            || (cos_cache.dims == 3 && cos_cache.c == 1 && cos_cache.elempack == 1);
        if (!cos_valid_dims || (cos_cache.w != 64 && cos_cache.w != 128))
            return -1;
        if (sin_cache.dims != cos_cache.dims || sin_cache.w != cos_cache.w
            || sin_cache.elempack != cos_cache.elempack || sin_cache.h != cos_cache.h || sin_cache.c != cos_cache.c)
            return -1;
        const int heads = x.h;
        const int T = x.c * x.elempack;
        const int cos_T = (cos_cache.dims == 2) ? (cos_cache.h * cos_cache.elempack) : cos_cache.h;
        if (cos_T != T)
            return -1;

        const size_t scalar_esize = x.elemsize / x.elempack;
        if ((cos_cache.elemsize / cos_cache.elempack) != scalar_esize
            || (sin_cache.elemsize / sin_cache.elempack) != scalar_esize)
            return -1;
        ncnn::VkMat& out = top_blobs[0];
        out.create(128, T, heads, scalar_esize, 1, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings = {x, cos_cache, sin_cache, out};
        std::vector<ncnn::vk_constant_type> constants(8);
        constants[0].i = T;
        constants[1].i = (x.elempack == 4) ? 1 : 0;
        constants[2].i = (cos_cache.dims == 2 && cos_cache.elempack == 4) ? 1 : 0;
        constants[3].i = (int)x.cstep;
        constants[4].i = (int)out.cstep;
        constants[5].i = cos_cache.w;
        constants[6].i = heads;
        constants[7].i = interleaved_;

        ncnn::VkMat dispatcher;
        dispatcher.w = 64;
        dispatcher.h = T;
        dispatcher.c = heads;
        cmd.record_pipeline(pipe_, bindings, constants, dispatcher);
        return 0;
    }

private:
    ncnn::Pipeline* pipe_ = nullptr;
#endif
    int interleaved_ = 1;
};

static ncnn::Layer* qwen_adaln_affine_creator(void*) { return new QwenAdaLNAffine(); }
static ncnn::Layer* qwen_adaln_gate_creator(void*) { return new QwenAdaLNGate(); }
static ncnn::Layer* qwen_swiglu_creator(void*) { return new QwenSwiGLU(); }
static ncnn::Layer* qwen_sage_attn_creator(void*) { return new QwenSageAttention(); }
static ncnn::Layer* qwen_prepv_creator(void*) { return new QwenPrepV(); }
static ncnn::Layer* qwen_attn_unpack_creator(void*) { return new QwenAttnUnpack(); }
static ncnn::Layer* qwen_permute_rope_creator(void*) { return new QwenPermuteRope(); }

void register_qwen_ops(ncnn::Net& net)
{
    net.register_custom_layer("QwenAdaLNAffine", qwen_adaln_affine_creator);
    net.register_custom_layer("QwenAdaLNGate", qwen_adaln_gate_creator);
    net.register_custom_layer("QwenSwiGLU", qwen_swiglu_creator);
    net.register_custom_layer("QwenSageAttention", qwen_sage_attn_creator);
    net.register_custom_layer("QwenPrepV", qwen_prepv_creator);
    net.register_custom_layer("QwenAttnUnpack", qwen_attn_unpack_creator);
    net.register_custom_layer("QwenPermuteRope", qwen_permute_rope_creator);
}

bool qwen_net_sage_active(const ncnn::Net& net)
{
#if NCNN_VULKAN
    for (const ncnn::Layer* layer : net.layers())
    {
        if (!layer || layer->type != "QwenSageAttention")
            continue;
        const QwenSageAttention* sage = static_cast<const QwenSageAttention*>(layer);
        if (sage->sage_active())
            return true;
    }
#else
    (void)net;
#endif
    return false;
}

// ============================================================================
// Runtime graph rewriter for blocks.ncnn.param (zero .bin weight order changes)
// ============================================================================

struct ParamNode
{
    std::string type;
    std::string name;
    int bottom_count = 0;
    int top_count = 0;
    std::vector<std::string> bottoms;
    std::vector<std::string> tops;
    std::vector<std::string> attrs;
    std::string raw_line;
    bool removed = false;

    std::string serialize() const
    {
        std::ostringstream os;
        os << type << ' ' << name << ' ' << bottom_count << ' ' << top_count;
        for (const auto& b : bottoms) os << ' ' << b;
        for (const auto& t : tops) os << ' ' << t;
        for (const auto& a : attrs) os << ' ' << a;
        return os.str();
    }
};

static bool parse_param_node(const std::string& line, ParamNode& node)
{
    std::istringstream ss(line);
    std::vector<std::string> tok;
    std::string t;
    while (ss >> t) tok.push_back(t);
    if (tok.size() < 4)
        return false;
    node.type = tok[0];
    node.name = tok[1];
    node.bottom_count = std::atoi(tok[2].c_str());
    node.top_count = std::atoi(tok[3].c_str());
    const size_t min_tok = 4 + (size_t)node.bottom_count + (size_t)node.top_count;
    if (node.bottom_count < 0 || node.top_count < 0 || tok.size() < min_tok)
        return false;
    node.bottoms.assign(tok.begin() + 4, tok.begin() + 4 + node.bottom_count);
    node.tops.assign(tok.begin() + 4 + node.bottom_count, tok.begin() + min_tok);
    node.attrs.assign(tok.begin() + min_tok, tok.end());
    node.raw_line = line;
    return true;
}

static bool qwen_swiglu_gemm_fuse_enabled(const ncnn::VulkanDevice* vkdev, bool use_cooperative_matrix)
{
    if (const char* calib = std::getenv("QWEN_CALIB_OUT"); calib && calib[0] != '\0')
        return false;
    if (const char* no_fuse = std::getenv("QWEN_NO_SWIGLU_GEMM_FUSE");
        no_fuse && no_fuse[0] != '\0' && std::strcmp(no_fuse, "0") != 0)
        return false;
    if (const char* force = std::getenv("QWEN_SWIGLU_GEMM_FUSE");
        force && force[0] != '\0' && std::strcmp(force, "0") != 0)
        return true;
#if NCNN_VULKAN
    // Vertical SwiGLU+QuantGemm fusion is a pure win on INT8 16x16x32 CoopMat GPUs
    // (fuses silu(gate)*up into the 1D O(M*K) k_quant_act_i8 pass, eliminating the
    // intermediate [M, 12288] BF16 round-trip with zero redundant work).
    // On SIMT GPUs without INT8 CoopMat (e.g. Apple Silicon / MoltenVK) or CPU mode
    // (vkdev == nullptr), stay unfused unless explicitly forced via QWEN_SWIGLU_GEMM_FUSE=1.
    if (vkdev && use_cooperative_matrix
        && vkdev->info.support_VK_KHR_cooperative_matrix()
        && vkdev->info.support_int8_cooperative_matrix()
        && vkdev->info.support_int8_storage()
        && vkdev->info.support_int8_arithmetic()
        && (vkdev->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
        && vkdev->info.max_shared_memory_size() >= 15360
        && vkdev->info.subgroup_size() == 32)
    {
        int cm_M = 0, cm_N = 0, cm_K = 0, cm_sg = 0;
        vkdev->info.get_optimal_cooperative_matrix_mnk(
            64, 128, 32,
            VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR,
            VK_SCOPE_SUBGROUP_KHR, cm_M, cm_N, cm_K, cm_sg);
        if (cm_M == 16 && cm_N == 16 && cm_K == 32)
            return true;
    }
#else
    (void)vkdev;
    (void)use_cooperative_matrix;
#endif
    return false;
}

bool rewrite_qwen_dit_fused_param(
    std::string& param,
    bool enable_adaln_swiglu,
    bool enable_sage,
    const ncnn::VulkanDevice* vkdev,
    bool use_cooperative_matrix,
    bool allow_swiglu_gemm_fuse)
{
    if (!enable_adaln_swiglu && !enable_sage)
        return true;

    std::istringstream in(param);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            lines.push_back(line);
    }
    if (lines.size() < 3)
        return false;

    std::vector<ParamNode> nodes;
    nodes.reserve(lines.size() - 2);
    for (size_t i = 2; i < lines.size(); ++i)
    {
        ParamNode n;
        if (!parse_param_node(lines[i], n))
            return false;
        nodes.push_back(std::move(n));
    }

    auto has_attr = [](const ParamNode& n, const char* kv) {
        for (const auto& a : n.attrs)
            if (a == kv) return true;
        return false;
    };

    int fused_adaln_aff = 0;
    int fused_adaln_gate = 0;
    int fused_swiglu = 0;
    int fused_swiglu_gemm = 0;
    int fused_sage = 0;
    int fused_prepv = 0;
    int fused_attn_unpack = 0;
    int fused_permute_rope = 0;

    bool enable_qkv_fuse = true;
    {
        const char* env = std::getenv("QWEN_NO_QKV_FUSE");
        if (env && env[0] != '\0' && std::strcmp(env, "0") != 0)
            enable_qkv_fuse = false;
    }
    const bool enable_swiglu_gemm_fuse =
        allow_swiglu_gemm_fuse && qwen_swiglu_gemm_fuse_enabled(vkdev, use_cooperative_matrix);

    // 1. Fuse LayerNorm(2=0) + BinaryOp(add 1) + BinaryOp(mul) -> QwenAdaLNAffine
    if (enable_adaln_swiglu)
    {
        for (size_t i = 0; i + 2 < nodes.size(); ++i)
        {
            if (nodes[i].removed || nodes[i + 1].removed || nodes[i + 2].removed)
                continue;
            const auto& ln = nodes[i];
            const auto& add1 = nodes[i + 1];
            const auto& mul = nodes[i + 2];
            if (ln.type == "LayerNorm" && has_attr(ln, "2=0") && ln.bottom_count == 1 && ln.top_count == 1
                && add1.type == "BinaryOp" && add1.bottom_count == 1 && add1.top_count == 1
                && has_attr(add1, "1=1") && has_attr(add1, "2=1.000000e+00")
                && mul.type == "BinaryOp" && mul.bottom_count == 2 && mul.top_count == 1
                && has_attr(mul, "0=2")
                && mul.bottoms[0] == ln.tops[0] && mul.bottoms[1] == add1.tops[0])
            {
                ParamNode fused;
                fused.type = "QwenAdaLNAffine";
                fused.name = ln.name + "_adaln";
                fused.bottom_count = 2;
                fused.top_count = 1;
                fused.bottoms = {ln.bottoms[0], add1.bottoms[0]};
                fused.tops = {mul.tops[0]};
                for (const auto& a : ln.attrs)
                    if (a.compare(0, 2, "1=") == 0)
                        fused.attrs.push_back(a);
                nodes[i] = std::move(fused);
                nodes[i + 1].removed = true;
                nodes[i + 2].removed = true;
                fused_adaln_aff++;
            }
        }

        // 2. Fuse TanH(gate) + BinaryOp(mul, tanh_out, x) + BinaryOp(add, res, mul_out) -> QwenAdaLNGate
        // Note: TanH can appear several lines earlier before QKV/MLP Gemms.
        std::unordered_map<std::string, size_t> tanh_by_top;
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (!nodes[i].removed && nodes[i].type == "TanH" && nodes[i].bottom_count == 1 && nodes[i].top_count == 1)
                tanh_by_top[nodes[i].tops[0]] = i;
        }
        for (size_t i = 0; i + 1 < nodes.size(); ++i)
        {
            if (nodes[i].removed || nodes[i + 1].removed)
                continue;
            const auto& mul = nodes[i];
            const auto& add = nodes[i + 1];
            if (mul.type == "BinaryOp" && mul.bottom_count == 2 && mul.top_count == 1 && has_attr(mul, "0=2")
                && add.type == "BinaryOp" && add.bottom_count == 2 && add.top_count == 1 && add.attrs.empty())
            {
                auto it = tanh_by_top.find(mul.bottoms[0]);
                if (it != tanh_by_top.end() && !nodes[it->second].removed && add.bottoms[1] == mul.tops[0])
                {
                    const std::string gate_in = nodes[it->second].bottoms[0];
                    nodes[it->second].removed = true;
                    ParamNode fused;
                    fused.type = "QwenAdaLNGate";
                    fused.name = add.name + "_gate";
                    fused.bottom_count = 3;
                    fused.top_count = 1;
                    fused.bottoms = {add.bottoms[0], mul.bottoms[1], gate_in};
                    fused.tops = {add.tops[0]};
                    nodes[i] = std::move(fused);
                    nodes[i + 1].removed = true;
                    fused_adaln_gate++;
                }
            }
        }

        // 3. Fuse Swish(g -> g_silu) + BinaryOp(mul, g_silu, u) -> QwenSwiGLU
        std::unordered_map<std::string, size_t> swish_by_top;
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (!nodes[i].removed && nodes[i].type == "Swish" && nodes[i].bottom_count == 1 && nodes[i].top_count == 1)
                swish_by_top[nodes[i].tops[0]] = i;
        }
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed)
                continue;
            const auto& mul = nodes[i];
            if (mul.type == "BinaryOp" && mul.bottom_count == 2 && mul.top_count == 1 && has_attr(mul, "0=2"))
            {
                auto it = swish_by_top.find(mul.bottoms[0]);
                if (it != swish_by_top.end() && !nodes[it->second].removed)
                {
                    const std::string g_in = nodes[it->second].bottoms[0];
                    nodes[it->second].removed = true;
                    ParamNode fused;
                    fused.type = "QwenSwiGLU";
                    fused.name = mul.name + "_swiglu";
                    fused.bottom_count = 2;
                    fused.top_count = 1;
                    fused.bottoms = {g_in, mul.bottoms[1]};
                    fused.tops = {mul.tops[0]};
                    nodes[i] = std::move(fused);
                    fused_swiglu++;
                }
            }
        }

        // 3b. Vertically fuse QwenSwiGLU(g, u) + QuantGemm(0=5/6, down_proj) -> QuantGemm(4=1)
        // Keeps QuantGemm in place to preserve exact .bin weight streaming order.
        if (enable_swiglu_gemm_fuse)
        {
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                if (nodes[i].removed || nodes[i].type != "QwenSwiGLU"
                    || nodes[i].bottom_count != 2 || nodes[i].top_count != 1)
                    continue;
                const std::string sw_top = nodes[i].tops[0];
                int consumer_count = 0;
                int qi = -1;
                for (size_t j = 0; j < nodes.size(); ++j)
                {
                    if (nodes[j].removed)
                        continue;
                    for (const auto& b : nodes[j].bottoms)
                    {
                        if (b == sw_top)
                        {
                            consumer_count++;
                            qi = (int)j;
                            break;
                        }
                    }
                }
                if (consumer_count != 1 || qi < 0)
                    continue;
                auto& qn = nodes[qi];
                if (qn.type == "QuantGemm" && qn.bottom_count == 1 && qn.top_count == 1
                    && qn.bottoms[0] == sw_top
                    && (has_attr(qn, "0=5") || has_attr(qn, "0=6")))
                {
                    qn.bottom_count = 2;
                    qn.bottoms = {nodes[i].bottoms[0], nodes[i].bottoms[1]};
                    qn.attrs.push_back("4=1");
                    nodes[i].removed = true;
                    fused_swiglu_gemm++;
                }
            }
        }
    }

    // 4. Upgrade SDPA -> QwenSageAttention
    if (enable_sage)
    {
        for (auto& n : nodes)
        {
            if (!n.removed && n.type == "SDPA")
            {
                n.type = "QwenSageAttention";
                fused_sage++;
            }
        }
    }

    // 5-7. Fuse QKV/attention layout ops (zero-weight, bit-exact, RMSNorm untouched)
    if (enable_qkv_fuse)
    {
        auto find_producer = [&](const std::string& blob) -> int {
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                if (nodes[i].removed)
                    continue;
                for (const auto& t : nodes[i].tops)
                    if (t == blob)
                        return (int)i;
            }
            return -1;
        };
        auto count_consumers = [&](const std::string& blob) -> int {
            int count = 0;
            for (const auto& n : nodes)
            {
                if (n.removed)
                    continue;
                for (const auto& b : n.bottoms)
                    if (b == blob)
                    {
                        count++;
                        break;
                    }
            }
            return count;
        };
        auto find_consumer = [&](const std::string& blob, const char* type, const char* attr) -> int {
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                if (nodes[i].removed || nodes[i].type != type)
                    continue;
                if (attr && !has_attr(nodes[i], attr))
                    continue;
                for (const auto& b : nodes[i].bottoms)
                    if (b == blob)
                        return (int)i;
            }
            return -1;
        };

        // 5. Reshape(0=128 1=32 2=-1) + Permute(0=2) -> QwenPrepV
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed)
                continue;
            const ParamNode& rs = nodes[i];
            if (rs.type != "Reshape" || rs.bottom_count != 1 || rs.top_count != 1
                || rs.attrs.size() != 3 || !has_attr(rs, "0=128") || !has_attr(rs, "1=32") || !has_attr(rs, "2=-1"))
                continue;
            const std::string rs_top = rs.tops[0];
            if (count_consumers(rs_top) != 1)
                continue;
            const int pi = find_consumer(rs_top, "Permute", "0=2");
            if (pi < 0 || nodes[pi].bottom_count != 1 || nodes[pi].top_count != 1
                || nodes[pi].attrs.size() != 1)
                continue;
            const std::string in_blob = rs.bottoms[0];
            const std::string perm_name = nodes[pi].name;
            const std::string out_blob = nodes[pi].tops[0];
            ParamNode fused;
            fused.type = "QwenPrepV";
            fused.name = perm_name + "_prepv";
            fused.bottom_count = 1;
            fused.top_count = 1;
            fused.bottoms = {in_blob};
            fused.tops = {out_blob};
            nodes[i] = std::move(fused);
            nodes[pi].removed = true;
            fused_prepv++;
        }

        // 6. Permute(0=2) + Reshape(0=4096 1=-1) -> QwenAttnUnpack
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed)
                continue;
            const ParamNode& pm = nodes[i];
            if (pm.type != "Permute" || pm.bottom_count != 1 || pm.top_count != 1
                || pm.attrs.size() != 1 || !has_attr(pm, "0=2"))
                continue;
            const std::string pm_bottom = pm.bottoms[0];
            const std::string pm_top = pm.tops[0];
            if (count_consumers(pm_top) != 1)
                continue;
            const int ri = find_consumer(pm_top, "Reshape", "0=4096");
            if (ri < 0 || nodes[ri].bottom_count != 1 || nodes[ri].top_count != 1
                || nodes[ri].attrs.size() != 2 || !has_attr(nodes[ri], "1=-1"))
                continue;
            const std::string rs_bottom = nodes[ri].bottoms[0];
            if (rs_bottom != pm_top)
                continue;
            const std::string perm_name = pm.name;
            const std::string out_blob = nodes[ri].tops[0];
            ParamNode fused;
            fused.type = "QwenAttnUnpack";
            fused.name = perm_name + "_unpack";
            fused.bottom_count = 1;
            fused.top_count = 1;
            fused.bottoms = {pm_bottom};
            fused.tops = {out_blob};
            nodes[i] = std::move(fused);
            nodes[ri].removed = true;
            fused_attn_unpack++;
        }

        // 7. Permute(0=2) + RotaryEmbed(0=1) after RMSNorm -> QwenPermuteRope
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed)
                continue;
            const ParamNode& pm = nodes[i];
            if (pm.type != "Permute" || pm.bottom_count != 1 || pm.top_count != 1
                || pm.attrs.size() != 1 || !has_attr(pm, "0=2"))
                continue;
            const std::string pm_bottom = pm.bottoms[0];
            const std::string pm_top = pm.tops[0];
            const int prod = find_producer(pm_bottom);
            if (prod < 0 || nodes[prod].type != "RMSNorm" || !has_attr(nodes[prod], "0=128"))
                continue;
            if (count_consumers(pm_top) != 1)
                continue;
            const int rti = find_consumer(pm_top, "RotaryEmbed", "0=1");
            if (rti < 0 || nodes[rti].bottom_count != 3 || nodes[rti].top_count != 1
                || nodes[rti].attrs.size() != 1 || nodes[rti].bottoms[0] != pm_top)
                continue;
            const std::string cos_blob = nodes[rti].bottoms[1];
            const std::string sin_blob = nodes[rti].bottoms[2];
            const std::string out_blob = nodes[rti].tops[0];
            const std::string perm_name = pm.name;
            ParamNode fused;
            fused.type = "QwenPermuteRope";
            fused.name = perm_name + "_rope";
            fused.bottom_count = 3;
            fused.top_count = 1;
            fused.bottoms = {pm_bottom, cos_blob, sin_blob};
            fused.tops = {out_blob};
            nodes[i] = std::move(fused);
            nodes[rti].removed = true;
            fused_permute_rope++;
        }
    }

    // Count remaining layers & unique blob names
    std::unordered_map<std::string, int> blob_ids;
    int final_layers = 0;
    std::ostringstream body;
    for (const auto& n : nodes)
    {
        if (n.removed)
            continue;
        final_layers++;
        for (const auto& b : n.bottoms) blob_ids.emplace(b, (int)blob_ids.size());
        for (const auto& t : n.tops) blob_ids.emplace(t, (int)blob_ids.size());
        body << n.serialize() << '\n';
    }

    std::ostringstream out;
    out << lines[0] << '\n' << final_layers << ' ' << blob_ids.size() << '\n' << body.str();
    param = out.str();

    fprintf(stderr, "[QwenFused] AdaLNAffine=%d AdaLNGate=%d SwiGLU=%d SwiGLUGemm=%d SageAttn=%d PrepV=%d AttnUnpack=%d PermuteRope=%d (layers %zu -> %d)\n",
        fused_adaln_aff, fused_adaln_gate, fused_swiglu, fused_swiglu_gemm, fused_sage,
        fused_prepv, fused_attn_unpack, fused_permute_rope, nodes.size(), final_layers);
    return true;
}

bool rewrite_qwen_te_fused_param(
    std::string& param,
    bool enable_kvcache,
    bool prune_edit_inputs,
    bool enable_layout_fuse,
    int* out_kvcache_layers,
    bool* out_pruned_edit,
    const ncnn::VulkanDevice* vkdev,
    bool use_cooperative_matrix)
{
    if (out_kvcache_layers) *out_kvcache_layers = 0;
    if (out_pruned_edit) *out_pruned_edit = false;

    bool disable_op_fuse = false;
    {
        const char* no_fuse = std::getenv("QWEN_NO_TE_FUSE");
        if (no_fuse && no_fuse[0] != '\0' && std::strcmp(no_fuse, "0") != 0)
            disable_op_fuse = true;
    }
    if (const char* no_layout = std::getenv("QWEN_NO_TE_LAYOUT_FUSE"))
    {
        if (no_layout[0] != '\0' && std::strcmp(no_layout, "0") != 0)
            enable_layout_fuse = false;
    }
    if (const char* no_kvc = std::getenv("QWEN_NO_TE_PREFIX_CACHE"))
    {
        if (no_kvc[0] != '\0' && std::strcmp(no_kvc, "0") != 0)
            enable_kvcache = false;
    }
    if (const char* no_prune = std::getenv("QWEN_NO_TE_T2I_PRUNE"))
    {
        if (no_prune[0] != '\0' && std::strcmp(no_prune, "0") != 0)
            prune_edit_inputs = false;
    }

    std::istringstream in(param);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            lines.push_back(line);
    }
    if (lines.size() < 3)
        return false;

    std::vector<ParamNode> nodes;
    nodes.reserve(lines.size() - 2);
    for (size_t i = 2; i < lines.size(); ++i)
    {
        ParamNode n;
        if (!parse_param_node(lines[i], n))
            return false;
        nodes.push_back(std::move(n));
    }

    auto has_attr = [](const ParamNode& n, const char* kv) {
        for (const auto& a : n.attrs)
            if (a == kv) return true;
        return false;
    };
    auto find_producer = [&](const std::string& blob) -> int {
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed)
                continue;
            for (const auto& t : nodes[i].tops)
                if (t == blob)
                    return (int)i;
        }
        return -1;
    };
    auto count_consumers = [&](const std::string& blob) -> int {
        int count = 0;
        for (const auto& n : nodes)
        {
            if (n.removed)
                continue;
            for (const auto& b : n.bottoms)
                if (b == blob)
                {
                    count++;
                    break;
                }
        }
        return count;
    };
    auto find_consumer = [&](const std::string& blob, const char* type, const char* attr) -> int {
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed || nodes[i].type != type)
                continue;
            if (attr && !has_attr(nodes[i], attr))
                continue;
            for (const auto& b : nodes[i].bottoms)
                if (b == blob)
                    return (int)i;
        }
        return -1;
    };
    auto replace_blob_uses = [&](const std::string& from_blob, const std::string& to_blob) {
        for (auto& n : nodes)
        {
            if (n.removed)
                continue;
            for (auto& b : n.bottoms)
                if (b == from_blob)
                    b = to_blob;
        }
    };

    // 0. Pure T2I pruning: strip zero-valued edit_image_embeds / edit_deep0..2 branches
    //    (all pruned nodes carry zero weights, preserving exact .bin weight streaming order).
    int pruned_edit_nodes = 0;
    if (prune_edit_inputs)
    {
        auto find_by_name = [&](const char* name) -> int {
            for (size_t i = 0; i < nodes.size(); ++i)
                if (!nodes[i].removed && nodes[i].name == name)
                    return (int)i;
            return -1;
        };
        const int idx_img_in = find_by_name("edit_image_embeds");
        const int idx_mask_in = find_by_name("edit_image_mask");
        const int idx_mask_sp = find_by_name("edit_image_mask_split");
        const int idx_tmask = find_by_name("edit_text_mask");
        const int idx_htext = find_by_name("edit_hidden_text");
        const int idx_himg = find_by_name("edit_hidden_image");
        const int idx_hadd = find_by_name("edit_hidden_add");
        if (idx_img_in >= 0 && idx_mask_in >= 0 && idx_mask_sp >= 0
            && idx_tmask >= 0 && idx_htext >= 0 && idx_himg >= 0 && idx_hadd >= 0
            && nodes[idx_img_in].type == "Input" && nodes[idx_mask_in].type == "Input"
            && nodes[idx_mask_sp].type == "Split"
            && nodes[idx_tmask].type == "BinaryOp" && nodes[idx_htext].type == "BinaryOp"
            && nodes[idx_himg].type == "BinaryOp" && nodes[idx_hadd].type == "BinaryOp"
            && nodes[idx_htext].bottom_count == 2 && nodes[idx_hadd].top_count == 1)
        {
            const std::string text_hidden = nodes[idx_htext].bottoms[0];
            const std::string edit_hidden = nodes[idx_hadd].tops[0];
            replace_blob_uses(edit_hidden, text_hidden);
            const int to_rm[] = {idx_img_in, idx_mask_in, idx_mask_sp, idx_tmask, idx_htext, idx_himg, idx_hadd};
            for (int r : to_rm)
            {
                nodes[r].removed = true;
                pruned_edit_nodes++;
            }

            // Also prune edit_deep0..2 zero residual adds
            const char* deep_in_names[3] = {"edit_deep0", "edit_deep1", "edit_deep2"};
            const char* deep_add_names[3] = {"edit_deep_add0", "edit_deep_add1", "edit_deep_add2"};
            for (int d = 0; d < 3; ++d)
            {
                const int di = find_by_name(deep_in_names[d]);
                const int da = find_by_name(deep_add_names[d]);
                if (di >= 0 && da >= 0
                    && nodes[di].type == "Input" && nodes[di].top_count == 1
                    && nodes[da].type == "BinaryOp"
                    && nodes[da].bottom_count == 2 && nodes[da].top_count == 1
                    && nodes[da].bottoms[1] == nodes[di].tops[0])
                {
                    replace_blob_uses(nodes[da].tops[0], nodes[da].bottoms[0]);
                    nodes[di].removed = true;
                    nodes[da].removed = true;
                    pruned_edit_nodes += 2;
                }
            }
            if (out_pruned_edit) *out_pruned_edit = true;
        }
    }

    int fused_swiglu = 0;
    int fused_swiglu_gemm = 0;
    int fused_prepv = 0;
    int fused_attn_unpack = 0;
    int fused_permute_rope = 0;

    const bool enable_swiglu_gemm_fuse = qwen_swiglu_gemm_fuse_enabled(vkdev, use_cooperative_matrix);

    if (!disable_op_fuse)
    {
        // 1. Swish(g) + BinaryOp(mul, g_silu, u) -> QwenSwiGLU (zero-weight, preserves .bin order)
        std::unordered_map<std::string, size_t> swish_by_top;
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (!nodes[i].removed && nodes[i].type == "Swish" && nodes[i].bottom_count == 1 && nodes[i].top_count == 1)
                swish_by_top[nodes[i].tops[0]] = i;
        }
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            if (nodes[i].removed)
                continue;
            const auto& mul = nodes[i];
            if (mul.type == "BinaryOp" && mul.bottom_count == 2 && mul.top_count == 1 && has_attr(mul, "0=2"))
            {
                auto it = swish_by_top.find(mul.bottoms[0]);
                if (it != swish_by_top.end() && !nodes[it->second].removed && count_consumers(mul.bottoms[0]) == 1)
                {
                    const std::string g_in = nodes[it->second].bottoms[0];
                    nodes[it->second].removed = true;
                    ParamNode fused;
                    fused.type = "QwenSwiGLU";
                    fused.name = mul.name + "_swiglu";
                    fused.bottom_count = 2;
                    fused.top_count = 1;
                    fused.bottoms = {g_in, mul.bottoms[1]};
                    fused.tops = {mul.tops[0]};
                    nodes[i] = std::move(fused);
                    fused_swiglu++;
                }
            }
        }

        // 1b. Vertically fuse QwenSwiGLU(g, u) + QuantGemm(0=5/6, down_proj) -> QuantGemm(4=1)
        if (enable_swiglu_gemm_fuse)
        {
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                if (nodes[i].removed || nodes[i].type != "QwenSwiGLU"
                    || nodes[i].bottom_count != 2 || nodes[i].top_count != 1)
                    continue;
                const std::string sw_top = nodes[i].tops[0];
                if (count_consumers(sw_top) != 1)
                    continue;
                const int qi = find_consumer(sw_top, "QuantGemm", nullptr);
                if (qi < 0)
                    continue;
                auto& qn = nodes[qi];
                if (qn.bottom_count == 1 && qn.top_count == 1 && qn.bottoms[0] == sw_top
                    && (has_attr(qn, "0=5") || has_attr(qn, "0=6")))
                {
                    qn.bottom_count = 2;
                    qn.bottoms = {nodes[i].bottoms[0], nodes[i].bottoms[1]};
                    qn.attrs.push_back("4=1");
                    nodes[i].removed = true;
                    fused_swiglu_gemm++;
                }
            }
        }

        if (enable_layout_fuse)
        {
            // 2. Reshape(0=128 1={8,32} 2=-1) + Permute(0=2) -> QwenPrepV
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                if (nodes[i].removed)
                    continue;
                const ParamNode& rs = nodes[i];
                if (rs.type != "Reshape" || rs.bottom_count != 1 || rs.top_count != 1
                    || rs.attrs.size() != 3 || !has_attr(rs, "0=128") || !has_attr(rs, "2=-1")
                    || (!has_attr(rs, "1=8") && !has_attr(rs, "1=32")))
                    continue;
                const std::string rs_top = rs.tops[0];
                if (count_consumers(rs_top) != 1)
                    continue;
                const int pi = find_consumer(rs_top, "Permute", "0=2");
                if (pi < 0 || nodes[pi].bottom_count != 1 || nodes[pi].top_count != 1
                    || nodes[pi].attrs.size() != 1)
                    continue;
                const std::string in_blob = rs.bottoms[0];
                const std::string perm_name = nodes[pi].name;
                const std::string out_blob = nodes[pi].tops[0];
                ParamNode fused;
                fused.type = "QwenPrepV";
                fused.name = perm_name + "_prepv";
                fused.bottom_count = 1;
                fused.top_count = 1;
                fused.bottoms = {in_blob};
                fused.tops = {out_blob};
                nodes[i] = std::move(fused);
                nodes[pi].removed = true;
                fused_prepv++;
            }

            // 3. Permute(0=2) + Reshape(0=4096 1=-1) -> QwenAttnUnpack
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                if (nodes[i].removed)
                    continue;
                const ParamNode& pm = nodes[i];
                if (pm.type != "Permute" || pm.bottom_count != 1 || pm.top_count != 1
                    || pm.attrs.size() != 1 || !has_attr(pm, "0=2"))
                    continue;
                const std::string pm_bottom = pm.bottoms[0];
                const std::string pm_top = pm.tops[0];
                if (count_consumers(pm_top) != 1)
                    continue;
                const int ri = find_consumer(pm_top, "Reshape", "0=4096");
                if (ri < 0 || nodes[ri].bottom_count != 1 || nodes[ri].top_count != 1
                    || nodes[ri].attrs.size() != 2 || !has_attr(nodes[ri], "1=-1")
                    || nodes[ri].bottoms[0] != pm_top)
                    continue;
                const std::string perm_name = pm.name;
                const std::string out_blob = nodes[ri].tops[0];
                ParamNode fused;
                fused.type = "QwenAttnUnpack";
                fused.name = perm_name + "_unpack";
                fused.bottom_count = 1;
                fused.top_count = 1;
                fused.bottoms = {pm_bottom};
                fused.tops = {out_blob};
                nodes[i] = std::move(fused);
                nodes[ri].removed = true;
                fused_attn_unpack++;
            }

            // 4. Permute(0=2) + RotaryEmbed (half-split or interleaved) after RMSNorm -> QwenPermuteRope
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                if (nodes[i].removed)
                    continue;
                const ParamNode& pm = nodes[i];
                if (pm.type != "Permute" || pm.bottom_count != 1 || pm.top_count != 1
                    || pm.attrs.size() != 1 || !has_attr(pm, "0=2"))
                    continue;
                const std::string pm_bottom = pm.bottoms[0];
                const std::string pm_top = pm.tops[0];
                const int prod = find_producer(pm_bottom);
                if (prod < 0 || nodes[prod].type != "RMSNorm" || !has_attr(nodes[prod], "0=128"))
                    continue;
                if (count_consumers(pm_top) != 1)
                    continue;
                const int rti = find_consumer(pm_top, "RotaryEmbed", nullptr);
                if (rti < 0 || nodes[rti].bottom_count != 3 || nodes[rti].top_count != 1
                    || nodes[rti].bottoms[0] != pm_top)
                    continue;
                const bool interleaved = has_attr(nodes[rti], "0=1");
                if (!interleaved && !nodes[rti].attrs.empty() && !has_attr(nodes[rti], "0=0"))
                    continue;
                const std::string cos_blob = nodes[rti].bottoms[1];
                const std::string sin_blob = nodes[rti].bottoms[2];
                const std::string out_blob = nodes[rti].tops[0];
                const std::string rope_name = nodes[rti].name;
                ParamNode fused;
                fused.type = "QwenPermuteRope";
                fused.name = rope_name + "_fused";
                fused.bottom_count = 3;
                fused.top_count = 1;
                fused.bottoms = {pm_bottom, cos_blob, sin_blob};
                fused.tops = {out_blob};
                fused.attrs = {interleaved ? "0=1" : "0=0"};
                nodes[rti] = std::move(fused);
                nodes[i].removed = true;
                fused_permute_rope++;
            }
        }
    }

    // 5. Upgrade TE SDPA layers to kv_cache=1 for System Prompt Prefix KV Caching
    std::vector<ParamNode> kv_inputs;
    int kv_layers = 0;
    if (enable_kvcache)
    {
        for (auto& n : nodes)
        {
            if (n.removed || n.type != "SDPA" || n.bottom_count != 4 || n.top_count != 1)
                continue;
            char idx_buf[8];
            std::snprintf(idx_buf, sizeof(idx_buf), "%02d", kv_layers);
            const std::string key_in = std::string("te_cache_k_in_") + idx_buf;
            const std::string val_in = std::string("te_cache_v_in_") + idx_buf;
            const std::string key_out = std::string("te_cache_k_out_") + idx_buf;
            const std::string val_out = std::string("te_cache_v_out_") + idx_buf;

            n.bottom_count = 6;
            n.top_count = 3;
            n.bottoms.push_back(key_in);
            n.bottoms.push_back(val_in);
            n.tops.push_back(key_out);
            n.tops.push_back(val_out);
            bool has_kvc_attr = false;
            for (auto& a : n.attrs)
            {
                if (a.compare(0, 2, "7=") == 0)
                {
                    a = "7=1";
                    has_kvc_attr = true;
                }
            }
            if (!has_kvc_attr)
                n.attrs.push_back("7=1");

            ParamNode in_k;
            in_k.type = "Input";
            in_k.name = std::string("te_kv_k_") + idx_buf;
            in_k.bottom_count = 0;
            in_k.top_count = 1;
            in_k.tops = {key_in};
            kv_inputs.push_back(std::move(in_k));

            ParamNode in_v;
            in_v.type = "Input";
            in_v.name = std::string("te_kv_v_") + idx_buf;
            in_v.bottom_count = 0;
            in_v.top_count = 1;
            in_v.tops = {val_in};
            kv_inputs.push_back(std::move(in_v));

            kv_layers++;
        }
        if (out_kvcache_layers) *out_kvcache_layers = kv_layers;
    }

    if (pruned_edit_nodes == 0 && kv_layers == 0
        && fused_swiglu == 0 && fused_swiglu_gemm == 0
        && fused_prepv == 0 && fused_attn_unpack == 0 && fused_permute_rope == 0)
    {
        fprintf(stderr, "[QwenTeFused] no changes (layers %zu unchanged)\n", nodes.size());
        return true;
    }

    std::unordered_map<std::string, int> blob_ids;
    int final_layers = 0;
    std::ostringstream body;
    for (const auto& n : kv_inputs)
    {
        final_layers++;
        for (const auto& t : n.tops) blob_ids.emplace(t, (int)blob_ids.size());
        body << n.serialize() << '\n';
    }
    for (const auto& n : nodes)
    {
        if (n.removed)
            continue;
        final_layers++;
        for (const auto& b : n.bottoms) blob_ids.emplace(b, (int)blob_ids.size());
        for (const auto& t : n.tops) blob_ids.emplace(t, (int)blob_ids.size());
        body << n.serialize() << '\n';
    }

    std::ostringstream out;
    out << lines[0] << '\n' << final_layers << ' ' << blob_ids.size() << '\n' << body.str();
    param = out.str();

    fprintf(stderr, "[QwenTeFused] SwiGLU=%d SwiGLUGemm=%d PrepV=%d AttnUnpack=%d PermuteRope=%d PrunedEdit=%d KvLayers=%d (layers %zu -> %d)\n",
        fused_swiglu, fused_swiglu_gemm, fused_prepv, fused_attn_unpack, fused_permute_rope, pruned_edit_nodes, kv_layers, nodes.size(), final_layers);
    return true;
}

} // namespace qwenimage
