// Weight-only quantized Gemm custom layer (Q8_0 / Q4_1, group_size=32) for ncnn Vulkan.

#include "quant_gemm.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if NCNN_VULKAN
#include "gpu.h"
#include "pipeline.h"
#endif

namespace qwenimage {

namespace {

constexpr int kQTypeQ8_0 = 1;
constexpr int kQTypeQ4_1 = 3;
constexpr int kQTypeQ2_1 = 4;

inline float fp16_bits_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0)
    {
        if (mant == 0)
        {
            bits = sign;
        }
        else
        {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0)
            {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    }
    else if (exp == 31)
    {
        bits = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

#if NCNN_VULKAN

// Tiled 64x64x32 Shared-Memory Q8_0 GEMM (group_size = 32, 16x16 workgroup, 4x4 thread tile)
static const char k_quant_gemm_q8_shader[] = R"glsl(
#version 450

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float A_tile[64][33];
shared float B_tile[64][33];

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 64;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0;

    const int k_u32_stride = p.K >> 2;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

        // Cooperative load A_tile[64][32]
#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 2; i++)
            {
                const int idx = tid + i * 256;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col));
                    A_tile[r0 + 0][col] = v.x;
                    A_tile[r0 + 1][col] = v.y;
                    A_tile[r0 + 2][col] = v.z;
                    A_tile[r0 + 3][col] = v.w;
                }
                else
                {
                    A_tile[r0 + 0][col] = 0.0;
                    A_tile[r0 + 1][col] = 0.0;
                    A_tile[r0 + 2][col] = 0.0;
                    A_tile[r0 + 3][col] = 0.0;
                }
            }
        }
#else
        for (int i = 0; i < 8; i++)
        {
            const int idx = tid + i * 256;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            if (gm < p.M)
                A_tile[row][col] = float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col));
            else
                A_tile[row][col] = 0.0;
        }
#endif

        // Cooperative load + dequant B_tile[64][32] (2 uint32 = 8 int8 per thread)
        for (int i = 0; i < 2; i++)
        {
            const int idx = tid + i * 256;
            const int row = idx >> 3;
            const int ucol = idx & 7;
            const int gn = block_n + row;
            if (gn < p.N)
            {
                float sc = 0.0;
                if (ucol == 0)
                {
                    const int s_idx = gn * p.groups_per_row + g;
                    const vec2 sp = unpackHalf2x16(scales_data[s_idx >> 1]);
                    sc = ((s_idx & 1) == 0) ? sp.x : sp.y;
                }
                sc = subgroupShuffle(sc, uint(lane & ~7));
                const int packed = int(qdata_data[gn * k_u32_stride + (g << 3) + ucol]);
                const int c0 = ucol << 2;
                B_tile[row][c0 + 0] = float(bitfieldExtract(packed, 0, 8)) * sc;
                B_tile[row][c0 + 1] = float(bitfieldExtract(packed, 8, 8)) * sc;
                B_tile[row][c0 + 2] = float(bitfieldExtract(packed, 16, 8)) * sc;
                B_tile[row][c0 + 3] = float(bitfieldExtract(packed, 24, 8)) * sc;
            }
            else
            {
                const int c0 = ucol << 2;
                B_tile[row][c0 + 0] = 0.0;
                B_tile[row][c0 + 1] = 0.0;
                B_tile[row][c0 + 2] = 0.0;
                B_tile[row][c0 + 3] = 0.0;
            }
        }

        barrier();

        const int m0 = ly << 2;
        const int n0 = lx << 2;
        for (int k = 0; k < 32; k++)
        {
            const float a0 = A_tile[m0 + 0][k];
            const float a1 = A_tile[m0 + 1][k];
            const float a2 = A_tile[m0 + 2][k];
            const float a3 = A_tile[m0 + 3][k];

            const float b0 = B_tile[n0 + 0][k];
            const float b1 = B_tile[n0 + 1][k];
            const float b2 = B_tile[n0 + 2][k];
            const float b3 = B_tile[n0 + 3][k];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        barrier();
    }

#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    const int gn0 = block_n + (lx << 2);
    if (gmb < M4)
    {
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]));
        }
    }
#else
    const int gm0 = block_m + (ly << 2);
    const int gn0 = block_n + (lx << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st1(top_blob_data, gm * p.N + gn, acc[i][j]);
        }
    }
#endif
}
)glsl";

// Tiled 64x64x32 Shared-Memory Q4_1 GEMM (group_size = 32, 16x16 workgroup, 4x4 thread tile)
static const char k_quant_gemm_q4_1_shader[] = R"glsl(
#version 450

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float A_tile[64][33];
shared float B_tile[64][33];

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 64;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0;

    const int k_u32_stride = p.K >> 3;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

        // Cooperative load A_tile[64][32]
#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 2; i++)
            {
                const int idx = tid + i * 256;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col));
                    A_tile[r0 + 0][col] = v.x;
                    A_tile[r0 + 1][col] = v.y;
                    A_tile[r0 + 2][col] = v.z;
                    A_tile[r0 + 3][col] = v.w;
                }
                else
                {
                    A_tile[r0 + 0][col] = 0.0;
                    A_tile[r0 + 1][col] = 0.0;
                    A_tile[r0 + 2][col] = 0.0;
                    A_tile[r0 + 3][col] = 0.0;
                }
            }
        }
#else
        for (int i = 0; i < 8; i++)
        {
            const int idx = tid + i * 256;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            if (gm < p.M)
                A_tile[row][col] = float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col));
            else
                A_tile[row][col] = 0.0;
        }
#endif

        // Cooperative load + dequant B_tile[64][32] (1 uint32 = 8 nibbles per thread)
        {
            const int row = tid >> 2;
            const int ucol = tid & 3;
            const int gn = block_n + row;
            const int c0 = ucol << 3;
            if (gn < p.N)
            {
                vec2 sm = vec2(0.0);
                if (ucol == 0)
                    sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = subgroupShuffle(sm.x, uint(lane & ~3));
                const float mn = subgroupShuffle(sm.y, uint(lane & ~3));
                const uint packed = qdata_data[gn * k_u32_stride + (g << 2) + ucol];
                B_tile[row][c0 + 0] = float((packed >> 0)  & 0xFu) * sc + mn;
                B_tile[row][c0 + 1] = float((packed >> 4)  & 0xFu) * sc + mn;
                B_tile[row][c0 + 2] = float((packed >> 8)  & 0xFu) * sc + mn;
                B_tile[row][c0 + 3] = float((packed >> 12) & 0xFu) * sc + mn;
                B_tile[row][c0 + 4] = float((packed >> 16) & 0xFu) * sc + mn;
                B_tile[row][c0 + 5] = float((packed >> 20) & 0xFu) * sc + mn;
                B_tile[row][c0 + 6] = float((packed >> 24) & 0xFu) * sc + mn;
                B_tile[row][c0 + 7] = float((packed >> 28) & 0xFu) * sc + mn;
            }
            else
            {
                for (int j = 0; j < 8; j++)
                    B_tile[row][c0 + j] = 0.0;
            }
        }

        barrier();

        const int m0 = ly << 2;
        const int n0 = lx << 2;
        for (int k = 0; k < 32; k++)
        {
            const float a0 = A_tile[m0 + 0][k];
            const float a1 = A_tile[m0 + 1][k];
            const float a2 = A_tile[m0 + 2][k];
            const float a3 = A_tile[m0 + 3][k];

            const float b0 = B_tile[n0 + 0][k];
            const float b1 = B_tile[n0 + 1][k];
            const float b2 = B_tile[n0 + 2][k];
            const float b3 = B_tile[n0 + 3][k];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        barrier();
    }

#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    const int gn0 = block_n + (lx << 2);
    if (gmb < M4)
    {
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]));
        }
    }
#else
    const int gm0 = block_m + (ly << 2);
    const int gn0 = block_n + (lx << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st1(top_blob_data, gm * p.N + gn, acc[i][j]);
        }
    }
#endif
}
)glsl";

// Stage 2+: Autotuned Winner VK_KHR_cooperative_matrix (fp16 16x16x16 -> fp32 acc) Q8_0 GEMM
// 4 Subgroups (128 threads) per 64x128x32 tile -> 2x2 subgroups, each owning 2x4 (32x64) = 8 coopmats
// 19.5 KB SMEM + padded stride=40 maximizes Ada Lovelace SM occupancy while keeping 16 MMA/barrier
static const char k_quant_gemm_q8_coopmat_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float16_t A_tile[64 * 40];
shared float16_t B_tile[128 * 40];
shared float C_scratch[4 * 256];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1; // 0..1 (2 rows of 32 = 64)
    const int sg_n = sg_id & 1;  // 0..1 (2 cols of 64 = 128)

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc02 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc03 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc12 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc13 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int k_u32_stride = p.K >> 2;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 4; i++)
            {
                const int idx = tid + i * 128;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = clamp(vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col)), -65504.0, 65504.0);
                    A_tile[(r0 + 0) * 40 + col] = float16_t(v.x);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(v.y);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(v.z);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(v.w);
                }
                else
                {
                    A_tile[(r0 + 0) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(0.0);
                }
            }
        }
#else
        for (int i = 0; i < 16; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[row * 40 + col] = (gm < p.M) ? float16_t(clamp(float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)), -65504.0, 65504.0)) : float16_t(0.0);
        }
#endif

        for (int i = 0; i < 8; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 3;
            const int ucol = idx & 7;
            const int gn = block_n + row;
            const int c0 = row * 40 + (ucol << 2);
            if (gn < p.N)
            {
                float sc = 0.0;
                if (ucol == 0)
                {
                    const int s_idx = gn * p.groups_per_row + g;
                    const vec2 sp = unpackHalf2x16(scales_data[s_idx >> 1]);
                    sc = ((s_idx & 1) == 0) ? sp.x : sp.y;
                }
                sc = subgroupShuffle(sc, uint(lane & ~7));
                const int packed = int(qdata_data[gn * k_u32_stride + (g << 3) + ucol]);
                B_tile[c0 + 0] = float16_t(float(bitfieldExtract(packed, 0, 8)) * sc);
                B_tile[c0 + 1] = float16_t(float(bitfieldExtract(packed, 8, 8)) * sc);
                B_tile[c0 + 2] = float16_t(float(bitfieldExtract(packed, 16, 8)) * sc);
                B_tile[c0 + 3] = float16_t(float(bitfieldExtract(packed, 24, 8)) * sc);
            }
            else
            {
                B_tile[c0 + 0] = float16_t(0.0);
                B_tile[c0 + 1] = float16_t(0.0);
                B_tile[c0 + 2] = float16_t(0.0);
                B_tile[c0 + 3] = float16_t(0.0);
            }
        }

        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 16;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b2;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b3;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 64 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 64 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b2, B_tile, (sg_n * 64 + 32) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b3, B_tile, (sg_n * 64 + 48) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);

            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc02 = coopMatMulAdd(a0, b2, acc02);
            acc03 = coopMatMulAdd(a0, b3, acc03);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
            acc12 = coopMatMulAdd(a1, b2, acc12);
            acc13 = coopMatMulAdd(a1, b3, acc13);
        }

        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 64;

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(C_scratch[c_off], C_scratch[c_off + 16], C_scratch[c_off + 32], C_scratch[c_off + 48])); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) buffer_st1(top_blob_data, gm * p.N + gn, C_scratch[sg_base + li]); \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif

    STORE_TILE(acc00, 0,  0)
    STORE_TILE(acc01, 0,  16)
    STORE_TILE(acc02, 0,  32)
    STORE_TILE(acc03, 0,  48)
    STORE_TILE(acc10, 16, 0)
    STORE_TILE(acc11, 16, 16)
    STORE_TILE(acc12, 16, 32)
    STORE_TILE(acc13, 16, 48)
    #undef STORE_TILE
}
)glsl";

// Stage 2+: Optimized VK_KHR_cooperative_matrix (fp16 16x16x16 -> fp32 acc) Q4_1 GEMM
// 8 Subgroups (256 threads) per 128x128x32 tile -> 4x2 subgroups, 8 coopmats/subgroup, bank-conflict-free stride=40
static const char k_quant_gemm_q4_1_coopmat_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float16_t A_tile[64 * 40];
shared float16_t B_tile[128 * 40];
shared float C_scratch[4 * 256];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1; // 0..1 (2 rows of 32 = 64)
    const int sg_n = sg_id & 1;  // 0..1 (2 cols of 64 = 128)

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc02 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc03 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc12 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc13 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int k_u32_stride = p.K >> 3;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 4; i++)
            {
                const int idx = tid + i * 128;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = clamp(vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col)), -65504.0, 65504.0);
                    A_tile[(r0 + 0) * 40 + col] = float16_t(v.x);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(v.y);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(v.z);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(v.w);
                }
                else
                {
                    A_tile[(r0 + 0) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(0.0);
                }
            }
        }
#else
        for (int i = 0; i < 16; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[row * 40 + col] = (gm < p.M) ? float16_t(clamp(float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)), -65504.0, 65504.0)) : float16_t(0.0);
        }
#endif

        for (int i = 0; i < 4; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 2;
            const int ucol = idx & 3;
            const int gn = block_n + row;
            const int c0 = row * 40 + (ucol << 3);
            if (gn < p.N)
            {
                vec2 sm = vec2(0.0);
                if (ucol == 0)
                    sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = subgroupShuffle(sm.x, uint(lane & ~3));
                const float mn = subgroupShuffle(sm.y, uint(lane & ~3));
                const uint packed = qdata_data[gn * k_u32_stride + (g << 2) + ucol];
                B_tile[c0 + 0] = float16_t(fma(float((packed >> 0)  & 0xFu), sc, mn));
                B_tile[c0 + 1] = float16_t(fma(float((packed >> 4)  & 0xFu), sc, mn));
                B_tile[c0 + 2] = float16_t(fma(float((packed >> 8)  & 0xFu), sc, mn));
                B_tile[c0 + 3] = float16_t(fma(float((packed >> 12) & 0xFu), sc, mn));
                B_tile[c0 + 4] = float16_t(fma(float((packed >> 16) & 0xFu), sc, mn));
                B_tile[c0 + 5] = float16_t(fma(float((packed >> 20) & 0xFu), sc, mn));
                B_tile[c0 + 6] = float16_t(fma(float((packed >> 24) & 0xFu), sc, mn));
                B_tile[c0 + 7] = float16_t(fma(float((packed >> 28) & 0xFu), sc, mn));
            }
            else
            {
                for (int j = 0; j < 8; j++)
                    B_tile[c0 + j] = float16_t(0.0);
            }
        }

        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 16;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b2;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b3;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 64 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 64 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b2, B_tile, (sg_n * 64 + 32) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b3, B_tile, (sg_n * 64 + 48) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);

            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc02 = coopMatMulAdd(a0, b2, acc02);
            acc03 = coopMatMulAdd(a0, b3, acc03);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
            acc12 = coopMatMulAdd(a1, b2, acc12);
            acc13 = coopMatMulAdd(a1, b3, acc13);
        }

        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 64;

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(C_scratch[c_off], C_scratch[c_off + 16], C_scratch[c_off + 32], C_scratch[c_off + 48])); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) buffer_st1(top_blob_data, gm * p.N + gn, C_scratch[sg_base + li]); \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif

    STORE_TILE(acc00, 0,  0)
    STORE_TILE(acc01, 0,  16)
    STORE_TILE(acc02, 0,  32)
    STORE_TILE(acc03, 0,  48)
    STORE_TILE(acc10, 16, 0)
    STORE_TILE(acc11, 16, 16)
    STORE_TILE(acc12, 16, 32)
    STORE_TILE(acc13, 16, 48)
    #undef STORE_TILE
}
)glsl";

// Stage 2: VK_KHR_cooperative_matrix (fp16 16x16x16 -> fp32 acc) Q2_1 GEMM
// 128 threads, 64x64x32 tile -> 64 rows x 2 uint32/row = EXACTLY 1 uint32 (16 x 2-bit weights) per thread!
static const char k_quant_gemm_q2_1_coopmat_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float16_t A_tile[64 * 32];
shared float16_t B_tile[64 * 32];
shared float C_scratch[4 * 256];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1;
    const int sg_n = sg_id & 1;

    const int block_n = int(gl_WorkGroupID.x) * 64;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int k_u32_stride = p.K >> 4;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 4; i++)
            {
                const int idx = tid + i * 128;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = clamp(vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col)), -65504.0, 65504.0);
                    A_tile[(r0 + 0) * 32 + col] = float16_t(v.x);
                    A_tile[(r0 + 1) * 32 + col] = float16_t(v.y);
                    A_tile[(r0 + 2) * 32 + col] = float16_t(v.z);
                    A_tile[(r0 + 3) * 32 + col] = float16_t(v.w);
                }
                else
                {
                    A_tile[(r0 + 0) * 32 + col] = float16_t(0.0);
                    A_tile[(r0 + 1) * 32 + col] = float16_t(0.0);
                    A_tile[(r0 + 2) * 32 + col] = float16_t(0.0);
                    A_tile[(r0 + 3) * 32 + col] = float16_t(0.0);
                }
            }
        }
#else
        for (int i = 0; i < 16; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[idx] = (gm < p.M) ? float16_t(clamp(float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)), -65504.0, 65504.0)) : float16_t(0.0);
        }
#endif

        // Exactly 1 uint32 (= 16 x 2-bit weights) per thread across 128 threads -> covers 64 x 32!
        {
            const int row = tid >> 1;
            const int ucol = tid & 1;
            const int gn = block_n + row;
            const int c0 = (row << 5) + (ucol << 4);
            if (gn < p.N)
            {
                const vec2 sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = sm.x;
                const float mn = sm.y;
                const uint packed = qdata_data[gn * k_u32_stride + (g << 1) + ucol];
                for (int j = 0; j < 16; j++)
                    B_tile[c0 + j] = float16_t(float((packed >> (j * 2)) & 3u) * sc + mn);
            }
            else
            {
                for (int j = 0; j < 16; j++)
                    B_tile[c0 + j] = float16_t(0.0);
            }
        }

        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 16;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b1;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 32 + k_off, 32, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 32 + k_off, 32, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 32 + 0)  * 32 + k_off, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 32 + 16) * 32 + k_off, 32, gl_CooperativeMatrixLayoutColumnMajor);

            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
        }

        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 32;

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    #define STORE_Q2(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(C_scratch[c_off], C_scratch[c_off + 16], C_scratch[c_off + 32], C_scratch[c_off + 48])); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_Q2(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) buffer_st1(top_blob_data, gm * p.N + gn, C_scratch[sg_base + li]); \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif
    STORE_Q2(acc00, 0,  0)
    STORE_Q2(acc01, 0,  16)
    STORE_Q2(acc10, 16, 0)
    STORE_Q2(acc11, 16, 16)
    #undef STORE_Q2
}
)glsl";

// Stage 1 fallback SIMT shader for Q2_1 (256 threads, 64x64x32 tile)
static const char k_quant_gemm_q2_1_shader[] = R"glsl(
#version 450

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float A_tile[64][33];
shared float B_tile[64][33];

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 64;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0;

    const int k_u32_stride = p.K >> 4;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 2; i++)
            {
                const int idx = tid + i * 256;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col));
                    A_tile[r0 + 0][col] = v.x;
                    A_tile[r0 + 1][col] = v.y;
                    A_tile[r0 + 2][col] = v.z;
                    A_tile[r0 + 3][col] = v.w;
                }
                else
                {
                    A_tile[r0 + 0][col] = 0.0;
                    A_tile[r0 + 1][col] = 0.0;
                    A_tile[r0 + 2][col] = 0.0;
                    A_tile[r0 + 3][col] = 0.0;
                }
            }
        }
#else
        for (int i = 0; i < 8; i++)
        {
            const int idx = tid + i * 256;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[row][col] = (gm < p.M) ? float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)) : 0.0;
        }
#endif

        if (tid < 128)
        {
            const int row = tid >> 1;
            const int ucol = tid & 1;
            const int gn = block_n + row;
            const int c0 = ucol << 4;
            if (gn < p.N)
            {
                const vec2 sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = sm.x;
                const float mn = sm.y;
                const uint packed = qdata_data[gn * k_u32_stride + (g << 1) + ucol];
                for (int j = 0; j < 16; j++)
                    B_tile[row][c0 + j] = float((packed >> (j * 2)) & 3u) * sc + mn;
            }
            else
            {
                for (int j = 0; j < 16; j++)
                    B_tile[row][c0 + j] = 0.0;
            }
        }

        barrier();

        const int m0 = ly << 2;
        const int n0 = lx << 2;
        for (int k = 0; k < 32; k++)
        {
            const float a0 = A_tile[m0 + 0][k];
            const float a1 = A_tile[m0 + 1][k];
            const float a2 = A_tile[m0 + 2][k];
            const float a3 = A_tile[m0 + 3][k];

            const float b0 = B_tile[n0 + 0][k];
            const float b1 = B_tile[n0 + 1][k];
            const float b2 = B_tile[n0 + 2][k];
            const float b3 = B_tile[n0 + 3][k];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        barrier();
    }

#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    const int gn0 = block_n + (lx << 2);
    if (gmb < M4)
    {
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]));
        }
    }
#else
    const int gm0 = block_m + (ly << 2);
    const int gn0 = block_n + (lx << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st1(top_blob_data, gm * p.N + gn, acc[i][j]);
        }
    }
#endif
}
)glsl";

#endif // NCNN_VULKAN

} // namespace

QuantGemm::QuantGemm()
    : qtype_(0), N_(0), K_(0), group_size_(32)
#if NCNN_VULKAN
    , pipeline_(nullptr), pipeline_pack4_(nullptr), use_coopmat_(false)
#endif
{
    one_blob_only = true;
    support_inplace = false;
    support_packing = false;
    support_bf16_storage = true;
    support_fp16_storage = false;
    support_int8_storage = false;

    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = false;
}

int QuantGemm::load_param(const ncnn::ParamDict& pd)
{
    qtype_ = pd.get(0, 0);
    N_ = pd.get(1, 0);
    K_ = pd.get(2, 0);
    group_size_ = pd.get(3, 32);

    if ((qtype_ != kQTypeQ8_0 && qtype_ != kQTypeQ4_1 && qtype_ != kQTypeQ2_1)
        || N_ <= 0 || K_ <= 0 || group_size_ != 32
        || (N_ % 2) != 0 || (K_ % 32) != 0)
    {
        fprintf(stderr, "QuantGemm invalid params: qtype=%d N=%d K=%d G=%d\n", qtype_, N_, K_, group_size_);
        return -1;
    }
    return 0;
}

int QuantGemm::load_model(const ncnn::ModelBin& mb)
{
    const int groups_per_row = K_ / group_size_;
    if (qtype_ == kQTypeQ8_0)
    {
        qdata_ = mb.load(N_ * (K_ / 4), 1);
        scales_ = mb.load((N_ * groups_per_row) / 2, 1);
    }
    else if (qtype_ == kQTypeQ4_1)
    {
        qdata_ = mb.load(N_ * (K_ / 8), 1);
        scales_ = mb.load(N_ * groups_per_row, 1);
    }
    else if (qtype_ == kQTypeQ2_1)
    {
        qdata_ = mb.load(N_ * (K_ / 16), 1);
        scales_ = mb.load(N_ * groups_per_row, 1);
    }
    else
    {
        return -1;
    }

    if (qdata_.empty() || scales_.empty())
        return -100;
    return 0;
}

inline float bf16_bits_to_f32(uint16_t b)
{
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16_bits(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

int QuantGemm::forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w != K_ || bottom_blob.elempack != 1
        || (bottom_blob.elemsize != 4u && bottom_blob.elemsize != 2u))
        return -1;

    const bool is_bf16 = (bottom_blob.elemsize == 2u);
    const int M = bottom_blob.h;
    top_blob.create(N_, M, bottom_blob.elemsize, 1, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const int groups_per_row = K_ / group_size_;
    const uint8_t* qbytes = static_cast<const uint8_t*>(qdata_.data);
    const uint16_t* s_u16 = static_cast<const uint16_t*>(scales_.data);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int m = 0; m < M; m++)
    {
        std::vector<float> a_tmp;
        const float* a_row = nullptr;
        if (is_bf16)
        {
            a_tmp.resize(K_);
            const uint16_t* src_bf16 = bottom_blob.row<const uint16_t>(m);
            for (int k = 0; k < K_; k++)
                a_tmp[k] = bf16_bits_to_f32(src_bf16[k]);
            a_row = a_tmp.data();
        }
        else
        {
            a_row = bottom_blob.row(m);
        }

        float* c_row_f32 = is_bf16 ? nullptr : top_blob.row(m);
        uint16_t* c_row_bf16 = is_bf16 ? top_blob.row<uint16_t>(m) : nullptr;
        for (int n = 0; n < N_; n++)
        {
            float sum = 0.f;
            if (qtype_ == kQTypeQ8_0)
            {
                const int8_t* b_q = reinterpret_cast<const int8_t*>(qbytes) + (size_t)n * K_;
                const uint16_t* b_s = s_u16 + (size_t)n * groups_per_row;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(b_s[g]);
                    const int base = g * 32;
                    float gsum = 0.f;
                    for (int i = 0; i < 32; i++)
                        gsum += a_row[base + i] * (float)b_q[base + i];
                    sum += gsum * sc;
                }
            }
            else if (qtype_ == kQTypeQ4_1)
            {
                const uint8_t* b_q = qbytes + (size_t)n * (K_ / 2);
                const uint16_t* b_sm = s_u16 + (size_t)n * groups_per_row * 2;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(b_sm[g * 2]);
                    const float mn = fp16_bits_to_f32(b_sm[g * 2 + 1]);
                    const int abase = g * 32;
                    const int qbase = g * 16;
                    for (int p = 0; p < 16; p++)
                    {
                        const uint8_t packed = b_q[qbase + p];
                        const float w0 = (float)(packed & 0x0Fu) * sc + mn;
                        const float w1 = (float)((packed >> 4) & 0x0Fu) * sc + mn;
                        sum += a_row[abase + p * 2] * w0 + a_row[abase + p * 2 + 1] * w1;
                    }
                }
            }
            else
            {
                const uint8_t* b_q = qbytes + (size_t)n * (K_ / 4);
                const uint16_t* b_sm = s_u16 + (size_t)n * groups_per_row * 2;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(b_sm[g * 2]);
                    const float mn = fp16_bits_to_f32(b_sm[g * 2 + 1]);
                    const int abase = g * 32;
                    const int qbase = g * 8;
                    for (int b = 0; b < 8; b++)
                    {
                        const uint8_t packed = b_q[qbase + b];
                        for (int j = 0; j < 4; j++)
                        {
                            const float w = (float)((packed >> (j * 2)) & 0x03u) * sc + mn;
                            sum += a_row[abase + b * 4 + j] * w;
                        }
                    }
                }
            }
            if (is_bf16)
                c_row_bf16[n] = f32_to_bf16_bits(sum);
            else
                c_row_f32[n] = sum;
        }
    }
    return 0;
}

#if NCNN_VULKAN

int QuantGemm::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;

    delete pipeline_;
    pipeline_ = nullptr;
    delete pipeline_pack4_;
    pipeline_pack4_ = nullptr;

    // 64x128x32 coopmat tile uses (64*40 + 128*40)*2 + 1024*4 = 19,456 bytes shared memory
    constexpr uint32_t kRequiredCoopMatSmem = 19456;
    use_coopmat_ = opt.use_cooperative_matrix
                   && vkdev->info.support_VK_KHR_cooperative_matrix()
                   && vkdev->info.support_cooperative_matrix()
                   && vkdev->info.support_cooperative_matrix_16_16_16()
                   && vkdev->info.support_fp16_arithmetic()
                   && (vkdev->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)
                   && vkdev->info.max_shared_memory_size() >= kRequiredCoopMatSmem
                   && vkdev->info.subgroup_size() == 32;

    auto pick_shader = [&](bool coop) -> const char* {
        if (qtype_ == kQTypeQ8_0)
            return coop ? k_quant_gemm_q8_coopmat_shader : k_quant_gemm_q8_shader;
        if (qtype_ == kQTypeQ4_1)
            return coop ? k_quant_gemm_q4_1_coopmat_shader : k_quant_gemm_q4_1_shader;
        return coop ? k_quant_gemm_q2_1_coopmat_shader : k_quant_gemm_q2_1_shader;
    };

    auto build_one = [&](bool coop, bool pack4, ncnn::Pipeline*& out_pipe) -> int {
        std::string shader_src(pick_shader(coop));
        if (pack4)
        {
            const auto pos = shader_src.find("#version 450\n");
            if (pos == std::string::npos)
                return -1;
            shader_src.insert(pos + std::strlen("#version 450\n"), "#define QUANT_GEMM_PACK4 1\n");
        }
        std::vector<uint32_t> spirv;
        int ret = ncnn::compile_spirv_module(shader_src.c_str(), opt, spirv);
        if (ret != 0)
            return ret;
        ncnn::Pipeline* pipe = new ncnn::Pipeline(vkdev);
        if (coop)
            pipe->set_local_size_xyz(128, 1, 1);
        else
            pipe->set_local_size_xyz(16, 16, 1);
        ret = pipe->create(
            spirv.data(), spirv.size() * sizeof(uint32_t),
            std::vector<ncnn::vk_specialization_type>());
        if (ret != 0)
        {
            delete pipe;
            return ret;
        }
        out_pipe = pipe;
        return 0;
    };

    auto try_build = [&](bool coop) -> int {
        int ret = build_one(coop, false, pipeline_);
        if (ret != 0)
            return ret;
        if (opt.use_packing_layout)
        {
            ret = build_one(coop, true, pipeline_pack4_);
            if (ret != 0)
            {
                delete pipeline_;
                pipeline_ = nullptr;
                return ret;
            }
        }
        return 0;
    };

    int ret = try_build(use_coopmat_);
    if (ret != 0 && use_coopmat_)
    {
        fprintf(stderr, "QuantGemm coopmat pipeline failed (ret=%d), falling back to SIMT\n", ret);
        use_coopmat_ = false;
        ret = try_build(false);
    }
    if (ret != 0)
    {
        fprintf(stderr, "QuantGemm failed to build Vulkan pipeline (qtype=%d, ret=%d)\n", qtype_, ret);
        return ret;
    }
    return 0;
}

int QuantGemm::destroy_pipeline(const ncnn::Option&)
{
    delete pipeline_;
    pipeline_ = nullptr;
    delete pipeline_pack4_;
    pipeline_pack4_ = nullptr;
    qdata_vk_.release();
    scales_vk_.release();
    return 0;
}

int QuantGemm::upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
{
    // CRITICAL: disable bf16/fp16/packing conversion so raw uint32 quantized bytes upload bit-exact!
    ncnn::Option raw_opt = opt;
    raw_opt.use_bf16_storage = false;
    raw_opt.use_bf16_packed = false;
    raw_opt.use_fp16_storage = false;
    raw_opt.use_fp16_packed = false;
    raw_opt.use_packing_layout = false;

    cmd.record_upload(qdata_, qdata_vk_, raw_opt);
    cmd.record_upload(scales_, scales_vk_, raw_opt);
    if (qdata_vk_.empty() || scales_vk_.empty())
    {
        qdata_vk_.release();
        scales_vk_.release();
        return -100;
    }
    if (opt.lightmode)
    {
        qdata_.release();
        scales_.release();
    }
    return 0;
}

int QuantGemm::forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    const int elempack = bottom_blob.elempack;
    if (bottom_blob.empty() || bottom_blob.dims != 2 || bottom_blob.w != K_ || bottom_blob.h <= 0
        || (elempack != 1 && elempack != 4))
        return -1;

    const ncnn::Pipeline* pipe = (elempack == 4) ? pipeline_pack4_ : pipeline_;
    if (!pipe)
        return -1;

    const int M = bottom_blob.h * elempack;
    const size_t out_elemsize = bottom_blob.elemsize;
    top_blob.create(N_, bottom_blob.h, out_elemsize, elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<ncnn::VkMat> bindings(4);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;
    bindings[2] = qdata_vk_;
    bindings[3] = scales_vk_;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = M;
    constants[1].i = N_;
    constants[2].i = K_;
    constants[3].i = K_ / group_size_;

    ncnn::VkMat dispatcher;
    if (use_coopmat_)
    {
        if (qtype_ == kQTypeQ8_0 || qtype_ == kQTypeQ4_1)
        {
            // local_size = (128, 1, 1), each workgroup covers 64x128 -> gx = ceil(N/128), gy = ceil(M/64)
            dispatcher.w = ((N_ + 127) / 128) * 128;
            dispatcher.h = (M + 63) / 64;
            dispatcher.c = 1;
        }
        else
        {
            // local_size = (128, 1, 1), each workgroup covers 64x64 -> gx = ceil(N/64), gy = ceil(M/64)
            dispatcher.w = ((N_ + 63) / 64) * 128;
            dispatcher.h = (M + 63) / 64;
            dispatcher.c = 1;
        }
    }
    else
    {
        // Workgroup covers 64x64 with local_size 16x16 -> dispatcher size is ceil(N/4) x ceil(M/4)
        dispatcher.w = (N_ + 3) / 4;
        dispatcher.h = (M + 3) / 4;
        dispatcher.c = 1;
    }

    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
    return 0;
}

#endif // NCNN_VULKAN

static ncnn::Layer* quant_gemm_layer_creator(void*)
{
    return new QuantGemm;
}

void register_quant_gemm_layer(ncnn::Net& net)
{
    net.register_custom_layer("QuantGemm", quant_gemm_layer_creator);
}

} // namespace qwenimage
