#include <metal_stdlib>
using namespace metal;

static inline ushort f32_to_bf16_bits(float v) {
    uint r = as_type<uint>(v);
    uint exp = (r >> 23) & 0xffu;
    uint man = r & 0x007fffffu;
    if (exp == 0xffu && man != 0u) {
        return ushort((r >> 16) | 0x0040u);
    }
    uint rnd = ((r >> 16) & 1u) + 0x00007fffu;
    return ushort((r + rnd) >> 16);
}

static inline ushort f8_e4m3_to_bf16_bits(uchar b, float scale) {
    uint r = uint(b);
    uint mag = r & 0x7fu;
    if (mag == 0x7fu) {
        return ushort(0x7fc0u);
    }
    uint sign = (r & 0x80u) << 24;
    float f = as_type<float>((mag << 20) | sign);
    f *= as_type<float>(0x7b800000u);
    f *= scale;
    return f32_to_bf16_bits(f);
}

// Kernel 0: f32_to_bf16 (vec4)
struct P1 { uint n; };
kernel void f32_to_bf16(
    device const float *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant P1 &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint base = idx * 4u;
    if (base + 3u < p.n) {
        float4 v = *(device const float4 *)(src + base);
        ushort4 o = ushort4(
            f32_to_bf16_bits(v.x),
            f32_to_bf16_bits(v.y),
            f32_to_bf16_bits(v.z),
            f32_to_bf16_bits(v.w));
        *(device ushort4 *)(dst + base) = o;
    } else {
        for (uint i = base; i < p.n && i < base + 4u; ++i) {
            dst[i] = f32_to_bf16_bits(src[i]);
        }
    }
}

// Kernel 1: f8_e4m3_to_bf16 (vec4)
struct PF8 { uint n; uint scale_bits; };
kernel void f8_e4m3_to_bf16(
    device const uchar *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant PF8 &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    float scale = as_type<float>(p.scale_bits);
    uint base = idx * 4u;
    if (base + 3u < p.n) {
        uchar4 v = *(device const uchar4 *)(src + base);
        ushort4 o = ushort4(
            f8_e4m3_to_bf16_bits(v.x, scale),
            f8_e4m3_to_bf16_bits(v.y, scale),
            f8_e4m3_to_bf16_bits(v.z, scale),
            f8_e4m3_to_bf16_bits(v.w, scale));
        *(device ushort4 *)(dst + base) = o;
    } else {
        for (uint i = base; i < p.n && i < base + 4u; ++i) {
            dst[i] = f8_e4m3_to_bf16_bits(src[i], scale);
        }
    }
}

// Kernel 2: gemm_nt_bf16_f32
// C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C[M, N]
// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1) (4 simdgroups, 2x2).
struct PGemm { uint m; uint n; uint k; uint alpha_bits; uint beta_bits; };
kernel void gemm_nt_bf16_f32(
    device const bfloat *A [[buffer(0)]],
    device const bfloat *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant PGemm &p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    threadgroup bfloat As[BM][PAD];
    threadgroup bfloat Bs[BK][PAD];
    threadgroup float Cs[BM][BN];

    const uint M = p.m;
    const uint N = p.n;
    const uint K = p.k;
    const float alpha = as_type<float>(p.alpha_bits);
    const float beta = as_type<float>(p.beta_bits);

    const uint row0 = tgpig.y * BM;
    const uint col0 = tgpig.x * BN;
    const uint sg_r = (sg >> 1) * 16;
    const uint sg_c = (sg & 1u) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // 128 threads cooperatively load 32x32 = 1024 elements (8 per thread) of A and B^T.
        for (uint i = tid; i < BM * BK; i += 128) {
            uint lr = i >> 5;
            uint lk = i & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            As[lr][lk] = (gr < M && gk < K) ? A[ulong(gr) * ulong(K) + ulong(gk)] : bfloat(0.0f);

            uint gc = col0 + lr;
            Bs[lk][lr] = (gc < N && gk < K) ? B[ulong(gc) * ulong(K) + ulong(gk)] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_bfloat8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_r][kk], PAD);
            simdgroup_load(ma1, &As[sg_r + 8][kk], PAD);
            simdgroup_load(mb0, &Bs[kk][sg_c], PAD);
            simdgroup_load(mb1, &Bs[kk][sg_c + 8], PAD);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &Cs[sg_r][sg_c], BN);
    simdgroup_store(acc01, &Cs[sg_r][sg_c + 8], BN);
    simdgroup_store(acc10, &Cs[sg_r + 8][sg_c], BN);
    simdgroup_store(acc11, &Cs[sg_r + 8][sg_c + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < BM * BN; i += 128) {
        uint lr = i >> 5;
        uint lc = i & 31u;
        uint gr = row0 + lr;
        uint gc = col0 + lc;
        if (gr < M && gc < N) {
            ulong off = ulong(gr) * ulong(N) + ulong(gc);
            float val = alpha * Cs[lr][lc];
            C[off] = (beta != 0.0f) ? (val + beta * C[off]) : val;
        }
    }
}

// Kernel 3: add_bias_f32
struct PMN { uint m; uint n; };
kernel void add_bias_f32(
    device float *out [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant PMN &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint total = p.m * p.n;
    if (idx >= total) return;
    out[idx] += bias[idx % p.n];
}

// Kernel 4: flash_attn_128 (head_dim = 128, BC = 16 -> 16 KiB shared memory).
// Grid: (ceil(seq / br), nh / gh, batch), Threadgroup: (256, 1, 1) (8 simdgroups).
struct PAttn {
    uint seq;
    uint nh;
    uint nkvh;
    uint causal;
    uint has_mask;
    uint has_gate;
    uint br;
    uint gh;
};
kernel void flash_attn_128(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const uchar *mask [[buffer(3)]],
    device const float *gate [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant PAttn &p [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tix [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint BC = 16;
    threadgroup float smem_k[BC * 128];
    threadgroup float smem_v[BC * 128];
    threadgroup uint smem_m[BC];

    const uint seq = p.seq;
    const uint nh = p.nh;
    const uint nkvh = p.nkvh;
    const uint q_dim = nh << 7;
    const uint kv_dim = nkvh << 7;
    const uint group = nh / nkvh;

    const uint bi = tgpig.z;
    const ulong q_bbase = ulong(bi) * ulong(seq) * ulong(q_dim);
    const ulong kv_bbase = ulong(bi) * ulong(seq) * ulong(kv_dim);

    const uint q_row_in = sg / p.gh;
    const uint h_in = sg % p.gh;
    const uint qi = tgpig.x * p.br + q_row_in;
    const uint hi = tgpig.y * p.gh + h_in;
    const uint kvh = hi / group;

    uint block_limit = seq;
    if (p.causal != 0u) {
        uint cta_max_q = tgpig.x * p.br + p.br;
        if (cta_max_q < seq) block_limit = cta_max_q;
    }

    const ulong q_elem = q_bbase + ulong(qi) * ulong(q_dim) + ulong(hi) * 128ul + ulong(lane) * 4ul;
    bool q_valid = (qi < seq) && (hi < nh);
    if (q_valid && p.has_mask != 0u) {
        q_valid = (mask[qi] != 0);
    }

    float4 qv = q_valid ? *(device const float4 *)(q + q_elem) : float4(0.0f);
    float4 ov = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (uint k_tile = 0; k_tile < block_limit; k_tile += BC) {
        for (uint li = tix; li < BC * 128; li += 256) {
            uint row_j = li >> 7;
            uint col_d = li & 127u;
            uint ki = k_tile + row_j;
            if (ki < seq) {
                ulong k_off = kv_bbase + ulong(ki) * ulong(kv_dim) + ulong(kvh) * 128ul + ulong(col_d);
                smem_k[li] = k[k_off];
                smem_v[li] = v[k_off];
            } else {
                smem_k[li] = 0.0f;
                smem_v[li] = 0.0f;
            }
        }
        if (tix < BC) {
            uint ki = k_tile + tix;
            if (ki >= seq) {
                smem_m[tix] = 0u;
            } else if (p.has_mask != 0u) {
                smem_m[tix] = (mask[ki] != 0) ? 1u : 0u;
            } else {
                smem_m[tix] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            uint tile_len = min(BC, block_limit - k_tile);
            for (uint j = 0; j < tile_len; ++j) {
                uint ki = k_tile + j;
                if (p.causal != 0u && ki > qi) break;
                if (smem_m[j] == 0u) continue;
                uint sb = (j << 7) + (lane << 2);
                float4 kv = *(threadgroup const float4 *)(smem_k + sb);
                float4 vv = *(threadgroup const float4 *)(smem_v + sb);
                float score = simd_sum(dot(qv, kv)) * scale;
                float new_m = max(m_val, score);
                float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
                float pv = exp(score - new_m);
                ov = ov * alpha + pv * vv;
                l_val = l_val * alpha + pv;
                m_val = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi < seq && hi < nh) {
        float4 res = float4(0.0f);
        if (q_valid && l_val > 0.0f) {
            res = ov * (1.0f / l_val);
            if (p.has_gate != 0u) {
                float4 gv = *(device const float4 *)(gate + q_elem);
                res *= 1.0f / (1.0f + exp(-gv));
            }
        }
        *(device float4 *)(out + q_elem) = res;
    }
}

// Kernel 5: rms_norm_f32 (1 threadgroup of 256 threads per row, safe for out == x)
struct PRms { uint rows; uint dim; uint eps_bits; uint offset_one; };
kernel void rms_norm_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant PRms &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.dim);
    float sum_sq = 0.0f;
    for (uint j = tid; j < p.dim; j += 256) {
        float v = x[base + j];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) smem[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) {
            float eps = as_type<float>(p.eps_bits);
            smem[0] = rsqrt(s / float(p.dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    float add_w = (p.offset_one != 0u) ? 1.0f : 0.0f;
    for (uint j = tid; j < p.dim; j += 256) {
        out[base + j] = x[base + j] * inv * (w[j] + add_w);
    }
}

// Kernel 6: adaln_mod_f32
struct PAdaln { uint rows; uint dim; uint scale_off; uint shift_off; };
kernel void adaln_mod_f32(
    device const float *x [[buffer(0)]],
    device const float *mod [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant PAdaln &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint total = p.rows * p.dim;
    if (idx >= total) return;
    uint j = idx % p.dim;
    out[idx] = (1.0f + mod[p.scale_off + j]) * x[idx] + mod[p.shift_off + j];
}

// Kernel 7: gated_residual_add_f32
struct PGres { uint rows; uint dim; uint gate_off; };
kernel void gated_residual_add_f32(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device const float *mod [[buffer(2)]],
    constant PGres &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint total = p.rows * p.dim;
    if (idx >= total) return;
    uint j = idx % p.dim;
    dst[idx] += mod[p.gate_off + j] * src[idx];
}

// Kernel 8: add_inplace_f32
kernel void add_inplace_f32(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant P1 &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n) return;
    dst[idx] += src[idx];
}

// Kernel 9: swiglu_inplace_f32
kernel void swiglu_inplace_f32(
    device float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    constant P1 &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n) return;
    float g = gate[idx];
    gate[idx] = (g / (1.0f + exp(-g))) * up[idx];
}

// Kernel 10: silu_inplace_f32
kernel void silu_inplace_f32(
    device float *x [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n) return;
    float v = x[idx];
    x[idx] = v / (1.0f + exp(-v));
}

// Kernel 11: gelu_tanh_inplace_f32
kernel void gelu_tanh_inplace_f32(
    device float *x [[buffer(0)]],
    constant P1 &p [[buffer(1)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n) return;
    float v = x[idx];
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[idx] = 0.5f * v * (1.0f + tanh(inner));
}

// Kernel 12: rope_1d_neox_apply_f32
struct PRope { uint seq; uint nh; uint head_dim; };
kernel void rope_1d_neox_apply_f32(
    device float *x [[buffer(0)]],
    device const float *cos_t [[buffer(1)]],
    device const float *sin_t [[buffer(2)]],
    constant PRope &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint half_dim = p.head_dim >> 1;
    uint total = p.seq * p.nh * half_dim;
    if (idx >= total) return;
    uint d = idx % half_dim;
    uint tmp = idx / half_dim;
    uint h = tmp % p.nh;
    uint s = tmp / p.nh;
    ulong fbase = ulong(s) * ulong(half_dim) + ulong(d);
    float c = cos_t[fbase];
    float sn = sin_t[fbase];
    ulong base = (ulong(s) * ulong(p.nh) + ulong(h)) * ulong(p.head_dim);
    float x0 = x[base + d];
    float x1 = x[base + half_dim + d];
    x[base + d] = x0 * c - x1 * sn;
    x[base + half_dim + d] = x1 * c + x0 * sn;
}

// Kernel 13: rope_3d_interleaved_apply_f32
kernel void rope_3d_interleaved_apply_f32(
    device float *x [[buffer(0)]],
    device const float *cos_t [[buffer(1)]],
    device const float *sin_t [[buffer(2)]],
    constant PRope &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint half_dim = p.head_dim >> 1;
    uint total = p.seq * p.nh * half_dim;
    if (idx >= total) return;
    uint d = idx % half_dim;
    uint tmp = idx / half_dim;
    uint h = tmp % p.nh;
    uint s = tmp / p.nh;
    ulong fbase = ulong(s) * ulong(half_dim) + ulong(d);
    float c = cos_t[fbase];
    float sn = sin_t[fbase];
    ulong base = (ulong(s) * ulong(p.nh) + ulong(h)) * ulong(p.head_dim) + ulong(2 * d);
    float x0 = x[base];
    float x1 = x[base + 1];
    x[base] = c * x0 - sn * x1;
    x[base + 1] = sn * x0 + c * x1;
}

// Kernel 14: copy_slice_f32
struct PCopy { uint src_off; uint dst_off; uint len; };
kernel void copy_slice_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant PCopy &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.len) return;
    dst[ulong(p.dst_off) + ulong(idx)] = src[ulong(p.src_off) + ulong(idx)];
}

// Kernel 15: softmax_rows_f32 (1 threadgroup of 256 threads per row)
struct PSoftmax { uint rows; uint cols; uint scale_bits; };
kernel void softmax_rows_f32(
    device float *x [[buffer(0)]],
    constant PSoftmax &p [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    float scale = as_type<float>(p.scale_bits);

    float mval = -INFINITY;
    for (uint j = tid; j < p.cols; j += 256) {
        float v = x[base + j] * scale;
        x[base + j] = v;
        mval = max(mval, v);
    }
    mval = simd_max(mval);
    if (lane == 0) smem[sg] = mval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float m = (lane < 8) ? smem[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0) smem[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mval = smem[0];

    float sum = 0.0f;
    for (uint j = tid; j < p.cols; j += 256) {
        float e = exp(x[base + j] - mval);
        x[base + j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) smem[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) smem[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint j = tid; j < p.cols; j += 256) {
        x[base + j] *= inv;
    }
}

// Kernel 16: channel_rms_norm_chw_f32
struct PChNorm { uint c; uint h; uint w; uint apply_silu; };
kernel void channel_rms_norm_chw_f32(
    device const float *x [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant PChNorm &p [[buffer(3)]],
    uint pos [[thread_position_in_grid]])
{
    uint hw = p.h * p.w;
    if (pos >= hw) return;
    float sum_sq = 0.0f;
    for (uint ch = 0; ch < p.c; ++ch) {
        float v = x[ulong(ch) * ulong(hw) + ulong(pos)];
        sum_sq += v * v;
    }
    float norm = sqrt(sum_sq);
    float inv = (norm > 1e-12f) ? (sqrt(float(p.c)) / norm) : 0.0f;
    for (uint ch = 0; ch < p.c; ++ch) {
        ulong off = ulong(ch) * ulong(hw) + ulong(pos);
        float y = x[off] * inv * gamma[ch];
        if (p.apply_silu != 0u) {
            y = y / (1.0f + exp(-y));
        }
        out[off] = y;
    }
}

// Kernel 17: im2col_3x3_pad1_tile_f32
struct PIm2Col { uint c; uint h; uint w; uint y0; uint tile_h; };
kernel void im2col_3x3_pad1_tile_f32(
    device const float *x [[buffer(0)]],
    device float *out_cols [[buffer(1)]],
    constant PIm2Col &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint k_dim = p.c * 9;
    uint rows = p.tile_h * p.w;
    if (idx >= rows * k_dim) return;
    uint col = idx % k_dim;
    uint r = idx / k_dim;
    uint xi = r % p.w;
    uint ty = r / p.w;
    uint y = p.y0 + ty;
    uint ch = col / 9;
    uint k = col % 9;
    int sy = int(y) + int(k / 3) - 1;
    int sx = int(xi) + int(k % 3) - 1;
    float val = 0.0f;
    if (sy >= 0 && sy < int(p.h) && sx >= 0 && sx < int(p.w)) {
        val = x[(ulong(ch) * ulong(p.h) + ulong(sy)) * ulong(p.w) + ulong(sx)];
    }
    out_cols[idx] = val;
}

// Kernel 18: col_out_to_chw_tile_bias_f32
struct PColOut { uint out_c; uint h; uint w; uint y0; uint tile_h; };
kernel void col_out_to_chw_tile_bias_f32(
    device const float *y_tile [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *out_chw [[buffer(2)]],
    constant PColOut &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint rows = p.tile_h * p.w;
    if (idx >= rows * p.out_c) return;
    uint oc = idx % p.out_c;
    uint r = idx / p.out_c;
    uint xi = r % p.w;
    uint ty = r / p.w;
    uint hw = p.h * p.w;
    ulong dst = ulong(oc) * ulong(hw) + ulong(p.y0 + ty) * ulong(p.w) + ulong(xi);
    out_chw[dst] = y_tile[idx] + bias[oc];
}

// Kernel 19: chw_to_hwc_f32
struct PChw { uint c; uint hw; };
kernel void chw_to_hwc_f32(
    device const float *x [[buffer(0)]],
    device float *out_hwc [[buffer(1)]],
    constant PChw &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint total = p.c * p.hw;
    if (idx >= total) return;
    uint pos = idx % p.hw;
    uint ch = idx / p.hw;
    out_hwc[ulong(pos) * ulong(p.c) + ulong(ch)] = x[idx];
}

// Kernel 20: nearest_upsample_2x_chw_f32
struct PUp { uint c; uint h; uint w; };
kernel void nearest_upsample_2x_chw_f32(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant PUp &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint h2 = p.h * 2;
    uint w2 = p.w * 2;
    uint hw2 = h2 * w2;
    if (idx >= p.c * hw2) return;
    uint rem = idx % hw2;
    uint ch = idx / hw2;
    uint dy = rem / w2;
    uint dx = rem % w2;
    uint sy = dy >> 1;
    uint sx = dx >> 1;
    out[idx] = x[(ulong(ch) * ulong(p.h) + ulong(sy)) * ulong(p.w) + ulong(sx)];
}

// Kernel 21: pack_q_group_bf16
struct PPackQ { uint seq; uint nh; uint h0; uint cur_g; };
kernel void pack_q_group_bf16(
    device const float *q [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant PPackQ &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint total_v4 = p.cur_g * p.seq * 32u;
    if (idx >= total_v4) return;
    uint d4 = idx & 31u;
    uint row = idx >> 5;
    uint s = row % p.seq;
    uint g_i = row / p.seq;
    uint h = p.h0 + g_i;
    ulong src_off = (ulong(s) * ulong(p.nh) + ulong(h)) * 128ul + ulong(d4) * 4ul;
    float4 v = *(device const float4 *)(q + src_off);
    ushort4 o = ushort4(
        f32_to_bf16_bits(v.x),
        f32_to_bf16_bits(v.y),
        f32_to_bf16_bits(v.z),
        f32_to_bf16_bits(v.w));
    *(device ushort4 *)(dst + ulong(row) * 128ul + ulong(d4) * 4ul) = o;
}

// Kernel 22: pack_kv_head_bf16
struct PPackKV { uint seq; uint nkvh; uint kvh; };
kernel void pack_kv_head_bf16(
    device const float *kv [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant PPackKV &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint total_v4 = p.seq * 32u;
    if (idx >= total_v4) return;
    uint d4 = idx & 31u;
    uint s = idx >> 5;
    ulong src_off = (ulong(s) * ulong(p.nkvh) + ulong(p.kvh)) * 128ul + ulong(d4) * 4ul;
    float4 v = *(device const float4 *)(kv + src_off);
    ushort4 o = ushort4(
        f32_to_bf16_bits(v.x),
        f32_to_bf16_bits(v.y),
        f32_to_bf16_bits(v.z),
        f32_to_bf16_bits(v.w));
    *(device ushort4 *)(dst + ulong(s) * 128ul + ulong(d4) * 4ul) = o;
}

// Kernel 23: masked_softmax_to_bf16
struct PMaskSm { uint rows; uint seq; uint has_mask; uint scale_bits; };
kernel void masked_softmax_to_bf16(
    device const float *scores [[buffer(0)]],
    device const uchar *mask [[buffer(1)]],
    device ushort *probs [[buffer(2)]],
    constant PMaskSm &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.seq);
    uint qi = row % p.seq;
    if (p.has_mask != 0u && mask[qi] == 0) {
        for (uint j = tid; j < p.seq; j += 256u) {
            probs[base + j] = 0u;
        }
        return;
    }
    float scale = as_type<float>(p.scale_bits);
    float m = -INFINITY;
    for (uint j = tid; j < p.seq; j += 256u) {
        if (p.has_mask == 0u || mask[j] != 0) {
            m = max(m, scores[base + j] * scale);
        }
    }
    m = simd_max(m);
    if (lane == 0) smem[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float x = (lane < 8) ? smem[lane] : -INFINITY;
        x = simd_max(x);
        if (lane == 0) smem[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = smem[0];
    if (gmax == -INFINITY) {
        for (uint j = tid; j < p.seq; j += 256u) {
            probs[base + j] = 0u;
        }
        return;
    }
    float s = 0.0f;
    for (uint j = tid; j < p.seq; j += 256u) {
        if (p.has_mask == 0u || mask[j] != 0) {
            s += exp(scores[base + j] * scale - gmax);
        }
    }
    s = simd_sum(s);
    if (lane == 0) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = simd_sum(x);
        if (lane == 0) smem[0] = (x > 0.0f) ? (1.0f / x) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = smem[0];
    for (uint j = tid; j < p.seq; j += 256u) {
        if (p.has_mask == 0u || mask[j] != 0) {
            probs[base + j] = f32_to_bf16_bits(exp(scores[base + j] * scale - gmax) * inv_sum);
        } else {
            probs[base + j] = 0u;
        }
    }
}

// Kernel 24: unpack_o_group_gate_f32
struct PUnpackO { uint seq; uint nh; uint h0; uint cur_g; uint has_gate; };
kernel void unpack_o_group_gate_f32(
    device const float *src [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant PUnpackO &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint total_v4 = p.cur_g * p.seq * 32u;
    if (idx >= total_v4) return;
    uint d4 = idx & 31u;
    uint row = idx >> 5;
    uint s = row % p.seq;
    uint g_i = row / p.seq;
    uint h = p.h0 + g_i;
    float4 ov = *(device const float4 *)(src + ulong(row) * 128ul + ulong(d4) * 4ul);
    ulong dst_off = (ulong(s) * ulong(p.nh) + ulong(h)) * 128ul + ulong(d4) * 4ul;
    if (p.has_gate != 0u) {
        float4 gv = *(device const float4 *)(gate + dst_off);
        ov *= 1.0f / (1.0f + exp(-gv));
    }
    *(device float4 *)(out + dst_off) = ov;
}
