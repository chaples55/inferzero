// 8-lane XMX kernels for Whisper encoder on Intel Xe-HPG / Alchemist (Arc A770, dg2-g10, 32-byte GRFs)
// and other 8-lane XMX GPUs (zero/whisper_engine.h, ARC_WH_XMX).
//
// 1. whisper_x8_gemm: Q8_0 (ACT32, per-32 f32 weight & activation scales) GEMM reusing gemm.cl's exact
//    w.wq / w.wh / aq / asc layouts (0 extra VRAM), tiled with A double-buffered in SLM and B read directly
//    from L1/L2 via coalesced 8-word block reads (4 sends/chunk vs 32), vectorized wh/asc block_read4 loads,
//    optional split DPAS (-DWX_DPASW) and split work-group barrier (-DWX_SPLIT), rgroup L2 swizzling, and
//    2x-unrolled superblock loop with compile-time SLM buffer indices.
//    Integer dot products are exact and the per-32 float scale accumulation order matches gemm.cl line 665
//    (hi 32-block first, then lo 32-block, in (s, j) order): bit-for-bit identical to DP4a gemm.cl.
//    Requires M % 32 == 0, N % (16 * WX_SGX) == 0, K % 256 == 0, ldc % 4 == 0, c_off % 4 == 0.
//
// 2. whisper_attn_x8 / whisper_attn_x8_qkv: FP16 XMX bidirectional encoder self-attention (HD=64,
//    q pre-scaled by 1/sqrt(64)), matching ops_vit.cl's vit_attn_rows layout (q, k, v f16 [nh][Mp][64];
//    out f32 [n][nh*64]). _qkv reads qkv f32 [Mp][3D] + bias f16 [3D] directly, eliminating wh_qkv_split.
//    8 sub-groups per work-group (64 query rows/WG), 32-key double-buffered SLM tiles (2x16-key sub-tiles
//    per barrier), row-wise online softmax with native_exp2 to cut peak GRF pressure, and coalesced output stores.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef WX_SPLIT
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
#define WX_BAR_ARRIVE() intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE)
#define WX_BAR_WAIT() intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE)
#else
#define WX_BAR_ARRIVE() barrier(CLK_LOCAL_MEM_FENCE)
#define WX_BAR_WAIT()
#endif

#define WX_SG 8
#define WX_LS 16

#if defined(cl_intel_subgroup_local_block_io) && !defined(WX_SLM_SCALAR)
#define WX_SLM_RD4(p) as_int4(intel_sub_group_block_read4((__local const uint*)(p)))
#define WX_SLM_RD8(p) as_int8(intel_sub_group_block_read8((__local const uint*)(p)))
#define WX_SLM_WR(p, v) intel_sub_group_block_write((__local uint*)(p), (v))
#else
inline int4 wx_slm_rd4_s(__local const uint* p) {
  const int l = (int)get_sub_group_local_id();
  return (int4)(as_int(p[l]), as_int(p[8 + l]), as_int(p[16 + l]), as_int(p[24 + l]));
}
inline int8 wx_slm_rd8_s(__local const uint* p) {
  const int l = (int)get_sub_group_local_id();
  return (int8)(as_int(p[l]), as_int(p[8 + l]), as_int(p[16 + l]), as_int(p[24 + l]),
                as_int(p[32 + l]), as_int(p[40 + l]), as_int(p[48 + l]), as_int(p[56 + l]));
}
#define WX_SLM_RD4(p) wx_slm_rd4_s(p)
#define WX_SLM_RD8(p) wx_slm_rd8_s(p)
#define WX_SLM_WR(p, v) (((__local uint*)(p))[get_sub_group_local_id()] = (v))
#endif

// ============================================================================
// 1. 8-lane INT8 XMX Q8_0 GEMM (ACT32, 32 x (16 * WX_SGX) work-group tile)
// ============================================================================
#ifndef WX_SGX
#define WX_SGX 8
#endif
#define WX_NT 4            // 8-row DPAS tiles per sub-group and work-group (32 rows)
#define WX_TM (WX_NT * 8)  // 32 rows per work-group
#if (WX_TM % WX_SGX) != 0
#error "whisper_x8: WX_SGX must divide 32"
#endif
#define WX_RPS (WX_TM / WX_SGX)  // rows loaded into SLM per sub-group per chunk

#ifdef WX_DPASW
#if (WX_SGX & 1) != 0
#error "whisper_x8: WX_DPASW requires an even WX_SGX"
#endif
#pragma OPENCL EXTENSION cl_intel_subgroup_split_matrix_multiply_accumulate : enable
#define WX_A_T int4
#define WX_SLM_RD_A(p, sx) WX_SLM_RD4((p) + ((sx) & 1) * 32)
#define WX_MAD_I8(a, b, c) intel_sub_group_i8_i8_split_matrix_mad_k32((a), (b), (c))
#else
#define WX_A_T int8
#define WX_SLM_RD_A(p, sx) WX_SLM_RD8(p)
#define WX_MAD_I8(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (c))
#endif

inline void wx_load_a_chunk(__global const char* aq_m0, int K, int s, int j, int sx, uint2* pref) {
  const int base_r = sx * WX_RPS;
  const int k_off = s * 256 + j * 64;
#pragma unroll
  for (int i = 0; i < WX_RPS; ++i) {
    __global const uint* rp = (__global const uint*)(aq_m0 + (size_t)(base_r + i) * K + k_off);
    pref[i] = intel_sub_group_block_read2(rp);
  }
}

inline void wx_store_a_chunk(__local uint* dst_buf, int j, int sx, const uint2* pref) {
  const int base_r = sx * WX_RPS;
  __local uint* dlo = dst_buf + (j * 2 + 0) * 256 + base_r * 8;
  __local uint* dhi = dst_buf + (j * 2 + 1) * 256 + base_r * 8;
#pragma unroll
  for (int i = 0; i < WX_RPS; ++i) {
    WX_SLM_WR(dlo + i * 8, pref[i].s0);
    WX_SLM_WR(dhi + i * 8, pref[i].s1);
  }
}

// Accumulate one 32-element half-chunk (h=1: elements 32..63, h=0: elements 0..31) for all 32 rows x 16 cols.
// Processes row tiles in pairs (t=0..1, then t=2..3) to overlap independent DPAS(W) instructions and SLM reads.
// Exact FMA nesting order matches gemm.cl line 665 when called with h=1 first, then h=0:
//   res[m] = fma(av_lo * dlo, (float)acc_lo, fma(av_hi * dhi, (float)acc_hi, res[m]))
#define WX_ACC_TILE(t, r0, r1, a_sc, d0, d1, res0, res1)        \
  {                                                             \
    const int o_ = (t) * 8;                                     \
    const float a0_ = intel_sub_group_shuffle((a_sc), 0);       \
    const float a1_ = intel_sub_group_shuffle((a_sc), 1);       \
    const float a2_ = intel_sub_group_shuffle((a_sc), 2);       \
    const float a3_ = intel_sub_group_shuffle((a_sc), 3);       \
    const float a4_ = intel_sub_group_shuffle((a_sc), 4);       \
    const float a5_ = intel_sub_group_shuffle((a_sc), 5);       \
    const float a6_ = intel_sub_group_shuffle((a_sc), 6);       \
    const float a7_ = intel_sub_group_shuffle((a_sc), 7);       \
    res0[o_ + 0] = fma(a0_ * (d0), (float)(r0).s0, res0[o_ + 0]); \
    res0[o_ + 1] = fma(a1_ * (d0), (float)(r0).s1, res0[o_ + 1]); \
    res0[o_ + 2] = fma(a2_ * (d0), (float)(r0).s2, res0[o_ + 2]); \
    res0[o_ + 3] = fma(a3_ * (d0), (float)(r0).s3, res0[o_ + 3]); \
    res0[o_ + 4] = fma(a4_ * (d0), (float)(r0).s4, res0[o_ + 4]); \
    res0[o_ + 5] = fma(a5_ * (d0), (float)(r0).s5, res0[o_ + 5]); \
    res0[o_ + 6] = fma(a6_ * (d0), (float)(r0).s6, res0[o_ + 6]); \
    res0[o_ + 7] = fma(a7_ * (d0), (float)(r0).s7, res0[o_ + 7]); \
    res1[o_ + 0] = fma(a0_ * (d1), (float)(r1).s0, res1[o_ + 0]); \
    res1[o_ + 1] = fma(a1_ * (d1), (float)(r1).s1, res1[o_ + 1]); \
    res1[o_ + 2] = fma(a2_ * (d1), (float)(r1).s2, res1[o_ + 2]); \
    res1[o_ + 3] = fma(a3_ * (d1), (float)(r1).s3, res1[o_ + 3]); \
    res1[o_ + 4] = fma(a4_ * (d1), (float)(r1).s4, res1[o_ + 4]); \
    res1[o_ + 5] = fma(a5_ * (d1), (float)(r1).s5, res1[o_ + 5]); \
    res1[o_ + 6] = fma(a6_ * (d1), (float)(r1).s6, res1[o_ + 6]); \
    res1[o_ + 7] = fma(a7_ * (d1), (float)(r1).s7, res1[o_ + 7]); \
  }

inline void wx_gemm_half_compute(const int8 b0, const int8 b1, const float d0, const float d1,
                                 const float4 av4, __local const uint* sa_half, int sx,
                                 float res0[WX_TM], float res1[WX_TM]) {
  // Batch 2 row-tiles at a time: issues 4 independent DPAS(W) instructions back-to-back while
  // keeping peak live r registers bounded (32 GRFs for 2 pairs).
  const WX_A_T a0 = WX_SLM_RD_A(sa_half + 0 * 64, sx);
  const WX_A_T a1 = WX_SLM_RD_A(sa_half + 1 * 64, sx);
  const int8 r0a = WX_MAD_I8(a0, b0, (int8)(0));
  const int8 r1a = WX_MAD_I8(a0, b1, (int8)(0));
  const int8 r0b = WX_MAD_I8(a1, b0, (int8)(0));
  const int8 r1b = WX_MAD_I8(a1, b1, (int8)(0));
  const WX_A_T a2 = WX_SLM_RD_A(sa_half + 2 * 64, sx);
  const WX_A_T a3 = WX_SLM_RD_A(sa_half + 3 * 64, sx);
  WX_ACC_TILE(0, r0a, r1a, av4.s0, d0, d1, res0, res1);
  WX_ACC_TILE(1, r0b, r1b, av4.s1, d0, d1, res0, res1);
  const int8 r0c = WX_MAD_I8(a2, b0, (int8)(0));
  const int8 r1c = WX_MAD_I8(a2, b1, (int8)(0));
  const int8 r0d = WX_MAD_I8(a3, b0, (int8)(0));
  const int8 r1d = WX_MAD_I8(a3, b1, (int8)(0));
  WX_ACC_TILE(2, r0c, r1c, av4.s2, d0, d1, res0, res1);
  WX_ACC_TILE(3, r0d, r1d, av4.s3, d0, d1, res0, res1);
}

// Compute one full 64-element chunk j of superblock s using 4 coalesced 8-word B block reads
// (8x fewer sends than 32x 1-word reads), 1 wh block_read4 (4x fewer), and 2 asc block_read4s (4x fewer).
// Overlaps global loads for the lo half (h=0) with the hi half (h=1) computation.
inline void wx_gemm_chunk(__global const uint* wqp, __global const uint* whp, __global const float* asc,
                          __local const uint* sa_buf, int M, int m0, int s, int j, int sx,
                          float res0[WX_TM], float res1[WX_TM]) {
  __global const uint* dp = wqp + (s * 4 + j) * 256;
  __global const uint* hp = whp + s * 128 + j * 32;

  // Issue hi half (h=1: words 8..15) B reads + chunk weight scales + hi activation scales first.
  const uint8 q2 = intel_sub_group_block_read8(dp + 128);
  const uint8 q3 = intel_sub_group_block_read8(dp + 192);
  const float4 d4 = as_float4(intel_sub_group_block_read4(hp));
  const size_t asc_base = ((size_t)s * 8 + 2 * j) * M + m0;
  const float4 av_hi = as_float4(intel_sub_group_block_read4((__global const uint*)(asc + asc_base + M)));

  // Issue lo half (h=0: words 0..7) B reads + lo activation scales ahead so latency hides behind h=1.
  const uint8 q0 = intel_sub_group_block_read8(dp);
  const uint8 q1 = intel_sub_group_block_read8(dp + 64);
  const float4 av_lo = as_float4(intel_sub_group_block_read4((__global const uint*)(asc + asc_base)));

  // De-interleave Q8_0's 16-col layout: even components = cols 0..7 (lane l), odd = cols 8..15 (lane 8+l).
  const int8 hi0 = as_int8((uint8)(q2.s0, q2.s2, q2.s4, q2.s6, q3.s0, q3.s2, q3.s4, q3.s6));
  const int8 hi1 = as_int8((uint8)(q2.s1, q2.s3, q2.s5, q2.s7, q3.s1, q3.s3, q3.s5, q3.s7));
  // hi half (elements 32..63) first, then lo half (0..31): matches gemm.cl line 665.
  wx_gemm_half_compute(hi0, hi1, d4.s2, d4.s3, av_hi, sa_buf + (j * 2 + 1) * 256, sx, res0, res1);

  const int8 lo0 = as_int8((uint8)(q0.s0, q0.s2, q0.s4, q0.s6, q1.s0, q1.s2, q1.s4, q1.s6));
  const int8 lo1 = as_int8((uint8)(q0.s1, q0.s3, q0.s5, q0.s7, q1.s1, q1.s3, q1.s5, q1.s7));
  wx_gemm_half_compute(lo0, lo1, d4.s0, d4.s1, av_lo, sa_buf + (j * 2 + 0) * 256, sx, res0, res1);
}

// Compute all 4 chunks of superblock s while optionally pipelining superblock s+1's A loads into nxt_buf.
// pref0 holds s+1 chunk 0 (prefetched before WX_BAR_WAIT so global latency overlaps barrier sync).
#define WX_RUN_SB_PIPE(s_idx, cur_buf, nxt_buf, pref_var)                                              \
  {                                                                                                    \
    wx_gemm_chunk(wqp, whp, asc, slm_a[cur_buf], M, m0, (s_idx), 0, sx, res0, res1);                   \
    wx_store_a_chunk(slm_a[nxt_buf], 0, sx, (pref_var));                                               \
    _Pragma("unroll") for (int j = 1; j < 4; ++j) {                                                    \
      wx_load_a_chunk(aq_m0, K, (s_idx) + 1, j, sx, (pref_var));                                       \
      wx_gemm_chunk(wqp, whp, asc, slm_a[cur_buf], M, m0, (s_idx), j, sx, res0, res1);                 \
      wx_store_a_chunk(slm_a[nxt_buf], j, sx, (pref_var));                                             \
    }                                                                                                  \
  }

#define WX_RUN_SB_TAIL(s_idx, cur_buf)                                                                 \
  {                                                                                                    \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {                                                    \
      wx_gemm_chunk(wqp, whp, asc, slm_a[cur_buf], M, m0, (s_idx), j, sx, res0, res1);                 \
    }                                                                                                  \
  }

// Grid: ((N / 16) * 8, M / 32), Local: (WX_SGX * 8, 1).
// Each work-group computes 32 rows x (16 * WX_SGX) cols; each sub-group owns 16 cols (2 halves) x 32 rows.
// Internal rgroup=4 swizzle groups 4 M-tiles per N-block so concurrent WGs share B weights in L1/L2.
__attribute__((intel_reqd_sub_group_size(WX_SG)))
__kernel void whisper_x8_gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                              __global const char* restrict aq, __global const float* restrict asc,
                              __global float* restrict C, int M, int N, int K, int ldc, int c_off,
                              int accumulate, int s_begin, int s_end) {
  (void)N;
  const int sx = (int)get_sub_group_id();
  const int nb = (int)get_num_groups(0), mt = (int)get_num_groups(1);
  const int w = (int)get_group_id(1) * nb + (int)get_group_id(0);
  const int rg = 4;
  const int grp = w / (rg * nb), rem = w % (rg * nb);
  const int rin = min(rg, mt - grp * rg);
  const int cb = rem / rin, row = grp * rg + rem % rin;
  const int m0 = row * WX_TM;
  const int g = cb * WX_SGX + sx;
  const int nsb = K / 256;

  __global const uint* wqp = wq + (size_t)g * nsb * (4 * 16 * WX_LS);
  __global const uint* whp = wh + (size_t)g * nsb * (8 * WX_LS);
  __global const char* aq_m0 = aq + (size_t)m0 * K;

  // Double-buffered A tile: 4 chunks x 2 halves x 32 rows x 8 uints = 2048 uints (8 KB) per buffer.
  __local uint slm_a[2][2048] __attribute__((aligned(64)));

  float res0[WX_TM], res1[WX_TM];
#pragma unroll
  for (int m = 0; m < WX_TM; ++m) {
    res0[m] = 0.0f;
    res1[m] = 0.0f;
  }

  if (s_begin < s_end) {
    uint2 pref[WX_RPS];
    // Preload first superblock into slm_a[0].
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wx_load_a_chunk(aq_m0, K, s_begin, j, sx, pref);
      wx_store_a_chunk(slm_a[0], j, sx, pref);
    }
    WX_BAR_ARRIVE();

    int s = s_begin;
    // 2x unrolled main loop with compile-time buffer indices (0 then 1) and split-barrier overlap.
    for (; s + 1 < s_end; s += 2) {
      wx_load_a_chunk(aq_m0, K, s + 1, 0, sx, pref);
      WX_BAR_WAIT();
      WX_RUN_SB_PIPE(s, 0, 1, pref);
      WX_BAR_ARRIVE();

      const bool has_s2 = (s + 2) < s_end;
      if (has_s2) wx_load_a_chunk(aq_m0, K, s + 2, 0, sx, pref);
      WX_BAR_WAIT();
      if (has_s2) {
        WX_RUN_SB_PIPE(s + 1, 1, 0, pref);
        WX_BAR_ARRIVE();
      } else {
        WX_RUN_SB_TAIL(s + 1, 1);
      }
    }
    if (s < s_end) {
      WX_BAR_WAIT();
      WX_RUN_SB_TAIL(s, 0);
    }
  }

  const int col0 = g * WX_LS;
  const int col1 = col0 + WX_SG;
#pragma unroll
  for (int m = 0; m < WX_TM; ++m) {
    __global uint* cp0 = (__global uint*)(C + c_off + (size_t)(m0 + m) * ldc + col0);
    __global uint* cp1 = (__global uint*)(C + c_off + (size_t)(m0 + m) * ldc + col1);
    float v0 = res0[m];
    float v1 = res1[m];
    if (accumulate == 1) {
      v0 += as_float(intel_sub_group_block_read(cp0));
      v1 += as_float(intel_sub_group_block_read(cp1));
    }
    intel_sub_group_block_write(cp0, as_uint(v0));
    intel_sub_group_block_write(cp1, as_uint(v1));
  }
}

#undef WX_ACC_TILE
#undef WX_RUN_SB_PIPE
#undef WX_RUN_SB_TAIL

// ============================================================================
// 2. 8-lane FP16 XMX Whisper encoder self-attention (HD=64, 64 query rows/WG)
// ============================================================================
#define WXA_HD 64
#define WXA_SG_WG 8  // 8 sub-groups x 8 query rows = 64 query rows per work-group
#define WX_LOG2E 1.44269504088896340736f

// Prefetch a 16-key tile [j0..j0+15] of K and V from f16 global memory into registers.
// Each of the 8 sub-groups loads 2 keys of K (e=0, 1) and 1 key-pair of V (c=sg).
inline void wx_attn_prefetch_kv(__global const half* kh, __global const half* vh, int n, int j0,
                                int sg, uint4* ke, uint4* ko, ushort8* ve, ushort8* vo) {
  const int k_even = j0 + 2 * sg;
  const int k_odd = k_even + 1;
  *ke = (k_even < n) ? intel_sub_group_block_read4((__global const uint*)(kh + (size_t)k_even * WXA_HD))
                     : (uint4)(0u);
  *ko = (k_odd < n) ? intel_sub_group_block_read4((__global const uint*)(kh + (size_t)k_odd * WXA_HD))
                    : (uint4)(0u);
  *ve = (k_even < n) ? intel_sub_group_block_read_us8((__global const ushort*)(vh + (size_t)k_even * WXA_HD))
                     : (ushort8)(0);
  *vo = (k_odd < n) ? intel_sub_group_block_read_us8((__global const ushort*)(vh + (size_t)k_odd * WXA_HD))
                    : (ushort8)(0);
}

inline uint4 wx_pack_k_qkv(__global const float* kp, const half2 bk[4], int lane) {
  const float2 k0 = vload2(lane, kp + 0) + convert_float2(bk[0]);
  const float2 k1 = vload2(lane, kp + 16) + convert_float2(bk[1]);
  const float2 k2 = vload2(lane, kp + 32) + convert_float2(bk[2]);
  const float2 k3 = vload2(lane, kp + 48) + convert_float2(bk[3]);
  return (uint4)(
      (uint)as_ushort(convert_half_rte(k0.s0)) | ((uint)as_ushort(convert_half_rte(k0.s1)) << 16),
      (uint)as_ushort(convert_half_rte(k1.s0)) | ((uint)as_ushort(convert_half_rte(k1.s1)) << 16),
      (uint)as_ushort(convert_half_rte(k2.s0)) | ((uint)as_ushort(convert_half_rte(k2.s1)) << 16),
      (uint)as_ushort(convert_half_rte(k3.s0)) | ((uint)as_ushort(convert_half_rte(k3.s1)) << 16));
}

inline ushort8 wx_pack_v_qkv(__global const float* vp, const half8 bv) {
  const float8 vf = as_float8(intel_sub_group_block_read8((__global const uint*)vp)) + convert_float8(bv);
  return as_ushort8(convert_half8_rte(vf));
}

// Prefetch a 16-key tile [j0..j0+15] of K and V directly from f32 qkv [Mp][3D] + f16 bias.
inline void wx_attn_prefetch_kv_qkv(__global const float* kh, __global const float* vh, int stride3d,
                                    const half2 bk[4], const half8 bv, int n, int j0, int sg, int lane,
                                    uint4* ke, uint4* ko, ushort8* ve, ushort8* vo) {
  const int k_even = j0 + 2 * sg;
  const int k_odd = k_even + 1;
  *ke = (k_even < n) ? wx_pack_k_qkv(kh + (size_t)k_even * stride3d, bk, lane) : (uint4)(0u);
  *ko = (k_odd < n) ? wx_pack_k_qkv(kh + (size_t)k_odd * stride3d, bk, lane) : (uint4)(0u);
  *ve = (k_even < n) ? wx_pack_v_qkv(vh + (size_t)k_even * stride3d, bv) : (ushort8)(0);
  *vo = (k_odd < n) ? wx_pack_v_qkv(vh + (size_t)k_odd * stride3d, bv) : (ushort8)(0);
}

// Store a prefetched 16-key tile into transposed SLM layouts ready for SIMD8 f16 DPAS:
//   slm_k: [4 dim-groups g][2 parities e][8 dim-pairs i][8 key-lanes lk] = 512 uints (2 KB)
//   slm_v: [8 dim-groups d8][8 key-pairs c][8 dims lane]                 = 512 uints (2 KB)
inline void wx_attn_store_kv(int sg, int lane, uint4 ke, uint4 ko, ushort8 ve, ushort8 vo,
                             __local uint* dst_k, __local uint* dst_v) {
  const int off = lane * 8 + sg;
  dst_k[(0 * 2 + 0) * 64 + off] = ke.s0;
  dst_k[(1 * 2 + 0) * 64 + off] = ke.s1;
  dst_k[(2 * 2 + 0) * 64 + off] = ke.s2;
  dst_k[(3 * 2 + 0) * 64 + off] = ke.s3;
  dst_k[(0 * 2 + 1) * 64 + off] = ko.s0;
  dst_k[(1 * 2 + 1) * 64 + off] = ko.s1;
  dst_k[(2 * 2 + 1) * 64 + off] = ko.s2;
  dst_k[(3 * 2 + 1) * 64 + off] = ko.s3;

  const int voff = sg * 8 + lane;
  dst_v[0 * 64 + voff] = (uint)ve.s0 | ((uint)vo.s0 << 16);
  dst_v[1 * 64 + voff] = (uint)ve.s1 | ((uint)vo.s1 << 16);
  dst_v[2 * 64 + voff] = (uint)ve.s2 | ((uint)vo.s2 << 16);
  dst_v[3 * 64 + voff] = (uint)ve.s3 | ((uint)vo.s3 << 16);
  dst_v[4 * 64 + voff] = (uint)ve.s4 | ((uint)vo.s4 << 16);
  dst_v[5 * 64 + voff] = (uint)ve.s5 | ((uint)vo.s5 << 16);
  dst_v[6 * 64 + voff] = (uint)ve.s6 | ((uint)vo.s6 << 16);
  dst_v[7 * 64 + voff] = (uint)ve.s7 | ((uint)vo.s7 << 16);
}

// Per-row online softmax using native_exp2 and packing directly into pa.sR to eliminate
// float8 tile_max / mn / corr / p0 / p1 and uint8 w0 / w1 temporaries (~40-56 GRFs saved).
#define WXA_SM_ROW(R, is_first, v0, v1, s0, s1, mx, l, o, pa)                              \
  {                                                                                        \
    const float tm_ = sub_group_reduce_max(fmax((s0).s##R, (s1).s##R));                    \
    if (is_first) {                                                                        \
      (mx).s##R = tm_;                                                                     \
    } else if (tm_ > (mx).s##R) {                                                          \
      const float c_ = native_exp2(((mx).s##R - tm_) * WX_LOG2E);                          \
      (mx).s##R = tm_;                                                                     \
      (l).s##R *= c_;                                                                      \
      (o)[0].s##R *= c_; (o)[1].s##R *= c_; (o)[2].s##R *= c_; (o)[3].s##R *= c_;          \
      (o)[4].s##R *= c_; (o)[5].s##R *= c_; (o)[6].s##R *= c_; (o)[7].s##R *= c_;          \
    }                                                                                      \
    const float mx2_ = (mx).s##R * WX_LOG2E;                                               \
    const float p0_ = (v0) ? native_exp2(fma((s0).s##R, WX_LOG2E, -mx2_)) : 0.0f;          \
    const float p1_ = (v1) ? native_exp2(fma((s1).s##R, WX_LOG2E, -mx2_)) : 0.0f;          \
    (l).s##R += p0_ + p1_;                                                                 \
    (pa).s##R = as_int((uint)as_ushort(convert_half_rte(p0_)) |                            \
                       ((uint)as_ushort(convert_half_rte(p1_)) << 16));                    \
  }

// Compute Q.K^T, row-wise online softmax, and P.V for one 16-key sub-tile in SLM.
inline void wx_attn_compute_sub(__local const uint* sk, __local const uint* sv, const int8 qa[4],
                                int j0, int n, int lane, bool is_first,
                                float8* mx, float8* l, float8 o[8]) {
  float8 s0 = (float8)(0.0f);
  float8 s1 = (float8)(0.0f);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int8 bk0 = WX_SLM_RD8(sk + (g * 2 + 0) * 64);
    const int8 bk1 = WX_SLM_RD8(sk + (g * 2 + 1) * 64);
    s0 = intel_sub_group_f16_f16_matrix_mad_k16(qa[g], bk0, s0);
    s1 = intel_sub_group_f16_f16_matrix_mad_k16(qa[g], bk1, s1);
  }

  const int k_even = j0 + 2 * lane;
  const bool v0 = (k_even < n);
  const bool v1 = (k_even + 1 < n);
  if (!v0) s0 = (float8)(-INFINITY);
  if (!v1) s1 = (float8)(-INFINITY);

  int8 pa;
  WXA_SM_ROW(0, is_first, v0, v1, s0, s1, *mx, *l, o, pa);
  WXA_SM_ROW(1, is_first, v0, v1, s0, s1, *mx, *l, o, pa);
  WXA_SM_ROW(2, is_first, v0, v1, s0, s1, *mx, *l, o, pa);
  WXA_SM_ROW(3, is_first, v0, v1, s0, s1, *mx, *l, o, pa);
  WXA_SM_ROW(4, is_first, v0, v1, s0, s1, *mx, *l, o, pa);
  WXA_SM_ROW(5, is_first, v0, v1, s0, s1, *mx, *l, o, pa);
  WXA_SM_ROW(6, is_first, v0, v1, s0, s1, *mx, *l, o, pa);
  WXA_SM_ROW(7, is_first, v0, v1, s0, s1, *mx, *l, o, pa);

#pragma unroll
  for (int d8 = 0; d8 < 8; ++d8) {
    const int8 bv = WX_SLM_RD8(sv + d8 * 64);
    o[d8] = intel_sub_group_f16_f16_matrix_mad_k16(pa, bv, o[d8]);
  }
}

#undef WXA_SM_ROW

// Coalesced row-major output store: 8 sub-group block writes (256 bytes = 4 cache lines) per row.
#define WXA_STORE_ROW(R)                                                                     \
  if (m0 + (R) < n) {                                                                        \
    const float ir_ = 1.0f / sub_group_reduce_add(l.s##R);                                   \
    __global uint* op_ = (__global uint*)(out + ((size_t)(m0 + (R)) * nh + h) * WXA_HD);     \
    intel_sub_group_block_write(op_ + 0 * WX_SG, as_uint(o[0].s##R * ir_));                  \
    intel_sub_group_block_write(op_ + 1 * WX_SG, as_uint(o[1].s##R * ir_));                  \
    intel_sub_group_block_write(op_ + 2 * WX_SG, as_uint(o[2].s##R * ir_));                  \
    intel_sub_group_block_write(op_ + 3 * WX_SG, as_uint(o[3].s##R * ir_));                  \
    intel_sub_group_block_write(op_ + 4 * WX_SG, as_uint(o[4].s##R * ir_));                  \
    intel_sub_group_block_write(op_ + 5 * WX_SG, as_uint(o[5].s##R * ir_));                  \
    intel_sub_group_block_write(op_ + 6 * WX_SG, as_uint(o[6].s##R * ir_));                  \
    intel_sub_group_block_write(op_ + 7 * WX_SG, as_uint(o[7].s##R * ir_));                  \
  }

inline void wx_attn_store_out(const float8 o[8], const float8 l, int m0, int n, int h, int nh,
                              __global float* out) {
  if (m0 < n) {
    WXA_STORE_ROW(0);
    WXA_STORE_ROW(1);
    WXA_STORE_ROW(2);
    WXA_STORE_ROW(3);
    WXA_STORE_ROW(4);
    WXA_STORE_ROW(5);
    WXA_STORE_ROW(6);
    WXA_STORE_ROW(7);
  }
}

#undef WXA_STORE_ROW

// Shared 32-key double-buffered SLM loop (2x16-key sub-tiles per barrier, halves barriers vs 16-key).
#define WXA_RUN_LOOP(PREFETCH_FN)                                                              \
  {                                                                                            \
    const int ntiles32 = (n + 31) / 32;                                                        \
    uint4 ke, ko;                                                                              \
    ushort8 ve, vo;                                                                            \
    PREFETCH_FN(0, &ke, &ko, &ve, &vo);                                                        \
    wx_attn_store_kv(sg, lane, ke, ko, ve, vo, slm_k[0][0], slm_v[0][0]);                      \
    if (16 < n) {                                                                              \
      PREFETCH_FN(16, &ke, &ko, &ve, &vo);                                                     \
      wx_attn_store_kv(sg, lane, ke, ko, ve, vo, slm_k[0][1], slm_v[0][1]);                    \
    }                                                                                          \
    WX_BAR_ARRIVE();                                                                           \
    int t32 = 0;                                                                               \
    for (; t32 + 1 < ntiles32; t32 += 2) {                                                     \
      const int j0 = t32 * 32, jn = j0 + 32;                                                   \
      PREFETCH_FN(jn, &ke, &ko, &ve, &vo);                                                     \
      WX_BAR_WAIT();                                                                           \
      wx_attn_compute_sub(slm_k[0][0], slm_v[0][0], qa, j0, n, lane, t32 == 0, &mx, &l, o);    \
      wx_attn_store_kv(sg, lane, ke, ko, ve, vo, slm_k[1][0], slm_v[1][0]);                    \
      const bool next_s1 = (jn + 16) < n;                                                      \
      if (next_s1) PREFETCH_FN(jn + 16, &ke, &ko, &ve, &vo);                                   \
      wx_attn_compute_sub(slm_k[0][1], slm_v[0][1], qa, j0 + 16, n, lane, false, &mx, &l, o);  \
      if (next_s1) wx_attn_store_kv(sg, lane, ke, ko, ve, vo, slm_k[1][1], slm_v[1][1]);       \
      WX_BAR_ARRIVE();                                                                         \
                                                                                               \
      const bool has_t2 = (t32 + 2) < ntiles32;                                                \
      const int j1 = j0 + 32, jn2 = j1 + 32;                                                   \
      if (has_t2) PREFETCH_FN(jn2, &ke, &ko, &ve, &vo);                                        \
      WX_BAR_WAIT();                                                                           \
      wx_attn_compute_sub(slm_k[1][0], slm_v[1][0], qa, j1, n, lane, false, &mx, &l, o);       \
      if (has_t2) wx_attn_store_kv(sg, lane, ke, ko, ve, vo, slm_k[0][0], slm_v[0][0]);        \
      const bool cur1_s1 = (j1 + 16) < n;                                                      \
      const bool next2_s1 = has_t2 && (jn2 + 16) < n;                                          \
      if (next2_s1) PREFETCH_FN(jn2 + 16, &ke, &ko, &ve, &vo);                                 \
      if (cur1_s1)                                                                             \
        wx_attn_compute_sub(slm_k[1][1], slm_v[1][1], qa, j1 + 16, n, lane, false, &mx, &l, o);\
      if (next2_s1) wx_attn_store_kv(sg, lane, ke, ko, ve, vo, slm_k[0][1], slm_v[0][1]);      \
      if (has_t2) WX_BAR_ARRIVE();                                                             \
    }                                                                                          \
    if (t32 < ntiles32) {                                                                      \
      const int j0 = t32 * 32;                                                                 \
      WX_BAR_WAIT();                                                                           \
      wx_attn_compute_sub(slm_k[0][0], slm_v[0][0], qa, j0, n, lane, t32 == 0, &mx, &l, o);    \
      if (j0 + 16 < n)                                                                         \
        wx_attn_compute_sub(slm_k[0][1], slm_v[0][1], qa, j0 + 16, n, lane, false, &mx, &l, o);\
    }                                                                                          \
  }

// Grid: (ceil(n / 64) * 64, nh), Local: (64, 1).
// q, k, v: f16 [nh][Mp][64] (q pre-scaled by 1/8 = 0.125f); out: f32 [n][nh * 64].
__attribute__((intel_reqd_sub_group_size(WX_SG)))
__kernel void whisper_attn_x8(__global const half* restrict q, __global const half* restrict k,
                              __global const half* restrict v, int n, int Mp, int nh,
                              __global float* restrict out) {
  if (n <= 0) return;
  const int sg = (int)get_sub_group_id();
  const int lane = (int)get_sub_group_local_id();
  const int h = (int)get_group_id(1);
  const int m0 = (int)get_group_id(0) * 64 + sg * 8;

  __global const half* qh = q + (size_t)h * Mp * WXA_HD;
  __global const half* kh = k + (size_t)h * Mp * WXA_HD;
  __global const half* vh = v + (size_t)h * Mp * WXA_HD;

  // Double-buffered 32-key K and V tiles: 2 * 2 * (2 KB + 2 KB) = 16 KB SLM per work-group.
  __local uint slm_k[2][2][512] __attribute__((aligned(64)));
  __local uint slm_v[2][2][512] __attribute__((aligned(64)));

  int8 qa[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    int x[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int mr = min(m0 + r, n - 1);
      x[r] = as_int(intel_sub_group_block_read((__global const uint*)(qh + (size_t)mr * WXA_HD + g * 16)));
    }
    qa[g] = (int8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
  }

  float8 o[8];
#pragma unroll
  for (int d8 = 0; d8 < 8; ++d8) o[d8] = (float8)(0.0f);
  float8 mx = (float8)(-INFINITY);
  float8 l = (float8)(0.0f);

#define WXA_PF_F16(jpos, pke, pko, pve, pvo) wx_attn_prefetch_kv(kh, vh, n, (jpos), sg, (pke), (pko), (pve), (pvo))
  WXA_RUN_LOOP(WXA_PF_F16)
#undef WXA_PF_F16

  wx_attn_store_out(o, l, m0, n, h, nh, out);
}

// Fused QKV bias + scale + layout + FP16 XMX encoder self-attention (eliminates wh_qkv_split round-trip).
// Grid: (ceil(n / 64) * 64, nh), Local: (64, 1).
// qkv: f32 [Mp][3 * D]; b: f16 [3 * D]; out: f32 [n][nh * 64] (D = nh * 64).
__attribute__((intel_reqd_sub_group_size(WX_SG)))
__kernel void whisper_attn_x8_qkv(__global const float* restrict qkv, __global const half* restrict b,
                                  int n, int D, int nh, __global float* restrict out) {
  if (n <= 0) return;
  const int sg = (int)get_sub_group_id();
  const int lane = (int)get_sub_group_local_id();
  const int h = (int)get_group_id(1);
  const int m0 = (int)get_group_id(0) * 64 + sg * 8;
  const int stride3d = 3 * D;

  __global const float* qh = qkv + h * WXA_HD;
  __global const float* kh = qkv + D + h * WXA_HD;
  __global const float* vh = qkv + 2 * D + h * WXA_HD;
  __global const half* bq = b + h * WXA_HD;
  __global const half* bkp = b + D + h * WXA_HD;
  __global const half* bvp = b + 2 * D + h * WXA_HD;

  // Preload K/V biases in f16 (8 GRFs total) matching vload2 / block_read8 lane layouts.
  half2 bk[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) bk[g] = vload2(0, bkp + g * 16 + 2 * lane);
  const half8 bv = (half8)(bvp[0 * 8 + lane], bvp[1 * 8 + lane], bvp[2 * 8 + lane], bvp[3 * 8 + lane],
                           bvp[4 * 8 + lane], bvp[5 * 8 + lane], bvp[6 * 8 + lane], bvp[7 * 8 + lane]);

  __local uint slm_k[2][2][512] __attribute__((aligned(64)));
  __local uint slm_v[2][2][512] __attribute__((aligned(64)));

  int8 qa[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float2 bqf = convert_float2(vload2(0, bq + g * 16 + 2 * lane));
    int x[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int mr = min(m0 + r, n - 1);
      const float2 q2 = (vload2(lane, qh + (size_t)mr * stride3d + g * 16) + bqf) * 0.125f;
      x[r] = as_int((uint)as_ushort(convert_half_rte(q2.s0)) | ((uint)as_ushort(convert_half_rte(q2.s1)) << 16));
    }
    qa[g] = (int8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
  }

  float8 o[8];
#pragma unroll
  for (int d8 = 0; d8 < 8; ++d8) o[d8] = (float8)(0.0f);
  float8 mx = (float8)(-INFINITY);
  float8 l = (float8)(0.0f);

#define WXA_PF_QKV(jpos, pke, pko, pve, pvo) \
  wx_attn_prefetch_kv_qkv(kh, vh, stride3d, bk, bv, n, (jpos), sg, lane, (pke), (pko), (pve), (pvo))
  WXA_RUN_LOOP(WXA_PF_QKV)
#undef WXA_PF_QKV

  wx_attn_store_out(o, l, m0, n, h, nh, out);
}

#undef WXA_RUN_LOOP
