// 8-lane XMX kernels for Whisper encoder on Intel Xe-HPG / Alchemist (Arc A770, dg2-g10, 32-byte GRFs)
// and other 8-lane XMX GPUs (zero/whisper_engine.h, ARC_WH_XMX).
//
// 1. whisper_x8_gemm: Q8_0 (ACT32, per-32 f32 weight & activation scales) GEMM reusing gemm.cl's exact
//    w.wq / w.wh / aq / asc layouts (0 extra VRAM), tiled with A double-buffered in SLM and B either read
//    directly from L1/L2 (WX_WGY=1, 32 rows/WG) or cooperatively loaded and shared across WX_WGY row
//    sub-groups in SLM (WX_WGY=2: 64 rows/WG, 2x B reuse; WX_WGY=4: 128 rows/WG, 4x B reuse). Uses
//    coalesced 8-word block reads, vectorized wh/asc block_read4 loads, optional split DPAS (-DWX_DPASW)
//    and split work-group barrier (-DWX_SPLIT), rgroup L2 swizzling, and 2x-unrolled loops with
//    compile-time SLM buffer indices.
//    Integer dot products are exact and the per-32 float scale accumulation order matches gemm.cl line 665
//    (hi 32-block first, then lo 32-block, in (s, j) order): bit-for-bit identical to DP4a gemm.cl.
//    Requires M % 32 == 0 (tail rows masked cleanly when M % (32 * WX_WGY) != 0),
//    N % (16 * WX_SGX) == 0, K % 256 == 0, ldc % 4 == 0, c_off % 4 == 0.
//
// 2. whisper_attn_x8: FP16 XMX bidirectional encoder self-attention (HD=64, q pre-scaled by 1/sqrt(64)),
//    matching ops_vit.cl's vit_attn_rows layout (q, k, v f16 [nh][Mp][64]; out f32 [n][nh*64]).
//    8 sub-groups per work-group (64 query rows/WG), K and V double-buffered and pre-transposed in SLM
//    in 16-key spans using even/odd key pairing so P.V needs zero shuffles. All sums and online softmax
//    stay in f32; Q, K, V, P are f16 (matching vit_x.cl).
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
#define WX_SLM_WR4(p, v) intel_sub_group_block_write4((__local uint*)(p), (v))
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
inline void wx_slm_wr4_s(__local uint* p, uint4 v) {
  const int l = (int)get_sub_group_local_id();
  p[l] = v.s0;
  p[8 + l] = v.s1;
  p[16 + l] = v.s2;
  p[24 + l] = v.s3;
}
#define WX_SLM_RD4(p) wx_slm_rd4_s(p)
#define WX_SLM_RD8(p) wx_slm_rd8_s(p)
#define WX_SLM_WR(p, v) (((__local uint*)(p))[get_sub_group_local_id()] = (v))
#define WX_SLM_WR4(p, v) wx_slm_wr4_s((p), (v))
#endif

// ============================================================================
// 1. 8-lane INT8 XMX Q8_0 GEMM (ACT32, (32*WX_WGY) x (16*WX_SGX) work-group tile)
// ============================================================================
#ifndef WX_SGX
#define WX_SGX 8
#endif
#ifndef WX_WGY
#define WX_WGY 1
#endif
#if WX_WGY != 1 && WX_WGY != 2 && WX_WGY != 4
#error "whisper_x8: WX_WGY must be 1, 2, or 4"
#endif
#define WX_NT 4            // 8-row DPAS tiles per sub-group (32 rows/SG)
#define WX_TM (WX_NT * 8)  // 32 rows per sub-group
#define WX_WG_TM (WX_TM * WX_WGY)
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
  do {                                                          \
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
  } while (0)

// Compute one 32-element half-chunk in two 2-tile DPAS(W) bursts.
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

#if WX_WGY > 1
// Single-chunk SLM helpers for WGY=2/4: B is cooperatively loaded across WX_WGY row sub-groups
// and pre-deinterleaved into (hi/lo, half0/half1) layout so every reader SG does 4 clean RD8s.
#define WX_B_LOADS (4 / WX_WGY)

inline void wx_store_a_chunk_1(__local uint* dst_a_sy, int sx, const uint2* pref) {
  const int base_r = sx * WX_RPS;
  __local uint* dlo = dst_a_sy + base_r * 8;
  __local uint* dhi = dst_a_sy + 256 + base_r * 8;
#pragma unroll
  for (int i = 0; i < WX_RPS; ++i) {
    WX_SLM_WR(dlo + i * 8, pref[i].s0);
    WX_SLM_WR(dhi + i * 8, pref[i].s1);
  }
}

inline void wx_load_b_chunk(__global const uint* wqp, int s, int j, int sy, uint8* pref_b) {
  __global const uint* dp = wqp + (s * 4 + j) * 256;
#pragma unroll
  for (int i = 0; i < WX_B_LOADS; ++i) {
    const int qi = sy * WX_B_LOADS + i;
    pref_b[i] = intel_sub_group_block_read8(dp + qi * 64);
  }
}

inline void wx_store_b_chunk(__local uint* dst_b_sx, int sy, const uint8* pref_b) {
#pragma unroll
  for (int i = 0; i < WX_B_LOADS; ++i) {
    const int qi = sy * WX_B_LOADS + i;  // 0..3
    const int hi = qi >> 1;              // 0 = lo (elems 0..31), 1 = hi (elems 32..63)
    const int pt = qi & 1;               // 0 = words 0..3, 1 = words 4..7
    const uint8 q = pref_b[i];
    const uint4 c0 = (uint4)(q.s0, q.s2, q.s4, q.s6);  // half 0 (cols 0..7)
    const uint4 c1 = (uint4)(q.s1, q.s3, q.s5, q.s7);  // half 1 (cols 8..15)
    WX_SLM_WR4(dst_b_sx + (hi * 2 + 0) * 64 + pt * 32, c0);
    WX_SLM_WR4(dst_b_sx + (hi * 2 + 1) * 64 + pt * 32, c1);
  }
}

inline void wx_gemm_chunk_slm(__global const uint* whp, __global const float* asc,
                              __local const uint* sa_a_sy, __local const uint* sb_b_sx,
                              int M, int m0_safe, int s, int j, int sx,
                              float res0[WX_TM], float res1[WX_TM]) {
  __global const uint* hp = whp + s * 128 + j * 32;
  const float4 d4 = as_float4(intel_sub_group_block_read4(hp));
  const size_t asc_base = ((size_t)s * 8 + 2 * j) * M + m0_safe;
  const float4 av_hi = as_float4(intel_sub_group_block_read4((__global const uint*)(asc + asc_base + M)));
  const float4 av_lo = as_float4(intel_sub_group_block_read4((__global const uint*)(asc + asc_base)));

  // hi half (elements 32..63) first, then lo half (0..31): matches gemm.cl line 665.
  const int8 hi0 = WX_SLM_RD8(sb_b_sx + 2 * 64);
  const int8 hi1 = WX_SLM_RD8(sb_b_sx + 3 * 64);
  wx_gemm_half_compute(hi0, hi1, d4.s2, d4.s3, av_hi, sa_a_sy + 256, sx, res0, res1);

  const int8 lo0 = WX_SLM_RD8(sb_b_sx + 0 * 64);
  const int8 lo1 = WX_SLM_RD8(sb_b_sx + 1 * 64);
  wx_gemm_half_compute(lo0, lo1, d4.s0, d4.s1, av_lo, sa_a_sy, sx, res0, res1);
}

// Grid: ((N / 16) * WX_WGY * 8, ceil(M / (32 * WX_WGY))), Local: (WX_SGX * WX_WGY * 8, 1).
// Each work-group computes (32*WX_WGY) rows x (16*WX_SGX) cols with double-buffered A and B in SLM:
//   WX_WGY=2, WX_SGX=8: 8 KB A + 16 KB B = 24 KB SLM (2x B reuse, 16 SGs/WG = 128 threads)
//   WX_WGY=4, WX_SGX=8: 16 KB A + 16 KB B = 32 KB SLM (4x B reuse, 32 SGs/WG = 256 threads)
// Tail sub-groups with m0 >= M clamp A/asc reads to M-32 and skip the C store (0 extra VRAM).
__attribute__((intel_reqd_sub_group_size(WX_SG)))
__kernel void whisper_x8_gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                              __global const char* restrict aq, __global const float* restrict asc,
                              __global float* restrict C, int M, int N, int K, int ldc, int c_off,
                              int accumulate, int s_begin, int s_end) {
  (void)N;
  const int sg = (int)get_sub_group_id();
  const int sx = sg & (WX_SGX - 1);
  const int sy = sg / WX_SGX;
  const int nb = (int)get_num_groups(0), mt = (int)get_num_groups(1);
  const int w = (int)get_group_id(1) * nb + (int)get_group_id(0);
  const int rg = 4;
  const int grp = w / (rg * nb), rem = w % (rg * nb);
  const int rin = min(rg, mt - grp * rg);
  const int cb = rem / rin, row = grp * rg + rem % rin;
  const int m0 = row * WX_WG_TM + sy * WX_TM;
  const int m0_safe = min(m0, M - WX_TM);
  const int g = cb * WX_SGX + sx;
  const int nsb = K / 256;

  __global const uint* wqp = wq + (size_t)g * nsb * (4 * 16 * WX_LS);
  __global const uint* whp = wh + (size_t)g * nsb * (8 * WX_LS);
  __global const char* aq_m0 = aq + (size_t)m0_safe * K;

  __local uint slm_a[2][WX_WGY][512] __attribute__((aligned(64)));
  __local uint slm_b[2][WX_SGX][256] __attribute__((aligned(64)));

  float res0[WX_TM], res1[WX_TM];
#pragma unroll
  for (int m = 0; m < WX_TM; ++m) {
    res0[m] = 0.0f;
    res1[m] = 0.0f;
  }

  if (s_begin < s_end) {
    uint2 pref_a[WX_RPS];
    uint8 pref_b[WX_B_LOADS];
    const int total_c = (s_end - s_begin) * 4;
    const int c_base = s_begin * 4;

    // Preload chunk 0 into buffer 0.
    wx_load_a_chunk(aq_m0, K, s_begin, 0, sx, pref_a);
    wx_load_b_chunk(wqp, s_begin, 0, sy, pref_b);
    wx_store_a_chunk_1(slm_a[0][sy], sx, pref_a);
    wx_store_b_chunk(slm_b[0][sx], sy, pref_b);
    WX_BAR_ARRIVE();

    int c = 0;
    // 2x unrolled chunk loop with compile-time buffer indices (0 -> 1, then 1 -> 0).
    // Stores prefetched chunk into slm[nxt] right after BAR_WAIT to free pref registers
    // before DPAS(W) compute, while reading only from slm[cur].
    for (; c + 2 < total_c; c += 2) {
      const int c0 = c_base + c;
      const int c1 = c0 + 1;
      const int c2 = c0 + 2;

      wx_load_a_chunk(aq_m0, K, c1 >> 2, c1 & 3, sx, pref_a);
      wx_load_b_chunk(wqp, c1 >> 2, c1 & 3, sy, pref_b);
      WX_BAR_WAIT();
      wx_store_a_chunk_1(slm_a[1][sy], sx, pref_a);
      wx_store_b_chunk(slm_b[1][sx], sy, pref_b);
      wx_gemm_chunk_slm(whp, asc, slm_a[0][sy], slm_b[0][sx], M, m0_safe, c0 >> 2, c0 & 3, sx, res0, res1);
      WX_BAR_ARRIVE();

      wx_load_a_chunk(aq_m0, K, c2 >> 2, c2 & 3, sx, pref_a);
      wx_load_b_chunk(wqp, c2 >> 2, c2 & 3, sy, pref_b);
      WX_BAR_WAIT();
      wx_store_a_chunk_1(slm_a[0][sy], sx, pref_a);
      wx_store_b_chunk(slm_b[0][sx], sy, pref_b);
      wx_gemm_chunk_slm(whp, asc, slm_a[1][sy], slm_b[1][sx], M, m0_safe, c1 >> 2, c1 & 3, sx, res0, res1);
      WX_BAR_ARRIVE();
    }
    // total_c is always a positive multiple of 4, so exactly 2 chunks remain here.
    {
      const int c0 = c_base + c;
      const int c1 = c0 + 1;
      wx_load_a_chunk(aq_m0, K, c1 >> 2, c1 & 3, sx, pref_a);
      wx_load_b_chunk(wqp, c1 >> 2, c1 & 3, sy, pref_b);
      WX_BAR_WAIT();
      wx_store_a_chunk_1(slm_a[1][sy], sx, pref_a);
      wx_store_b_chunk(slm_b[1][sx], sy, pref_b);
      wx_gemm_chunk_slm(whp, asc, slm_a[0][sy], slm_b[0][sx], M, m0_safe, c0 >> 2, c0 & 3, sx, res0, res1);
      WX_BAR_ARRIVE();

      WX_BAR_WAIT();
      wx_gemm_chunk_slm(whp, asc, slm_a[1][sy], slm_b[1][sx], M, m0_safe, c1 >> 2, c1 & 3, sx, res0, res1);
    }
  }

  if (m0 < M) {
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
}
#else
// Compute all 4 chunks of superblock s while pipelining superblock s+1's A loads into nxt_buf.
// pref_var holds s+1 chunk 0 (prefetched before WX_BAR_WAIT so global latency overlaps barrier sync).
#define WX_RUN_SB_PIPE(s_idx, cur_buf, nxt_buf, pref_var)                                              \
  do {                                                                                                 \
    wx_gemm_chunk(wqp, whp, asc, slm_a[cur_buf], M, m0, (s_idx), 0, sx, res0, res1);                   \
    wx_store_a_chunk(slm_a[nxt_buf], 0, sx, (pref_var));                                               \
    _Pragma("unroll") for (int j = 1; j < 4; ++j) {                                                    \
      wx_load_a_chunk(aq_m0, K, (s_idx) + 1, j, sx, (pref_var));                                       \
      wx_gemm_chunk(wqp, whp, asc, slm_a[cur_buf], M, m0, (s_idx), j, sx, res0, res1);                 \
      wx_store_a_chunk(slm_a[nxt_buf], j, sx, (pref_var));                                             \
    }                                                                                                  \
  } while (0)
#define WX_RUN_SB_TAIL(s_idx, cur_buf)                                                                 \
  do {                                                                                                 \
    _Pragma("unroll") for (int j = 0; j < 4; ++j)                                                      \
      wx_gemm_chunk(wqp, whp, asc, slm_a[cur_buf], M, m0, (s_idx), j, sx, res0, res1);                 \
  } while (0)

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
    // Preload first superblock into slm_a[0].
    uint2 pref[WX_RPS];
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

#undef WX_RUN_SB_PIPE
#undef WX_RUN_SB_TAIL
#endif  // WX_WGY > 1

#undef WX_ACC_TILE

// ============================================================================
// 2. 8-lane FP16 XMX Whisper encoder self-attention (HD=64, 64 query rows/WG)
// ============================================================================
#define WXA_HD 64
#define WXA_SG_WG 8  // 8 sub-groups x 8 query rows = 64 query rows per work-group

inline float8 wx_max8(float8 v) {
  return (float8)(sub_group_reduce_max(v.s0), sub_group_reduce_max(v.s1), sub_group_reduce_max(v.s2),
                  sub_group_reduce_max(v.s3), sub_group_reduce_max(v.s4), sub_group_reduce_max(v.s5),
                  sub_group_reduce_max(v.s6), sub_group_reduce_max(v.s7));
}

inline float8 wx_sum8(float8 v) {
  return (float8)(sub_group_reduce_add(v.s0), sub_group_reduce_add(v.s1), sub_group_reduce_add(v.s2),
                  sub_group_reduce_add(v.s3), sub_group_reduce_add(v.s4), sub_group_reduce_add(v.s5),
                  sub_group_reduce_add(v.s6), sub_group_reduce_add(v.s7));
}

// Prefetch a 16-key tile [j0..j0+15] of K and V from global memory into registers.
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

  // Double-buffered K and V tiles: 2 * (2 KB + 2 KB) = 8 KB SLM per work-group.
  __local uint slm_k[2][512] __attribute__((aligned(64)));
  __local uint slm_v[2][512] __attribute__((aligned(64)));

  // Preload 8 query rows x 64 dims in SIMD8 f16 DPAS A-operand layout (4 groups of 16 halves).
  // Sub-groups with m0 >= n still participate in the barrier loop using clamped dummy rows and skip the store.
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

  // Preload first 16-key tile into buffer 0.
  {
    uint4 ke0, ko0;
    ushort8 ve0, vo0;
    wx_attn_prefetch_kv(kh, vh, n, 0, sg, &ke0, &ko0, &ve0, &vo0);
    wx_attn_store_kv(sg, lane, ke0, ko0, ve0, vo0, slm_k[0], slm_v[0]);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const int ntiles = (n + 15) / 16;
  for (int t = 0; t < ntiles; ++t) {
    const int j0 = t * 16;
    const int cur = t & 1;
    const bool has_next = (t + 1) < ntiles;
    uint4 ke_n = (uint4)(0u), ko_n = (uint4)(0u);
    ushort8 ve_n = (ushort8)(0), vo_n = (ushort8)(0);
    if (has_next) wx_attn_prefetch_kv(kh, vh, n, j0 + 16, sg, &ke_n, &ko_n, &ve_n, &vo_n);

    // S[8 rows][even/odd 8 keys] = Q[8][64] . K[64][8]^T
    float8 s0 = (float8)(0.0f);
    float8 s1 = (float8)(0.0f);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int8 bk0 = WX_SLM_RD8(slm_k[cur] + (g * 2 + 0) * 64);
      const int8 bk1 = WX_SLM_RD8(slm_k[cur] + (g * 2 + 1) * 64);
      s0 = intel_sub_group_f16_f16_matrix_mad_k16(qa[g], bk0, s0);
      s1 = intel_sub_group_f16_f16_matrix_mad_k16(qa[g], bk1, s1);
    }

    if (j0 + 16 > n) {
      const int k_even = j0 + 2 * lane;
      if (k_even >= n) s0 = (float8)(-INFINITY);
      if (k_even + 1 >= n) s1 = (float8)(-INFINITY);
    }

    // Online softmax step (skip rescaling when no row's running max increased).
    const float8 tile_max = wx_max8(fmax(s0, s1));
    if (t == 0) {
      mx = tile_max;
    } else {
      const float8 mn = fmax(mx, tile_max);
      if (sub_group_any(any(mn > mx))) {
        const float8 corr = native_exp(mx - mn);
        mx = mn;
        l *= corr;
#pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) o[d8] *= corr;
      }
    }

    float8 p0 = native_exp(s0 - mx);
    float8 p1 = native_exp(s1 - mx);
    if (j0 + 16 > n) {
      const int k_even = j0 + 2 * lane;
      if (k_even >= n) p0 = (float8)(0.0f);
      if (k_even + 1 >= n) p1 = (float8)(0.0f);
    }
    l += p0 + p1;

    // Pack even/odd probabilities as f16 pairs for SIMD8 f16 DPAS A operand (zero shuffles).
    const uint8 w0 = convert_uint8(as_ushort8(convert_half8_rte(p0)));
    const uint8 w1 = convert_uint8(as_ushort8(convert_half8_rte(p1)));
    const int8 pa = as_int8(w0 | (w1 << 16));

    // O[8 rows][64 dims] += P[8][16 keys] . V[16 keys][64 dims]
#pragma unroll
    for (int d8 = 0; d8 < 8; ++d8) {
      const int8 bv = WX_SLM_RD8(slm_v[cur] + d8 * 64);
      o[d8] = intel_sub_group_f16_f16_matrix_mad_k16(pa, bv, o[d8]);
    }

    if (has_next) {
      wx_attn_store_kv(sg, lane, ke_n, ko_n, ve_n, vo_n, slm_k[cur ^ 1], slm_v[cur ^ 1]);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  const float8 inv = 1.0f / wx_sum8(l);
  if (m0 < n) {
    const int d_lane = lane;
#pragma unroll
    for (int d8 = 0; d8 < 8; ++d8) {
      const float8 x = o[d8] * inv;
      const float xr[8] = {x.s0, x.s1, x.s2, x.s3, x.s4, x.s5, x.s6, x.s7};
      const int d = d8 * 8 + d_lane;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (m0 + r < n) out[((size_t)(m0 + r) * nh + h) * WXA_HD + d] = xr[r];
      }
    }
  }
}
