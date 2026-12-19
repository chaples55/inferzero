// 8-lane XMX kernels for Whisper encoder on Intel Xe-HPG / Alchemist (Arc A770, dg2-g10, 32-byte GRFs)
// and other 8-lane XMX GPUs (zero/whisper_engine.h, ARC_WH_XMX).
//
// 1. whisper_x8_gemm: Q8_0 (ACT32, per-32 f32 weight & activation scales) GEMM reusing gemm.cl's exact
//    w.wq / w.wh / aq / asc layouts (0 extra VRAM), tiled with A double-buffered in SLM and B read directly
//    from L1/L2. Supports both 1-pass (accumulate=0) and 2-pass residual (accumulate=1) modes, with optional
//    split DPAS (-DWX_DPASW, cl_intel_subgroup_split_matrix_multiply_accumulate).
//    Integer dot products are exact and the per-32 float scale accumulation order matches gemm.cl line 665
//    (hi 32-block first, then lo 32-block, in (s, j) order): bit-for-bit identical to DP4a gemm.cl.
//    Requires M % 32 == 0, N % (16 * WX_SGX) == 0, K % 256 == 0, ldc % 4 == 0, c_off % 4 == 0.
//
// 2. whisper_attn_x8: FP16 XMX bidirectional encoder self-attention (HD=64, q pre-scaled by 1/sqrt(64)),
//    matching ops_vit.cl's vit_attn_rows layout (q, k, v f16 [nh][Mp][64]; out f32 [n][nh*64]).
//    8 sub-groups per work-group (64 query rows/WG), K and V double-buffered and pre-transposed in SLM
//    in 16-key spans using even/odd key pairing so P.V needs zero shuffles. All sums and online softmax
//    stay in f32; Q, K, V, P are f16 (matching vit_x.cl).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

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

// Compute one 32-element half-chunk (h=1: elements 32..63, h=0: elements 0..31) for all 32 rows x 16 cols.
// Calling h=1 first and then h=0 matches gemm.cl line 665's exact FMA nesting order:
//   res[m] = fma(av_lo * dlo, (float)acc_lo, fma(av_hi * dhi, (float)acc_hi, res[m]))
inline void wx_gemm_half(__global const uint* wqp, __global const uint* whp, __global const float* asc,
                         __local const uint* sa_buf, int M, int m0, int s, int j, int h, int sx,
                         float res0[WX_TM], float res1[WX_TM]) {
  __global const uint* dp = wqp + (s * 4 + j) * 256 + h * 128;
  __global const uint* hp = whp + s * 128 + (2 * j + h) * 16;

  // Load 8-column halves c=0 (cols 0..7) and c=1 (cols 8..15) of this 16-column group directly from L1/L2.
  const int8 b0 = (int8)(
      as_int(intel_sub_group_block_read(dp + 0 * WX_LS)), as_int(intel_sub_group_block_read(dp + 1 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + 2 * WX_LS)), as_int(intel_sub_group_block_read(dp + 3 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + 4 * WX_LS)), as_int(intel_sub_group_block_read(dp + 5 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + 6 * WX_LS)), as_int(intel_sub_group_block_read(dp + 7 * WX_LS)));
  const int8 b1 = (int8)(
      as_int(intel_sub_group_block_read(dp + WX_SG + 0 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + WX_SG + 1 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + WX_SG + 2 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + WX_SG + 3 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + WX_SG + 4 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + WX_SG + 5 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + WX_SG + 6 * WX_LS)),
      as_int(intel_sub_group_block_read(dp + WX_SG + 7 * WX_LS)));

  const float d0 = as_float(intel_sub_group_block_read(hp));
  const float d1 = as_float(intel_sub_group_block_read(hp + WX_SG));

  __local const uint* sa_half = sa_buf + (j * 2 + h) * 256;
  __global const float* asc_row = asc + ((size_t)s * 8 + 2 * j + h) * M + m0;

#pragma unroll
  for (int t = 0; t < WX_NT; ++t) {
    const WX_A_T a = WX_SLM_RD_A(sa_half + t * 64, sx);
    const float av = as_float(intel_sub_group_block_read((__global const uint*)(asc_row + t * 8)));
    const int8 r0 = WX_MAD_I8(a, b0, (int8)(0));
    const int8 r1 = WX_MAD_I8(a, b1, (int8)(0));
    const int o = t * 8;
    const float a0 = intel_sub_group_shuffle(av, 0);
    const float a1 = intel_sub_group_shuffle(av, 1);
    const float a2 = intel_sub_group_shuffle(av, 2);
    const float a3 = intel_sub_group_shuffle(av, 3);
    const float a4 = intel_sub_group_shuffle(av, 4);
    const float a5 = intel_sub_group_shuffle(av, 5);
    const float a6 = intel_sub_group_shuffle(av, 6);
    const float a7 = intel_sub_group_shuffle(av, 7);
    res0[o + 0] = fma(a0 * d0, (float)r0.s0, res0[o + 0]);
    res0[o + 1] = fma(a1 * d0, (float)r0.s1, res0[o + 1]);
    res0[o + 2] = fma(a2 * d0, (float)r0.s2, res0[o + 2]);
    res0[o + 3] = fma(a3 * d0, (float)r0.s3, res0[o + 3]);
    res0[o + 4] = fma(a4 * d0, (float)r0.s4, res0[o + 4]);
    res0[o + 5] = fma(a5 * d0, (float)r0.s5, res0[o + 5]);
    res0[o + 6] = fma(a6 * d0, (float)r0.s6, res0[o + 6]);
    res0[o + 7] = fma(a7 * d0, (float)r0.s7, res0[o + 7]);
    res1[o + 0] = fma(a0 * d1, (float)r1.s0, res1[o + 0]);
    res1[o + 1] = fma(a1 * d1, (float)r1.s1, res1[o + 1]);
    res1[o + 2] = fma(a2 * d1, (float)r1.s2, res1[o + 2]);
    res1[o + 3] = fma(a3 * d1, (float)r1.s3, res1[o + 3]);
    res1[o + 4] = fma(a4 * d1, (float)r1.s4, res1[o + 4]);
    res1[o + 5] = fma(a5 * d1, (float)r1.s5, res1[o + 5]);
    res1[o + 6] = fma(a6 * d1, (float)r1.s6, res1[o + 6]);
    res1[o + 7] = fma(a7 * d1, (float)r1.s7, res1[o + 7]);
  }
}

// Grid: ((N / 16) * 8, M / 32), Local: (WX_SGX * 8, 1).
// Each work-group computes 32 rows x (16 * WX_SGX) cols; each sub-group owns 16 cols (2 halves) x 32 rows.
__attribute__((intel_reqd_sub_group_size(WX_SG)))
__kernel void whisper_x8_gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                              __global const char* restrict aq, __global const float* restrict asc,
                              __global float* restrict C, int M, int N, int K, int ldc, int c_off,
                              int accumulate, int s_begin, int s_end) {
  (void)N;
  const int sx = (int)get_sub_group_id();
  const int m0 = (int)get_group_id(1) * WX_TM;
  const int g = (int)get_group_id(0) * WX_SGX + sx;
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
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = s_begin; s < s_end; ++s) {
      const int cur = (s - s_begin) & 1;
      const bool has_next = (s + 1) < s_end;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (has_next) wx_load_a_chunk(aq_m0, K, s + 1, j, sx, pref);
        // hi half (elements 32..63) first, then lo half (0..31): matches gemm.cl line 665.
        wx_gemm_half(wqp, whp, asc, slm_a[cur], M, m0, s, j, 1, sx, res0, res1);
        wx_gemm_half(wqp, whp, asc, slm_a[cur], M, m0, s, j, 0, sx, res0, res1);
        if (has_next) wx_store_a_chunk(slm_a[cur ^ 1], j, sx, pref);
      }
      if (has_next) barrier(CLK_LOCAL_MEM_FENCE);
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
