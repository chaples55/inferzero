// attn_fx_x8: the prompt attention as flash attention on 8-lane XMX (Alchemist / Arc A770, Xe-HPG;
// zero/xe2/engine_xe2.h attnfx_init). Mirrors attn_fx.cl (16-lane) using 8-lane int8 / u8 DPAS:
//   - HD <= 128 (incl. HD = 128): M = 8 rows/SG, float8 o[HD / 8] (128 GRFs at HD = 128 in SIMD8, 0 spills @ 256 GRF)
//   - HD == 256 with -DFX_SPLIT_D=2: paired sub-groups each own 128 dims (M = 8 full DPAS, float8 o[16] = 128 GRFs,
//     qa[4] = 32 GRFs, 0 spills @ 256 GRF), summing exact int8 Q.K halves through SLM and skipping P-quant on dj == 1.
//   - Optional -DFX_RT_OVR=4 (e.g. ARC_ATTN_FX_RT=4): 4 rows/SG (64 GRFs of o at HD=128) for 128-GRF A/B.
// Reads the exact same int8 K/V cache layout ([dim word][16 keys] for K, [dim][16 keys] uint4 for V) as attn_q8 and
// attn_fx, splitting each 16-key K block into two 8-key halves for 8-lane DPAS and reading V's 32 keys straight into
// the B operand (zero transpose). Online softmax over 32-key spans (log2 domain, P*vsc quantized to 0..255 per row
// and 32-key span). Q.K computes one 8-key half at a time straight into s0..s3, overwrites s0..s3 in-place with
// p0..p3, keeps uniform per-row softmax state in scalars (1 GRF vs 8 GRFs in SIMD8), and packs P bytes through SLM
// (p_slm, 256 B/SG, zero bank conflicts on DWORD reads) instead of 96 sub-group shuffles per span.
// Checked at start-up against attn_q8 by attnfx_check(); auto-disables if diff exceeds tolerance.
// -DATTN_XMX_EMU: DPAS emulation fallback using dot_4x8packed_{ss,us}_int + sub-group shuffles (tests without XMX).
// Grid: (ceil(M / (FX_RT * NT)) * 8 * NT * NH * FX_SPLIT_D, nkv * HPG / NH), local (8 * NT * NH * FX_SPLIT_D, 1).

#define FX_SG 8
#ifndef FX_SPLIT_D
#define FX_SPLIT_D 1
#endif
#if FX_SPLIT_D != 1 && FX_SPLIT_D != 2
#error "attn_fx_x8: FX_SPLIT_D must be 1 or 2"
#endif
#if FX_SPLIT_D == 2 && (HD % 64 != 0)
#error "attn_fx_x8: FX_SPLIT_D=2 requires HD a multiple of 64"
#endif

#ifdef FX_RT_OVR
#define FX_RT FX_RT_OVR
#elif HD <= 128 || FX_SPLIT_D == 2
#define FX_RT 8
#else
#define FX_RT 4
#endif

#if FX_RT == 8
#define FX_VF float8
#define FX_VI int8
#define FX_VU uint8
#define FX_CVTF convert_float8
#define FX_CVTI convert_int8_rte
#elif FX_RT == 4
#define FX_VF float4
#define FX_VI int4
#define FX_VU uint4
#define FX_CVTF convert_float4
#define FX_CVTI convert_int4_rte
#else
#error "attn_fx_x8: FX_RT must be 4 or 8"
#endif

#define FX_HD_SG (HD / FX_SPLIT_D)      // head dims owned by one sub-group
#define FX_KB_SG (FX_HD_SG / 32)        // 32-dim slices per sub-group (scores: DPAS K = 32 depth)
#define FX_DG_SG (FX_HD_SG / 8)         // 8-dim groups per sub-group (P . V: DPAS N = 8 columns)
#define FX_BU    (4 * HD)               // uints in one 16-key block of K (and of V)
#define FX_NRG   (NT * NH)              // (token-tile, head) row-groups per work-group
#define FX_NSG   (FX_NRG * FX_SPLIT_D)  // sub-groups per work-group
#if HD % 32 || HD > 256 || HPG % NH
#error "attn_fx_x8: HD a multiple of 32 up to 256, NH dividing HPG"
#endif
#if defined(V4R) && HD != 256
#error "attn_fx_x8: V4R with 256-dim heads only"
#endif

#ifdef ATTN_XMX_EMU
inline int fx8_i8_row(uint a, int8 b, int acc) {
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 0), (uint)b.s0);
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 1), (uint)b.s1);
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 2), (uint)b.s2);
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 3), (uint)b.s3);
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 4), (uint)b.s4);
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 5), (uint)b.s5);
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 6), (uint)b.s6);
  acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, 7), (uint)b.s7);
  return acc;
}
inline int fx8_u8_row(uint a, int8 b, int acc) {
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 0), (uint)b.s0);
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 1), (uint)b.s1);
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 2), (uint)b.s2);
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 3), (uint)b.s3);
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 4), (uint)b.s4);
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 5), (uint)b.s5);
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 6), (uint)b.s6);
  acc += dot_4x8packed_us_int(intel_sub_group_shuffle(a, 7), (uint)b.s7);
  return acc;
}
#if FX_RT == 8
inline int8 fx8_mad_i8(int8 a, int8 b, int8 c) {
  return (int8)(fx8_i8_row((uint)a.s0, b, c.s0), fx8_i8_row((uint)a.s1, b, c.s1),
                fx8_i8_row((uint)a.s2, b, c.s2), fx8_i8_row((uint)a.s3, b, c.s3),
                fx8_i8_row((uint)a.s4, b, c.s4), fx8_i8_row((uint)a.s5, b, c.s5),
                fx8_i8_row((uint)a.s6, b, c.s6), fx8_i8_row((uint)a.s7, b, c.s7));
}
inline int8 fx8_mad_u8(uint8 a, int8 b, int8 c) {
  return (int8)(fx8_u8_row(a.s0, b, c.s0), fx8_u8_row(a.s1, b, c.s1),
                fx8_u8_row(a.s2, b, c.s2), fx8_u8_row(a.s3, b, c.s3),
                fx8_u8_row(a.s4, b, c.s4), fx8_u8_row(a.s5, b, c.s5),
                fx8_u8_row(a.s6, b, c.s6), fx8_u8_row(a.s7, b, c.s7));
}
#else
inline int4 fx8_mad_i8(int4 a, int8 b, int4 c) {
  return (int4)(fx8_i8_row((uint)a.s0, b, c.s0), fx8_i8_row((uint)a.s1, b, c.s1),
                fx8_i8_row((uint)a.s2, b, c.s2), fx8_i8_row((uint)a.s3, b, c.s3));
}
inline int4 fx8_mad_u8(uint4 a, int8 b, int4 c) {
  return (int4)(fx8_u8_row(a.s0, b, c.s0), fx8_u8_row(a.s1, b, c.s1),
                fx8_u8_row(a.s2, b, c.s2), fx8_u8_row(a.s3, b, c.s3));
}
#endif
#else
#define fx8_mad_i8(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (c))
#define fx8_mad_u8(a, b, c) intel_sub_group_u8_i8_matrix_mad_k32((a), (b), (c))
#endif

// Load 8 keys (half h = 0: keys 0..7, h = 1: keys 8..15) of a 32-dim slice kb from a 16-key K block [w=0..7][k=0..15].
inline int8 fx8_ldk(__global const uint* kp, int kb, int h) {
  __global const uint* p = kp + kb * 128 + h * 8;
  return (int8)(as_int(intel_sub_group_block_read(p + 0 * 16)),
                as_int(intel_sub_group_block_read(p + 1 * 16)),
                as_int(intel_sub_group_block_read(p + 2 * 16)),
                as_int(intel_sub_group_block_read(p + 3 * 16)),
                as_int(intel_sub_group_block_read(p + 4 * 16)),
                as_int(intel_sub_group_block_read(p + 5 * 16)),
                as_int(intel_sub_group_block_read(p + 6 * 16)),
                as_int(intel_sub_group_block_read(p + 7 * 16)));
}

#if FX_RT == 8
#define FX8_FOR_R(M) M(0, s0) M(1, s1) M(2, s2) M(3, s3) M(4, s4) M(5, s5) M(6, s6) M(7, s7)
#else
#define FX8_FOR_R(M) M(0, s0) M(1, s1) M(2, s2) M(3, s3)
#endif

#if FX_RT == 8
inline float8 fx8_rsum(float8 v) {
  return (float8)(sub_group_reduce_add(v.s0), sub_group_reduce_add(v.s1),
                  sub_group_reduce_add(v.s2), sub_group_reduce_add(v.s3),
                  sub_group_reduce_add(v.s4), sub_group_reduce_add(v.s5),
                  sub_group_reduce_add(v.s6), sub_group_reduce_add(v.s7));
}
#else
inline float4 fx8_rsum(float4 v) {
  return (float4)(sub_group_reduce_add(v.s0), sub_group_reduce_add(v.s1),
                  sub_group_reduce_add(v.s2), sub_group_reduce_add(v.s3));
}
#endif

__attribute__((intel_reqd_sub_group_size(FX_SG)))
__kernel void attn_fx_x8(__global const char* qi, __global const float* qsc, __global const uint* kq,
                         __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                         int nh, int pos0, int M_valid, __global float* out, int win, int nc_lo, int nc_hi) {
  (void)win; (void)nc_lo; (void)nc_hi;  // (attn_q8's arguments; the engine sends only plain causal prompts here)
#if FX_SPLIT_D == 2
  // Shared partial int8 Q.K sums across paired sub-groups (dj = 0, 1) and shared P bytes (written by dj = 0 only).
  __local int qk_slm[FX_NRG][2][4][FX_RT][FX_SG];
  __local uint p_slm[FX_NRG][FX_RT][8];
#else
  // Per-sub-group P-packing scratch (uint guarantees 4-byte alignment for DWORD DPAS A reads; 256 B/SG at FX_RT=8).
  __local uint p_slm[FX_NSG][FX_RT][8];
#endif

  const int lid = get_local_id(0), sg = lid / FX_SG, lane = lid % FX_SG;
  const int dj = sg % FX_SPLIT_D, rg = sg / FX_SPLIT_D;
  const int tg = rg % NT, hh = rg / NT;
  const int wt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);  // (latest tokens, most keys, first)
  const int g = (int)get_group_id(1) / (HPG / NH), h = g * HPG + ((int)get_group_id(1) % (HPG / NH)) * NH + hh;
  const int m0 = (wt * NT + tg) * FX_RT;
  const bool active = m0 < M_valid;
#if FX_SPLIT_D == 1
  if (!active) return;
#endif
  const int nrow = active ? min(FX_RT, M_valid - m0) : 0;
  const int pfirst = pos0 + m0, plast = pos0 + m0 + max(nrow, 1) - 1;
  const int nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc;
  const int kb_base = dj * FX_KB_SG;
  const int dg_base = dj * FX_DG_SG;
#if FX_SPLIT_D == 2
  const int p_idx = rg;
#else
  const int p_idx = sg;
#endif

  // q as 8-lane DPAS A operand (32 GRFs for HD=128/M=8 and HD=256/Split-D=2/M=8; 16 GRFs for HD=128/M=4):
  // lane l holds bytes 4l..4l+3 of each 32-dim slice kb, component r = row m0 + r.
#ifdef FX_QRE
  const size_t qstride = (size_t)nh * HD / 4;
  __global const int* qbase = (__global const int*)(qi + ((size_t)(active ? m0 : 0) * nh + h) * HD) + lane;
#define FX8_QR(r, kb) ((r) < nrow ? qbase[(size_t)(r) * qstride + (kb) * 8] : 0)
#if FX_RT == 8
#define FX8_QA(kb) \
  ((int8)(FX8_QR(0, kb), FX8_QR(1, kb), FX8_QR(2, kb), FX8_QR(3, kb), \
          FX8_QR(4, kb), FX8_QR(5, kb), FX8_QR(6, kb), FX8_QR(7, kb)))
#else
#define FX8_QA(kb) ((int4)(FX8_QR(0, kb), FX8_QR(1, kb), FX8_QR(2, kb), FX8_QR(3, kb)))
#endif
#else
#define FX8_QA(kb) qa[(kb) - kb_base]
  FX_VI qa[FX_KB_SG];
  if (active) {
    __global const int* qrow[FX_RT];
#pragma unroll
    for (int r = 0; r < FX_RT; ++r)
      qrow[r] = (__global const int*)(qi + ((size_t)(m0 + (r < nrow ? r : 0)) * nh + h) * HD) + lane;
#pragma unroll
    for (int kbl = 0; kbl < FX_KB_SG; ++kbl) {
      const int kb = kb_base + kbl;
#if FX_RT == 8
      qa[kbl] = (int8)(qrow[0][kb * 8],
                       1 < nrow ? qrow[1][kb * 8] : 0,
                       2 < nrow ? qrow[2][kb * 8] : 0,
                       3 < nrow ? qrow[3][kb * 8] : 0,
                       4 < nrow ? qrow[4][kb * 8] : 0,
                       5 < nrow ? qrow[5][kb * 8] : 0,
                       6 < nrow ? qrow[6][kb * 8] : 0,
                       7 < nrow ? qrow[7][kb * 8] : 0);
#else
      qa[kbl] = (int4)(qrow[0][kb * 8],
                       1 < nrow ? qrow[1][kb * 8] : 0,
                       2 < nrow ? qrow[2][kb * 8] : 0,
                       3 < nrow ? qrow[3][kb * 8] : 0);
#endif
    }
  } else {
#pragma unroll
    for (int kbl = 0; kbl < FX_KB_SG; ++kbl) qa[kbl] = (FX_VI)0;
  }
#endif

  // Uniform per-row state as scalars (each array of 8 floats/ints fits in 1 GRF vs 8 GRFs as a vector).
  float qs_r[FX_RT];
  int pos_r[FX_RT];
  float mx_r[FX_RT];
#pragma unroll
  for (int r = 0; r < FX_RT; ++r) {
    const bool act = r < nrow;
    qs_r[r] = act ? qsc[(size_t)(m0 + r) * nh + h] * M_LOG2E_F : 0.0f;
    pos_r[r] = act ? pfirst + r : -1;
    mx_r[r] = -INFINITY;
  }

  FX_VF o[FX_DG_SG];
#pragma unroll
  for (int i = 0; i < FX_DG_SG; ++i) o[i] = (FX_VF)0.0f;
  FX_VF lp = (FX_VF)0.0f;
  const int bl = active ? plast / 16 : 0;  // last 16-key block any row of this sub-group sees
  const int nsp = active ? plast / 32 + 1 : 0;
#if FX_SPLIT_D == 2
  // All sub-groups in a work-group must traverse the same loop trip count to hit barrier() uniformly.
  const int wg_m_last = min(M_valid, (wt * NT + NT) * FX_RT) - 1;
  const int wg_nsp = (pos0 + max(wg_m_last, 0)) / 32 + 1;
#else
  const int wg_nsp = nsp;
#endif

  for (int s = 0; s < wg_nsp; ++s) {
    const bool do_span = active && s < nsp;
    const int k0 = 32 * s, b0 = 2 * s, b1 = min(2 * s + 1, bl);
    const size_t o0 = blk0 + (size_t)(b0 % nbc), o1 = blk0 + (size_t)(b1 % nbc);
    __global const uint* kp0 = kq + o0 * FX_BU;
    __global const uint* kp1 = kq + o1 * FX_BU;
#if defined(FX_PF) && defined(cl_intel_subgroup_buffer_prefetch)
#ifndef FX_PFD
#define FX_PFD 1
#endif
    if (do_span && s + FX_PFD < nsp) {
      const int nb0 = 2 * (s + FX_PFD), nb1 = min(2 * (s + FX_PFD) + 1, bl);
      for (int p = sg; p < 32; p += FX_NSG) {
        const size_t ob = blk0 + (size_t)(((p & 8) ? nb1 : nb0) % nbc);
#ifdef V4R
        if ((p & 16) && (p & 4)) continue;
        __global const uint* base = (p & 16) ? (__global const uint*)vq + ob * (FX_BU / 2) : kq + ob * FX_BU;
        intel_sub_group_block_prefetch_ui8(base + (p & 7) * 128);
#else
        __global const uint* base = (p & 16) ? (__global const uint*)vq : kq;
        intel_sub_group_block_prefetch_ui8(base + ob * FX_BU + (p & 7) * 128);
#endif
      }
    }
#endif

#if FX_SPLIT_D == 2
    // Q . K partial over this sub-group's 128 dims (one 8-key half live at a time: 8 GRFs instead of 32).
    if (do_span) {
#define FX8_QK_PART(hh_idx, kp, kh)                                                   \
  {                                                                                   \
    FX_VI a_ = (FX_VI)0;                                                              \
    _Pragma("unroll") for (int kbl = 0; kbl < FX_KB_SG; ++kbl)                        \
      a_ = fx8_mad_i8(FX8_QA(kb_base + kbl), fx8_ldk((kp), kb_base + kbl, (kh)), a_); \
    FX8_FOR_R(FX8_ST_QK_EL)                                                           \
  }
#define FX8_ST_QK_EL(r, c) qk_slm[rg][dj][hh_idx_][r][lane] = a_.c;
      { const int hh_idx_ = 0; FX8_QK_PART(0, kp0, 0) }
      { const int hh_idx_ = 1; FX8_QK_PART(1, kp0, 1) }
      { const int hh_idx_ = 2; FX8_QK_PART(2, kp1, 0) }
      { const int hh_idx_ = 3; FX8_QK_PART(3, kp1, 1) }
#undef FX8_ST_QK_EL
#undef FX8_QK_PART
    }
    // Barrier 1: both qk_slm halves ready, and prior span's p_slm reads complete.
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

    float corr_r[FX_RT];
    float ps_r[FX_RT];
    if (do_span) {
      const float ks0 = ksc[o0 * 16 + lane], ks1 = ksc[o0 * 16 + 8 + lane];
      const float ks2 = ksc[o1 * 16 + lane], ks3 = ksc[o1 * 16 + 8 + lane];
      const int key0 = k0 + lane, key1 = k0 + 8 + lane;
      const int key2 = (b1 == 2 * s + 1) ? k0 + 16 + lane : INT_MAX;
      const int key3 = (b1 == 2 * s + 1) ? k0 + 24 + lane : INT_MAX;
      const bool need_mask = (k0 + 31 > pfirst || b1 != 2 * s + 1);

      FX_VF s0, s1, s2, s3;
#if FX_SPLIT_D == 2
#define FX8_LD_QK_EL(r, c) (float)(qk_slm[rg][0][hh_idx_][r][lane] + qk_slm[rg][1][hh_idx_][r][lane]) * qs_r[r] * ks_
#define FX8_MASK_EL(r, c) \
  if (need_mask && key_ > pos_r[r]) s_cur_.c = -INFINITY;
#define FX8_LOAD_SCORE(dst, hh_idx, ks, key) \
  {                                          \
    const int hh_idx_ = (hh_idx);            \
    const float ks_ = (ks);                  \
    dst = (FX_VF)(                           \
      FX8_LD_QK_EL(0, s0), FX8_LD_QK_EL(1, s1), FX8_LD_QK_EL(2, s2), FX8_LD_QK_EL(3, s3) \
      FX8_TAIL_LD                            \
    );                                       \
    const int key_ = (key);                  \
    FX_VF s_cur_ = dst;                      \
    FX8_FOR_R(FX8_MASK_EL)                   \
    dst = s_cur_;                            \
  }
#if FX_RT == 8
#define FX8_TAIL_LD , FX8_LD_QK_EL(4, s4), FX8_LD_QK_EL(5, s5), FX8_LD_QK_EL(6, s6), FX8_LD_QK_EL(7, s7)
#else
#define FX8_TAIL_LD
#endif
      FX8_LOAD_SCORE(s0, 0, ks0, key0)
      FX8_LOAD_SCORE(s1, 1, ks1, key1)
      FX8_LOAD_SCORE(s2, 2, ks2, key2)
      FX8_LOAD_SCORE(s3, 3, ks3, key3)
#undef FX8_TAIL_LD
#undef FX8_LOAD_SCORE
#undef FX8_MASK_EL
#undef FX8_LD_QK_EL
#else
      // One 8-key half at a time straight into float s0..s3: only one int8 accumulator `a_` live at a time.
#define FX8_SC_EL(r, c) \
  (need_mask && key_ > pos_r[r]) ? -INFINITY : (float)a_.c * qs_r[r] * ks_
#if FX_RT == 8
#define FX8_TAIL_SC , FX8_SC_EL(4, s4), FX8_SC_EL(5, s5), FX8_SC_EL(6, s6), FX8_SC_EL(7, s7)
#else
#define FX8_TAIL_SC
#endif
#define FX8_HALF(dst, kp, kh, ks, key)                                                \
  {                                                                                   \
    FX_VI a_ = (FX_VI)0;                                                              \
    _Pragma("unroll") for (int kbl = 0; kbl < FX_KB_SG; ++kbl)                        \
      a_ = fx8_mad_i8(FX8_QA(kb_base + kbl), fx8_ldk((kp), kb_base + kbl, (kh)), a_); \
    const float ks_ = (ks);                                                           \
    const int key_ = (key);                                                           \
    dst = (FX_VF)(FX8_SC_EL(0, s0), FX8_SC_EL(1, s1), FX8_SC_EL(2, s2), FX8_SC_EL(3, s3) FX8_TAIL_SC); \
  }
      FX8_HALF(s0, kp0, 0, ks0, key0)
      FX8_HALF(s1, kp0, 1, ks1, key1)
      FX8_HALF(s2, kp1, 0, ks2, key2)
      FX8_HALF(s3, kp1, 1, ks3, key3)
#undef FX8_HALF
#undef FX8_TAIL_SC
#undef FX8_SC_EL
#endif

      // Online softmax in-place: overwrite s0..s3 with p0..p3, uniform per-row state in scalars.
      const float vs0 = key0 <= plast ? vsc[o0 * 16 + lane] : 0.0f;
      const float vs1 = key1 <= plast ? vsc[o0 * 16 + 8 + lane] : 0.0f;
      const float vs2 = key2 <= plast ? vsc[o1 * 16 + lane] : 0.0f;
      const float vs3 = key3 <= plast ? vsc[o1 * 16 + 8 + lane] : 0.0f;
      const float vmt = sub_group_reduce_max(fmax(fmax(vs0, vs1), fmax(vs2, vs3)));

      float inv_r[FX_RT];
#define FX8_SM_ROW(r, c)                                                                          \
  {                                                                                               \
    const float tm_ = sub_group_reduce_max(fmax(fmax(s0.c, s1.c), fmax(s2.c, s3.c)));             \
    const bool grew_ = tm_ > mx_r[r];                                                             \
    const float mn_ = fmax(mx_r[r], tm_);                                                         \
    const float cr_ = grew_ ? native_exp2(mx_r[r] - mn_) : 1.0f;                                  \
    corr_r[r] = cr_;                                                                              \
    lp.c *= cr_;                                                                                  \
    mx_r[r] = mn_;                                                                                \
    const float ms_ = isinf(mn_) ? 0.0f : mn_;                                                    \
    s0.c = native_exp2(s0.c - ms_);                                                               \
    s1.c = native_exp2(s1.c - ms_);                                                               \
    s2.c = native_exp2(s2.c - ms_);                                                               \
    s3.c = native_exp2(s3.c - ms_);                                                               \
    lp.c += (s0.c + s1.c) + (s2.c + s3.c);                                                        \
    const float pmv_ = native_exp2(tm_ - ms_) * vmt;                                              \
    ps_r[r] = pmv_ * (1.0f / 255.0f);                                                             \
    inv_r[r] = pmv_ > 0.0f ? 255.0f * native_recip(pmv_) : 0.0f;                                  \
  }
      FX8_FOR_R(FX8_SM_ROW)
#undef FX8_SM_ROW

      // Pack P * vsc quantized to 0..255 straight into p_slm (no q0..q3 vectors, no shuffle network).
#if FX_SPLIT_D == 2
      if (dj == 0)
#endif
      {
#define FX8_PK_ROW(r, c)                                                                          \
  {                                                                                               \
    __local uchar* pdst_ = (__local uchar*)p_slm[p_idx][r];                                       \
    const float iv_ = inv_r[r];                                                                   \
    pdst_[0  + lane] = (uchar)min(convert_int_rte(s0.c * vs0 * iv_), 255);                        \
    pdst_[8  + lane] = (uchar)min(convert_int_rte(s1.c * vs1 * iv_), 255);                        \
    pdst_[16 + lane] = (uchar)min(convert_int_rte(s2.c * vs2 * iv_), 255);                        \
    pdst_[24 + lane] = (uchar)min(convert_int_rte(s3.c * vs3 * iv_), 255);                        \
  }
        FX8_FOR_R(FX8_PK_ROW)
#undef FX8_PK_ROW
      }
    }

#if FX_SPLIT_D == 2
    // Barrier 2: dj==0's p_slm write visible to dj==1, and both finished reading qk_slm.
    barrier(CLK_LOCAL_MEM_FENCE);
#else
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#endif

    if (do_span) {
#if FX_RT == 8
      const uint8 pa = (uint8)(p_slm[p_idx][0][lane], p_slm[p_idx][1][lane],
                               p_slm[p_idx][2][lane], p_slm[p_idx][3][lane],
                               p_slm[p_idx][4][lane], p_slm[p_idx][5][lane],
                               p_slm[p_idx][6][lane], p_slm[p_idx][7][lane]);
#else
      const uint4 pa = (uint4)(p_slm[p_idx][0][lane], p_slm[p_idx][1][lane],
                               p_slm[p_idx][2][lane], p_slm[p_idx][3][lane]);
#endif
#if FX_SPLIT_D == 1
      // Ensure every lane finishes reading p_slm before the next span overwrites it.
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#endif
      // P . V: lane d holds dim 8*(dg_base + i) + d's 32 keys directly from the two uint4 blocks (no transpose).
#ifdef V4R
      __global const uint2* vp0 = (__global const uint2*)vq + o0 * HD;
      __global const uint2* vp1 = (__global const uint2*)vq + o1 * HD;
#define FX8_VLD(vp, ix) V4R_UNPACK((vp)[ix])
#else
      __global const uint4* vp0 = vq + o0 * (FX_BU / 4);
      __global const uint4* vp1 = vq + o1 * (FX_BU / 4);
#define FX8_VLD(vp, ix) (vp)[ix]
#endif
#define FX8_UPD_EL(r, c) o[i].c = fma(o[i].c, corr_r[r], (float)acc.c * ps_r[r]);
#pragma unroll
      for (int i = 0; i < FX_DG_SG; ++i) {
        const int di = 8 * (dg_base + i) + lane;
        const uint4 v0 = FX8_VLD(vp0, di), v1 = FX8_VLD(vp1, di);
        const FX_VI acc = fx8_mad_u8(pa, as_int8((uint8)(v0, v1)), (FX_VI)0);
        FX8_FOR_R(FX8_UPD_EL)
      }
#undef FX8_UPD_EL
#undef FX8_VLD
    }
  }

  if (active) {
    const FX_VF inv = (FX_VF)1.0f / fx8_rsum(lp);
#define FX8_WR(r, c)                                                                             \
    if (r < nrow) {                                                                              \
      __global float* dst = out + ((size_t)(m0 + r) * nh + h) * HD + 8 * dg_base + lane;         \
      _Pragma("unroll") for (int i = 0; i < FX_DG_SG; ++i) dst[8 * i] = o[i].c * inv.c;          \
    }
    FX8_FOR_R(FX8_WR)
#undef FX8_WR
  }
#undef FX8_FOR_R
#undef FX8_QA
#ifdef FX_QRE
#undef FX8_QR
#endif
}
