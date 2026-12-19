// attn_fx_x8: SLM-tiled flash attention on 8-lane XMX (Alchemist / Arc A770, Xe-HPG;
// zero/xe2/engine_xe2.h attnfx_init). Cooperative double-buffered SLM shares each 32-key span of K and V across the
// entire work-group (32x fewer global K/V reads vs unshared Pass 2), laid out so every Q.K and P.V DPAS reads its
// 8-word B operand with a single intel_sub_group_block_read8 (8x fewer B-load instructions).
//   - HD <= 128 (incl. HD = 128): FX_SPLIT_D=1, M=8 rows/SG, float8 o[16] (128 GRFs). Double-buffered SLM = 16 KB
//     (K 8 KB + V 8 KB) + p_slm (8 KB at 32 SGs -> 24 KB total, 2 WGs/Xe-core = 64 threads/core, 100% occupancy).
//   - HD == 256 with -DFX_SPLIT_D=2: paired sub-groups each own 128 dims (M=8 full DPAS, float8 o[16] = 128 GRFs),
//     summing exact int8 Q.K halves through SLM and skipping P-pack on dj == 1. Double-buffered SLM = 32 KB (K+V) +
//     qk_slm (<= 16 KB; 4 halves when FX_NRG<=8, 2 halves when FX_NRG>8) + p_slm (2-4 KB) = 50-52 KB <= 64 KB.
//   - Default -DFX_QRE (set by engine_xe2.h for sg8): reloads qa from L1 (frees 32 GRFs); uniform per-row softmax
//     state is lane-packed into 6 scalar GRFs (vs 48 GRFs), targeting 0 spills at 256 GRF on both HD=128 and HD=256.
//   - Optional -DFX_RT_OVR=4 (ARC_ATTN_FX_RT=4): 4 rows/SG (64 GRFs of o at HD=128) for 128-GRF A/B.
//   - P packing uses 4-lane shuffle XOR into DWORD stores (zero byte-store RMW contention) and a single block_read8.
//   - -DATTN_XMX_EMU: DPAS emulation fallback using dot_4x8packed_{ss,us}_int + sub-group shuffles.
//   - V4R compatible: unpacks 4-bit V once per work-group during cooperative SLM load.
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
#define FX8_FOR_R(M) M(0, s0) M(1, s1) M(2, s2) M(3, s3) M(4, s4) M(5, s5) M(6, s6) M(7, s7)
#define FX8_BLK_RD_P(p) intel_sub_group_block_read8((p))
#elif FX_RT == 4
#define FX_VF float4
#define FX_VI int4
#define FX_VU uint4
#define FX8_FOR_R(M) M(0, s0) M(1, s1) M(2, s2) M(3, s3)
#define FX8_BLK_RD_P(p) intel_sub_group_block_read4((p))
#else
#error "attn_fx_x8: FX_RT must be 4 or 8"
#endif

#define FX_HD_SG (HD / FX_SPLIT_D)      // head dims owned by one sub-group
#define FX_KB_SG (FX_HD_SG / 32)        // 32-dim slices per sub-group (scores: DPAS K = 32 depth)
#define FX_DG_SG (FX_HD_SG / 8)         // 8-dim groups per sub-group (P . V: DPAS N = 8 columns)
#define FX_KB_FULL (HD / 32)            // 32-dim slices across full head dim
#define FX_DG_FULL (HD / 8)             // 8-dim groups across full head dim
#define FX_KTILES (4 * FX_KB_FULL)      // K DPAS B-tiles per 32-key span (64 uints each)
#define FX_VTILES FX_DG_FULL            // V DPAS B-tiles per 32-key span (64 uints each)
#define FX_TOTAL_TILES (FX_KTILES + FX_VTILES)
#define FX_BU (4 * HD)                  // uints in one 16-key block of K (and of V)
#define FX_NRG (NT * NH)                // (token-tile, head) row-groups per work-group
#define FX_NSG (FX_NRG * FX_SPLIT_D)    // sub-groups per work-group
#if FX_SPLIT_D == 2
#if FX_NRG <= 8
#define FX_QK_CHUNKS 4
#else
#define FX_QK_CHUNKS 2
#endif
#endif
#if (FX_SPLIT_D == 1) && (FX_TOTAL_TILES % FX_NSG == 0) && (FX_TOTAL_TILES / FX_NSG <= 2)
#define FX_PF_N (FX_TOTAL_TILES / FX_NSG)
#else
#define FX_PF_N 0
#endif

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

#define FX8_BCAST(v, r) intel_sub_group_broadcast((v), (uint)(r))
#define FX8_SLM_B(p) as_int8(intel_sub_group_block_read8((__local const uint*)(p)))

// Cooperative load of one 64-uint DPAS B-tile (either K slice or V dim-group) for a 32-key span.
inline uint8 fx8_load_tile(__global const uint* kq, __global const uint4* vq, size_t wo0, size_t wo1,
                           int ti, int lane) {
  if (ti < FX_KTILES) {
    const int hh = ti / FX_KB_FULL;
    const int kb = ti % FX_KB_FULL;
    __global const uint* kp = kq + ((hh & 2) ? wo1 : wo0) * FX_BU + kb * 128 + (hh & 1) * 8;
    return (uint8)(intel_sub_group_block_read(kp + 0 * 16), intel_sub_group_block_read(kp + 1 * 16),
                   intel_sub_group_block_read(kp + 2 * 16), intel_sub_group_block_read(kp + 3 * 16),
                   intel_sub_group_block_read(kp + 4 * 16), intel_sub_group_block_read(kp + 5 * 16),
                   intel_sub_group_block_read(kp + 6 * 16), intel_sub_group_block_read(kp + 7 * 16));
  }
  const int di = 8 * (ti - FX_KTILES) + lane;
#ifdef V4R
  const uint4 v0 = V4R_UNPACK(((__global const uint2*)vq + wo0 * HD)[di]);
  const uint4 v1 = V4R_UNPACK(((__global const uint2*)vq + wo1 * HD)[di]);
#else
  const uint4 v0 = vq[wo0 * (FX_BU / 4) + di];
  const uint4 v1 = vq[wo1 * (FX_BU / 4) + di];
#endif
  return (uint8)(v0, v1);
}

inline void fx8_store_tile(__local uint* k_dst, __local uint* v_dst, int ti, uint8 tv) {
  if (ti < FX_KTILES) intel_sub_group_block_write8(k_dst + ti * 64, tv);
  else intel_sub_group_block_write8(v_dst + (ti - FX_KTILES) * 64, tv);
}

// Pack 8 quantized P bytes (lanes 0..7) into 2 contiguous DWORDs in SLM (zero byte-store RMW contention).
#define FX8_PK4(dst_u, x_)                                                                  \
  {                                                                                         \
    uint q_ = (uint)min(convert_int_rte(x_), 255) << (8 * (lane & 3));                      \
    q_ |= intel_sub_group_shuffle_xor(q_, 1);                                               \
    q_ |= intel_sub_group_shuffle_xor(q_, 2);                                               \
    if ((lane & 3) == 0) (dst_u)[lane >> 2] = q_;                                           \
  }

__attribute__((intel_reqd_sub_group_size(FX_SG)))
__kernel void attn_fx_x8(__global const char* qi, __global const float* qsc, __global const uint* kq,
                         __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                         int nh, int pos0, int M_valid, __global float* out, int win, int nc_lo, int nc_hi) {
  (void)win; (void)nc_lo; (void)nc_hi;  // (attn_q8's arguments; the engine sends only plain causal prompts here)
  __local uint k_slm[2][FX_KTILES * 64] __attribute__((aligned(64)));
  __local uint v_slm[2][FX_VTILES * 64] __attribute__((aligned(64)));
#if FX_SPLIT_D == 2
  __local int qk_slm[FX_NRG][2][FX_QK_CHUNKS][FX_RT][FX_SG];
  __local uint p_slm[FX_NRG][FX_RT][8] __attribute__((aligned(64)));
#else
  __local uint p_slm[FX_NSG][FX_RT][8] __attribute__((aligned(64)));
#endif

  const int lid = get_local_id(0), sg = lid / FX_SG, lane = lid % FX_SG;
  const int dj = sg % FX_SPLIT_D, rg = sg / FX_SPLIT_D;
  const int tg = rg % NT, hh = rg / NT;
  const int wt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);  // (latest tokens, most keys, first)
  const int g = (int)get_group_id(1) / (HPG / NH);
  const int h = g * HPG + ((int)get_group_id(1) % (HPG / NH)) * NH + hh;
  const int m0 = (wt * NT + tg) * FX_RT;
  const bool active = m0 < M_valid;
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

  // q as 8-lane DPAS A operand; default -DFX_QRE reloads from L1 each span to save 32 GRFs.
#ifdef FX_QRE
  const size_t qstride = (size_t)nh * HD / 4;
  __global const int* qbase = (__global const int*)(qi + ((size_t)(active ? m0 : 0) * nh + h) * HD) + lane;
#define FX8_QR(r, kb) ((r) < nrow ? qbase[(size_t)(r) * qstride + (kb) * 8] : 0)
#if FX_RT == 8
#define FX8_QA(kb)                                                                           \
  ((int8)(FX8_QR(0, kb), FX8_QR(1, kb), FX8_QR(2, kb), FX8_QR(3, kb),                        \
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
                       1 < nrow ? qrow[1][kb * 8] : 0, 2 < nrow ? qrow[2][kb * 8] : 0,
                       3 < nrow ? qrow[3][kb * 8] : 0, 4 < nrow ? qrow[4][kb * 8] : 0,
                       5 < nrow ? qrow[5][kb * 8] : 0, 6 < nrow ? qrow[6][kb * 8] : 0,
                       7 < nrow ? qrow[7][kb * 8] : 0);
#else
      qa[kbl] = (int4)(qrow[0][kb * 8],
                       1 < nrow ? qrow[1][kb * 8] : 0, 2 < nrow ? qrow[2][kb * 8] : 0,
                       3 < nrow ? qrow[3][kb * 8] : 0);
#endif
    }
  } else {
#pragma unroll
    for (int kbl = 0; kbl < FX_KB_SG; ++kbl) qa[kbl] = (FX_VI)0;
  }
#endif

  // Lane-packed uniform per-row state: lane r holds row r (6 GRFs total instead of 48 GRFs).
  const float qs_v = (lane < nrow) ? qsc[(size_t)(m0 + lane) * nh + h] * M_LOG2E_F : 0.0f;
  const int pos_v = (lane < nrow) ? pfirst + lane : -1;
  float mx_v = -INFINITY;
  float lp_v = 0.0f;
  float corr_v = 1.0f;
  float ps_v = 0.0f;

  FX_VF o[FX_DG_SG];
#pragma unroll
  for (int i = 0; i < FX_DG_SG; ++i) o[i] = (FX_VF)0.0f;

  const int bl = active ? plast / 16 : 0;
  const int nsp = active ? plast / 32 + 1 : 0;
  // Uniform work-group bounds: every sub-group loads cooperatively and traverses the same barriers.
  const int wg_m_last = min(M_valid, (wt * NT + NT) * FX_RT) - 1;
  const int wg_bl = (pos0 + max(wg_m_last, 0)) / 16;
  const int wg_nsp = wg_bl / 2 + 1;

  // Prologue: cooperatively load span 0 into buffer 0.
  if (wg_nsp > 0) {
    const size_t wo0 = blk0;
    const size_t wo1 = blk0 + (size_t)(min(1, wg_bl) % nbc);
    for (int ti = sg; ti < FX_TOTAL_TILES; ti += FX_NSG)
      fx8_store_tile(k_slm[0], v_slm[0], ti, fx8_load_tile(kq, vq, wo0, wo1, ti, lane));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (int s = 0; s < wg_nsp; ++s) {
    const int cur = s & 1, nxt = cur ^ 1;
    const bool do_span = active && s < nsp;
    const bool has_next = s + 1 < wg_nsp;
    const int k0 = 32 * s, b0 = 2 * s, b1 = min(2 * s + 1, bl);
    const size_t o0 = blk0 + (size_t)(b0 % nbc), o1 = blk0 + (size_t)(b1 % nbc);

#define FX8_K_TILE(hh_idx, kb) FX8_SLM_B(k_slm[cur] + ((hh_idx) * FX_KB_FULL + (kb)) * 64)

#define FX8_SM_PK_ROW(r, c)                                                                  \
  {                                                                                          \
    const float tm_ = sub_group_reduce_max(fmax(fmax(s0.c, s1.c), fmax(s2.c, s3.c)));        \
    const float mx_old_ = FX8_BCAST(mx_v, r);                                                \
    const bool grew_ = tm_ > mx_old_;                                                        \
    const float mn_ = fmax(mx_old_, tm_);                                                    \
    const float cr_ = grew_ ? native_exp2(mx_old_ - mn_) : 1.0f;                             \
    const float ms_ = isinf(mn_) ? 0.0f : mn_;                                               \
    s0.c = native_exp2(s0.c - ms_);                                                          \
    s1.c = native_exp2(s1.c - ms_);                                                          \
    s2.c = native_exp2(s2.c - ms_);                                                          \
    s3.c = native_exp2(s3.c - ms_);                                                          \
    const float lsum_ = sub_group_reduce_add((s0.c + s1.c) + (s2.c + s3.c));                 \
    const float pmv_ = native_exp2(tm_ - ms_) * vmt;                                         \
    const float ps_ = pmv_ * (1.0f / 255.0f);                                                \
    const float iv_ = pmv_ > 0.0f ? 255.0f * native_recip(pmv_) : 0.0f;                      \
    if (lane == r) {                                                                         \
      mx_v = mn_;                                                                            \
      lp_v = lp_v * cr_ + lsum_;                                                             \
      corr_v = cr_;                                                                          \
      ps_v = ps_;                                                                            \
    }                                                                                        \
    if (!FX_SKIP_PK) {                                                                       \
      __local uint* pdst_ = p_slm[p_idx][r];                                                 \
      FX8_PK4(pdst_ + 0, s0.c * vs0 * iv_)                                                   \
      FX8_PK4(pdst_ + 2, s1.c * vs1 * iv_)                                                   \
      FX8_PK4(pdst_ + 4, s2.c * vs2 * iv_)                                                   \
      FX8_PK4(pdst_ + 6, s3.c * vs3 * iv_)                                                   \
    }                                                                                        \
  }

#define FX8_PV_LOOP                                                                          \
  {                                                                                          \
    const FX_VU pa = FX8_BLK_RD_P(p_slm[p_idx][0]);                                          \
    _Pragma("unroll") for (int i = 0; i < FX_DG_SG; ++i) {                                   \
      const FX_VI acc = fx8_mad_u8(pa, FX8_SLM_B(v_slm[cur] + (dg_base + i) * 64), (FX_VI)0);\
      FX8_FOR_R(FX8_UPD_EL)                                                                  \
    }                                                                                        \
  }
#define FX8_UPD_EL(r, c) \
  o[i].c = fma(o[i].c, FX8_BCAST(corr_v, r), (float)acc.c * FX8_BCAST(ps_v, r));

#if FX_SPLIT_D == 2
#define FX_SKIP_PK (dj != 0)
#define FX8_ST_QK_EL(r, c) qk_slm[rg][dj][slot_][r][lane] = a_.c;
#define FX8_QK_PART(hh_idx, slot)                                                            \
  {                                                                                          \
    FX_VI a_ = (FX_VI)0;                                                                     \
    _Pragma("unroll") for (int kbl = 0; kbl < FX_KB_SG; ++kbl)                               \
      a_ = fx8_mad_i8(FX8_QA(kb_base + kbl), FX8_K_TILE((hh_idx), kb_base + kbl), a_);       \
    const int slot_ = (slot);                                                                \
    FX8_FOR_R(FX8_ST_QK_EL)                                                                  \
  }
#define FX8_LD_QK_EL(r, c)                                                                   \
  ((need_mask && key_ > FX8_BCAST(pos_v, r))                                                 \
       ? -INFINITY                                                                           \
       : (float)(qk_slm[rg][0][slot_][r][lane] + qk_slm[rg][1][slot_][r][lane])              \
             * FX8_BCAST(qs_v, r) * ks_)
#if FX_RT == 8
#define FX8_TAIL_LD , FX8_LD_QK_EL(4, s4), FX8_LD_QK_EL(5, s5), FX8_LD_QK_EL(6, s6), FX8_LD_QK_EL(7, s7)
#else
#define FX8_TAIL_LD
#endif
#define FX8_LOAD_SCORE(dst, slot, ks, key)                                                   \
  {                                                                                          \
    const int slot_ = (slot);                                                                \
    const float ks_ = (ks);                                                                  \
    const int key_ = (key);                                                                  \
    dst = (FX_VF)(FX8_LD_QK_EL(0, s0), FX8_LD_QK_EL(1, s1),                                  \
                  FX8_LD_QK_EL(2, s2), FX8_LD_QK_EL(3, s3) FX8_TAIL_LD);                     \
  }

    FX_VF s0, s1, s2, s3;
    const float ks0 = do_span ? ksc[o0 * 16 + lane] : 0.0f;
    const float ks1 = do_span ? ksc[o0 * 16 + 8 + lane] : 0.0f;
    const float ks2 = do_span ? ksc[o1 * 16 + lane] : 0.0f;
    const float ks3 = do_span ? ksc[o1 * 16 + 8 + lane] : 0.0f;
    const int key0 = k0 + lane, key1 = k0 + 8 + lane;
    const int key2 = (b1 == 2 * s + 1) ? k0 + 16 + lane : INT_MAX;
    const int key3 = (b1 == 2 * s + 1) ? k0 + 24 + lane : INT_MAX;
    const bool need_mask = (k0 + 31 > pfirst || b1 != 2 * s + 1);

#if FX_QK_CHUNKS == 4
    if (do_span) {
      FX8_QK_PART(0, 0)
      FX8_QK_PART(1, 1)
      FX8_QK_PART(2, 2)
      FX8_QK_PART(3, 3)
    }
    // Barrier 1: qk_slm ready, and prior span's p_slm reads complete.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (do_span) {
      FX8_LOAD_SCORE(s0, 0, ks0, key0)
      FX8_LOAD_SCORE(s1, 1, ks1, key1)
      FX8_LOAD_SCORE(s2, 2, ks2, key2)
      FX8_LOAD_SCORE(s3, 3, ks3, key3)
      const float vs0 = key0 <= plast ? vsc[o0 * 16 + lane] : 0.0f;
      const float vs1 = key1 <= plast ? vsc[o0 * 16 + 8 + lane] : 0.0f;
      const float vs2 = key2 <= plast ? vsc[o1 * 16 + lane] : 0.0f;
      const float vs3 = key3 <= plast ? vsc[o1 * 16 + 8 + lane] : 0.0f;
      const float vmt = sub_group_reduce_max(fmax(fmax(vs0, vs1), fmax(vs2, vs3)));
      FX8_FOR_R(FX8_SM_PK_ROW)
    }
#else
    if (do_span) {
      FX8_QK_PART(0, 0)
      FX8_QK_PART(1, 1)
    }
    // Barrier 1: halves 0..1 ready, and prior span's p_slm reads complete.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (do_span) {
      FX8_LOAD_SCORE(s0, 0, ks0, key0)
      FX8_LOAD_SCORE(s1, 1, ks1, key1)
    }
    // Barrier 2: both dj finished reading halves 0..1 before qk_slm is reused.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (do_span) {
      FX8_QK_PART(2, 0)
      FX8_QK_PART(3, 1)
    }
    // Barrier 3: halves 2..3 ready.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (do_span) {
      FX8_LOAD_SCORE(s2, 0, ks2, key2)
      FX8_LOAD_SCORE(s3, 1, ks3, key3)
      const float vs0 = key0 <= plast ? vsc[o0 * 16 + lane] : 0.0f;
      const float vs1 = key1 <= plast ? vsc[o0 * 16 + 8 + lane] : 0.0f;
      const float vs2 = key2 <= plast ? vsc[o1 * 16 + lane] : 0.0f;
      const float vs3 = key3 <= plast ? vsc[o1 * 16 + 8 + lane] : 0.0f;
      const float vmt = sub_group_reduce_max(fmax(fmax(vs0, vs1), fmax(vs2, vs3)));
      FX8_FOR_R(FX8_SM_PK_ROW)
    }
#endif
    // Load next span into double-buffer nxt before the barrier synchronizing p_slm and slm[nxt].
    if (has_next) {
      const int nb0 = 2 * (s + 1), nb1 = min(2 * (s + 1) + 1, wg_bl);
      const size_t wo0 = blk0 + (size_t)(nb0 % nbc), wo1 = blk0 + (size_t)(nb1 % nbc);
      for (int ti = sg; ti < FX_TOTAL_TILES; ti += FX_NSG)
        fx8_store_tile(k_slm[nxt], v_slm[nxt], ti, fx8_load_tile(kq, vq, wo0, wo1, ti, lane));
    }
    // Final barrier of span: p_slm ready, qk_slm reads done, and slm[nxt] visible for span s+1.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (do_span) FX8_PV_LOOP

#undef FX8_LOAD_SCORE
#undef FX8_TAIL_LD
#undef FX8_LD_QK_EL
#undef FX8_QK_PART
#undef FX8_ST_QK_EL
#undef FX_SKIP_PK
#else
#define FX_SKIP_PK 0
#define FX8_SC_EL(r, c) \
  (need_mask && key_ > FX8_BCAST(pos_v, r)) ? -INFINITY : (float)a_.c * FX8_BCAST(qs_v, r) * ks_
#if FX_RT == 8
#define FX8_TAIL_SC , FX8_SC_EL(4, s4), FX8_SC_EL(5, s5), FX8_SC_EL(6, s6), FX8_SC_EL(7, s7)
#else
#define FX8_TAIL_SC
#endif
#define FX8_HALF(dst, hh_idx, ks, key)                                                       \
  {                                                                                          \
    FX_VI a_ = (FX_VI)0;                                                                     \
    _Pragma("unroll") for (int kbl = 0; kbl < FX_KB_SG; ++kbl)                               \
      a_ = fx8_mad_i8(FX8_QA(kb_base + kbl), FX8_K_TILE((hh_idx), kb_base + kbl), a_);       \
    const float ks_ = (ks);                                                                  \
    const int key_ = (key);                                                                  \
    dst = (FX_VF)(FX8_SC_EL(0, s0), FX8_SC_EL(1, s1),                                        \
                  FX8_SC_EL(2, s2), FX8_SC_EL(3, s3) FX8_TAIL_SC);                           \
  }

    if (do_span) {
      const float ks0 = ksc[o0 * 16 + lane], ks1 = ksc[o0 * 16 + 8 + lane];
      const float ks2 = ksc[o1 * 16 + lane], ks3 = ksc[o1 * 16 + 8 + lane];
      const int key0 = k0 + lane, key1 = k0 + 8 + lane;
      const int key2 = (b1 == 2 * s + 1) ? k0 + 16 + lane : INT_MAX;
      const int key3 = (b1 == 2 * s + 1) ? k0 + 24 + lane : INT_MAX;
      const bool need_mask = (k0 + 31 > pfirst || b1 != 2 * s + 1);
      FX_VF s0, s1, s2, s3;
      FX8_HALF(s0, 0, ks0, key0)
      FX8_HALF(s1, 1, ks1, key1)
      FX8_HALF(s2, 2, ks2, key2)
      FX8_HALF(s3, 3, ks3, key3)

      const float vs0 = key0 <= plast ? vsc[o0 * 16 + lane] : 0.0f;
      const float vs1 = key1 <= plast ? vsc[o0 * 16 + 8 + lane] : 0.0f;
      const float vs2 = key2 <= plast ? vsc[o1 * 16 + lane] : 0.0f;
      const float vs3 = key3 <= plast ? vsc[o1 * 16 + 8 + lane] : 0.0f;
      const float vmt = sub_group_reduce_max(fmax(fmax(vs0, vs1), fmax(vs2, vs3)));
      FX8_FOR_R(FX8_SM_PK_ROW)
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }

#if FX_PF_N > 0
    // Issue next span's global loads after s0..s3 die (0 extra peak GRFs), overlapped with P.V.
    uint8 pf[FX_PF_N];
    if (has_next) {
      const int nb0 = 2 * (s + 1), nb1 = min(2 * (s + 1) + 1, wg_bl);
      const size_t wo0 = blk0 + (size_t)(nb0 % nbc), wo1 = blk0 + (size_t)(nb1 % nbc);
#pragma unroll
      for (int p = 0; p < FX_PF_N; ++p)
        pf[p] = fx8_load_tile(kq, vq, wo0, wo1, sg + p * FX_NSG, lane);
    }
    if (do_span) FX8_PV_LOOP
    if (has_next) {
#pragma unroll
      for (int p = 0; p < FX_PF_N; ++p)
        fx8_store_tile(k_slm[nxt], v_slm[nxt], sg + p * FX_NSG, pf[p]);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
#else
    if (do_span) FX8_PV_LOOP
    if (has_next) {
      const int nb0 = 2 * (s + 1), nb1 = min(2 * (s + 1) + 1, wg_bl);
      const size_t wo0 = blk0 + (size_t)(nb0 % nbc), wo1 = blk0 + (size_t)(nb1 % nbc);
      for (int ti = sg; ti < FX_TOTAL_TILES; ti += FX_NSG)
        fx8_store_tile(k_slm[nxt], v_slm[nxt], ti, fx8_load_tile(kq, vq, wo0, wo1, ti, lane));
      barrier(CLK_LOCAL_MEM_FENCE);
    }
#endif

#undef FX8_HALF
#undef FX8_TAIL_SC
#undef FX8_SC_EL
#undef FX_SKIP_PK
#endif

#undef FX8_UPD_EL
#undef FX8_PV_LOOP
#undef FX8_SM_PK_ROW
#undef FX8_K_TILE
  }

  if (active) {
    const float inv_v = (lane < nrow) ? (1.0f / lp_v) : 0.0f;
#define FX8_WR(r, c)                                                                        \
    if (r < nrow) {                                                                         \
      const float iv_ = FX8_BCAST(inv_v, r);                                                \
      __global float* dst = out + ((size_t)(m0 + r) * nh + h) * HD + 8 * dg_base + lane;    \
      _Pragma("unroll") for (int i = 0; i < FX_DG_SG; ++i) dst[8 * i] = o[i].c * iv_;       \
    }
    FX8_FOR_R(FX8_WR)
#undef FX8_WR
  }
#undef FX8_BCAST
#undef FX8_SLM_B
#undef FX8_PK4
#undef FX8_FOR_R
#undef FX8_BLK_RD_P
#undef FX8_QA
#ifdef FX_QRE
#undef FX8_QR
#endif
}
