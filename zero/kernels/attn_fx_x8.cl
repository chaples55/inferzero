// attn_fx_x8: the prompt attention as flash attention on 8-lane XMX (Alchemist / Arc A770, Xe-HPG;
// zero/xe2/engine_xe2.h attnfx_init). Mirrors attn_fx.cl (16-lane) using 8-lane int8 / u8 DPAS:
//   - HD <= 128 (incl. HD = 128): M = 8 rows/SG, float8 o[HD / 8] (128 GRFs at HD = 128 in SIMD8, 0 spills @ 256 GRF)
//   - HD >  128 (incl. HD = 256): M = 4 rows/SG, float4 o[HD / 8] (128 GRFs at HD = 256 in SIMD8, 0 spills @ 256 GRF)
// Reads the exact same int8 K/V cache layout ([dim word][16 keys] for K, [dim][16 keys] uint4 for V) as attn_q8 and
// attn_fx, splitting each 16-key K block into two 8-key halves for 8-lane DPAS and reading V's 32 keys straight into
// the B operand (zero transpose). Online softmax over 32-key spans (log2 domain, P*vsc quantized to 0..255 per row
// and 32-key span). Checked at start-up against attn_q8 by attnfx_check(); auto-disables if diff exceeds tolerance.
// -DATTN_XMX_EMU: DPAS emulation fallback using dot_4x8packed_{ss,us}_int + sub-group shuffles (tests without XMX).
// Grid: (ceil(M / (FX_RT * NT)) * 8 * NT * NH, nkv * HPG / NH), local (8 * NT * NH, 1).

#define FX_SG 8
#if HD <= 128
#define FX_RT 8
#define FX_VF float8
#define FX_VI int8
#define FX_VU uint8
#define FX_CVTF convert_float8
#define FX_CVTI convert_int8_rte
#else
#define FX_RT 4
#define FX_VF float4
#define FX_VI int4
#define FX_VU uint4
#define FX_CVTF convert_float4
#define FX_CVTI convert_int4_rte
#endif

#define FX_KB (HD / 32)    // 32-dim slices of a row (scores: DPAS K = 32 depth)
#define FX_DG (HD / 8)     // 8-dim groups of the output (P . V: DPAS N = 8 columns)
#define FX_BU (4 * HD)     // uints in one 16-key block of K (and of V)
#define FX_NSG (NT * NH)   // sub-groups per work-group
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

// Pack 4 consecutive lanes' bytes (0..255) into one uint, replicated within each 4-lane half.
inline uint fx8_pack4(int q, int lane) {
  uint x = (uint)(q & 0xFF) << (8 * (lane & 3));
  x |= intel_sub_group_shuffle_xor(x, 1);
  x |= intel_sub_group_shuffle_xor(x, 2);
  return x;
}

// Pack one row's 32 quantized P bytes (q0: keys 0..7, q1: 8..15, q2: 16..23, q3: 24..31; lane = key mod 8)
// into 8-lane DPAS A layout: lane l holds bytes (4l, 4l+1, 4l+2, 4l+3).
inline uint fx8_pack_p_row(int q0, int q1, int q2, int q3, int lane) {
  const uint p0 = fx8_pack4(q0, lane);
  const uint p1 = fx8_pack4(q1, lane);
  const uint p2 = fx8_pack4(q2, lane);
  const uint p3 = fx8_pack4(q3, lane);
  const int src = (lane & 1) << 2;  // 0 for even dst lane, 4 for odd dst lane
  const uint g0 = intel_sub_group_shuffle(p0, src);
  const uint g1 = intel_sub_group_shuffle(p1, src);
  const uint g2 = intel_sub_group_shuffle(p2, src);
  const uint g3 = intel_sub_group_shuffle(p3, src);
  const uint lo = (lane & 2) ? g1 : g0;
  const uint hi = (lane & 2) ? g3 : g2;
  return (lane & 4) ? hi : lo;
}

#if FX_RT == 8
inline float8 fx8_rmax(float8 v) {
  return (float8)(sub_group_reduce_max(v.s0), sub_group_reduce_max(v.s1),
                  sub_group_reduce_max(v.s2), sub_group_reduce_max(v.s3),
                  sub_group_reduce_max(v.s4), sub_group_reduce_max(v.s5),
                  sub_group_reduce_max(v.s6), sub_group_reduce_max(v.s7));
}
inline float8 fx8_rsum(float8 v) {
  return (float8)(sub_group_reduce_add(v.s0), sub_group_reduce_add(v.s1),
                  sub_group_reduce_add(v.s2), sub_group_reduce_add(v.s3),
                  sub_group_reduce_add(v.s4), sub_group_reduce_add(v.s5),
                  sub_group_reduce_add(v.s6), sub_group_reduce_add(v.s7));
}
#else
inline float4 fx8_rmax(float4 v) {
  return (float4)(sub_group_reduce_max(v.s0), sub_group_reduce_max(v.s1),
                  sub_group_reduce_max(v.s2), sub_group_reduce_max(v.s3));
}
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
  const int lid = get_local_id(0), sg = lid / FX_SG, lane = lid % FX_SG;
  const int tg = sg % NT, hh = sg / NT;
  const int wt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);  // (latest tokens, most keys, first)
  const int g = (int)get_group_id(1) / (HPG / NH), h = g * HPG + ((int)get_group_id(1) % (HPG / NH)) * NH + hh;
  const int m0 = (wt * NT + tg) * FX_RT;
  if (m0 >= M_valid) return;
  const int nrow = min(FX_RT, M_valid - m0);
  const int pfirst = pos0 + m0, plast = pos0 + m0 + nrow - 1;
  const int nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc;

  // q as 8-lane DPAS A operand (32 GRFs for both HD=128/M=8 and HD=256/M=4):
  // lane l holds bytes 4l..4l+3 of each 32-dim slice kb, component r = row m0 + r.
#ifdef FX_QRE
  const size_t qstride = (size_t)nh * HD / 4;
  __global const int* qbase = (__global const int*)(qi + ((size_t)m0 * nh + h) * HD) + lane;
#define FX8_QR(r, kb) ((r) < nrow ? qbase[(size_t)(r) * qstride + (kb) * 8] : 0)
#if FX_RT == 8
#define FX8_QA(kb) \
  ((int8)(FX8_QR(0, kb), FX8_QR(1, kb), FX8_QR(2, kb), FX8_QR(3, kb), \
          FX8_QR(4, kb), FX8_QR(5, kb), FX8_QR(6, kb), FX8_QR(7, kb)))
#else
#define FX8_QA(kb) ((int4)(FX8_QR(0, kb), FX8_QR(1, kb), FX8_QR(2, kb), FX8_QR(3, kb)))
#endif
#else
#define FX8_QA(kb) qa[kb]
  FX_VI qa[FX_KB];
  {
    __global const int* qrow[FX_RT];
#pragma unroll
    for (int r = 0; r < FX_RT; ++r)
      qrow[r] = (__global const int*)(qi + ((size_t)(m0 + (r < nrow ? r : 0)) * nh + h) * HD) + lane;
#pragma unroll
    for (int kb = 0; kb < FX_KB; ++kb) {
#if FX_RT == 8
      qa[kb] = (int8)(qrow[0][kb * 8],
                      1 < nrow ? qrow[1][kb * 8] : 0,
                      2 < nrow ? qrow[2][kb * 8] : 0,
                      3 < nrow ? qrow[3][kb * 8] : 0,
                      4 < nrow ? qrow[4][kb * 8] : 0,
                      5 < nrow ? qrow[5][kb * 8] : 0,
                      6 < nrow ? qrow[6][kb * 8] : 0,
                      7 < nrow ? qrow[7][kb * 8] : 0);
#else
      qa[kb] = (int4)(qrow[0][kb * 8],
                      1 < nrow ? qrow[1][kb * 8] : 0,
                      2 < nrow ? qrow[2][kb * 8] : 0,
                      3 < nrow ? qrow[3][kb * 8] : 0);
#endif
    }
  }
#endif

  FX_VF qsv = (FX_VF)0.0f;
  FX_VI posv = (FX_VI)(-1);  // (a row past M_valid sees no key)
  {
    float qs_[FX_RT];
    int ps_[FX_RT];
#pragma unroll
    for (int r = 0; r < FX_RT; ++r) {
      const bool act = r < nrow;
      qs_[r] = act ? qsc[(size_t)(m0 + r) * nh + h] * M_LOG2E_F : 0.0f;
      ps_[r] = act ? pfirst + r : -1;
    }
#if FX_RT == 8
    qsv = (float8)(qs_[0], qs_[1], qs_[2], qs_[3], qs_[4], qs_[5], qs_[6], qs_[7]);
    posv = (int8)(ps_[0], ps_[1], ps_[2], ps_[3], ps_[4], ps_[5], ps_[6], ps_[7]);
#else
    qsv = (float4)(qs_[0], qs_[1], qs_[2], qs_[3]);
    posv = (int4)(ps_[0], ps_[1], ps_[2], ps_[3]);
#endif
  }

  FX_VF o[FX_DG];
#pragma unroll
  for (int i = 0; i < FX_DG; ++i) o[i] = (FX_VF)0.0f;
  FX_VF mx = (FX_VF)(-INFINITY), lp = (FX_VF)0.0f;
  const int bl = plast / 16;  // last 16-key block any row of this sub-group sees
  const int nsp = plast / 32 + 1;

  for (int s = 0; s < nsp; ++s) {
    const int k0 = 32 * s, b0 = 2 * s, b1 = min(2 * s + 1, bl);
    const size_t o0 = blk0 + (size_t)(b0 % nbc), o1 = blk0 + (size_t)(b1 % nbc);
    __global const uint* kp0 = kq + o0 * FX_BU;
    __global const uint* kp1 = kq + o1 * FX_BU;
#if defined(FX_PF) && defined(cl_intel_subgroup_buffer_prefetch)
#ifndef FX_PFD
#define FX_PFD 1
#endif
    if (s + FX_PFD < nsp) {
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
    // Q . K: two 16-key blocks split into four 8-key halves
    FX_VI a0 = (FX_VI)0, a1 = (FX_VI)0, a2 = (FX_VI)0, a3 = (FX_VI)0;
#pragma unroll
    for (int kb = 0; kb < FX_KB; ++kb) {
      const FX_VI qk = FX8_QA(kb);
      a0 = fx8_mad_i8(qk, fx8_ldk(kp0, kb, 0), a0);
      a1 = fx8_mad_i8(qk, fx8_ldk(kp0, kb, 1), a1);
      a2 = fx8_mad_i8(qk, fx8_ldk(kp1, kb, 0), a2);
      a3 = fx8_mad_i8(qk, fx8_ldk(kp1, kb, 1), a3);
    }
    const float ks0 = ksc[o0 * 16 + lane], ks1 = ksc[o0 * 16 + 8 + lane];
    const float ks2 = ksc[o1 * 16 + lane], ks3 = ksc[o1 * 16 + 8 + lane];
    FX_VF s0 = FX_CVTF(a0) * qsv * ks0, s1 = FX_CVTF(a1) * qsv * ks1;
    FX_VF s2 = FX_CVTF(a2) * qsv * ks2, s3 = FX_CVTF(a3) * qsv * ks3;
    const int key0 = k0 + lane, key1 = k0 + 8 + lane;
    const int key2 = (b1 == 2 * s + 1) ? k0 + 16 + lane : INT_MAX;
    const int key3 = (b1 == 2 * s + 1) ? k0 + 24 + lane : INT_MAX;
    if (k0 + 31 > pfirst || b1 != 2 * s + 1) {
      s0 = select((FX_VF)(-INFINITY), s0, (FX_VI)(key0) <= posv);
      s1 = select((FX_VF)(-INFINITY), s1, (FX_VI)(key1) <= posv);
      s2 = select((FX_VF)(-INFINITY), s2, (FX_VI)(key2) <= posv);
      s3 = select((FX_VF)(-INFINITY), s3, (FX_VI)(key3) <= posv);
    }
    // Online softmax step per row (log2 domain, no divergent branch on max growth)
    const FX_VF tm = fx8_rmax(fmax(fmax(s0, s1), fmax(s2, s3)));
    const FX_VI grew = isgreater(tm, mx);
    const FX_VF mn = fmax(mx, tm);
    const FX_VF corr = select((FX_VF)1.0f, native_exp2(mx - mn), grew);
    lp *= corr;
    mx = mn;
    const FX_VF ms = select(mx, (FX_VF)0.0f, isinf(mx));
    const FX_VF p0 = native_exp2(s0 - ms), p1 = native_exp2(s1 - ms);
    const FX_VF p2 = native_exp2(s2 - ms), p3 = native_exp2(s3 - ms);
    lp += (p0 + p1) + (p2 + p3);
    // Quantize P * vsc to 0..255 against the row's 32-key span bound
    const FX_VF pb = native_exp2(tm - ms);
    const float vs0 = key0 <= plast ? vsc[o0 * 16 + lane] : 0.0f;
    const float vs1 = key1 <= plast ? vsc[o0 * 16 + 8 + lane] : 0.0f;
    const float vs2 = key2 <= plast ? vsc[o1 * 16 + lane] : 0.0f;
    const float vs3 = key3 <= plast ? vsc[o1 * 16 + 8 + lane] : 0.0f;
    const float vmt = sub_group_reduce_max(fmax(fmax(vs0, vs1), fmax(vs2, vs3)));
    const FX_VF pmv = pb * vmt;
    const FX_VF inv = select((FX_VF)0.0f, 255.0f * native_recip(pmv), isgreater(pmv, (FX_VF)0.0f));
    const FX_VI q0 = min(FX_CVTI(p0 * vs0 * inv), (FX_VI)255);
    const FX_VI q1 = min(FX_CVTI(p1 * vs1 * inv), (FX_VI)255);
    const FX_VI q2 = min(FX_CVTI(p2 * vs2 * inv), (FX_VI)255);
    const FX_VI q3 = min(FX_CVTI(p3 * vs3 * inv), (FX_VI)255);
    const FX_VF ps = pmv * (1.0f / 255.0f);
#if FX_RT == 8
    const uint8 pa = (uint8)(fx8_pack_p_row(q0.s0, q1.s0, q2.s0, q3.s0, lane),
                             fx8_pack_p_row(q0.s1, q1.s1, q2.s1, q3.s1, lane),
                             fx8_pack_p_row(q0.s2, q1.s2, q2.s2, q3.s2, lane),
                             fx8_pack_p_row(q0.s3, q1.s3, q2.s3, q3.s3, lane),
                             fx8_pack_p_row(q0.s4, q1.s4, q2.s4, q3.s4, lane),
                             fx8_pack_p_row(q0.s5, q1.s5, q2.s5, q3.s5, lane),
                             fx8_pack_p_row(q0.s6, q1.s6, q2.s6, q3.s6, lane),
                             fx8_pack_p_row(q0.s7, q1.s7, q2.s7, q3.s7, lane));
#else
    const uint4 pa = (uint4)(fx8_pack_p_row(q0.s0, q1.s0, q2.s0, q3.s0, lane),
                             fx8_pack_p_row(q0.s1, q1.s1, q2.s1, q3.s1, lane),
                             fx8_pack_p_row(q0.s2, q1.s2, q2.s2, q3.s2, lane),
                             fx8_pack_p_row(q0.s3, q1.s3, q2.s3, q3.s3, lane));
#endif
    // P . V: lane d holds dim 8*i + d's 32 keys directly from the two uint4 blocks (no transpose)
#ifdef V4R
    __global const uint2* vp0 = (__global const uint2*)vq + o0 * HD;
    __global const uint2* vp1 = (__global const uint2*)vq + o1 * HD;
#define FX8_VLD(vp, ix) V4R_UNPACK((vp)[ix])
#else
    __global const uint4* vp0 = vq + o0 * (FX_BU / 4);
    __global const uint4* vp1 = vq + o1 * (FX_BU / 4);
#define FX8_VLD(vp, ix) (vp)[ix]
#endif
#pragma unroll
    for (int i = 0; i < FX_DG; ++i) {
      const uint4 v0 = FX8_VLD(vp0, 8 * i + lane), v1 = FX8_VLD(vp1, 8 * i + lane);
      const FX_VI acc = fx8_mad_u8(pa, as_int8((uint8)(v0, v1)), (FX_VI)0);
      o[i] = fma(o[i], corr, FX_CVTF(acc) * ps);
    }
#undef FX8_VLD
  }

  const FX_VF inv = (FX_VF)1.0f / fx8_rsum(lp);
#define FX8_WR(r, c)                                                                  \
  if (r < nrow) {                                                                     \
    __global float* dst = out + ((size_t)(m0 + r) * nh + h) * HD + lane;              \
    _Pragma("unroll") for (int i = 0; i < FX_DG; ++i) dst[8 * i] = o[i].c * inv.c;    \
  }
#if FX_RT == 8
  FX8_WR(0, s0) FX8_WR(1, s1) FX8_WR(2, s2) FX8_WR(3, s3)
  FX8_WR(4, s4) FX8_WR(5, s5) FX8_WR(6, s6) FX8_WR(7, s7)
#else
  FX8_WR(0, s0) FX8_WR(1, s1) FX8_WR(2, s2) FX8_WR(3, s3)
#endif
#undef FX8_WR
#undef FX8_QA
#ifdef FX_QRE
#undef FX8_QR
#endif
}
