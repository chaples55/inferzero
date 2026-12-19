// The attention strategy's plan (zero/gemm/attn_plan.h, the prompt-attention tuning plan's step A) against the
// expressions it replaced (engine_setup.h attn_hs / attn_tpw / qwen_ps / fa_gq, zero/xe2/engine_xe2.h attnx_wanted /
// attnfx_wanted / attnfx_defs / attnfx_init / xe2_fa_gq_cap / xe2_fx_qre, engine.h attn_decode_rows' switches; main
// 88b8557d, copied below as they were): every GPU kind with its real hardware's traits; DPAS offered or not; an iGPU's
// XMX checks passed or not; GQA ratios 1-16; the switches that override a default, each alone and a few together. Then
// ARC_ATTN_PLAN: each key against the older switch it aliases, the routes, and the values the kernels cannot take
// (left out with a note). No GPU needed.
//   .\build.ps1 tests\test_attn_plan.cpp; .\bin\test_attn_plan.exe   (ALL OK)
#include "../zero/gemm/attn_plan.h"
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0, cases = 0;

struct Hw {
  const char* what;
  uint32_t id;
  bool igpu, sg8, xehpc;
};

// What a GPU ends up with: the values the kernels are built and launched with, after the engine's own filters (the
// kind of XMX the GPU has; the model's filters, which did not change, left out)
struct Got {
  int hs, tpw;
  int pns, phg, ptt, ptpw, pfrom;
  bool fx, q8x;
  int nt, nh, pfd;
  bool pf, grf128, qre;
  int fa_gq;
  int dec_sg, dec_smax;
  bool dec_grf128, kw8;
  int ds, ds_len, alch_from;  // (alch_from: the position attn_dsplit starts at below 8 q heads, -1 never)
  bool operator==(const Got& o) const {
    return hs == o.hs && tpw == o.tpw && pns == o.pns && (pns == 0 || (phg == o.phg && ptt == o.ptt && ptpw == o.ptpw && pfrom == o.pfrom)) &&
           fx == o.fx && q8x == o.q8x && (!fx || (nt == o.nt && nh == o.nh && pfd == o.pfd && pf == o.pf && grf128 == o.grf128 && qre == o.qre)) &&
           fa_gq == o.fa_gq && dec_sg == o.dec_sg && dec_smax == o.dec_smax && dec_grf128 == o.dec_grf128 && kw8 == o.kw8 &&
           ds == o.ds && ds_len == o.ds_len && alch_from == o.alch_from;
  }
};
static std::string show(const Got& g) {
  char b[400];
  snprintf(b, sizeof b, "hs %d tpw %d ps %d/%d/%d/%d/%d fx %d q8x %d nt %d nh %d pfd %d pf %d grf128 %d qre %d gq %d dec %d/%d/%d/%d ds %d/%d/%d",
           g.hs, g.tpw, g.pns, g.phg, g.ptt, g.ptpw, g.pfrom, g.fx, g.q8x, g.nt, g.nh, g.pfd, g.pf, g.grf128, g.qre, g.fa_gq,
           g.dec_sg, g.dec_smax, g.dec_grf128, g.kw8, g.ds, g.ds_len, g.alch_from);
  return b;
}

// the switches as strings, as a user sets them (nullptr: unset)
struct Sw {
  const char* what = "none";
  const char *plan = nullptr, *qwen_ps = nullptr, *fx_wg = nullptr, *fa_gq = nullptr, *fx = nullptr, *xmx = nullptr;
  const char *fx_pf = nullptr, *fx_pfd = nullptr, *fx_grf = nullptr, *fx_qre = nullptr, *dec_grf = nullptr;
  const char *dec_sg = nullptr, *dec_smax = nullptr, *dec_kw8 = nullptr, *ds = nullptr, *ds_from = nullptr, *ds_s = nullptr;
};
// (attn_env_read's reading, from the strings instead of the environment)
static gemm::AttnEnv env_of(const Sw& s) {
  gemm::AttnEnv e;
  if (s.plan) e.plan = s.plan;
  if (s.qwen_ps) e.qwen_ps_set = true, e.qwen_ps = s.qwen_ps;
  if (s.fx_wg) e.fx_wg_set = true, e.fx_wg = s.fx_wg;
  if (s.fa_gq) e.fa_gq_set = true, e.fa_gq = atoi(s.fa_gq);
  if (s.fx) e.fx = atoi(s.fx);
  if (s.xmx) e.xmx = atoi(s.xmx) != 0 ? 1 : 0;
  if (s.fx_pf) e.fx_pf = atoi(s.fx_pf) != 0;
  if (s.fx_pfd) e.fx_pfd = std::clamp(atoi(s.fx_pfd), 1, 4);
  if (s.fx_grf) e.fx_grf_set = true, e.fx_grf = s.fx_grf;
  if (s.fx_qre) e.fx_qre = atoi(s.fx_qre) != 0 ? 1 : 0;
  if (s.dec_grf) e.dec_grf128 = std::string(s.dec_grf) == "128";
  if (s.dec_sg) e.dec_sg_set = true, e.dec_sg = atoi(s.dec_sg);
  if (s.dec_smax) e.dec_smax_set = true, e.dec_smax = atoi(s.dec_smax);
  if (s.dec_kw8) e.dec_kw8 = atoi(s.dec_kw8) != 0;
  if (s.ds) e.ds = atoi(s.ds);
  if (s.ds_from) e.ds_from_set = true, e.ds_from = atoi(s.ds_from);
  if (s.ds_s) e.ds_len_set = true, e.ds_len = atoi(s.ds_s);
  return e;
}

// ---- Before: main 88b8557d's expressions (a Qwen model, 256-dim heads)
static int hs_for(int hpg) {
  for (int h : {3, 2, 1})
    if (hpg % h == 0 && ((hpg / h) & (hpg / h - 1)) == 0 && hpg / h <= 32) return h;
  return 1;
}
static int gq_div(int hpg, int cap) {
  for (int g = std::min(hpg, cap); g > 1; --g)
    if (hpg % g == 0) return g;
  return 1;
}
static Got before(const Hw& h, bool xmx, bool xmx_ok, int hpg, const Sw& s) {
  Got g{};
  // attn_hs, attn_tpw
  g.hs = hpg % 4 == 0 && hpg / 4 <= 32 && ((hpg / 4) & (hpg / 4 - 1)) == 0 ? 4 : hs_for(hpg);
  g.tpw = 32 / (hpg / g.hs);
  // qwen_ps (hd 256, not Gemma)
  {
    int pns = 0, phg = 0, ptt = 0, tpw = 0, from = 0;
    if (s.qwen_ps) {
      if (sscanf(s.qwen_ps, "%d,%d,%d,%d,%d", &pns, &phg, &ptt, &tpw, &from) < 4 || phg <= 0 || ptt <= 0 || tpw <= 0 ||
          (pns && (hpg % phg || tpw % ptt)))
        pns = 0;
      // (since 2026-12-05 a work-group past the 256-register file's 512 is left out too: the driver refused 1,024)
      if (pns && 16L * (hpg / phg) * (tpw / ptt) * pns > 512) pns = 0;
    }
    g.pns = pns, g.phg = phg, g.ptt = ptt, g.ptpw = tpw, g.pfrom = from;
  }
  // attnfx_wanted (the model's filters left out)
  const bool igpu = h.igpu;
  {
    const int e = s.fx ? (atoi(s.fx) != 0 ? 1 : 0) : -1;
    const bool on = e < 0 ? (!igpu || (xmx && !h.sg8 && xmx_ok)) : e == 1;
    g.fx = !h.sg8 && on && xmx;
  }
  // attnx_wanted (without ARC_ATTN_XEMU)
  {
    const int e = s.xmx ? (atoi(s.xmx) != 0 ? 1 : 0) : -1;
    const bool on = e < 0 ? (!igpu || (xmx && !h.sg8 && xmx_ok)) : e == 1;
    g.q8x = on && (xmx && !h.sg8) && g.hs <= 4;
  }
  // attnfx_init's nt / nh, attnfx_defs
  {
    const int cap = 32;
    int nh = hpg % 2 == 0 ? 2 : 1, nt = 32 / nh;
    if (s.fx_wg) sscanf(s.fx_wg, "%d,%d", &nt, &nh);
    if (nh < 1 || hpg % nh) nh = hpg;
    while (nh > 1 && nt * nh > cap) {
      int d = nh - 1;
      while (hpg % d) --d;
      nh = d;
    }
    if (nt < 1 || nt * nh > cap) nt = std::max(1, cap / nh);
    g.nt = nt, g.nh = nh;
    g.pf = !s.fx_pf || atoi(s.fx_pf) != 0;
    g.pfd = s.fx_pfd ? std::clamp(atoi(s.fx_pfd), 1, 4) : 1;
    const bool xehpc_on = !igpu && !h.sg8 && h.xehpc;
    g.grf128 = s.fx_grf ? std::string(s.fx_grf) == "128" : xehpc_on;
    const int qre_e = s.fx_qre ? (atoi(s.fx_qre) != 0 ? 1 : 0) : -1;
    g.qre = qre_e < 0 ? false : qre_e == 1;
  }
  // fa_gq, xe2_fa_gq_cap (2026-12-08: 2 on every kind with 32-byte registers, the 8-lane ones, DPAS or not; 1 on Xe-LP)
  {
    const bool xe_lp = gemm::kind_of(h.id, h.igpu, h.xehpc, h.sg8) == gemm::Kind::XeLP;
    const int cap = xe_lp ? 1 : h.sg8 ? 2 : 4;
    g.fa_gq = gq_div(hpg, s.fa_gq && atoi(s.fa_gq) > 0 ? atoi(s.fa_gq) : cap);
  }
  // attn_decode_rows
  g.dec_grf128 = s.dec_grf && std::string(s.dec_grf) == "128";
  g.dec_sg = s.dec_sg ? std::clamp(atoi(s.dec_sg), 1, 512) : 512;
  g.dec_smax = s.dec_smax ? (std::max(1, atoi(s.dec_smax)) + 15) / 16 * 16 : 256;
  g.kw8 = s.dec_kw8 && atoi(s.dec_kw8) != 0;
  g.ds = s.ds ? atoi(s.ds) : -1;
  g.ds_len = s.ds_s ? (std::max(256, atoi(s.ds_s)) + 15) / 16 * 16 : 256;
  {
    const int from = s.ds_from ? atoi(s.ds_from) : 16384;
    const bool alch = g.ds < 0 && hpg < 8 && from >= 0 && h.sg8 && !igpu;
    g.alch_from = alch ? from : -1;
  }
  return g;
}

// ---- After: the plan, read the way the engine reads it now
static Got after(const Hw& h, bool xmx, bool xmx_ok, int hpg, const Sw& s, std::string* notes = nullptr) {
  gemm::AttnIn in;
  in.kind = gemm::kind_of(h.id, h.igpu, h.xehpc, h.sg8), in.dpas = xmx, in.integrated = h.igpu;
  in.hpg = hpg, in.hd = 256, in.fx_hd = 256;
  in.os_linux = false;  // (the expressions it replaced: Windows' values; Linux's own below)
  const gemm::AttnPlan p = gemm::plan_attention(in, env_of(s), notes);
  Got g{};
  g.hs = p.hs, g.tpw = p.tpw;
  g.pns = p.ps_pns, g.phg = p.ps_phg, g.ptt = p.ps_ptt, g.ptpw = p.ps_tpw, g.pfrom = p.ps_from;
  {
    const bool on = p.fx < 0 ? p.fx_kind && (!h.igpu || xmx_ok) : p.fx == 1;
    g.fx = !h.sg8 && on && xmx;
  }
  {
    const bool on = p.q8x < 0 ? p.q8x_kind && (!h.igpu || xmx_ok) : p.q8x == 1;
    g.q8x = on && (xmx && !h.sg8) && p.hs <= 4;
  }
  g.nt = p.fx_nt, g.nh = p.fx_nh, g.pfd = p.fx_pfd, g.pf = p.fx_pf, g.grf128 = p.fx_grf128, g.qre = p.fx_qre;
  g.fa_gq = p.fa_gq;
  g.dec_sg = p.dec_sg, g.dec_smax = p.dec_smax, g.dec_grf128 = p.dec_grf128, g.kw8 = p.dec_kw8;
  g.ds = p.ds, g.ds_len = p.ds_len;
  g.alch_from = p.ds < 0 && hpg < p.ds_hpg && p.ds_from >= 0 ? p.ds_from : -1;
  return g;
}

static void check(bool ok, const std::string& what) {
  ++cases;
  if (!ok) {
    ++fails;
    if (fails <= 40) printf("FAIL %s\n", what.c_str());
  }
}

int main() {
  const Hw hws[] = {
      {"Iris Xe (Tiger Lake)", 0x9A49, true, true, false},  {"DG1 (discrete Xe-LP)", 0x4905, false, true, false},
      {"Meteor Lake 125H", 0x7D55, true, true, false},      {"Arrow Lake-H 140T", 0x7D51, true, true, false},
      {"Lunar Lake 140V", 0x64A0, true, false, false},      {"Panther Lake B390", 0xB080, true, false, false},
      {"A770", 0x56A0, false, true, false},                 {"B580", 0xE20B, false, false, false},
      {"Pro B60", 0xE211, false, false, false},             {"Pro B70", 0xE223, false, false, false},
      {"Data Center GPU Max", 0x0BD5, false, false, true},  {"unknown discrete, 16 lanes", 0x1234, false, false, false},
      {"unknown discrete, 8 lanes", 0x1234, false, true, false},
  };
  std::vector<Sw> sws;
  auto add = [&](Sw s) { sws.push_back(s); };
  add(Sw{});
  { Sw s; s.what = "ARC_QWEN_PS=2,3,2,16"; s.qwen_ps = "2,3,2,16"; add(s); }
  { Sw s; s.what = "ARC_QWEN_PS=2,2,2,8,4096"; s.qwen_ps = "2,2,2,8,4096"; add(s); }
  { Sw s; s.what = "ARC_QWEN_PS=2,3,2 (3 fields)"; s.qwen_ps = "2,3,2"; add(s); }
  { Sw s; s.what = "ARC_QWEN_PS=2,0,2,16 (phg 0)"; s.qwen_ps = "2,0,2,16"; add(s); }
  { Sw s; s.what = "ARC_QWEN_PS=2,5,2,16 (phg not dividing)"; s.qwen_ps = "2,5,2,16"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_WG=4,2"; s.fx_wg = "4,2"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_WG=32,1"; s.fx_wg = "32,1"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_WG=8"; s.fx_wg = "8"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_WG=40,8"; s.fx_wg = "40,8"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_WG=5,3"; s.fx_wg = "5,3"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FA_GQ=2"; s.fa_gq = "2"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FA_GQ=3"; s.fa_gq = "3"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FA_GQ=0"; s.fa_gq = "0"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX=0"; s.fx = "0"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX=1"; s.fx = "1"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX=2"; s.fx = "2"; add(s); }
  { Sw s; s.what = "ARC_ATTN_XMX=0"; s.xmx = "0"; add(s); }
  { Sw s; s.what = "ARC_ATTN_XMX=1"; s.xmx = "1"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_PF=0"; s.fx_pf = "0"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_PFD=3"; s.fx_pfd = "3"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_PFD=9"; s.fx_pfd = "9"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_GRF=128"; s.fx_grf = "128"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_GRF=256"; s.fx_grf = "256"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_QRE=1"; s.fx_qre = "1"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX_QRE=0"; s.fx_qre = "0"; add(s); }
  { Sw s; s.what = "ARC_ATTN_DEC_GRF=128"; s.dec_grf = "128"; add(s); }
  { Sw s; s.what = "ARC_ATTN_DEC_SG=256"; s.dec_sg = "256"; add(s); }
  { Sw s; s.what = "ARC_ATTN_DEC_SG=4096"; s.dec_sg = "4096"; add(s); }
  { Sw s; s.what = "ARC_ATTN_DEC_SMAX=100"; s.dec_smax = "100"; add(s); }
  { Sw s; s.what = "ARC_ATTN_DEC_KW8=1"; s.dec_kw8 = "1"; add(s); }
  { Sw s; s.what = "ARC_QWEN_DSPLIT=0"; s.ds = "0"; add(s); }
  { Sw s; s.what = "ARC_QWEN_DSPLIT=1"; s.ds = "1"; add(s); }
  { Sw s; s.what = "ARC_QWEN_DSPLIT_FROM=8192"; s.ds_from = "8192"; add(s); }
  { Sw s; s.what = "ARC_QWEN_DSPLIT_FROM=-1"; s.ds_from = "-1"; add(s); }
  { Sw s; s.what = "ARC_QWEN_DS_S=500"; s.ds_s = "500"; add(s); }
  { Sw s; s.what = "ARC_QWEN_DS_S=64"; s.ds_s = "64"; add(s); }
  { Sw s; s.what = "ARC_ATTN_FX=1 ARC_ATTN_FX_WG=8,4 ARC_ATTN_FX_GRF=128 ARC_ATTN_FA_GQ=2"; s.fx = "1", s.fx_wg = "8,4", s.fx_grf = "128", s.fa_gq = "2"; add(s); }
  { Sw s; s.what = "ARC_ATTN_XMX=1 ARC_ATTN_FX=0 ARC_QWEN_PS=2,2,2,8 ARC_QWEN_DSPLIT=1"; s.xmx = "1", s.fx = "0", s.qwen_ps = "2,2,2,8", s.ds = "1"; add(s); }

  // 1. every kind, DPAS or not, the iGPU's XMX checks passed or not, GQA ratios 1-16, each switch: the same values
  for (const Hw& h : hws) {
    int bad = 0, n = 0;
    for (int xmx = 0; xmx < 2; ++xmx)
      for (int ok = 0; ok < 2; ++ok)
        for (int hpg : {1, 2, 3, 4, 6, 8, 12, 16})
          for (const Sw& s : sws) {
            const Got a = before(h, xmx, ok, hpg, s), b = after(h, xmx, ok, hpg, s);
            ++n;
            check(a == b, std::string(h.what) + " xmx " + std::to_string(xmx) + " checks " + std::to_string(ok) + " hpg " +
                              std::to_string(hpg) + " " + s.what + ":\n  before " + show(a) + "\n  after  " + show(b));
            bad += !(a == b);
          }
    printf("%-28s %4d cases, %d different\n", h.what, n, bad);
  }

  // 2. ARC_ATTN_PLAN's keys against the switches they alias (each GPU, each ratio): the same values
  struct Pair { const char* plan; Sw old; };
  std::vector<Pair> pairs;
  { Sw s; s.qwen_ps = "2,3,2,16"; pairs.push_back({"ps,pns=2,phg=3,ptt=2,ptpw=16", s}); }
  { Sw s; s.qwen_ps = "2,2,2,8,4096"; pairs.push_back({"pns=2,phg=2,ptt=2,ptpw=8,from=4096", s}); }
  { Sw s; s.fx_wg = "4,2"; pairs.push_back({"nt=4,nh=2", s}); }
  { Sw s; s.fx_wg = "40,8"; pairs.push_back({"nt=40,nh=8", s}); }
  { Sw s; s.fa_gq = "2"; pairs.push_back({"gq=2", s}); }
  { Sw s; s.fx = "0"; s.xmx = "0"; pairs.push_back({"q8", s}); }
  { Sw s; s.fx = "0"; s.xmx = "1"; pairs.push_back({"q8x", s}); }
  { Sw s; s.fx = "1"; pairs.push_back({"fx", s}); }
  { Sw s; s.fx_pf = "0"; s.fx_pfd = "3"; s.fx_grf = "128"; s.fx_qre = "1"; pairs.push_back({"pf=0,pfd=3,grf=128,qre=1", s}); }
  { Sw s; s.dec_sg = "256"; s.dec_smax = "100"; s.dec_grf = "128"; s.dec_kw8 = "1"; pairs.push_back({"dsg=256,dsmax=100,dgrf=128,kw8=1", s}); }
  { Sw s; s.ds = "1"; s.ds_s = "500"; pairs.push_back({" ds=1 , dslen=500 ", s}); }
  { Sw s; pairs.push_back({"auto", s}); }
  { Sw s; pairs.push_back({"", s}); }
  for (const Pair& pr : pairs)
    for (const Hw& h : hws)
      for (int xmx = 0; xmx < 2; ++xmx)
        for (int hpg : {2, 4, 6, 8}) {
          Sw np;
          np.plan = pr.plan;
          const Got a = after(h, xmx, true, hpg, pr.old), b = after(h, xmx, true, hpg, np);
          check(a == b, std::string("ARC_ATTN_PLAN=") + pr.plan + " on " + h.what + " hpg " + std::to_string(hpg) +
                            ":\n  alias " + show(a) + "\n  plan  " + show(b));
        }
  // (a key wins over its alias)
  {
    Sw s;
    s.fa_gq = "2", s.plan = "gq=4";
    const Got g = after(hws[9], true, true, 8, s);
    check(g.fa_gq == 4, "gq=4 over ARC_ATTN_FA_GQ=2");
    Sw t;
    t.fx = "1", t.plan = "q8";
    check(!after(hws[9], true, true, 8, t).fx, "route q8 over ARC_ATTN_FX=1");
    Sw u;
    u.plan = "dsfrom=8192";
    check(after(hws[9], true, true, 4, u).alch_from == 8192, "dsfrom=8192 on a B70 (any GPU)");
    check(after(hws[9], true, true, 4, Sw{}).alch_from == -1, "no attn_dsplit start on a B70 by default");
    check(after(hws[6], true, true, 4, Sw{}).alch_from == 16384, "the A770's attn_dsplit from 16,384");
  }
  // 3. values the kernels cannot take: left out with a note, the defaults kept
  struct Bad { const char* plan; const char* says; };
  const Bad bads[] = {{"hs=5", "hs=5 left out"}, {"hs=3", "hs=3 left out"}, {"tpw=3", "tpw=3 left out"},
                      {"tpw=64", "tpw=64 left out"}, {"ps", "route ps left out"}, {"pns=2,phg=0,ptt=2,ptpw=8", "attn_ps left out"},
                      {"gq=0", "gq=0 left out"}, {"fa", "route fa left out"}, {"xx", "route 'xx' not known"},
                      {"foo=1", "key 'foo' not known"}, {"hs=two", "not a number"}};
  for (const Bad& b : bads) {
    Sw s;
    s.plan = b.plan;
    std::string notes;
    const Got g = after(hws[9], true, true, 8, s, &notes), d = after(hws[9], true, true, 8, Sw{});
    check(g == d && notes.find(b.says) != std::string::npos,
          std::string("ARC_ATTN_PLAN=") + b.plan + ": defaults kept and '" + b.says + "' said (notes: " + notes + ")");
  }
  // (values it can take: hs 2 and tpw 8 for 8 q heads a kv head: 4 sub-groups a token, 16 x 4 x 8 = 512 work-items)
  {
    Sw s;
    s.plan = "hs=2,tpw=8";
    std::string notes;
    const Got g = after(hws[9], true, true, 8, s, &notes);
    check(g.hs == 2 && g.tpw == 8 && notes.empty(), "hs=2,tpw=8 on 8 q heads a kv head (notes: " + notes + ")");
    // (past the 256-register file's 512 work-items: left out, the defaults kept; the 27B's attn_q8 with tpw=32 was
    //  refused by the driver at its launch on Xe-LPG, 2026-12-05)
    s.plan = "tpw=32";
    notes.clear();
    const Got h = after(hws[9], true, true, 8, s, &notes), hd = after(hws[9], true, true, 8, Sw{});
    check(h == hd && notes.find("tpw=32 left out") != std::string::npos,
          "tpw=32 with hs 4 (16 x 2 x 32 = 1,024 work-items) left out (notes: " + notes + ")");
    for (const Hw& hw : hws) {
      notes.clear();
      const Got a = after(hw, false, true, 6, s, &notes), d = after(hw, false, true, 6, Sw{});
      check(a == d && a.hs == 3 && a.tpw == 16 && notes.find("tpw=32 left out") != std::string::npos,
            std::string("the 27B (6 q heads a kv head, nsp 2) with tpw=32 on ") + hw.what + ": left out (notes: " + notes + ")");
    }
    s.plan = "ps,pns=4,phg=2,ptt=1,ptpw=16";
    notes.clear();
    const Got q = after(hws[9], true, true, 8, s, &notes);
    check(q == hd && notes.find("attn_ps left out: its work-group 4096") != std::string::npos,
          "ps,pns=4,phg=2,ptt=1,ptpw=16 on 8 q heads a kv head (4,096 work-items) left out (notes: " + notes + ")");
    s.plan = "ps,pns=2,phg=3,ptt=2,ptpw=16";
    notes.clear();
    const Got r = after(hws[9], true, true, 6, s, &notes);
    check(r.pns == 2 && notes.empty(), "ps,pns=2,phg=3,ptt=2,ptpw=16 on the 27B (512 work-items) taken (notes: " + notes + ")");
  }
  // k4 (2026-12-06): on by default for Xe-LPG (Meteor Lake) and Xe-HPG (Alchemist Pass 1), k4=0 / k4=1 over the default anywhere;
  // never below 4 q heads a sub-group (the 27B's 6 q heads: hs 3; k4=1 there is left out with a note)
  for (const Hw& hw : hws) {
    for (int hpg : {8, 4, 6}) {
      gemm::AttnIn in;
      in.kind = gemm::kind_of(hw.id, hw.igpu, hw.xehpc, hw.sg8), in.hpg = hpg, in.hd = 256, in.fx_hd = 256, in.integrated = hw.igpu;
      for (int v = -1; v <= 1; ++v) {
        Sw s;
        if (v >= 0) s.plan = v ? "k4=1" : "k4=0";
        std::string notes;
        const gemm::AttnPlan p = gemm::plan_attention(in, env_of(s), &notes);
        const bool fits = p.hs >= 4, k4 = fits && (v < 0 ? (in.kind == gemm::Kind::XeLPG || in.kind == gemm::Kind::XeHPG) : v == 1);
        const bool noted = notes.find("k4=1 left out") != std::string::npos;
        check(p.k4 == k4 && (v == 1 && !fits ? noted : notes.empty()) &&
                  gemm::attn_plan_text(p, gemm::AttnRoute::Q8).find(k4 ? "k4 1" : "k4 0") != std::string::npos,
              std::string("k4 on ") + hw.what + ", " + std::to_string(hpg) + " q heads a kv head (hs " + std::to_string(p.hs) + ")" +
                  (v < 0 ? " by default" : v ? " with k4=1" : " with k4=0") + ": " + (k4 ? "on" : "off") + " (notes: " + notes + ")");
      }
    }
  }
  // attn_fa's gq on Linux (2026-12-07): 8 on the B-series with DPAS, every other kind and Windows as before; a gq set by
  // hand wins on either OS
  for (const Hw& hw : hws) {
    for (int hpg : {8, 4, 6}) {
      for (int xmx = 0; xmx < 2; ++xmx) {
        gemm::AttnIn in;
        in.kind = gemm::kind_of(hw.id, hw.igpu, hw.xehpc, hw.sg8), in.dpas = xmx, in.integrated = hw.igpu;
        in.hpg = hpg, in.hd = 256, in.fx_hd = 256;
        in.os_linux = false;
        const int win = gemm::plan_attention(in, env_of(Sw{})).fa_gq;
        in.os_linux = true;
        const int lin = gemm::plan_attention(in, env_of(Sw{})).fa_gq;
        Sw s;
        s.plan = "gq=2";
        const int hand = gemm::plan_attention(in, env_of(s)).fa_gq;
        const bool b = in.kind == gemm::Kind::Xe2HPG && xmx;
        const int want = b ? (hpg % 8 == 0 ? 8 : hpg % 6 == 0 ? 6 : 4) : win;
        check(lin == want && hand == (hpg % 2 == 0 ? 2 : 1),
              std::string("attn_fa's gq on Linux, ") + hw.what + ", " + std::to_string(hpg) + " q heads a kv head, dpas " +
                  std::to_string(xmx) + ": " + std::to_string(lin) + " (Windows " + std::to_string(win) + ", want " +
                  std::to_string(want) + "), gq=2 by hand " + std::to_string(hand));
      }
    }
  }
  // attn_fa's value rows as block reads (2026-12-08): on by default where the kind's entry says (Meteor Lake, the 140T,
  // the B390, the B-series since 2026-12-08 / 09); vb=0 / 1 by hand on any GPU. Each kind against its entry, not a list
  for (const Hw& hw : hws) {
    gemm::AttnIn in;
    in.kind = gemm::kind_of(hw.id, hw.igpu, hw.xehpc, hw.sg8), in.dpas = false, in.integrated = hw.igpu;
    in.hpg = 4, in.hd = 256, in.fx_hd = 256;
    const bool def = gemm::plan_attention(in, env_of(Sw{})).fa_vb;
    Sw on, off;
    on.plan = "vb=1", off.plan = "vb=0";
    std::string notes;
    const bool hon = gemm::plan_attention(in, env_of(on), &notes).fa_vb, hoff = gemm::plan_attention(in, env_of(off), &notes).fa_vb;
    check(def == gemm::kind_entry(in.kind).attn.fa_vb && hon && !hoff && notes.empty(),
          std::string("attn_fa's vb, ") + hw.what + ": default " + std::to_string(def) + ", vb=1 " + std::to_string(hon) +
              ", vb=0 " + std::to_string(hoff) + " (notes: " + notes + ")");
  }
  // QSA's decode split (2026-12-09): over the seen tiles by default on every kind; qsl=0 the earlier split, 2 the check
  for (const Hw& hw : hws) {
    gemm::AttnIn in;
    in.kind = gemm::kind_of(hw.id, hw.igpu, hw.xehpc, hw.sg8), in.integrated = hw.igpu, in.hpg = 8;
    const int def = gemm::plan_attention(in, env_of(Sw{})).qsl;
    int got[3];
    const char* plans[3] = {"qsl=0", "qsl=1", "qsl=2"};
    for (int v = 0; v < 3; ++v) {
      Sw s;
      s.plan = plans[v];
      got[v] = gemm::plan_attention(in, env_of(s)).qsl;
    }
    check(def == 1 && got[0] == 0 && got[1] == 1 && got[2] == 2,
          std::string("QSA's decode split, ") + hw.what + ": default " + std::to_string(def));
    // (attn_fxq for the sparse masks' prompt chunks, 2026-12-16: off by default but for Qwen4 on the B-series, qfx=1
    //  on, 0 off; any other value left out)
    Sw f, g, h;
    f.plan = "qfx=1", g.plan = "qfx=2", h.plan = "qfx=0";
    gemm::AttnIn q4 = in;
    q4.qwen4 = true;
    const bool bser = in.kind == gemm::Kind::Xe2HPG;
    check(gemm::plan_attention(q4, env_of(Sw{})).qfx == bser && !gemm::plan_attention(q4, env_of(h)).qfx,
          std::string("attn_fxq by default for Qwen4, ") + hw.what + ": " + (bser ? "on" : "off"));
    std::string fnote, gnote;
    check(!gemm::plan_attention(in, env_of(Sw{})).qfx && gemm::plan_attention(in, env_of(f), &fnote).qfx &&
              !gemm::plan_attention(in, env_of(g), &gnote).qfx && fnote.empty() && !gnote.empty(),
          std::string("attn_fxq's key, ") + hw.what);
    // (a tensor shard's own target, 2026-12-10: off by default, qsh=N taken within 0..512)
    Sw a, b, c;
    a.plan = "qsh=128", b.plan = "qsh=9999", c.plan = "qsh=-3";
    const int q0 = gemm::plan_attention(in, env_of(Sw{})).qsh, qa = gemm::plan_attention(in, env_of(a)).qsh,
              qb = gemm::plan_attention(in, env_of(b)).qsh, qc = gemm::plan_attention(in, env_of(c)).qsh;
    check(q0 == 0 && qa == 128 && qb == 512 && qc == 0, std::string("QSA's shard target qsh, ") + hw.what + ": " +
                                                         std::to_string(q0) + " / " + std::to_string(qa) + " / " +
                                                         std::to_string(qb) + " / " + std::to_string(qc));
    // (attn_fa's sub-groups a work-group, 2026-12-11: the kind's default (1 on Xe-LPG and Alchemist since
    //  2026-12-11, 16 on every other kind), fz=1 / 2 / 4 / 8 / 16 taken, any other value left out with a note. A prompt
    //  chunk's, fa_fz_pp: 16 on every kind, or the hand-set value)
    const int fz0 = gemm::plan_attention(in, env_of(Sw{})).fa_fz;
    const bool fz1 = in.kind == gemm::Kind::XeLPG || in.kind == gemm::Kind::XeHPG;
    bool fz_ok = fz0 == gemm::kind_entry(in.kind).attn.fa_fz && fz0 == (fz1 ? 1 : 16) &&
                 gemm::plan_attention(in, env_of(Sw{})).fa_fz_pp == 16;
    // (a prompt chunk by the keys at its end: past 4,096 Xe-LPG's as one token's, 16 on every other kind)
    const auto pz = gemm::plan_attention(in, env_of(Sw{}));
    fz_ok = fz_ok && pz.fa_fz_of(1, 100) == fz0 && pz.fa_fz_of(8, 9000) == fz0 && pz.fa_fz_of(4096, 4096) == 16 &&
            pz.fa_fz_of(9, 4097) == (in.kind == gemm::Kind::XeLPG ? 1 : 16);
    for (int v : {1, 2, 4, 8, 16}) {
      Sw s;
      const std::string pl = "fz=" + std::to_string(v);
      s.plan = pl.c_str();
      std::string notes;
      const auto p = gemm::plan_attention(in, env_of(s), &notes);
      fz_ok = fz_ok && p.fa_fz == v && p.fa_fz_pp == v && p.fa_fz_of(4096, 4096) == v && notes.empty();
    }
    for (int v : {0, 3, 32}) {
      Sw s;
      const std::string pl = "fz=" + std::to_string(v);
      s.plan = pl.c_str();
      std::string notes;
      fz_ok = fz_ok && gemm::plan_attention(in, env_of(s), &notes).fa_fz == fz0 &&
              notes.find("fz=" + std::to_string(v) + " left out") != std::string::npos;
    }
    check(fz_ok, std::string("attn_fa's fz, ") + hw.what + ": default " + std::to_string(fz0));
    // (attn_fa's split combined by its last split, 1b: on for Xe-HPG since Pass 1, off elsewhere; fcomb=0 / 1 taken, 2 left out)
    const bool fc0 = gemm::plan_attention(in, env_of(Sw{})).fa_fcomb;
    bool fc_ok = fc0 == gemm::kind_entry(in.kind).attn.fa_fcomb && fc0 == (in.kind == gemm::Kind::XeHPG);
    for (int v : {0, 1, 2}) {
      Sw s;
      const std::string pl = "fcomb=" + std::to_string(v);
      s.plan = pl.c_str();
      std::string notes;
      const bool got = gemm::plan_attention(in, env_of(s), &notes).fa_fcomb;
      fc_ok = fc_ok && (v < 2 ? got == (v == 1) && notes.empty()
                              : got == fc0 && notes.find("fcomb=2 left out") != std::string::npos);
    }
    check(fc_ok, std::string("attn_fa's fcomb, ") + hw.what);
    // (attn_gate_quant's work in attn_fa, 1c: on for Xe-HPG since Pass 1, off elsewhere; fgate=0 / 1 taken, 2 left out)
    const bool fg0 = gemm::plan_attention(in, env_of(Sw{})).fa_fgate;
    bool fg_ok = fg0 == gemm::kind_entry(in.kind).attn.fa_fgate && fg0 == (in.kind == gemm::Kind::XeHPG);
    for (int v : {0, 1, 2}) {
      Sw s;
      const std::string pl = "fgate=" + std::to_string(v);
      s.plan = pl.c_str();
      std::string notes;
      const bool got = gemm::plan_attention(in, env_of(s), &notes).fa_fgate;
      fg_ok = fg_ok && (v < 2 ? got == (v == 1) && notes.empty()
                              : got == fg0 && notes.find("fgate=2 left out") != std::string::npos);
    }
    check(fg_ok, std::string("attn_fa's fgate, ") + hw.what);
  }
  // attn_fa's loops one row at a time (2026-12-08): on wherever its q heads a sub-group pass 6 (Alchemist: 2; the B-series' Linux gq 8
  // spilled), off below; u1=0 / 1 by hand on any GPU
  for (const Hw& hw : hws)
    for (int lin = 0; lin < 2; ++lin)
      for (int hpg : {8, 6, 4, 2}) {
        gemm::AttnIn in;
        in.kind = gemm::kind_of(hw.id, hw.igpu, hw.xehpc, hw.sg8), in.dpas = true, in.integrated = hw.igpu;
        in.hpg = hpg, in.hd = 256, in.fx_hd = 256, in.os_linux = lin != 0;
        const gemm::AttnPlan d = gemm::plan_attention(in, env_of(Sw{}));
        Sw on, off, g8;
        on.plan = "u1=1", off.plan = "u1=0", g8.plan = "gq=8";
        const bool hon = gemm::plan_attention(in, env_of(on)).fa_u1, hoff = gemm::plan_attention(in, env_of(off)).fa_u1;
        const gemm::AttnPlan h8 = gemm::plan_attention(in, env_of(g8));
        const int from = in.kind == gemm::Kind::XeHPG ? 2 : 6;  // (Alchemist from 3 q heads, 2026-12-10, #125)
        check(d.fa_u1 == (d.fa_gq > from) && hon && !hoff && h8.fa_u1 == (h8.fa_gq > from) && (hpg != 8 || h8.fa_u1),
              std::string("attn_fa's u1, ") + hw.what + (lin ? " Linux" : " Windows") + ", " + std::to_string(hpg) +
                  " q heads a kv head: gq " + std::to_string(d.fa_gq) + " u1 " + std::to_string(d.fa_u1));
      }
  // attn_fa's q heads a sub-group at most 4 on Alchemist, whatever is asked (2026-12-10: above 4 it spills even with
  // u1); other kinds take gq=8
  for (const Hw& hw : hws) {
    gemm::AttnIn in;
    in.kind = gemm::kind_of(hw.id, hw.igpu, hw.xehpc, hw.sg8), in.dpas = true, in.integrated = hw.igpu;
    in.hpg = 8, in.hd = 256, in.fx_hd = 256, in.os_linux = true;
    Sw g8;
    g8.plan = "gq=8";
    const int got = gemm::plan_attention(in, env_of(g8)).fa_gq;
    check(got == (in.kind == gemm::Kind::XeHPG ? 4 : 8), std::string("attn_fa's gq=8 by hand, ") + hw.what + ": gq " +
                                                            std::to_string(got));
  }
  // Inkling's prompt attention (2026-12-14): 3 q heads a sub-group by default on Xe-LPG, Alchemist and the B-series
  // (2026-12-15), 1 on the others; gq=3 by hand with 256 registers where a register has 32 bytes, 128 on the 64-byte
  // ones; a gq that doesn't divide is said
  for (const Hw& hw : hws) {
    gemm::AttnIn in;
    in.kind = gemm::kind_of(hw.id, hw.igpu, hw.xehpc, hw.sg8), in.dpas = true, in.integrated = hw.igpu;
    in.hpg = 3, in.hd = 128, in.inkling = true;
    const bool reg64 = in.kind == gemm::Kind::Xe2LPG || in.kind == gemm::Kind::Xe3LPG ||
                       in.kind == gemm::Kind::Xe2HPG || in.kind == gemm::Kind::XeHPC;
    const gemm::AttnPlan d = gemm::plan_attention(in, env_of(Sw{}));
    Sw g3, g3l, g2;
    g3.plan = "gq=3", g3l.plan = "gq=3,grf=128", g2.plan = "gq=2";
    const gemm::AttnPlan a = gemm::plan_attention(in, env_of(g3));
    const gemm::AttnPlan b = gemm::plan_attention(in, env_of(g3l));
    std::string notes;
    const gemm::AttnPlan c = gemm::plan_attention(in, env_of(g2), &notes);
    const bool three = in.kind == gemm::Kind::XeLPG || in.kind == gemm::Kind::XeHPG || in.kind == gemm::Kind::Xe2HPG;
    check(d.ink_gq == (three ? 3 : 1) && d.ink_grf256 == (three && !reg64) && a.ink_gq == 3 &&
              a.ink_grf256 == !reg64 && b.ink_gq == 3 && !b.ink_grf256 && c.ink_gq == 1 &&
              notes.find("gq=2 taken as 1") != std::string::npos,
          std::string("Inkling's prompt attention, ") + hw.what);
    // (2026-12-15: rows=2 shares them over two rows too, 256 registers on every kind; past 4 it is lowered and said)
    Sw r2, r9;
    r2.plan = "gq=3,rows=2", r9.plan = "rows=9";
    const gemm::AttnPlan e = gemm::plan_attention(in, env_of(r2));
    notes.clear();
    const gemm::AttnPlan g = gemm::plan_attention(in, env_of(r9), &notes);
    check(d.ink_rows == 1 && e.ink_gq == 3 && e.ink_rows == 2 && e.ink_grf256 && e.ink_kb == (reg64 ? 2 : 1) &&
              a.ink_kb == 2 && g.ink_rows == 4 &&
              notes.find("rows=9 taken as 4") != std::string::npos,
          std::string("Inkling's prompt attention, rows a sub-group, ") + hw.what);
    // (tile, 2026-12-15: 1 by default on Xe-LPG and Alchemist, 2 on the B-series where no 16-lane XMX is said, 0 on the
    //  others; tile=0 and rows by hand turn it off; one row a sub-group, 256 registers on the 32-byte ones at any gq)
    Sw t0, t1, t9;
    t0.plan = "tile=0", t1.plan = "gq=1,tile=1", t9.plan = "tile=9,rows=2";
    const int tile = in.kind == gemm::Kind::Xe2HPG ? 2 : three ? 1 : 0;
    const gemm::AttnPlan tz = gemm::plan_attention(in, env_of(t0));
    const gemm::AttnPlan ta = gemm::plan_attention(in, env_of(t1));
    notes.clear();
    const gemm::AttnPlan tb = gemm::plan_attention(in, env_of(t9), &notes);
    check(d.ink_tile == tile && tz.ink_tile == 0 && tz.ink_gq == d.ink_gq && e.ink_tile == 0 &&
              ta.ink_tile == 1 && ta.ink_grf256 == !reg64 && tb.ink_tile == (reg64 ? 2 : 1) &&
              tb.ink_rows == 1 && (notes.find("tile=2 taken as 1") != std::string::npos) == !reg64 &&
              notes.find("tile=9 taken as 3") != std::string::npos &&
              notes.find("tile=3 taken as 2") != std::string::npos &&
              notes.find("rows left out") != std::string::npos,
          std::string("Inkling's prompt attention, 16 keys a tile, ") + hw.what);
    // (tile=3, 2026-12-17: ink_attn_x where the GPU has 16-lane XMX; B-series and Xe-HPG default 3; tile=2
    //  and ARC_ATTN_XMX=0 the form before; a default lowered to 2 says nothing)
    Sw t3, t2, x0;
    t3.plan = "tile=3", t2.plan = "tile=2", x0.xmx = "0";
    const bool bs = in.kind == gemm::Kind::Xe2HPG || in.kind == gemm::Kind::XeHPG;
    std::string quiet;
    gemm::plan_attention(in, env_of(Sw{}), &quiet);
    gemm::AttnIn x16 = in;
    x16.xmx16 = true;
    const gemm::AttnPlan tx = gemm::plan_attention(x16, env_of(t3)), tn = gemm::plan_attention(in, env_of(t3));
    check(tx.ink_tile == 3 && tx.ink_rows == 1 && tn.ink_tile == (reg64 ? 2 : 1) &&
              gemm::plan_attention(x16, env_of(Sw{})).ink_tile == (bs ? 3 : tile) &&
              gemm::plan_attention(x16, env_of(t2)).ink_tile == (reg64 ? 2 : 1) &&
              gemm::plan_attention(x16, env_of(x0)).ink_tile == tile &&
              (in.kind == gemm::Kind::XeHPG || quiet.find("tile=") == std::string::npos),
          std::string("Inkling's prompt attention on XMX, ") + hw.what);
  }
  printf("%d cases, %d failed\n", cases, fails);
  if (fails == 0) printf("ALL OK\n");
  return fails ? 1 : 0;
}
