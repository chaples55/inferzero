// Synthetic tiny Spark-X2.5 / 2.6 (`spark2_5`) GGUF with 3:1 hybrid SWA + full attention, head_dim = 256,
// dual NEOX RoPE (256-dim SWA / 64-dim Full), head-wise sigmoid attn_gate, exact erf GeGLU FFN, and spark2_5
// byte-level BPE vocabulary for fast CPU/GPU verification against tools/ref_forward.
//
// Shape: 4 layers (layers 0,1,2 SWA window 8, layer 3 full), E = 256, FF = 512, H = 8, HKV = 2 (GQA = 4, matching
// Spark-X2.6-4B's 16/4), HD = 256, rot_swa = 256, rot_full = 64, vocab = 512.
//
// usage: make_tiny_spark OUT.gguf [--seed N] [--split-qkv] [--dspark DRAFT.gguf]
#include "../src/log.h"
#include "../zero/gguf_pack.h"
#include "../src/quants.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Rng {
  uint64_t s[4];
  bool have = false;
  double spare = 0;
  explicit Rng(uint64_t seed) {
    for (auto& x : s) {
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      x = z ^ (z >> 31);
    }
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
  }
  double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  double normal() {
    if (have) { have = false; return spare; }
    double u1;
    do u1 = uniform(); while (u1 <= 0);
    const double u2 = uniform(), r = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
    spare = r * std::sin(a);
    have = true;
    return r * std::cos(a);
  }
};

struct Kv { std::string key; uint32_t t, et; GgufValue v; };
struct Tensor {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type;
  std::vector<uint8_t> data;
};

struct Model {
  std::vector<Kv> kv;
  std::vector<Tensor> ts;
  void u32(const std::string& k, int64_t v) { kv.push_back({k, 4, 0, v}); }
  void f32(const std::string& k, double v) { kv.push_back({k, 6, 0, v}); }
  void b(const std::string& k, bool v) { kv.push_back({k, 7, 0, v}); }
  void str(const std::string& k, const std::string& v) { kv.push_back({k, 8, 0, v}); }
  void arr(const std::string& k, uint32_t et, const GgufValue& v) { kv.push_back({k, 9, et, v}); }
  void add_tensor(const std::string& name, uint32_t type, std::vector<uint64_t> dims, std::vector<uint8_t> data) {
    ts.push_back({name, std::move(dims), type, std::move(data)});
  }
  void write(const std::string& path) {
    zpack::Writer w(path);
    w.put("GGUF", 4);
    w.put<uint32_t>(3);
    w.put<uint64_t>(ts.size());
    w.put<uint64_t>(kv.size());
    for (auto& k : kv) zpack::put_kv(w, k.key, k.t, k.et, k.v);
    uint64_t off = 0;
    for (auto& t : ts) {
      w.str(t.name);
      w.put<uint32_t>((uint32_t)t.dims.size());
      for (uint64_t d : t.dims) w.put<uint64_t>(d);
      w.put<uint32_t>(t.type);
      w.put<uint64_t>(off);
      off = (off + t.data.size() + 31) / 32 * 32;
    }
    w.pad(32);
    for (auto& t : ts) {
      w.put(t.data.data(), t.data.size());
      w.pad(32);
    }
    w.close();
  }
};

std::vector<uint8_t> rand_q8(Rng& rng, int rows, int cols, double scale) {
  std::vector<float> f((size_t)rows * cols);
  for (float& v : f) v = (float)(rng.normal() * scale);
  return quantize_rows_q8_0(f.data(), rows, cols);
}

std::vector<uint8_t> rand_f32(Rng& rng, int n, double mean, double scale) {
  std::vector<float> f(n);
  for (float& v : f) v = (float)(mean + scale * rng.normal());
  std::vector<uint8_t> b(f.size() * 4);
  memcpy(b.data(), f.data(), b.size());
  return b;
}

std::string gpt2_byte_tok(int b) {
  auto utf8 = [](uint32_t cp) {
    std::string s;
    if (cp < 0x80) s.push_back((char)cp);
    else { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
    return s;
  };
  if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) return utf8((uint32_t)b);
  int n = 0;
  for (int x = 0; x < b; ++x)
    if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255))) ++n;
  return utf8((uint32_t)(256 + n));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    zlog::eprintf("usage: make_tiny_spark OUT.gguf [--seed N] [--split-qkv] [--dspark DRAFT.gguf]\n");
    return 1;
  }
  const std::string out_path = argv[1];
  std::string dspark_out;
  uint64_t seed = 42;
  bool split_qkv = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--split-qkv") split_qkv = true;
    else if (a == "--dspark" && i + 1 < argc) dspark_out = argv[++i];
    else { zlog::eprintf("unknown arg: %s\n", a.c_str()); return 1; }
  }

  constexpr int NL = 4, E = 256, FF = 512, H = 8, HKV = 2, HD = 256, SWA = 8, ROT_FULL = 64, V = 512;
  Rng rng(seed);
  Model m;

  m.str("general.architecture", "spark2_5");
  m.str("general.name", "tiny-spark2_5");
  m.u32("spark2_5.block_count", NL);
  m.u32("spark2_5.context_length", 1024);
  m.u32("spark2_5.embedding_length", E);
  m.u32("spark2_5.feed_forward_length", FF);
  m.u32("spark2_5.attention.head_count", H);
  m.u32("spark2_5.attention.head_count_kv", HKV);
  m.u32("spark2_5.attention.key_length", HD);
  m.u32("spark2_5.attention.value_length", HD);
  m.u32("spark2_5.attention.sliding_window", SWA);
  m.f32("spark2_5.attention.layer_norm_rms_epsilon", 1e-6);
  m.u32("spark2_5.rope.dimension_count", ROT_FULL);
  m.u32("spark2_5.rope.dimension_count_swa", HD);
  m.f32("spark2_5.rope.freq_base", 5000000.0);
  m.f32("spark2_5.rope.freq_base_swa", 10000.0);
  {
    std::vector<int64_t> pat = {1, 1, 1, 0};
    m.arr("spark2_5.attention.sliding_window_pattern", 4, pat);
  }

  // Minimal byte-level BPE vocabulary (pre = "spark2_5")
  m.str("tokenizer.ggml.model", "gpt2");
  m.str("tokenizer.ggml.pre", "spark2_5");
  m.u32("tokenizer.ggml.bos_token_id", 0);
  m.u32("tokenizer.ggml.eos_token_id", 1);
  m.b("tokenizer.ggml.add_bos_token", false);
  m.str("tokenizer.chat_template",
        "{{ bos_token }}"
        "{%- if tools %}<|System|>{% for t in tools %}{{ t | tojson(separators=(',', ':')) }}{% endfor %}{% endif %}"
        "{%- for m in messages %}"
        "{%- if m['role'] == 'user' %}<|User|>{{ m['content'] }}"
        "{%- elif m['role'] == 'assistant' %}<|Bot|>{{ m['content'] }}<｜end▁of▁sentence｜>{% endif %}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}<|Bot|>{% if enable_thinking %}<think>"
        "{% if reasoning_effort == 'low' %}[low]{% endif %}\n{% else %}<think>\n</think>\n{% endif %}{% endif %}");

  std::vector<std::string> toks, merges;
  std::vector<int64_t> ttypes;
  const char* specials[] = {
      "<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<|System|>", "<|User|>", "<|Bot|>", "<|Tool|>",
      "<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"};
  for (const char* s : specials) {
    toks.push_back(s);
    ttypes.push_back(3);
  }
  for (int b = 0; b < 256; ++b) {
    toks.push_back(gpt2_byte_tok(b));
    ttypes.push_back(1);
  }
  const std::vector<std::pair<std::string, std::string>> pairs = {
      {"h", "e"}, {"he", "l"}, {"hel", "l"}, {"hell", "o"}, {"w", "o"}, {"wo", "r"}, {"wor", "l"}, {"worl", "d"}};
  for (const auto& [a, b] : pairs) {
    toks.push_back(a + b);
    ttypes.push_back(1);
    merges.push_back(a + " " + b);
  }
  while ((int)toks.size() < V) {
    toks.push_back("<extra_" + std::to_string(toks.size()) + ">");
    ttypes.push_back(3);
  }
  m.arr("tokenizer.ggml.tokens", 8, toks);
  m.arr("tokenizer.ggml.token_type", 4, ttypes);
  m.arr("tokenizer.ggml.merges", 8, merges);

  const double sc = 0.04;
  m.add_tensor("token_embd.weight", GGML_Q8_0, {E, V}, rand_q8(rng, V, E, 0.1));
  m.add_tensor("output_norm.weight", GGML_F32, {E}, rand_f32(rng, E, 1.0, 0.1));
  for (int il = 0; il < NL; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    m.add_tensor(p + "attn_norm.weight", GGML_F32, {E}, rand_f32(rng, E, 1.0, 0.1));
    m.add_tensor(p + "ffn_norm.weight", GGML_F32, {E}, rand_f32(rng, E, 1.0, 0.1));
    if (split_qkv) {
      m.add_tensor(p + "attn_q.weight", GGML_Q8_0, {E, H * HD}, rand_q8(rng, H * HD, E, sc));
      m.add_tensor(p + "attn_k.weight", GGML_Q8_0, {E, HKV * HD}, rand_q8(rng, HKV * HD, E, sc));
      m.add_tensor(p + "attn_v.weight", GGML_Q8_0, {E, HKV * HD}, rand_q8(rng, HKV * HD, E, sc));
    } else {
      const int qkv_rows = (H + 2 * HKV) * HD;
      m.add_tensor(p + "attn_qkv.weight", GGML_Q8_0, {E, (uint64_t)qkv_rows}, rand_q8(rng, qkv_rows, E, sc));
    }
    m.add_tensor(p + "attn_gate.weight", GGML_F32, {E, H}, rand_f32(rng, H * E, 0.0, 0.05));
    m.add_tensor(p + "attn_output.weight", GGML_Q8_0, {H * HD, E}, rand_q8(rng, E, H * HD, sc));
    m.add_tensor(p + "ffn_gate.weight", GGML_Q8_0, {E, FF}, rand_q8(rng, FF, E, sc));
    m.add_tensor(p + "ffn_up.weight", GGML_Q8_0, {E, FF}, rand_q8(rng, FF, E, sc));
    m.add_tensor(p + "ffn_down.weight", GGML_Q8_0, {FF, E}, rand_q8(rng, E, FF, sc));
  }

  m.write(out_path);
  printf("wrote %s (spark2_5: %d layers [3 SWA-%d + 1 Full rot=%d], E=%d, FF=%d, H=%d/%d, HD=%d, V=%d%s)\n",
         out_path.c_str(), NL, SWA, ROT_FULL, E, FF, H, HKV, HD, V, split_qkv ? ", split QKV" : ", fused QKV");

  if (!dspark_out.empty()) {
    constexpr int DL = 2, DR = 32, DB = 7;
    const std::vector<int64_t> taps = {1, 3};  // 1-based -> target layers 0 and 2
    const int NT = (int)taps.size();
    Model d;
    d.str("general.architecture", "dflash");
    d.str("general.name", "tiny-spark2_5-dspark");
    d.u32("dflash.block_count", DL);
    d.u32("dflash.context_length", 1024);
    d.u32("dflash.embedding_length", E);
    d.u32("dflash.feed_forward_length", FF);
    d.u32("dflash.attention.head_count", H);
    d.u32("dflash.attention.head_count_kv", HKV);
    d.u32("dflash.attention.key_length", HD);
    d.u32("dflash.attention.value_length", HD);
    d.u32("dflash.attention.sliding_window", SWA);
    d.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    d.f32("dflash.rope.freq_base", 5000000.0);
    d.f32("dflash.rope.freq_base_swa", 10000.0);
    d.u32("dflash.block_size", DB);
    d.u32("tokenizer.ggml.mask_token_id", 2);
    d.arr("dflash.target_layers", 4, taps);
    d.add_tensor("fc_norm.weight", GGML_F32, {E, (uint64_t)NT}, rand_f32(rng, NT * E, 1.0, 0.1));
    d.add_tensor("fc.weight", GGML_Q8_0, {(uint64_t)(NT * E), E}, rand_q8(rng, E, NT * E, sc));
    d.add_tensor("enc.output_norm.weight", GGML_F32, {E}, rand_f32(rng, E, 1.0, 0.1));
    d.add_tensor("output_norm.weight", GGML_F32, {E}, rand_f32(rng, E, 1.0, 0.1));
    d.add_tensor("markov_w1.weight", GGML_Q8_0, {DR, V}, rand_q8(rng, V, DR, 0.05));
    d.add_tensor("markov_w2.weight", GGML_Q8_0, {DR, V}, rand_q8(rng, V, DR, 0.05));
    for (int il = 0; il < DL; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      d.add_tensor(p + "attn_norm.weight", GGML_F32, {E}, rand_f32(rng, E, 1.0, 0.1));
      d.add_tensor(p + "ffn_norm.weight", GGML_F32, {E}, rand_f32(rng, E, 1.0, 0.1));
      d.add_tensor(p + "attn_gate.weight", GGML_Q8_0, {E, H}, rand_q8(rng, H, E, 0.05));
      d.add_tensor(p + "attn_q.weight", GGML_Q8_0, {E, H * HD}, rand_q8(rng, H * HD, E, sc));
      d.add_tensor(p + "attn_k.weight", GGML_Q8_0, {E, HKV * HD}, rand_q8(rng, HKV * HD, E, sc));
      d.add_tensor(p + "attn_v.weight", GGML_Q8_0, {E, HKV * HD}, rand_q8(rng, HKV * HD, E, sc));
      d.add_tensor(p + "attn_output.weight", GGML_Q8_0, {H * HD, E}, rand_q8(rng, E, H * HD, sc));
      d.add_tensor(p + "ffn_gate.weight", GGML_Q8_0, {E, FF}, rand_q8(rng, FF, E, sc));
      d.add_tensor(p + "ffn_up.weight", GGML_Q8_0, {E, FF}, rand_q8(rng, FF, E, sc));
      d.add_tensor(p + "ffn_down.weight", GGML_Q8_0, {FF, E}, rand_q8(rng, E, FF, sc));
    }
    d.write(dspark_out);
    printf("wrote %s (dflash Spark DSpark: %d SWA-%d layers, B=%d, R=%d, taps=[1,3])\n",
           dspark_out.c_str(), DL, SWA, DB, DR);
  }
  return 0;
}
