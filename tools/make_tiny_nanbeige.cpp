// Synthetic tiny Nanbeige4.3 (`nanbeige`) GGUF with real looped-layer structure, score-based `llama` SPM
// vocabulary, and random Q8_0 / F32 weights for fast CPU/GPU verification against tools/ref_forward without
// needing the multi-GB model files.
//
// Shape: 2 physical layers x 2 loops = 4 logical layers, E = 256, FF = 512, H = 12, HKV = 2 (GQA = 6, matching
// Nanbeige4.3-3B's 48/8), HD = 128, rope_base = 120000000.0, eps = 1e-5, vocab = 512 (special tokens + <0x00>..
// <0xFF> byte tokens + ASCII chars and common subwords with SPM scores).
//
// usage: make_tiny_nanbeige OUT.gguf [--seed N] [--no-loop] [--skip-loop-norm]
#include "../src/log.h"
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
  std::vector<uint64_t> dims;  // ne0 first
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

std::vector<uint8_t> rand_norm(Rng& rng, int n) {
  std::vector<float> f(n);
  for (float& v : f) v = (float)(1.0 + 0.1 * rng.normal());
  std::vector<uint8_t> b(f.size() * 4);
  memcpy(b.data(), f.data(), b.size());
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    zlog::eprintf("usage: make_tiny_nanbeige OUT.gguf [--seed N] [--no-loop] [--skip-loop-norm]\n");
    return 1;
  }
  const std::string out_path = argv[1];
  uint64_t seed = 4303;
  int num_loops = 2;
  bool skip_loop_norm = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--no-loop") num_loops = 1;
    else if (a == "--skip-loop-norm") skip_loop_norm = true;
    else { zlog::eprintf("unknown arg: %s\n", a.c_str()); return 1; }
  }

  constexpr int E = 256, FF = 512, H = 12, HKV = 2, D = 128, NL = 2, V = 512;
  Rng rng(seed);

  std::vector<std::string> toks(V);
  std::vector<double> scores(V, -1000.0);
  std::vector<int64_t> ttypes(V, 1);

  toks[0] = "<unk>"; ttypes[0] = 3; scores[0] = -1000.0;
  toks[1] = "<s>";   ttypes[1] = 3; scores[1] = -1000.0;
  toks[2] = "</s>";  ttypes[2] = 3; scores[2] = -1000.0;
  for (int b = 0; b < 256; ++b) {
    char hex[8];
    snprintf(hex, sizeof hex, "<0x%02X>", b);
    toks[3 + b] = hex;
    ttypes[3 + b] = 6;
    scores[3 + b] = 0.0;
  }
  int next_id = 259;
  auto add_tok = [&](const std::string& s, double sc, int64_t ty = 1) {
    toks[next_id] = s;
    scores[next_id] = sc;
    ttypes[next_id] = ty;
    return next_id++;
  };
  add_tok("\xE2\x96\x81", -500.0);
  for (int c = 33; c <= 126; ++c) add_tok(std::string(1, (char)c), -400.0 - (double)(c - 33));
  add_tok("\n", -300.0);
  const char* subwords[] = {
      "he", "ll", "lo", "hel", "hell", "hello", "\xE2\x96\x81""hello",
      "wo", "rl", "ld", "wor", "worl", "world", "\xE2\x96\x81""world",
      "sy", "st", "em", "sys", "syst", "system",
      "us", "er", "user",
      "as", "si", "an", "nt", "ass", "assi", "assist", "assista", "assistan", "assistant",
      "Hi", "\xE2\x96\x81""Hi", "th", "the", "\xE2\x96\x81""the", "in", "ng", "ing", "and", "\xE2\x96\x81""and",
      "is", "\xE2\x96\x81""is", "to", "\xE2\x96\x81""to", "of", "\xE2\x96\x81""of",
      "re", "te", "test", "\xE2\x96\x81""test"
  };
  double sc = -10.0;
  for (const char* sw : subwords) {
    if (next_id >= 490) break;
    bool dup = false;
    for (int j = 259; j < next_id; ++j) if (toks[j] == sw) { dup = true; break; }
    if (!dup) { add_tok(sw, sc); sc -= 1.0; }
  }
  while (next_id < 500) add_tok("pad_" + std::to_string(next_id), -999.0, 5);
  const int id_im_start = add_tok("<|im_start|>", -1000.0, 3);
  const int id_im_end   = add_tok("<|im_end|>",   -1000.0, 3);
  add_tok("<|endoftext|>", -1000.0, 3);
  add_tok("<think>",       -1000.0, 4);
  add_tok("</think>",      -1000.0, 4);
  add_tok("<tool_call>",   -1000.0, 4);
  add_tok("</tool_call>",  -1000.0, 4);
  while (next_id < V) add_tok("<|unused_" + std::to_string(next_id) + "|>", -1000.0, 5);

  Model m;
  m.str("general.architecture", "nanbeige");
  m.str("general.name", "Tiny-Nanbeige4.3");
  m.u32("general.file_type", 7);
  m.u32("nanbeige.block_count", NL);
  m.u32("nanbeige.num_loops", num_loops);
  m.b("nanbeige.skip_loop_final_norm", skip_loop_norm);
  m.u32("nanbeige.context_length", 4096);
  m.u32("nanbeige.embedding_length", E);
  m.u32("nanbeige.feed_forward_length", FF);
  m.u32("nanbeige.attention.head_count", H);
  m.u32("nanbeige.attention.head_count_kv", HKV);
  m.u32("nanbeige.attention.key_length", D);
  m.u32("nanbeige.attention.value_length", D);
  m.u32("nanbeige.rope.dimension_count", D);
  m.f32("nanbeige.rope.freq_base", 120000000.0);
  m.f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5);
  m.u32("nanbeige.vocab_size", V);
  m.f32("general.sampling.temp", 0.6);
  m.f32("general.sampling.top_p", 0.95);
  m.u32("general.sampling.top_k", 20);
  m.str("tokenizer.ggml.model", "llama");
  m.str("tokenizer.ggml.pre", "default");
  m.b("tokenizer.ggml.add_space_prefix", true);
  m.str("tokenizer.ggml.metaspace.prepend_scheme", "first");
  m.b("tokenizer.ggml.add_bos_token", true);
  m.b("tokenizer.ggml.add_eos_token", false);
  m.u32("tokenizer.ggml.bos_token_id", id_im_start);
  m.u32("tokenizer.ggml.eos_token_id", id_im_end);
  m.u32("tokenizer.ggml.unknown_token_id", 0);
  m.u32("tokenizer.ggml.padding_token_id", 0);
  m.arr("tokenizer.ggml.tokens", 8, toks);
  m.arr("tokenizer.ggml.scores", 6, scores);
  m.arr("tokenizer.ggml.token_type", 5, ttypes);

  m.add_tensor("token_embd.weight", GGML_Q8_0, {E, V}, rand_q8(rng, V, E, 0.2));
  m.add_tensor("output_norm.weight", GGML_F32, {E}, rand_norm(rng, E));
  m.add_tensor("output.weight", GGML_Q8_0, {E, V}, rand_q8(rng, V, E, 0.1 / std::sqrt((double)E)));

  const double sc_in = 0.25 / std::sqrt((double)E);
  const double sc_ao = 0.25 / std::sqrt((double)(H * D));
  const double sc_dn = 0.25 / std::sqrt((double)FF);
  for (int il = 0; il < NL; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    m.add_tensor(p + "attn_norm.weight",   GGML_F32,  {E},        rand_norm(rng, E));
    m.add_tensor(p + "attn_q.weight",      GGML_Q8_0, {E, H*D},   rand_q8(rng, H*D, E, sc_in));
    m.add_tensor(p + "attn_k.weight",      GGML_Q8_0, {E, HKV*D}, rand_q8(rng, HKV*D, E, sc_in));
    m.add_tensor(p + "attn_v.weight",      GGML_Q8_0, {E, HKV*D}, rand_q8(rng, HKV*D, E, sc_in));
    m.add_tensor(p + "attn_output.weight", GGML_Q8_0, {H*D, E},   rand_q8(rng, E, H*D, sc_ao));
    m.add_tensor(p + "ffn_norm.weight",    GGML_F32,  {E},        rand_norm(rng, E));
    m.add_tensor(p + "ffn_gate.weight",    GGML_Q8_0, {E, FF},    rand_q8(rng, FF, E, sc_in));
    m.add_tensor(p + "ffn_up.weight",      GGML_Q8_0, {E, FF},    rand_q8(rng, FF, E, sc_in));
    m.add_tensor(p + "ffn_down.weight",    GGML_Q8_0, {FF, E},    rand_q8(rng, E, FF, sc_dn));
  }

  m.write(out_path);
  printf("wrote %s (nanbeige: %d phys x %d loops = %d logical, skip_loop_final_norm=%d)\n",
         out_path.c_str(), NL, num_loops, NL * num_loops, (int)skip_loop_norm);
  return 0;
}
