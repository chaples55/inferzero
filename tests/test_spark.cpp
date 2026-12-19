// Unit tests for Spark-X2.5 / Spark-X2.6 tokenizer pre-splitting, Jinja tojson(separators=...) normalization,
// chatinput::render, and spark::OutputParser (<think>, <tool_call><arg_key>/<arg_value>, streaming holdback).
#include "../src/tokenizer.h"
#include "../src/chat_jinja.h"
#include "../src/chat_spark.h"
#include "../tools/chat_input.h"
#include "../zero/gguf_pack.h"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      zlog::eprintf("FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

static std::string gpt2_tok(int b) {
  auto u8 = [](uint32_t cp) {
    std::string s;
    if (cp < 0x80) s.push_back((char)cp);
    else { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
    return s;
  };
  if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) return u8((uint32_t)b);
  int n = 0;
  for (int x = 0; x < b; ++x)
    if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255))) ++n;
  return u8((uint32_t)(256 + n));
}

static std::string write_spark_tok_gguf() {
  const std::string p = (std::filesystem::temp_directory_path() / "test_spark_tok.gguf").string();
  zpack::Writer w(p);
  w.put("GGUF", 4);
  w.put<uint32_t>(3);
  w.put<uint64_t>(0);
  w.put<uint64_t>(8);
  zpack::put_kv(w, "general.architecture", 8, 0, GgufValue{"spark2_5"});
  zpack::put_kv(w, "tokenizer.ggml.model", 8, 0, GgufValue{"gpt2"});
  zpack::put_kv(w, "tokenizer.ggml.pre", 8, 0, GgufValue{"spark2_5"});
  zpack::put_kv(w, "tokenizer.ggml.bos_token_id", 4, 0, GgufValue{int64_t(0)});
  zpack::put_kv(w, "tokenizer.ggml.eos_token_id", 4, 0, GgufValue{int64_t(1)});
  std::vector<std::string> toks, merges;
  std::vector<int64_t> types;
  for (const char* s : {"<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<|User|>", "<|Bot|>", "<tool_call>"}) {
    toks.push_back(s);
    types.push_back(3);
  }
  for (int b = 0; b < 256; ++b) {
    toks.push_back(gpt2_tok(b));
    types.push_back(1);
  }
  // Add a 2-digit merge ("1" + "2" -> "12") AND a punct+newline merge ("." + "\n" -> ".\n"):
  // spark2_5 pre-tokenizer must split digits individually and keep \n separate from punctuation, so neither fires.
  toks.push_back("12");
  types.push_back(1);
  merges.push_back("1 2");
  toks.push_back("." + gpt2_tok('\n'));
  types.push_back(1);
  merges.push_back(". " + gpt2_tok('\n'));
  toks.push_back("hi");
  types.push_back(1);
  merges.push_back("h i");
  zpack::put_kv(w, "tokenizer.ggml.tokens", 9, 8, GgufValue{toks});
  zpack::put_kv(w, "tokenizer.ggml.token_type", 9, 4, GgufValue{types});
  zpack::put_kv(w, "tokenizer.ggml.merges", 9, 8, GgufValue{merges});
  w.pad(32);
  w.close();
  return p;
}

static void test_tokenizer() {
  const std::string path = write_spark_tok_gguf();
  {
    GgufFile g(path);
    Tokenizer tok(g);
    // "hi" merges inside one word
    const auto id_hi = tok.encode("hi", false);
    CHECK(id_hi.size() == 1 && tok.decode(id_hi) == "hi", "word merge 'hi' must produce 1 token");
    // "123" must split digit-by-digit under spark2_5 (never merging "12")
    const auto id_num = tok.encode("123", false);
    CHECK(id_num.size() == 3 && tok.decode(id_num) == "123", "spark2_5 must split digits individually");
    // "hi.\nhi" must keep '.' and '\n' separate (never merging ".\n")
    const auto id_nl = tok.encode("hi.\nhi", false);
    CHECK(id_nl.size() == 4 && tok.decode(id_nl) == "hi.\nhi", "spark2_5 must split newline separately from punct");
    // Special tokens round-trip
    const auto id_sp = tok.encode("<｜start▁of▁sentence｜><|User|>hi<|Bot|>", true);
    CHECK(id_sp.size() == 4 && id_sp[0] == 0 && id_sp[1] == 2 && id_sp[3] == 3, "special tokens parsed");
  }
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

static void test_jinja_and_chatinput() {
  const std::string tmpl =
      "{{ bos_token }}"
      "{%- if tools %}<|System|>{% for t in tools %}{{ t | tojson(separators=(',', ':')) }}{% endfor %}{% endif %}"
      "{%- for m in messages %}<|User|>{{ m['content'] }}{% endfor %}"
      "{%- if add_generation_prompt %}<|Bot|>{% if enable_thinking %}<think>"
      "{% if reasoning_effort == 'low' %}[low]{% endif %}\n{% else %}<think>\n</think>\n{% endif %}{% endif %}";
  JinjaChat jc(tmpl, "<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>");
  const std::string path = write_spark_tok_gguf();
  {
    GgufFile g(path);
    Tokenizer tok(g);
    chatinput::ModelTemplate mt;
    mt.spark = &jc;

    const Json body_low = Json::parse(
        R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low",)"
        R"("tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}]})");
    const auto p_low = chatinput::render(body_low, tok, mt);
    CHECK(p_low.text.find("<|System|>") != std::string::npos, "tools rendered via tojson(separators=...)");
    CHECK(p_low.text.find("<think>[low]") != std::string::npos, "reasoning_effort=low forwarded");

    const Json body_off = Json::parse(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"})");
    const auto p_off = chatinput::render(body_off, tok, mt);
    CHECK(!p_off.options.enable_thinking, "reasoning_effort=none disables thinking");
    CHECK(p_off.text.find("<think>\n</think>") != std::string::npos, "non-thinking prefill rendered");

    const Json body_none = Json::parse(
        R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"none",)"
        R"("tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}]})");
    const auto p_none = chatinput::render(body_none, tok, mt);
    CHECK(p_none.no_call_tok == 4, "tool_choice=none suppresses <tool_call> token");
  }
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

static void test_output_parser() {
  const Json tools = Json::array();
  // 1. Native <arg_key>/<arg_value> with mixed JSON + raw strings + thinking + byte-by-byte streaming
  const std::string full =
      "Check state\n</think>\nSure!\n"
      "<tool_call>set_light<arg_key>entity</arg_key><arg_value>light.kitchen</arg_value>"
      "<arg_key>brightness</arg_key><arg_value>80</arg_value>"
      "<arg_key>on</arg_key><arg_value>true</arg_value>"
      "<arg_key>meta</arg_key><arg_value>{\"zone\":\"a\"}</arg_value></tool_call>";
  spark::OutputParser p(true, tools);
  std::string sr, sc, dr, dc;
  for (size_t i = 1; i <= full.size(); ++i) {
    p.update(full.substr(0, i), i == full.size(), dr, dc);
    sr += dr;
    sc += dc;
  }
  CHECK(chat::trim(sr) == "Check state", "streamed reasoning matches");
  CHECK(chat::trim(sc) == "Sure!", "streamed content stops cleanly before <tool_call>");
  CHECK(p.reasoning_text(full) == "Check state", "reasoning_text matches");
  CHECK(p.content_text(full) == "Sure!", "content_text matches");
  const auto calls = p.tool_calls(full);
  CHECK(calls.size() == 1, "1 native tool call parsed");
  if (calls.size() == 1) {
    CHECK(calls[0].name == "set_light", "tool name matches");
    CHECK(calls[0].arguments["entity"].str() == "light.kitchen", "raw string arg matches");
    CHECK(calls[0].arguments["brightness"].as_int() == 80, "integer arg parsed as JSON");
    CHECK(calls[0].arguments["on"].as_bool() == true, "bool arg parsed as JSON");
    CHECK(calls[0].arguments["meta"]["zone"].str() == "a", "nested JSON object arg parsed");
  }
  const auto partials = p.partial_tool_calls(full, true);
  CHECK(partials.size() == 1 && partials[0].name == "set_light" && partials[0].done, "partial_tool_calls final");

  // 2. Qwen <function=> fallback inside <tool_call>
  const std::string qwen_fb = "<tool_call><function=get_time><parameter=tz>UTC</parameter></function></tool_call>";
  const auto qcs = spark::parse_tool_calls(qwen_fb, tools);
  CHECK(qcs.size() == 1 && qcs[0].name == "get_time" && qcs[0].arguments["tz"].str() == "UTC",
        "Qwen <function=> fallback parsed");
}

int main() {
  test_tokenizer();
  test_jinja_and_chatinput();
  test_output_parser();
  if (g_fail) {
    zlog::eprintf("test_spark: %d FAILED\n", g_fail);
    return 1;
  }
  printf("test_spark: all passed\n");
  return 0;
}
