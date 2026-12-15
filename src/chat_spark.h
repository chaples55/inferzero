// Spark-X2.5 / Spark-X2.6 output parser: <think>...</think> reasoning and
// <tool_call>fn_name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call> XML tool calls.
#pragma once
#include "chat.h"
#include <string>
#include <vector>

namespace spark {

inline std::vector<chat::ToolCall> parse_tool_calls(const std::string& text, const Json& tools) {
  std::vector<chat::ToolCall> calls;
  size_t pos = 0;
  while ((pos = text.find("<tool_call>", pos)) != std::string::npos) {
    const size_t end = text.find("</tool_call>", pos);
    if (end == std::string::npos) break;
    const std::string block = text.substr(pos + 11, end - (pos + 11));
    pos = end + 12;
    if (block.find("<function=") != std::string::npos) {
      auto qcs = chat::parse_tool_calls("<tool_call>" + block + "</tool_call>", tools);
      for (auto& c : qcs) calls.push_back(std::move(c));
      continue;
    }
    const size_t first_k = block.find("<arg_key>");
    const std::string name = chat::trim(first_k == std::string::npos ? block : block.substr(0, first_k));
    if (name.empty()) continue;
    Json args = Json::object();
    size_t p = first_k == std::string::npos ? block.size() : first_k;
    while (p < block.size()) {
      const size_t ks = block.find("<arg_key>", p);
      if (ks == std::string::npos) break;
      const size_t ke = block.find("</arg_key>", ks + 9);
      if (ke == std::string::npos) break;
      const size_t vs = block.find("<arg_value>", ke + 10);
      if (vs == std::string::npos) break;
      const size_t ve = block.find("</arg_value>", vs + 11);
      if (ve == std::string::npos) break;
      const std::string key = chat::trim(block.substr(ks + 9, ke - (ks + 9)));
      const std::string raw = block.substr(vs + 11, ve - (vs + 11));
      const std::string trimmed = chat::trim(raw);
      Json val;
      if (!trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[' || trimmed == "true" || trimmed == "false" ||
                               trimmed == "null" || (trimmed[0] >= '0' && trimmed[0] <= '9') || trimmed[0] == '-')) {
        try {
          val = Json::parse(trimmed);
        } catch (...) {
          val = Json(raw);
        }
      } else {
        val = Json(raw);
      }
      args.set(key, std::move(val));
      p = ve + 12;
    }
    (void)tools;
    calls.push_back({name, std::move(args)});
  }
  return calls;
}

class OutputParser : public chat::OutputParserBase {
 public:
  OutputParser(bool thinking, const Json& tools) : in_reasoning_(thinking), tools_(tools) {}

  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    d_reason.clear();
    d_content.clear();
    if (in_reasoning_) {
      const size_t e = text.find("</think>");
      if (e == std::string::npos) {
        const size_t safe = final ? text.size() : hold_back(text, text.size(), "</think>");
        emit(text, reason_end_, std::max(reason_end_, safe), d_reason);
        return;
      }
      emit(text, reason_end_, e, d_reason);
      in_reasoning_ = false;
      content_start_ = e + 8;
      while (content_start_ < text.size() && text[content_start_] == '\n') ++content_start_;
      content_end_ = content_start_;
      if (content_start_ >= text.size() && !final) return;
    }
    if (content_start_ == std::string::npos) content_start_ = content_end_ = 0;
    if (tool_started_) return;
    if (content_end_ == content_start_) {
      while (content_end_ < text.size() &&
             (text[content_end_] == '\n' || text[content_end_] == ' ' || text[content_end_] == '\r'))
        ++content_end_;
      content_start_ = content_end_;
      if (content_end_ >= text.size()) return;
    }
    size_t limit = text.size();
    const size_t tc = text.find("<tool_call>", content_start_);
    if (tc != std::string::npos) {
      tool_started_ = true;
      limit = tc;
      while (limit > content_end_ && (text[limit - 1] == '\n' || text[limit - 1] == ' ')) --limit;
    } else if (!final) {
      limit = hold_back(text, text.size(), "<tool_call>");
    }
    if (limit > content_end_) emit(text, content_end_, limit, d_content);
  }

  std::string reasoning_text(const std::string& text) const override {
    const size_t e = text.find("</think>");
    return in_reasoning_start_ ? chat::trim(text.substr(0, e)) : "";
  }
  std::string content_text(const std::string& text) const override {
    size_t s = 0;
    if (in_reasoning_start_) {
      const size_t e = text.find("</think>");
      if (e == std::string::npos) return "";
      s = e + 8;
    }
    std::string c = text.substr(s);
    const size_t tc = c.find("<tool_call>");
    if (tc != std::string::npos) c = c.substr(0, tc);
    return chat::trim(c);
  }
  std::vector<chat::ToolCall> tool_calls(const std::string& text) const override {
    const size_t e = in_reasoning_start_ ? text.find("</think>") : 0;
    if (e == std::string::npos) return {};
    return parse_tool_calls(text.substr(e), tools_);
  }
  std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool final) const override {
    if (!final) return {};
    const auto cs = tool_calls(text);
    std::vector<chat::PartialToolCall> out;
    out.reserve(cs.size());
    for (const auto& c : cs) out.push_back({c.name, c.arguments.dump(), true});
    return out;
  }

 private:
  bool in_reasoning_, in_reasoning_start_ = in_reasoning_;
  Json tools_;
  size_t reason_end_ = 0, content_start_ = std::string::npos, content_end_ = 0;
  bool tool_started_ = false;

  static size_t hold_back(const std::string& text, size_t end, const std::string& tag) {
    for (size_t k = std::min(tag.size() - 1, end); k > 0; --k)
      if (text.compare(end - k, k, tag, 0, k) == 0) return end - k;
    return end;
  }
  void emit(const std::string& text, size_t& from, size_t to, std::string& out) {
    if (to <= from) return;
    const size_t t = chat::utf8_end(text, from, to);
    out = text.substr(from, t - from);
    if (&from == &reason_end_ && from == 0) {
      size_t k = 0;
      while (k < out.size() && out[k] == '\n') ++k;
      out = out.substr(k);
    }
    from = t;
  }
};

}  // namespace spark
