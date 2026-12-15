// Nanbeige4.3 chat template (native C++ port of tokenizer.chat_template from Nanbeige/Nanbeige4.3-3B):
// ChatML (<|im_start|> / <|im_end|>), <think>\n...\n</think>\n\n, XML (default) or JSON tool calls,
// enable_thinking (false -> empty <think>\n\n</think>\n\n) and preserve_thinking.
#pragma once
#include "chat.h"
#include "json.h"
#include <stdexcept>
#include <string>

namespace nanbeige {

inline std::string visible_text(const Json& c) {
  if (c.is_string()) return c.as_string();
  if (c.is_array()) {
    std::string out;
    for (const Json& item : c.items()) {
      if (item.is_string()) {
        out += item.as_string();
      } else if (item.is_object()) {
        const std::string ty = item["type"].str();
        if (ty == "text") {
          out += item["text"].str();
        } else if (ty == "image" || ty == "image_url" || ty == "video" || ty == "video_url" || ty == "audio" ||
                   ty == "audio_url" || ty == "input_audio") {
          std::string mt = ty;
          if (const size_t p = mt.find("_url"); p != std::string::npos) mt.erase(p, 4);
          if (const size_t p = mt.find("input_"); p != std::string::npos) mt.erase(p, 6);
          out += "<reminder>You are unable to process this " + mt +
                 " because you don't have multi-modal input ability. Try different methods.</reminder>";
        }
      }
    }
    return out;
  }
  return c.is_null() ? "" : c.str();
}

// Renders messages + tools matching Nanbeige/Nanbeige4.3-3B's Jinja template.
// `tool_call_format`: "xml" (default, parsed by chat::OutputParser / tcon::QwenCall) or "json".
inline std::string render(const Json& messages, const Json& tools, const ChatOptions& opt,
                          const std::string& tool_call_format = "xml") {
  std::string out;
  const size_t n = messages.size();
  auto role = [&](size_t i) { return messages[i]["role"].str(); };
  const bool has_tools = tools.is_array() && tools.size() > 0;
  const bool json_tools = tool_call_format == "json";

  // Default system prompt strings from Nanbeige4.3-3B tokenizer_config.json (UTF-8 hex-escaped for portable MSVC/GCC)
  static const char* kDefaultSys =
      "\xE4\xBD\xA0\xE6\x98\xAF\xE5\x8D\x97\xE5\x8C\x97\xE9\x98\x81\xEF\xBC\x8C\xE4\xB8\x80\xE6\xAC\xBE\xE7\x94\xB1"
      "BOSS\xE7\x9B\xB4\xE8\x81\x98\xE8\x87\xAA\xE4\xB8\xBB\xE7\xA0\x94\xE5\x8F\x91\xE5\xB9\xB6\xE8\xAE\xAD\xE7\xBB\x83"
      "\xE7\x9A\x84\xE4\xB8\x93\xE4\xB8\x9A\xE5\xA4\xA7\xE8\xAF\xAD\xE8\xA8\x80\xE6\xA8\xA1\xE5\x9E\x8B\xE3\x80\x82";
  static const char* kDefaultToolSys =
      "\xE4\xBD\xA0\xE6\x98\xAF\xE4\xB8\x80\xE4\xBD\x8D\xE5\xB7\xA5\xE5\x85\xB7\xE5\x87\xBD\xE6\x95\xB0\xE8\xB0\x83\xE7"
      "\x94\xA8\xE4\xB8\x93\xE5\xAE\xB6\xEF\xBC\x8C\xE4\xBD\xA0\xE4\xBC\x9A\xE5\xBE\x97\xE5\x88\xB0\xE4\xB8\x80\xE4\xB8"
      "\xAA\xE9\x97\xAE\xE9\xA2\x98\xE5\x92\x8C\xE4\xB8\x80\xE7\xBB\x84\xE5\x8F\xAF\xE8\x83\xBD\xE7\x9A\x84\xE5\xB7\xA5"
      "\xE5\x85\xB7\xE5\x87\xBD\xE6\x95\xB0\xE3\x80\x82\xE6\xA0\xB9\xE6\x8D\xAE\xE9\x97\xAE\xE9\xA2\x98\xEF\xBC\x8C\xE4"
      "\xBD\xA0\xE9\x9C\x80\xE8\xA6\x81\xE8\xBF\x9B\xE8\xA1\x8C\xE4\xB8\x80\xE4\xB8\xAA\xE6\x88\x96\xE5\xA4\x9A\xE4\xB8"
      "\xAA\xE5\x87\xBD\xE6\x95\xB0/\xE5\xB7\xA5\xE5\x85\xB7\xE8\xB0\x83\xE7\x94\xA8\xE4\xBB\xA5\xE5\xAE\x9E\xE7\x8E"
      "\xB0\xE7\x9B\xAE\xE7\x9A\x84\xEF\xBC\x8C\xE8\xAF\xB7\xE5\xB0\xBD\xE9\x87\x8F\xE5\xB0\x9D\xE8\xAF\x95\xE6\x8E\xA2"
      "\xE7\xB4\xA2\xE9\x80\x9A\xE8\xBF\x87\xE5\xB7\xA5\xE5\x85\xB7\xE8\xA7\xA3\xE5\x86\xB3\xE9\x97\xAE\xE9\xA2\x98\xE3"
      "\x80\x82\n\xE5\xA6\x82\xE6\x9E\x9C\xE6\xB2\xA1\xE6\x9C\x89\xE4\xB8\x80\xE4\xB8\xAA\xE5\x87\xBD\xE6\x95\xB0\xE5"
      "\x8F\xAF\xE4\xBB\xA5\xE4\xBD\xBF\xE7\x94\xA8\xEF\xBC\x8C\xE8\xAF\xB7\xE7\x9B\xB4\xE6\x8E\xA5\xE4\xBD\xBF\xE7\x94"
      "\xA8\xE8\x87\xAA\xE7\x84\xB6\xE8\xAF\xAD\xE8\xA8\x80\xE5\x9B\x9E\xE5\xA4\x8D\xE7\x94\xA8\xE6\x88\xB7\xE3\x80\x82"
      "\n\xE5\xA6\x82\xE6\x9E\x9C\xE7\xBB\x99\xE5\xAE\x9A\xE7\x9A\x84\xE9\x97\xAE\xE9\xA2\x98\xE7\xBC\xBA\xE5\xB0\x91"
      "\xE5\x87\xBD\xE6\x95\xB0\xE6\x89\x80\xE9\x9C\x80\xE7\x9A\x84\xE5\x8F\x82\xE6\x95\xB0\xEF\xBC\x8C\xE8\xAF\xB7\xE4"
      "\xBD\xBF\xE7\x94\xA8\xE8\x87\xAA\xE7\x84\xB6\xE8\xAF\xAD\xE8\xA8\x80\xE8\xBF\x9B\xE8\xA1\x8C\xE6\x8F\x90\xE9\x97"
      "\xAE\xEF\xBC\x8C\xE5\x90\x91\xE7\x94\xA8\xE6\x88\xB7\xE8\xAF\xA2\xE9\x97\xAE\xE5\xBF\x85\xE8\xA6\x81\xE4\xBF\xA1"
      "\xE6\x81\xAF\xE3\x80\x82\n\xE5\xA6\x82\xE6\x9E\x9C\xE8\xB0\x83\xE7\x94\xA8\xE7\xBB\x93\xE6\x9E\x9C\xE5\xB7\xB2"
      "\xE7\xBB\x8F\xE8\xB6\xB3\xE5\xA4\x9F\xE5\x9B\x9E\xE7\xAD\x94\xE7\x94\xA8\xE6\x88\xB7\xE9\x97\xAE\xE9\xA2\x98\xEF"
      "\xB7\xE5\xAF\xB9\xE5\x8E\x86\xE5\x8F\xB2\xE7\xBB\x93\xE6\x9E\x9C\xE8\xBF\x9B\xE8\xA1\x8C\xE6\x80\xBB\xE7\xBB\x93"
      "\xEF\xBC\x8C\xE4\xBD\xBF\xE7\x94\xA8\xE8\x87\xAA\xE7\x84\xB6\xE8\xAF\xAD\xE8\xA8\x80\xE5\x9B\x9E\xE5\xA4\x8D\xE7"
      "\x94\xA8\xE6\x88\xB7\xE3\x80\x82";

  if (has_tools) {
    out += "<|im_start|>system\n";
    if (n > 0 && role(0) == "system") out += visible_text(messages[0]["content"]) + "\n\n";
    else out += kDefaultToolSys;
    out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (const Json& t : tools.items()) out += "\n" + t.dump(true);
    if (json_tools) {
      out += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
             "<tool_call></tool_call> XML tags:\n"
             "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
    } else {
      out += "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML "
             "format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
             "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
             "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
    }
  } else {
    if (n > 0 && role(0) == "system")
      out += "<|im_start|>system\n" + visible_text(messages[0]["content"]) + "<|im_end|>\n";
    else
      out += std::string("<|im_start|>system\n") + kDefaultSys + "<|im_end|>\n";
  }

  // Last real user query (ignoring <tool_response>...</tool_response> wrapper turns)
  size_t last_query_index = n > 0 ? n - 1 : 0;
  for (size_t i = n; i-- > 0;) {
    if (role(i) == "user") {
      const std::string vt = visible_text(messages[i]["content"]);
      if (!(chat::starts_with(vt, "<tool_response>") && chat::ends_with(vt, "</tool_response>"))) {
        last_query_index = i;
        break;
      }
    }
  }

  for (size_t i = 0; i < n; ++i) {
    const Json& m = messages[i];
    const std::string r = role(i);
    std::string content = visible_text(m["content"]);
    if (r == "system") {
      if (i != 0) throw std::runtime_error("System message must be at the beginning.");
      continue;
    }
    if (r == "assistant") {
      std::string reasoning;
      if (m["reasoning_content"].is_string()) {
        reasoning = m["reasoning_content"].as_string();
      } else if (const size_t e = content.find("</think>"); e != std::string::npos) {
        std::string pre = chat::rstrip_nl(content.substr(0, e));
        if (const size_t s = pre.rfind("<think>"); s != std::string::npos) pre = pre.substr(s + 7);
        reasoning = chat::lstrip_nl(pre);
        content = chat::rstrip_nl(chat::lstrip_nl(content.substr(e + 8)));
      }
      content = chat::trim(content);
      reasoning = chat::trim(reasoning);
      if (!opt.preserve_thinking && i < last_query_index)
        out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + content;
      else
        out += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content;
      const Json& tcs = m["tool_calls"];
      if (tcs.is_array() && tcs.size() > 0) {
        for (size_t ti = 0; ti < tcs.size(); ++ti) {
          const Json& tc0 = tcs[ti];
          const Json& tc = tc0.has("function") ? tc0["function"] : tc0;
          if (json_tools) {
            if ((ti == 0 && !content.empty()) || ti > 0) out += "\n";
            out += "<tool_call>\n{\"name\": \"" + tc["name"].str() + "\", \"arguments\": ";
            const Json& a = tc["arguments"];
            out += a.is_string() ? a.as_string() : a.dump(true);
            out += "}\n</tool_call>";
          } else {
            if (ti == 0) out += content.empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=";
            else out += "\n<tool_call>\n<function=";
            out += tc["name"].str() + ">\n";
            const Json args = chat::arguments_object(tc0);
            for (const auto& [ak, av] : args.entries()) {
              out += "<parameter=" + ak + ">\n";
              out += av.is_string() ? av.as_string() : av.dump(true);
              out += "\n</parameter>\n";
            }
            out += "</function>\n</tool_call>";
          }
        }
      }
      out += "<|im_end|>\n";
    } else if (r == "tool") {
      if (i == 0 || role(i - 1) != "tool") out += "<|im_start|>user";
      out += "\n<tool_response>\n" + content + "\n</tool_response>";
      if (i + 1 == n || role(i + 1) != "tool") out += "<|im_end|>\n";
    } else if (!r.empty()) {
      out += "<|im_start|>" + r + "\n" + content + "<|im_end|>\n";
    }
  }

  if (opt.add_generation_prompt) {
    out += "<|im_start|>assistant\n";
    out += opt.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
  }
  return out;
}

}  // namespace nanbeige
