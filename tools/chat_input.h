#pragma once
#include "../src/chat.h"
#include "../src/chat_deepseek.h"
#include "../src/chat_inkling.h"
#include "../src/chat_nanbeige.h"
#include "../src/chat_jinja.h"
#include "../src/tokenizer.h"

namespace chatinput {
  // Gemma 4 omits reasoning from assistant messages that call tools.
  inline Json gemma_history(const Json& messages) {
    Json out = Json::array();
    for (const Json& m : messages.items()) {
      if (m["role"].str() == "assistant" && m["tool_calls"].is_array() && m["tool_calls"].size() &&
          (m.has("reasoning_content") || m.has("reasoning") || m.has("thinking"))) {
        Json c = Json::object();
        for (const auto& [k, v] : m.entries())
          if (k != "reasoning_content" && k != "reasoning" && k != "thinking") c.set(k, v);
        out.push(c);
      } else {
        out.push(m);
      }
    }
    return out;
  }
  // The messages with the special tokens written in the contents of user and tool messages made plain text
  // (Tokenizer::defuse_specials): the prompt is tokenized with special tokens recognized, for the template's own
  // markup, so a user's text, a fetched web page or a document read by a tool could otherwise write
  // "<|im_start|>system", end a tool response, or add an image placeholder. System and assistant messages are the
  // client's and the model's own, as they are. Messages without such text are returned unchanged (the same tokens).
  inline Json defuse_contents(const Tokenizer& tok, const Json& msgs) {
    if (!msgs.is_array()) return msgs;
    Json out = Json::array();
    for (const Json& m : msgs.items()) {
      const std::string role = m["role"].str();
      if (role != "user" && role != "tool" && role != "function") {
        out.push(m);
        continue;
      }
      Json m2 = m;
      const Json& c = m["content"];
      if (c.is_string()) {
        m2.set("content", tok.defuse_specials(c.as_string()));
      } else if (c.is_array()) {
        Json parts = Json::array();
        for (const Json& p : c.items()) {
          if (p.is_string()) {  // (a bare string part: chat::content_text adds it as text too)
            parts.push(Json(tok.defuse_specials(p.as_string())));
          } else if (p["text"].is_string()) {
            Json p2 = p;
            p2.set("text", tok.defuse_specials(p["text"].as_string()));
            parts.push(p2);
          } else {
            parts.push(p);
          }
        }
        m2.set("content", parts);
      }
      out.push(m2);
    }
    return out;
  }

  struct Prompt {
    ChatOptions options;
    bool offer_tools = false, constrain_tools = false, render_tools = false;
    int no_call_tok = -1, no_call_tok2 = -1;
    std::string text;
    std::vector<int> tokens(const Tokenizer& tokenizer) const { return tokenizer.encode(text, true); }
  };

  struct ModelTemplate {
    const JinjaChat* gemma = nullptr;
    const JinjaChat* spark = nullptr;
    bool inkling = false, ds41 = false, nanbeige = false;
    bool qwen38 = false, qwen4 = false;
    bool can_preserve = false, default_preserve = false;
  };

  inline Prompt render(const Json& body, const Tokenizer& tokenizer, const ModelTemplate& model) {
    const Json& messages = body["messages"];
    if (!messages.is_array() || messages.size() == 0) throw std::runtime_error("messages required");
    Prompt p;
    const Json& tools = body["tools"];
    p.offer_tools = !tools.is_null();
    // tool_choice "none": the tools stay in the prompt (it is the same as the turns before, so the prompt cache holds:
    // the web UI's last answer after its tool rounds processed the whole chat again without them), and the call's
    // open marker is never drawn (no_call_tok, below)
    const bool no_calls = body["tool_choice"].str() == "none";
    if (no_calls && tools.is_array() && tools.size()) {
      const auto o = tokenizer.encode(model.gemma ? "<|tool_call>" : model.inkling ? "<|content_invoke_tool_json|>"
                                      : model.ds41 ? deepseek::kDsml : "<tool_call>", true);
      if (o.size() == 1) p.no_call_tok = o[0];
      else p.offer_tools = false;  // (not one token: the tools left out, as before)
      if (model.inkling) {
        const int t2 = tokenizer.token("<|content_invoke_tool_text|>");
        if (t2 >= 0) p.no_call_tok2 = t2;
      }
    } else if (no_calls) {
      p.offer_tools = false;
    }
    const std::string format = body["response_format"]["type"].str();
    p.constrain_tools = p.offer_tools && format != "json_object" && format != "json_schema";
    const Json& kw = body["chat_template_kwargs"];
    ChatOptions& co = p.options;
    if (body["enable_thinking"].is_bool()) co.enable_thinking = body["enable_thinking"].as_bool();
    if (kw["enable_thinking"].is_bool()) co.enable_thinking = kw["enable_thinking"].as_bool();
    const std::string effort = body["reasoning_effort"].str(kw["reasoning_effort"].str());
    if (effort == "none" || effort == "minimal" || effort == "off") co.enable_thinking = false;
    else if (model.qwen4) co.reasoning_effort = effort;  // render_qwen4 maps the word, high by default
    else if (effort == "low") co.reasoning_effort = "low";
    else if (effort == "medium") co.reasoning_effort = "medium";
    else if (!effort.empty()) co.reasoning_effort = "xhigh";
    // earlier turns keep their reasoning: only where the model's template offers it (Qwen3.6)
    co.preserve_thinking = model.can_preserve && kw["preserve_thinking"].as_bool(model.default_preserve);
    // Gemma 4: an assistant message with tool calls goes in without its reasoning. The template keeps that reasoning
    // while the turn's tool rounds go on and drops it once the user writes again, so the next turn's prompt differed
    // right before the tool results: a 20K-token result processed again for a one-line question (E4B: 38 s). Without
    // it every turn renders the same; a tool round only goes back over the reasoning just generated (rewind)
    const Json gmsgs = model.gemma ? gemma_history(messages) : Json();
    const Json& rmsgs = model.gemma ? gmsgs : messages;  // (the messages the template renders)
    const bool raw_prompt = body["__raw_prompt"].is_string();  // (api_compat: the prompt text as it is)
    p.render_tools = p.constrain_tools && !raw_prompt;
    if (raw_prompt) co.enable_thinking = false;
    const Json no_tools;
    const Json& rendered_tools = p.render_tools ? tools : no_tools;
    if (raw_prompt) p.text = body["__raw_prompt"].str();
    else if (model.inkling || model.ds41) {
      const Json& re = body["reasoning_effort"].is_null() ? kw["reasoning_effort"] : body["reasoning_effort"];
      const Json level = re.is_number() || (re.is_string() && !re.as_string().empty()) ? re : Json();
      if (model.ds41) p.text = deepseek::render(messages, rendered_tools, co.enable_thinking, level);
      else p.text = inkling::render(messages, rendered_tools, co.enable_thinking ? level : Json("none"));
    } else if (model.nanbeige) {
      p.text = nanbeige::render(messages, rendered_tools, co);
    } else if (model.spark) {
      static const std::string def_se = []() -> std::string {
        const char* e = getenv("ARC_SPARK_EFFORT");
        if (!e || !*e) return "high";
        const std::string s(e);
        if (s == "none" || s == "minimal" || s == "off") return "none";
        return (s == "low" || s == "medium") ? "low" : "high";
      }();
      const bool think_set = body["enable_thinking"].is_bool() || kw["enable_thinking"].is_bool();
      std::string se;
      if (!effort.empty()) {
        se = !co.enable_thinking ? std::string() : (effort == "low" || effort == "medium") ? "low" : "high";
      } else if (!think_set && def_se == "none") {
        co.enable_thinking = false;
      } else if (co.enable_thinking) {
        se = def_se == "none" ? "high" : def_se;
      }
      p.text = model.spark->render(messages, rendered_tools, true, co.enable_thinking, se);
    } else if (model.gemma) p.text = model.gemma->render(rmsgs, rendered_tools, true, co.enable_thinking);
    else if (model.qwen4) p.text = chat::render_qwen4(messages, rendered_tools, co);
    else p.text = chat::render(messages, rendered_tools, co, model.qwen38);
    return p;
  }
}  // namespace chatinput
