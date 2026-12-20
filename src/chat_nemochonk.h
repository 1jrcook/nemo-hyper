#pragma once
#include <cstdint>
#include <string>
#include <vector>

// ============================================================================
// Exact Mistral 5 / NemoChonk Chat Template + Thinking & Tool-Call Parser
// Matches official `models/templates/mistralai-NemoChonk.jinja` byte-for-byte
// and supports live OpenAI incremental `delta.tool_calls` SSE streaming!
// ============================================================================

namespace nch {

struct ToolCallItem {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct StreamToolDelta {
    int         index = -1;
    std::string id;              // non-empty on header chunk
    std::string name;            // non-empty on header chunk
    std::string arguments_delta; // incremental JSON argument text
    bool        is_header = false;
};

struct ChatMessage {
    std::string role;              // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCallItem> tool_calls;
};

// Format ONLY the frozen pre-user agent prefix (system prompt + tool schemas + model settings)
// so it matches token-for-token the strict prefix of `format_nemochonk_prompt` on any later turn!
static inline std::string format_nemochonk_prefix(
    const std::string& system_content,
    const std::string& tools_raw_json_array = "",
    const std::string& reasoning_effort = "high",
    bool enable_thinking = true)
{
    std::string out = "<s>";
    if (!system_content.empty()) {
        out += "[SYSTEM_PROMPT]";
        out += system_content;
        out += "[/SYSTEM_PROMPT]";
    }
    std::string effort = reasoning_effort;
    for (char& c : effort) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    if (effort == "off" || effort == "none") enable_thinking = false;
    if (!enable_thinking) effort = "low";
    else if (effort == "minimal" || effort == "low") effort = "low";
    else if (effort == "xhigh" || effort == "max") effort = "max";
    else effort = "high";

    if (!tools_raw_json_array.empty() && tools_raw_json_array != "[]" && tools_raw_json_array != "null" &&
        tools_raw_json_array.find('{') != std::string::npos)
    {
        out += "[AVAILABLE_TOOLS]";
        out += tools_raw_json_array;
        out += "[/AVAILABLE_TOOLS]";
    }
    out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort + "\"}[/MODEL_SETTINGS]";
    return out;
}

// Format OpenAI messages + tools + reasoning_effort -> exact NemoChonk Tekken v15 prompt
static inline std::string format_nemochonk_prompt(
    const std::vector<ChatMessage>& messages,
    const std::string& tools_raw_json_array = "",
    const std::string& reasoning_effort = "high",
    bool enable_thinking = true)
{
    std::string out = "<s>";
    bool first_user = true;

    std::string effort = reasoning_effort;
    for (char& c : effort) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    if (effort == "off" || effort == "none") {
        enable_thinking = false;
    }
    if (!enable_thinking) {
        effort = "low";
    } else if (effort == "minimal" || effort == "low") {
        effort = "low";
    } else if (effort == "xhigh" || effort == "max") {
        effort = "max";
    } else {
        // "medium", "high", "on", "", etc. -> "high" (NemoChonk default)
        effort = "high";
    }

    auto has_tools = [](const std::string& s) -> bool {
        if (s.empty() || s == "[]" || s == "null") return false;
        // Must contain at least one tool object `{`
        return s.find('{') != std::string::npos;
    };

    std::vector<std::string> last_assistant_tool_ids;
    bool tools_emitted = false;
    auto emit_tools_and_settings = [&]() {
        if (tools_emitted) return;
        tools_emitted = true;
        if (has_tools(tools_raw_json_array)) {
            out += "[AVAILABLE_TOOLS]";
            out += tools_raw_json_array;
            out += "[/AVAILABLE_TOOLS]";
        }
        out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort + "\"}[/MODEL_SETTINGS]";
    };

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        bool first = (i == 0) || (messages[i - 1].role != m.role);
        bool last  = (i + 1 == messages.size()) || (messages[i + 1].role != m.role);

        if (m.role == "system") {
            out += "[SYSTEM_PROMPT]";
            out += m.content;
            out += "[/SYSTEM_PROMPT]";
            // When a second system message carries per-run dynamic context (recalled memory / runId paths),
            // emit [AVAILABLE_TOOLS]+[MODEL_SETTINGS] immediately after messages[0] so the static
            // agent system prompt + all tool schemas form an unbroken cacheable & pinnable prefix!
            if (i == 0 && i + 1 < messages.size() && messages[i + 1].role == "system") {
                emit_tools_and_settings();
            }
        } else if (m.role == "user") {
            last_assistant_tool_ids.clear();
            if (first_user) {
                first_user = false;
                emit_tools_and_settings();
            }
            if (first) out += "[INST]";
            else out += "\n\n";
            out += m.content;
            if (last) out += "[/INST]";
        } else if (m.role == "assistant") {
            if (first) last_assistant_tool_ids.clear();
            if (!m.reasoning_content.empty()) {
                out += "[THINK]" + m.reasoning_content + "[/THINK]";
            }
            out += m.content;
            for (const auto& tc : m.tool_calls) {
                out += "[TOOL_CALLS]" + tc.name + "[ARGS]" + (tc.arguments_json.empty() ? "{}" : tc.arguments_json);
                if (!tc.id.empty()) last_assistant_tool_ids.push_back(tc.id);
            }
            if (last) out += "</s>";
        } else if (m.role == "tool") {
            // Collect contiguous run of tool messages and order them to match
            // the preceding assistant turn's tool_call_id sequence (matches official Jinja!).
            size_t j = i;
            while (j < messages.size() && messages[j].role == "tool") ++j;
            size_t count = j - i;
            std::vector<uint8_t> emitted(count, 0);

            if (!last_assistant_tool_ids.empty()) {
                for (const auto& want_id : last_assistant_tool_ids) {
                    for (size_t k = 0; k < count; ++k) {
                        if (!emitted[k] && messages[i + k].tool_call_id == want_id) {
                            out += "[TOOL_RESULTS]" + messages[i + k].content + "[/TOOL_RESULTS]";
                            emitted[k] = 1;
                            break;
                        }
                    }
                }
            }
            for (size_t k = 0; k < count; ++k) {
                if (!emitted[k]) {
                    out += "[TOOL_RESULTS]" + messages[i + k].content + "[/TOOL_RESULTS]";
                }
            }
            last_assistant_tool_ids.clear();
            i = j - 1;
        }
    }

    // If thinking disabled, prefill empty [THINK][/THINK] to steer straight to final answer / tool call
    if (!enable_thinking) {
        out += "[THINK][/THINK]";
    }
    return out;
}

// Extract the longest valid UTF-8 prefix from `buf`, leaving any trailing
// incomplete multi-byte codepoint (1..3 bytes) inside `buf` for the next token.
static inline std::string take_valid_utf8(std::string& buf) {
    if (buf.empty()) return "";
    size_t n = buf.size();
    // Walk back past up to 3 trailing continuation bytes (10xxxxxx)
    size_t tail = n;
    size_t cont = 0;
    while (tail > 0 && cont < 3 && (((unsigned char)buf[tail - 1] & 0xC0) == 0x80)) {
        --tail;
        ++cont;
    }
    if (tail > 0) {
        unsigned char lead = (unsigned char)buf[tail - 1];
        size_t expected = 1;
        if ((lead & 0x80) == 0x00) expected = 1;
        else if ((lead & 0xE0) == 0xC0) expected = 2;
        else if ((lead & 0xF0) == 0xE0) expected = 3;
        else if ((lead & 0xF8) == 0xF0) expected = 4;
        else expected = 1; // stray continuation/invalid byte -> don't stall forever

        size_t have = n - (tail - 1);
        if (have < expected) {
            // Incomplete sequence starts at (tail - 1)
            size_t cut = tail - 1;
            std::string ready = buf.substr(0, cut);
            buf.erase(0, cut);
            return ready;
        }
    }
    std::string ready;
    ready.swap(buf);
    return ready;
}

// Streaming splitter for [THINK]...[/THINK] and live incremental [TOOL_CALLS]name[ARGS]{...}
struct NemoStreamSplitter {
    // Tekken v15 special token IDs (match TekkenTokenizer constants)
    static constexpr int32_t ID_TOOL_CALLS = 9;
    static constexpr int32_t ID_ARGS       = 32;
    static constexpr int32_t ID_THINK      = 34;
    static constexpr int32_t ID_THINK_END  = 35;

    enum class Mode { Content, Think, ToolName, ToolArgs };

    Mode        mode = Mode::Content;
    bool        in_think = false;
    bool        saw_think_close = false;
    bool        in_tool_calls = false;

    std::string utf8_buf;
    std::string tool_raw;

    int         next_call_idx = 0;
    int         cur_call_idx = -1;
    std::string cur_call_id;
    std::string cur_name_buf;
    bool        cur_header_emitted = false;
    std::vector<ToolCallItem> completed_calls;

    void reset() {
        mode = Mode::Content;
        in_think = false;
        saw_think_close = false;
        in_tool_calls = false;
        utf8_buf.clear();
        tool_raw.clear();
        next_call_idx = 0;
        cur_call_idx = -1;
        cur_call_id.clear();
        cur_name_buf.clear();
        cur_header_emitted = false;
        completed_calls.clear();
    }

    static std::string trim_ws(std::string s) {
        size_t a = 0;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        size_t b = s.size();
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    void flush_active_utf8(std::string& out_reasoning, std::string& out_content,
                           std::vector<StreamToolDelta>& out_tool_deltas) {
        if (utf8_buf.empty()) return;
        std::string tail;
        tail.swap(utf8_buf);
        if (mode == Mode::Think) {
            out_reasoning += tail;
        } else if (mode == Mode::Content) {
            out_content += tail;
        } else if (mode == Mode::ToolArgs && cur_header_emitted && !completed_calls.empty()) {
            completed_calls.back().arguments_json += tail;
            out_tool_deltas.push_back({ cur_call_idx, "", "", tail, false });
        }
    }

    void finalize_open_tool_call(std::vector<StreamToolDelta>& out_tool_deltas) {
        if (mode == Mode::ToolArgs) {
            if (!utf8_buf.empty() && cur_header_emitted && !completed_calls.empty()) {
                std::string tail;
                tail.swap(utf8_buf);
                completed_calls.back().arguments_json += tail;
                out_tool_deltas.push_back({ cur_call_idx, "", "", tail, false });
            }
            if (cur_header_emitted && !completed_calls.empty()) {
                // Ensure zero-argument calls always produce valid "{}" JSON
                std::string trimmed = trim_ws(completed_calls.back().arguments_json);
                if (trimmed.empty()) {
                    completed_calls.back().arguments_json = "{}";
                    out_tool_deltas.push_back({ cur_call_idx, "", "", "{}", false });
                }
            }
        } else if (mode == Mode::ToolName && !cur_header_emitted) {
            // Fallback recovery if model emitted [TOOL_CALLS]fn{"a":1} without [ARGS]
            std::string raw = trim_ws(cur_name_buf);
            if (!raw.empty()) {
                std::string fn = raw;
                std::string args = "{}";
                size_t brace = raw.find('{');
                if (brace != std::string::npos && brace > 0) {
                    fn = trim_ws(raw.substr(0, brace));
                    args = trim_ws(raw.substr(brace));
                    if (args.empty()) args = "{}";
                }
                completed_calls.push_back({ cur_call_id, fn, args });
                out_tool_deltas.push_back({ cur_call_idx, cur_call_id, fn, "", true });
                out_tool_deltas.push_back({ cur_call_idx, "", "", args, false });
                cur_header_emitted = true;
            }
        }
    }

    // Feed decoded token (with exact Tekken token ID when >= 0) -> incremental reasoning, content, and tool deltas
    void feed_token(int32_t tok_id, const std::string& piece,
                    std::string& out_reasoning,
                    std::string& out_content,
                    std::vector<StreamToolDelta>& out_tool_deltas)
    {
        out_reasoning.clear();
        out_content.clear();
        out_tool_deltas.clear();
        if (piece.empty() && tok_id < 0) return;

        bool is_think_open  = (tok_id == ID_THINK)      || (tok_id < 0 && piece == "[THINK]");
        bool is_think_close = (tok_id == ID_THINK_END)  || (tok_id < 0 && piece == "[/THINK]");
        bool is_tool_calls  = (tok_id == ID_TOOL_CALLS) || (tok_id < 0 && piece == "[TOOL_CALLS]");
        bool is_args        = (tok_id == ID_ARGS)       || (tok_id < 0 && piece == "[ARGS]");

        if (is_think_open && mode != Mode::ToolName && mode != Mode::ToolArgs) {
            flush_active_utf8(out_reasoning, out_content, out_tool_deltas);
            mode = Mode::Think;
            in_think = true;
            return;
        }
        if (is_think_close && mode == Mode::Think) {
            flush_active_utf8(out_reasoning, out_content, out_tool_deltas);
            mode = Mode::Content;
            in_think = false;
            saw_think_close = true;
            return;
        }
        if (is_tool_calls) {
            if (mode == Mode::ToolName || mode == Mode::ToolArgs) {
                finalize_open_tool_call(out_tool_deltas);
            } else {
                flush_active_utf8(out_reasoning, out_content, out_tool_deltas);
            }
            in_think = false;
            in_tool_calls = true;
            mode = Mode::ToolName;
            cur_call_idx = next_call_idx++;
            cur_call_id = "call_nemo_" + std::to_string(cur_call_idx + 1);
            cur_name_buf.clear();
            cur_header_emitted = false;
            utf8_buf.clear();
            tool_raw += "[TOOL_CALLS]";
            return;
        }
        if (is_args && mode == Mode::ToolName) {
            std::string fn = trim_ws(cur_name_buf);
            completed_calls.push_back({ cur_call_id, fn, "" });
            out_tool_deltas.push_back({ cur_call_idx, cur_call_id, fn, "", true });
            cur_header_emitted = true;
            mode = Mode::ToolArgs;
            utf8_buf.clear();
            tool_raw += "[ARGS]";
            return;
        }

        if (mode == Mode::ToolName) {
            cur_name_buf += piece;
            tool_raw += piece;
            return;
        }
        if (mode == Mode::ToolArgs) {
            tool_raw += piece;
            utf8_buf += piece;
            std::string ready = take_valid_utf8(utf8_buf);
            if (!ready.empty() && cur_header_emitted && !completed_calls.empty()) {
                completed_calls.back().arguments_json += ready;
                out_tool_deltas.push_back({ cur_call_idx, "", "", ready, false });
            }
            return;
        }
        if (mode == Mode::Think) {
            utf8_buf += piece;
            out_reasoning = take_valid_utf8(utf8_buf);
            return;
        }
        utf8_buf += piece;
        out_content = take_valid_utf8(utf8_buf);
    }

    // Flush any remaining buffered UTF-8 bytes or unclosed tool call at EOS
    void finish(std::string& out_reasoning,
                std::string& out_content,
                std::vector<StreamToolDelta>& out_tool_deltas)
    {
        out_reasoning.clear();
        out_content.clear();
        out_tool_deltas.clear();
        if (mode == Mode::ToolName || mode == Mode::ToolArgs) {
            finalize_open_tool_call(out_tool_deltas);
        } else {
            flush_active_utf8(out_reasoning, out_content, out_tool_deltas);
        }
    }

    // Legacy convenience wrapper
    void feed(const std::string& piece, std::string& out_reasoning, std::string& out_content) {
        std::vector<StreamToolDelta> ignored;
        feed_token(-1, piece, out_reasoning, out_content, ignored);
    }

    bool has_tool_calls() const {
        return !completed_calls.empty();
    }

    const std::vector<ToolCallItem>& tool_calls() const {
        return completed_calls;
    }
};

} // namespace nch
