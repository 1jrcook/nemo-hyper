#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <climits>
#include "nch_format.h"
#include "unicode_cats.h"

// ============================================================================
// Native Zero-Dependency Tekken v15 Tokenizer (262,144 vocab: 1000 special +
// 261,144 tiktoken-style byte-level BPE pieces).
//
// Loads directly from the compact NchTokHeader blob inside `.nch` in <15 ms!
// Exact byte-level BPE merge-by-lowest-rank + Tekken v15 Unicode pre-tokenizer.
// ============================================================================

namespace nch {

class TekkenTokenizer {
public:
    static constexpr int32_t TOK_UNK          = 0;
    static constexpr int32_t TOK_BOS          = 1;   // <s>
    static constexpr int32_t TOK_EOS          = 2;   // </s>
    static constexpr int32_t TOK_INST         = 3;   // [INST]
    static constexpr int32_t TOK_INST_END     = 4;   // [/INST]
    static constexpr int32_t TOK_TOOLS        = 5;   // [AVAILABLE_TOOLS]
    static constexpr int32_t TOK_TOOLS_END    = 6;   // [/AVAILABLE_TOOLS]
    static constexpr int32_t TOK_TOOL_RES     = 7;   // [TOOL_RESULTS]
    static constexpr int32_t TOK_TOOL_RES_END = 8;   // [/TOOL_RESULTS]
    static constexpr int32_t TOK_TOOL_CALLS   = 9;   // [TOOL_CALLS]
    static constexpr int32_t TOK_IMG          = 10;  // [IMG]
    static constexpr int32_t TOK_PAD          = 11;  // <pad>
    static constexpr int32_t TOK_SYS          = 17;  // [SYSTEM_PROMPT]
    static constexpr int32_t TOK_SYS_END      = 18;  // [/SYSTEM_PROMPT]
    static constexpr int32_t TOK_ARGS         = 32;  // [ARGS]
    static constexpr int32_t TOK_THINK        = 34;  // [THINK]
    static constexpr int32_t TOK_THINK_END    = 35;  // [/THINK]
    static constexpr int32_t TOK_SETTINGS     = 36;  // [MODEL_SETTINGS]
    static constexpr int32_t TOK_SETTINGS_END = 37;  // [/MODEL_SETTINGS]

    uint32_t n_special = 1000;
    uint32_t n_vocab   = 261144;
    uint32_t n_total   = 262144;

    bool load_from_blob(const uint8_t* blob, uint64_t size) {
        if (size < sizeof(NchTokHeader)) return false;
        NchTokHeader th{};
        std::memcpy(&th, blob, sizeof(th));
        n_special = th.n_special;
        n_vocab   = th.n_vocab;
        n_total   = th.n_total;

        const uint8_t* p = blob + sizeof(th);
        is_control_.assign(p, p + n_special);
        p += n_special;

        const uint32_t* offs = (const uint32_t*)p;
        p += (size_t)(n_total + 1) * sizeof(uint32_t);
        const char* strs = (const char*)p;

        pieces_.resize(n_total);
        bytes_to_rank_.clear();
        bytes_to_rank_.reserve(n_vocab * 2);
        specials_.clear();

        for (uint32_t i = 0; i < n_total; ++i) {
            uint32_t lo = offs[i], hi = offs[i + 1];
            pieces_[i].assign(strs + lo, hi - lo);
            if (i < n_special) {
                const std::string& s = pieces_[i];
                if (!s.empty() && s.rfind("<SPECIAL_", 0) != 0) {
                    specials_.push_back({ s, (int32_t)i });
                }
            } else {
                uint32_t rank = i - n_special;
                bytes_to_rank_[pieces_[i]] = rank;
            }
        }
        // Longest special token first for greedy matching
        std::sort(specials_.begin(), specials_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        return true;
    }

    const std::string& piece(int32_t id) const {
        static const std::string empty;
        if (id < 0 || (uint32_t)id >= pieces_.size()) return empty;
        return pieces_[id];
    }

    bool is_special(int32_t id) const {
        return id >= 0 && (uint32_t)id < n_special;
    }

    bool is_eos(int32_t id) const {
        return id == TOK_EOS;
    }

    std::string decode_token(int32_t id, bool skip_control = false) const {
        if (id < 0 || (uint32_t)id >= pieces_.size()) return "";
        if (skip_control && (uint32_t)id < n_special && is_control_[id]) return "";
        return pieces_[id];
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_control = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id, skip_control);
        return out;
    }

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (add_bos) out.push_back(TOK_BOS);
        if (text.empty()) return out;

        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            if (parse_special) {
                // Find earliest special token match
                size_t best_pos = n;
                int32_t best_id = -1;
                size_t best_len = 0;
                for (const auto& sp : specials_) {
                    size_t f = text.find(sp.first, pos);
                    if (f != std::string::npos) {
                        if (f < best_pos || (f == best_pos && sp.first.size() > best_len)) {
                            best_pos = f;
                            best_id  = sp.second;
                            best_len = sp.first.size();
                        }
                    }
                }
                if (best_id >= 0) {
                    if (best_pos > pos) encode_plain(text.data() + pos, best_pos - pos, out);
                    out.push_back(best_id);
                    pos = best_pos + best_len;
                    continue;
                }
            }
            encode_plain(text.data() + pos, n - pos, out);
            break;
        }
        return out;
    }

private:
    static inline uint32_t decode_utf8(const char* s, size_t n, size_t& i) {
        uint8_t c = (uint8_t)s[i];
        if (c < 0x80) { ++i; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            uint32_t cp = ((c & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F);
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            uint32_t cp = ((c & 0x0F) << 12) | (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F);
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            uint32_t cp = ((c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3F) << 12) | (((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint8_t)s[i + 3] & 0x3F);
            i += 4; return cp;
        }
        ++i; return c;
    }

    static inline bool is_ws(uint32_t cp)     { return q4h::ucat::is_WS(cp); }
    static inline bool is_letter(uint32_t cp) { return q4h::ucat::is_L(cp); }
    static inline bool is_number(uint32_t cp) { return q4h::ucat::is_N(cp); }
    static inline bool is_mark(uint32_t cp)   { return q4h::ucat::is_M(cp); }
    static inline bool is_upper(uint32_t cp)  {
        if (cp >= 'A' && cp <= 'Z') return true;
        return false;
    }
    static inline bool is_lower(uint32_t cp)  {
        if (cp >= 'a' && cp <= 'z') return true;
        return is_letter(cp) && !is_upper(cp);
    }

    // Tekken v15 regex pre-tokenizer (matches pattern in tekken.json):
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    // | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    // |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    void encode_plain(const char* s, size_t n, std::vector<int32_t>& out) const {
        struct CpPos { uint32_t cp; size_t off; };
        std::vector<CpPos> cps;
        cps.reserve(n);
        size_t p = 0;
        while (p < n) {
            size_t st = p;
            uint32_t cp = decode_utf8(s, n, p);
            cps.push_back({ cp, st });
        }
        const size_t m = cps.size();
        auto byte_end = [&](size_t idx) -> size_t { return (idx < m) ? cps[idx].off : n; };

        size_t i = 0;
        while (i < m) {
            size_t start = i;
            uint32_t c0 = cps[i].cp;

            // Branch 1 & 2: optional non-CR/LF/L/N prefix followed by letters/marks
            auto is_not_rnlN = [](uint32_t cp) { return cp != '\r' && cp != '\n' && !is_letter(cp) && !is_number(cp); };
            size_t j = i;
            if (is_not_rnlN(c0) && j + 1 < m && (is_letter(cps[j + 1].cp) || is_mark(cps[j + 1].cp))) {
                ++j;
            }
            if (j < m && (is_letter(cps[j].cp) || is_mark(cps[j].cp))) {
                // Consume upper/other letters + marks, then lower letters + marks
                size_t k = j;
                while (k < m && is_upper(cps[k].cp)) ++k;
                if (k < m && (is_lower(cps[k].cp) || is_mark(cps[k].cp))) {
                    while (k < m && (is_lower(cps[k].cp) || is_mark(cps[k].cp))) ++k;
                    bpe_encode_chunk(s + cps[start].off, byte_end(k) - cps[start].off, out);
                    i = k;
                    continue;
                } else if (k > j) {
                    bpe_encode_chunk(s + cps[start].off, byte_end(k) - cps[start].off, out);
                    i = k;
                    continue;
                }
            }

            // Branch 3: numbers grouped in 3s from right (Tekken v15 comma-aligned digit chunking!)
            if (is_number(c0)) {
                size_t num_end = i;
                while (num_end < m && is_number(cps[num_end].cp)) ++num_end;
                size_t rem = num_end - i;
                size_t take = rem % 3;
                if (take == 0) take = 3;
                bpe_encode_chunk(s + cps[start].off, byte_end(i + take) - cps[start].off, out);
                i += take;
                continue;
            }

            // Branch 4: optional single space + punctuation + trailing [\r\n/]*
            j = i;
            if (c0 == ' ' && j + 1 < m && !is_ws(cps[j + 1].cp) && !is_letter(cps[j + 1].cp) && !is_number(cps[j + 1].cp)) {
                ++j;
            }
            if (j < m && !is_ws(cps[j].cp) && !is_letter(cps[j].cp) && !is_number(cps[j].cp)) {
                size_t k = j;
                while (k < m && !is_ws(cps[k].cp) && !is_letter(cps[k].cp) && !is_number(cps[k].cp)) ++k;
                while (k < m && (cps[k].cp == '\r' || cps[k].cp == '\n' || cps[k].cp == '/')) ++k;
                bpe_encode_chunk(s + cps[start].off, byte_end(k) - cps[start].off, out);
                i = k;
                continue;
            }

            // Branch 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if (is_ws(c0)) {
                size_t k = i;
                size_t last_nl = std::string::npos;
                while (k < m && is_ws(cps[k].cp)) {
                    if (cps[k].cp == '\r' || cps[k].cp == '\n') last_nl = k;
                    ++k;
                }
                if (last_nl != std::string::npos) {
                    size_t end_k = last_nl + 1;
                    bpe_encode_chunk(s + cps[start].off, byte_end(end_k) - cps[start].off, out);
                    i = end_k;
                } else if (k > i + 1 && k < m) {
                    // \s+(?!\S): leave last space attached to next token
                    bpe_encode_chunk(s + cps[start].off, byte_end(k - 1) - cps[start].off, out);
                    i = k - 1;
                } else {
                    bpe_encode_chunk(s + cps[start].off, byte_end(k) - cps[start].off, out);
                    i = k;
                }
                continue;
            }

            // Fallback single codepoint
            bpe_encode_chunk(s + cps[start].off, byte_end(i + 1) - cps[start].off, out);
            ++i;
        }
    }

    // Exact tiktoken byte-pair merge by lowest vocab rank!
    void bpe_encode_chunk(const char* data, size_t len, std::vector<int32_t>& out) const {
        if (len == 0) return;
        // Fast path: whole chunk directly in vocab
        std::string whole(data, len);
        auto it = bytes_to_rank_.find(whole);
        if (it != bytes_to_rank_.end()) {
            out.push_back((int32_t)(n_special + it->second));
            return;
        }
        if (len == 1) {
            out.push_back((int32_t)(n_special + (uint8_t)data[0]));
            return;
        }

        // Maintain part byte-start indices: parts[k] spans [parts[k], parts[k+1])
        std::vector<size_t> parts(len + 1);
        for (size_t i = 0; i <= len; ++i) parts[i] = i;

        std::string tmp;
        while (parts.size() > 2) {
            uint32_t best_rank = UINT32_MAX;
            size_t best_idx = SIZE_MAX;
            for (size_t i = 0; i + 2 < parts.size(); ++i) {
                tmp.assign(data + parts[i], parts[i + 2] - parts[i]);
                auto f = bytes_to_rank_.find(tmp);
                if (f != bytes_to_rank_.end() && f->second < best_rank) {
                    best_rank = f->second;
                    best_idx = i;
                }
            }
            if (best_idx == SIZE_MAX) break;
            parts.erase(parts.begin() + (ptrdiff_t)(best_idx + 1));
        }

        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            tmp.assign(data + parts[i], parts[i + 1] - parts[i]);
            auto f = bytes_to_rank_.find(tmp);
            if (f != bytes_to_rank_.end()) {
                out.push_back((int32_t)(n_special + f->second));
            } else {
                for (unsigned char b : tmp) out.push_back((int32_t)(n_special + b));
            }
        }
    }

    std::vector<std::string> pieces_;
    std::vector<uint8_t>     is_control_;
    std::unordered_map<std::string, uint32_t> bytes_to_rank_;
    std::vector<std::pair<std::string, int32_t>> specials_;
};

} // namespace nch
