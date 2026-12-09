// Clean-room Apache-2.0 header-only CERT-LOOP fail-closed verifier & Anti-DoS breaker (C++20).
// Zero external JSON dependency, zero model-specific IDs, zero CUDA/engine coupling.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flash_loop {

struct CertToolSchema {
    std::string name;
    std::unordered_set<std::string> allowed_params;
    std::vector<std::string> required_params;
    // "string"|"integer"|"number"|"boolean"|"object"|"array"|"null"|"any",
    // optionally pipe-delimited for JSON Schema unions (e.g. "string|null", "integer|null").
    std::unordered_map<std::string, std::string> param_types;
};

struct CertToolCall {
    std::string name;
    std::string raw_arguments_json;
};

struct CertLoopConfig {
    bool enabled = false;
    std::uint32_t max_escalations_turn = 1;
    std::uint32_t max_escalations_req = 3;
    bool require_closed_reasoning = true;
    bool require_non_empty_visible = true;
    bool strict_unknown_params = true;
    std::string abstain_prefix =
        "[CERT-LOOP FAIL-CLOSED ABSTENTION] Output rejected by deterministic verifier: ";
};

struct CertVerdict {
    bool passed = true;
    std::string reason = "ok_verified";
    std::string abstain_message;
};

class CertCircuitBreaker {
public:
    explicit CertCircuitBreaker(CertLoopConfig cfg = {}) : cfg_(std::move(cfg)) {}
    void reset_turn() noexcept { turn_escalations_ = 0; }
    [[nodiscard]] bool can_escalate() const noexcept {
        return cfg_.enabled && turn_escalations_ < cfg_.max_escalations_turn &&
               req_escalations_ < cfg_.max_escalations_req;
    }
    bool consume_escalation() noexcept {
        if (!can_escalate()) return false;
        ++turn_escalations_;
        ++req_escalations_;
        return true;
    }
    void record_check(bool passed) noexcept {
        ++total_checks_;
        if (!passed) ++total_rejections_;
    }
    void record_abstention() noexcept { ++total_abstentions_; }
    [[nodiscard]] std::uint32_t request_escalations() const noexcept { return req_escalations_; }
    [[nodiscard]] std::uint32_t turn_escalations() const noexcept { return turn_escalations_; }
    [[nodiscard]] std::uint32_t total_checks() const noexcept { return total_checks_; }
    [[nodiscard]] std::uint32_t total_rejections() const noexcept { return total_rejections_; }
    [[nodiscard]] std::uint32_t total_abstentions() const noexcept { return total_abstentions_; }

private:
    CertLoopConfig cfg_;
    std::uint32_t turn_escalations_ = 0;
    std::uint32_t req_escalations_ = 0;
    std::uint32_t total_checks_ = 0;
    std::uint32_t total_rejections_ = 0;
    std::uint32_t total_abstentions_ = 0;
};

namespace detail {

inline constexpr int kMaxJsonDepth = 64;
enum class JsonKind : std::uint8_t { Invalid, Null, Bool, Int, Number, String, Array, Object };
using ParsedObj = std::unordered_map<std::string, JsonKind>;

struct JsonParser {
    std::string_view s;
    std::size_t pos = 0;

    [[nodiscard]] static bool is_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }
    [[nodiscard]] static bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }
    [[nodiscard]] static bool is_blank(std::string_view sv) noexcept {
        for (const char c : sv)
            if (!is_ws(c)) return false;
        return true;
    }
    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
            return;
        }
        const unsigned n = (cp <= 0x7FFu) ? 2u : (cp <= 0xFFFFu ? 3u : 4u);
        out.push_back(static_cast<char>(((0xF0u << (4u - n)) & 0xFFu) | (cp >> (6u * (n - 1u)))));
        for (unsigned i = n - 1u; i > 0u; --i) {
            out.push_back(static_cast<char>(0x80u | ((cp >> (6u * (i - 1u))) & 0x3Fu)));
        }
    }

    [[nodiscard]] bool eof() const noexcept { return pos >= s.size(); }
    [[nodiscard]] char peek() const noexcept { return eof() ? '\0' : s[pos]; }
    bool eat(char c) noexcept {
        if (eof() || s[pos] != c) return false;
        ++pos;
        return true;
    }
    bool eat_lit(std::string_view lit) noexcept {
        if (s.substr(pos, lit.size()) != lit) return false;
        pos += lit.size();
        return true;
    }
    void skip_ws() noexcept {
        while (!eof() && is_ws(s[pos])) ++pos;
    }

    [[nodiscard]] bool parse_hex4(std::uint32_t& out) noexcept {
        if (pos + 4u > s.size()) return false;
        std::uint32_t val = 0;
        for (std::size_t i = 0; i < 4u; ++i) {
            const char c = s[pos + i];
            const int nib = is_digit(c) ? (c - '0')
                                        : ((c >= 'a' && c <= 'f')
                                               ? (10 + c - 'a')
                                               : ((c >= 'A' && c <= 'F') ? (10 + c - 'A') : -1));
            if (nib < 0) return false;
            val = (val << 4u) | static_cast<std::uint32_t>(nib);
        }
        pos += 4u;
        out = val;
        return true;
    }
    [[nodiscard]] bool parse_unicode(std::string* out) {
        std::uint32_t cp = 0;
        if (!parse_hex4(cp) || (cp >= 0xDC00u && cp <= 0xDFFFu)) return false;
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            std::uint32_t lo = 0;
            if (!eat_lit("\\u") || !parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
        }
        if (out != nullptr) append_utf8(*out, cp);
        return true;
    }
    [[nodiscard]] bool parse_escape(std::string* out) {
        if (eof()) return false;
        const char esc = s[pos++];
        if (esc == 'u') return parse_unicode(out);
        static constexpr std::string_view kIn = "\"\\/bfnrt";
        static constexpr std::string_view kOut = "\"\\/\b\f\n\r\t";
        const std::size_t idx = kIn.find(esc);
        if (idx == std::string_view::npos) return false;
        if (out != nullptr) out->push_back(kOut[idx]);
        return true;
    }
    [[nodiscard]] bool parse_string(std::string* out) {
        if (!eat('"')) return false;
        if (out != nullptr) out->clear();
        while (!eof()) {
            const char c = s[pos++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20u) return false;
            if (c == '\\') {
                if (!parse_escape(out)) return false;
            } else if (out != nullptr) {
                out->push_back(c);
            }
        }
        return false;
    }
    [[nodiscard]] bool consume_digits(std::int64_t& total, std::int64_t& last_nz) noexcept {
        if (!is_digit(peek())) return false;
        while (is_digit(peek())) {
            if (s[pos] != '0') last_nz = total;
            ++total;
            ++pos;
        }
        return true;
    }
    [[nodiscard]] bool parse_exponent(std::int64_t& exp_val) noexcept {
        if (!eat('e') && !eat('E')) return true;
        const bool neg = eat('-');
        if (!neg) (void)eat('+');
        if (!is_digit(peek())) return false;
        constexpr std::int64_t kMaxExp = 1LL << 50;
        while (is_digit(peek())) {
            if (exp_val < kMaxExp) exp_val = exp_val * 10 + (s[pos] - '0');
            ++pos;
        }
        if (neg) exp_val = -exp_val;
        return true;
    }
    [[nodiscard]] JsonKind parse_number() noexcept {
        (void)eat('-');
        if (!is_digit(peek())) return JsonKind::Invalid;
        std::int64_t total = 0;
        std::int64_t last_nz = -1;
        if (eat('0')) {
            total = 1;
            if (is_digit(peek())) return JsonKind::Invalid;
        } else {
            (void)consume_digits(total, last_nz);
        }
        const std::int64_t int_len = total;
        if (eat('.') && !consume_digits(total, last_nz)) return JsonKind::Invalid;
        std::int64_t exp_val = 0;
        if (!parse_exponent(exp_val)) return JsonKind::Invalid;
        return (last_nz < 0 || exp_val >= (last_nz + 1 - int_len)) ? JsonKind::Int
                                                                   : JsonKind::Number;
    }

    template <typename ElemFn>
    [[nodiscard]] bool parse_delimited(int depth, char open, char close, ElemFn&& elem) {
        if (depth >= kMaxJsonDepth || !eat(open)) return false;
        skip_ws();
        if (eat(close)) return true;
        while (!eof()) {
            if (!elem()) return false;
            skip_ws();
            if (eat(',')) continue;
            return eat(close);
        }
        return false;
    }
    [[nodiscard]] bool parse_member(int depth, ParsedObj* out, bool* dup_key) {
        std::string key;
        skip_ws();
        if (!parse_string(out != nullptr ? &key : nullptr)) return false;
        skip_ws();
        if (!eat(':')) return false;
        const JsonKind kind = parse_value(depth + 1);
        if (kind == JsonKind::Invalid) return false;
        if (out != nullptr && !out->emplace(std::move(key), kind).second) {
            if (dup_key != nullptr) *dup_key = true;
            return false;
        }
        return true;
    }
    [[nodiscard]] JsonKind parse_object(int depth, ParsedObj* out = nullptr,
                                        bool* dup_key = nullptr) {
        const bool ok =
            parse_delimited(depth, '{', '}', [&] { return parse_member(depth, out, dup_key); });
        return ok ? JsonKind::Object : JsonKind::Invalid;
    }
    [[nodiscard]] JsonKind parse_value(int depth) {
        skip_ws();
        const char c = peek();
        if (c == '"') return parse_string(nullptr) ? JsonKind::String : JsonKind::Invalid;
        if (c == '{') return parse_object(depth);
        if (c == '[') {
            const bool ok = parse_delimited(
                depth, '[', ']', [&] { return parse_value(depth + 1) != JsonKind::Invalid; });
            return ok ? JsonKind::Array : JsonKind::Invalid;
        }
        if (eat_lit("true") || eat_lit("false")) return JsonKind::Bool;
        if (eat_lit("null")) return JsonKind::Null;
        return (c == '-' || is_digit(c)) ? parse_number() : JsonKind::Invalid;
    }
};

[[nodiscard]] inline bool matches_single_type(JsonKind k, std::string_view expected) noexcept {
    if (expected.empty() || expected == "any") return true;
    if (expected == "number") return k == JsonKind::Int || k == JsonKind::Number;
    static constexpr std::array<std::pair<std::string_view, JsonKind>, 6> kMap{{
        {"null", JsonKind::Null},
        {"string", JsonKind::String},
        {"integer", JsonKind::Int},
        {"boolean", JsonKind::Bool},
        {"object", JsonKind::Object},
        {"array", JsonKind::Array},
    }};
    for (const auto& [name, kind] : kMap)
        if (expected == name) return k == kind;
    return false;
}

[[nodiscard]] inline bool kind_matches_type(JsonKind k, std::string_view expected) noexcept {
    if (expected.empty() || expected == "any") return true;
    for (std::size_t start = 0; start <= expected.size();) {
        const std::size_t bar = expected.find('|', start);
        const std::size_t end = (bar == std::string_view::npos) ? expected.size() : bar;
        if (matches_single_type(k, expected.substr(start, end - start))) return true;
        if (bar == std::string_view::npos) break;
        start = bar + 1u;
    }
    return false;
}

[[nodiscard]] inline CertVerdict make_fail(const CertLoopConfig& cfg, std::string reason) {
    return CertVerdict{false, reason, cfg.abstain_prefix + reason};
}

[[nodiscard]] inline std::string validate_schema_params(const CertToolCall& call,
                                                        const CertToolSchema& schema,
                                                        const CertLoopConfig& cfg,
                                                        const ParsedObj& parsed) {
    for (const auto& req : schema.required_params) {
        if (!parsed.contains(req)) return "missing_required_param:" + call.name + "." + req;
    }
    for (const auto& [k, kind] : parsed) {
        if (!schema.allowed_params.empty() && !schema.allowed_params.contains(k)) {
            if (cfg.strict_unknown_params) return "unknown_param:" + call.name + "." + k;
            continue;
        }
        const auto tit = schema.param_types.find(k);
        if (tit != schema.param_types.end() && !kind_matches_type(kind, tit->second)) {
            return "type_mismatch:" + call.name + "." + k + ":expected_" + tit->second;
        }
    }
    return {};
}

}  // namespace detail

[[nodiscard]] inline CertVerdict verify_tool_call(
    const CertToolCall& call, const std::unordered_map<std::string, CertToolSchema>& schemas,
    const CertLoopConfig& cfg) {
    if (call.name.empty()) return detail::make_fail(cfg, "empty_tool_name");
    const CertToolSchema* schema = nullptr;
    if (!schemas.empty()) {
        const auto it = schemas.find(call.name);
        if (it == schemas.end()) return detail::make_fail(cfg, "tool_not_allowed:" + call.name);
        schema = &it->second;
    }
    detail::JsonParser cur{call.raw_arguments_json, 0};
    cur.skip_ws();
    detail::ParsedObj parsed;
    bool dup_key = false;
    if (cur.parse_object(0, &parsed, &dup_key) != detail::JsonKind::Object) {
        const std::string tag = dup_key ? "duplicate_json_key:" : "invalid_json_arguments:";
        return detail::make_fail(cfg, tag + call.name);
    }
    cur.skip_ws();
    if (!cur.eof()) return detail::make_fail(cfg, "trailing_json_arguments:" + call.name);
    if (schema == nullptr) return CertVerdict{true, "ok_tool_call", {}};
    if (std::string err = detail::validate_schema_params(call, *schema, cfg, parsed);
        !err.empty()) {
        return detail::make_fail(cfg, std::move(err));
    }
    return CertVerdict{true, "ok_tool_call", {}};
}

[[nodiscard]] inline CertVerdict verify_completion_span(
    std::string_view visible_text, bool saw_reasoning_close, bool expect_reasoning,
    const std::vector<CertToolCall>& tool_calls,
    const std::unordered_map<std::string, CertToolSchema>& schemas, const CertLoopConfig& cfg) {
    if (cfg.require_closed_reasoning && expect_reasoning && !saw_reasoning_close) {
        return detail::make_fail(cfg, "unclosed_reasoning_block");
    }
    if (cfg.require_non_empty_visible && detail::JsonParser::is_blank(visible_text) &&
        tool_calls.empty()) {
        return detail::make_fail(cfg, "empty_visible_output");
    }
    for (const auto& tc : tool_calls) {
        if (CertVerdict v = verify_tool_call(tc, schemas, cfg); !v.passed) return v;
    }
    return CertVerdict{true, "ok_verified", {}};
}

[[nodiscard]] inline std::string build_cert_diagnostic_prompt(std::string_view reason,
                                                              std::string_view prev_snippet = {}) {
    std::string msg =
        "[CERT-LOOP VERIFIER DIAGNOSTIC] Previous tool call or output failed deterministic "
        "verification (";
    msg.append(reason).append("). ");
    if (!prev_snippet.empty()) {
        msg.append("Previous snippet: ").append(prev_snippet.substr(0, 280u)).push_back('\n');
    }
    msg.append(
        "Either issue a valid schema/policy-compliant tool call OR abstain plainly without "
        "calling any invalid tool.");
    return msg;
}

}  // namespace flash_loop
