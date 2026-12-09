// Clean-room Apache-2.0 header-only ThinkGuard runtime primitive (C++20).
// Zero model-specific token IDs, zero CUDA/engine coupling, zero per-token heap allocations.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flash_loop {

enum class ThinkPhase : std::uint8_t { Think = 0, Visible = 1 };
enum class RepMode : std::uint8_t { Think = 0, Prose = 1, Code = 2 };

struct ThinkGuardConfig {
    bool enabled = false;
    std::int32_t open_id = -1;
    std::int32_t close_id = -1;
    std::int32_t eos_id = -1;
    std::int32_t nl2_id = -1;
    std::int32_t tool_open_id = -1;
    std::int32_t tool_close_id = -1;
    std::unordered_set<std::int32_t> eos_ids;
    std::unordered_set<std::int32_t> boundary_ids;
    std::unordered_set<std::int32_t> fence_ids;

    double budget_frac = 0.75;
    std::int32_t abs_max_think = 24576;
    std::int32_t budget_grace = 48;

    float soft_bias_max = 0.0f;
    float soft_firm_bias = 16.0f;
    std::int32_t soft_start_abs = 3584;
    std::int32_t soft_end_abs = 8192;
    std::int32_t soft_firm_abs = 12288;
    double soft_start_frac = 0.25;
    double soft_end_frac = 0.50;
    double soft_firm_frac = 0.68;

    std::size_t long_n = 24;
    std::size_t long_win = 4096;
    std::size_t long_think_k = 4;
    std::size_t long_think_hard_k = 6;
    double long_think_nov_max = 0.58;
    std::size_t long_vis_k = 3;
    std::size_t long_vis_hard_k = 4;
    double long_vis_nov_max = 0.58;

    std::size_t short_n = 10;
    std::size_t short_win = 512;
    std::size_t short_think_k = 8;
    std::size_t short_vis_k = 6;
    double short_novelty_max = 0.45;
    std::size_t short_hard_k = 12;
    double short_hard_nov_max = 0.65;

    std::size_t code_long_n = 64;
    std::size_t code_long_win = 2048;
    std::size_t code_long_k = 6;
    double code_novelty_max = 0.25;
    std::size_t code_periodic_reps = 12;
    std::size_t code_periodic_p1_reps = 64;

    [[nodiscard]] bool is_stop_token(std::int32_t tok) const noexcept {
        return tok >= 0 && (tok == eos_id || eos_ids.contains(tok));
    }
};

namespace detail {

inline constexpr std::size_t kRingCap = 4096;
inline constexpr std::size_t kRingMask = kRingCap - 1u;
inline constexpr std::size_t kShortCap = 1024;

// Zero-allocation sliding-window hash table backed by a fixed ring of Cap nodes.
template <std::size_t Cap, std::size_t Buckets>
struct RingHashTable {
    static constexpr std::uint16_t kNull = 0xFFFFu;
    struct Node {
        std::uint64_t key = 0;
        std::uint32_t pos = 0;
        std::uint16_t prev = kNull;
        std::uint16_t gen = 0;
    };
    std::array<std::uint16_t, Buckets> head{};
    std::array<Node, Cap> nodes{};
    std::uint16_t gen = 1;

    RingHashTable() noexcept { head.fill(kNull); }
    void reset() noexcept {
        if (++gen != 0u) return;
        gen = 1;
        head.fill(kNull);
        for (auto& nd : nodes) nd.gen = 0;
    }
    [[nodiscard]] bool valid_link(std::uint16_t idx, std::size_t bkt,
                                  std::uint32_t bound) const noexcept {
        return idx != kNull && nodes[idx].gen == gen && nodes[idx].pos < bound &&
               (static_cast<std::size_t>(nodes[idx].key) & (Buckets - 1u)) == bkt;
    }
    [[nodiscard]] std::uint32_t record(std::uint64_t key, std::uint32_t t, std::uint32_t win,
                                       std::uint32_t n) noexcept {
        const std::uint32_t ew = std::min<std::uint32_t>(win, static_cast<std::uint32_t>(Cap));
        const std::uint32_t cutoff = (t >= ew) ? (t - ew) : 0u;
        const std::size_t bkt = static_cast<std::size_t>(key) & (Buckets - 1u);
        std::uint32_t count = 0;
        std::uint32_t last_seen = t;
        std::uint32_t last_match = 0;
        bool has_last = false;
        for (std::uint16_t cur = head[bkt]; valid_link(cur, bkt, last_seen);) {
            const Node& nd = nodes[cur];
            if (nd.pos < cutoff) break;
            last_seen = nd.pos;
            cur = nd.prev;
            if (nd.key != key) continue;
            if (!has_last) last_match = nd.pos;
            has_last = true;
            ++count;
        }
        if (has_last && (t - last_match) < n) return 0u;
        const std::uint16_t h = head[bkt];
        const std::uint16_t prev = (valid_link(h, bkt, t) && (t - nodes[h].pos) < Cap) ? h : kNull;
        const auto slot = static_cast<std::uint16_t>(t & (Cap - 1u));
        nodes[slot] = Node{key, t, prev, gen};
        head[bkt] = slot;
        return count + 1u;
    }
};

class PhaseWindow {
public:
    PhaseWindow() = default;
    PhaseWindow(PhaseWindow&&) noexcept = default;
    PhaseWindow& operator=(PhaseWindow&&) noexcept = default;
    PhaseWindow(const PhaseWindow& o)
        : pos_(o.pos_),
          store_(o.store_ != nullptr ? std::make_unique<Storage>(*o.store_) : nullptr) {}
    PhaseWindow& operator=(const PhaseWindow& o) {
        if (this != &o) *this = PhaseWindow(o);
        return *this;
    }
    void reset() noexcept {
        pos_ = 0;
        if (store_ == nullptr) return;
        store_->long_tab.reset();
        store_->short_tab.reset();
    }
    [[nodiscard]] std::string push_and_check(const std::int32_t* tokens, std::size_t count,
                                             RepMode mode, const ThinkGuardConfig& cfg) {
        if (count == 0u) return {};
        if (store_ == nullptr) store_ = std::make_unique<Storage>();
        const Rules r = make_rules(mode, cfg);
        std::string triggered;
        for (std::size_t i = 0; i < count; ++i) {
            const auto t = static_cast<std::uint32_t>(pos_);
            store_->ring[pos_++ & kRingMask] = tokens[i];
            if (std::string hit = check_step(t, r); triggered.empty() && !hit.empty()) {
                triggered = std::move(hit);
            }
        }
        return triggered;
    }

private:
    struct Storage {
        std::array<std::int32_t, kRingCap> ring{};
        RingHashTable<kRingCap, kRingCap> long_tab;
        RingHashTable<kShortCap, kShortCap> short_tab;
    };
    struct Scale {
        std::size_t n = 0;
        std::size_t win = 0;
        std::size_t soft_k = 0;
        std::size_t hard_k = std::numeric_limits<std::size_t>::max();
        double soft_nov = 0.0;
        double hard_nov = 2.0;
        const char* soft_tag = "";
        const char* hard_tag = "";
    };
    struct Rules {
        Scale lng;
        Scale sht;
        std::size_t p_reps = 0;
        std::size_t p_p1 = 0;
        std::size_t p_span = 0;
        const char* p_tag = "";
    };

    [[nodiscard]] static Rules make_rules(RepMode mode, const ThinkGuardConfig& c) noexcept {
        if (mode == RepMode::Code) {
            return {{c.code_long_n, c.code_long_win, c.code_long_k,
                     std::numeric_limits<std::size_t>::max(), c.code_novelty_max, 0.0,
                     "code_long_n", ""},
                    {},
                    c.code_periodic_reps,
                    c.code_periodic_p1_reps,
                    128u,
                    "code_periodic_p"};
        }
        const bool th = (mode == RepMode::Think);
        return {{c.long_n, c.long_win, th ? c.long_think_k : c.long_vis_k,
                 th ? c.long_think_hard_k : c.long_vis_hard_k,
                 th ? c.long_think_nov_max : c.long_vis_nov_max, 2.0, "long_lownov_n", "long_n"},
                {c.short_n, c.short_win, th ? c.short_think_k : c.short_vis_k,
                 th ? (c.short_hard_k + 4u) : c.short_hard_k, c.short_novelty_max,
                 c.short_hard_nov_max, "short_lownov_n", "short_hard_n"},
                th ? 8u : 6u,
                32u,
                64u,
                "periodic_p"};
    }
    [[nodiscard]] std::int32_t ring_back(std::size_t k) const noexcept {
        return store_->ring[(pos_ - 1u - k) & kRingMask];
    }
    [[nodiscard]] std::uint64_t hash_ngram(std::size_t start, std::size_t n) const noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(store_->ring[(start + i) & kRingMask]));
            h = (h ^ v) * 1099511628211ULL;
        }
        h = (h ^ (h >> 33u)) * 0xff51afd7ed558ccdULL;
        return h ^ (h >> 33u);
    }
    [[nodiscard]] double novelty_ratio() const noexcept {
        const std::size_t n = std::min<std::size_t>(pos_, 256u);
        if (n < 64u) return 1.0;
        const std::size_t total = n - 7u;
        std::array<std::uint64_t, 512> keys{};
        std::array<std::uint8_t, 512> used{};
        std::size_t uniq = 0;
        for (std::size_t i = 0; i < total; ++i) {
            const std::uint64_t h = hash_ngram(pos_ - n + i, 8u);
            std::size_t slot = static_cast<std::size_t>(h) & 511u;
            while (used[slot] != 0u && keys[slot] != h) slot = (slot + 1u) & 511u;
            if (used[slot] == 0u) {
                used[slot] = 1u;
                keys[slot] = h;
                ++uniq;
            }
        }
        return static_cast<double>(uniq) / static_cast<double>(total);
    }
    [[nodiscard]] bool matches_period(std::size_t p, std::size_t reps) const noexcept {
        for (std::size_t k = 1u; k < reps; ++k) {
            for (std::size_t j = 0; j < p; ++j)
                if (ring_back(k * p + j) != ring_back(j)) return false;
        }
        return true;
    }
    [[nodiscard]] std::size_t tail_periodic(std::size_t min_reps, std::size_t min_p1,
                                            std::size_t min_span) const noexcept {
        const std::size_t avail = std::min<std::size_t>(pos_, kRingCap);
        if (avail < std::max(min_reps * 2u, min_span)) return 0u;
        const std::size_t r1 = std::max(min_p1, min_span);
        if (avail >= r1 && matches_period(1u, r1)) return 1u;
        const std::size_t max_p = std::min<std::size_t>(64u, avail / min_reps);
        const std::int32_t last = ring_back(0u);
        for (std::size_t p = 2u; p <= max_p; ++p) {
            if (ring_back(p) != last) continue;
            const std::size_t reps = std::max(min_reps, (min_span + p - 1u) / p);
            if (avail >= p * reps && matches_period(p, reps)) return p;
        }
        return 0u;
    }
    template <typename Tab>
    [[nodiscard]] std::string check_scale(Tab& tab, std::uint32_t t, const Scale& s) {
        if (s.n == 0u || std::min<std::size_t>(pos_, kRingCap) < s.n) return {};
        const std::uint32_t cnt =
            tab.record(hash_ngram(pos_ - s.n, s.n), t, static_cast<std::uint32_t>(s.win),
                       static_cast<std::uint32_t>(s.n));
        if (cnt >= s.hard_k && (s.hard_nov > 1.0 || novelty_ratio() < s.hard_nov)) {
            return std::string(s.hard_tag) + std::to_string(s.n) + "_k" + std::to_string(cnt);
        }
        if (cnt >= s.soft_k && novelty_ratio() < s.soft_nov) {
            return std::string(s.soft_tag) + std::to_string(s.n) + "_k" + std::to_string(cnt);
        }
        return {};
    }
    [[nodiscard]] std::string check_step(std::uint32_t t, const Rules& r) {
        if (std::string h = check_scale(store_->long_tab, t, r.lng); !h.empty()) return h;
        if (std::string h = check_scale(store_->short_tab, t, r.sht); !h.empty()) return h;
        const std::size_t p = (pos_ >= r.p_span) ? tail_periodic(r.p_reps, r.p_p1, r.p_span) : 0u;
        return (p > 0u) ? (std::string(r.p_tag) + std::to_string(p)) : std::string{};
    }

    std::size_t pos_ = 0;
    std::unique_ptr<Storage> store_;
};

}  // namespace detail

struct ThinkGuardState {
    ThinkPhase phase = ThinkPhase::Visible;
    bool forced_close = false;
    bool stopped = false;
    bool in_tool_call = false;
    bool in_code_fence = false;
    bool rescued_post_close = false;
    std::int32_t think_tokens = 0;
    std::int32_t vis_tokens = 0;
    std::int32_t total_out_tokens = 0;
    detail::PhaseWindow win;

    [[nodiscard]] static ThinkGuardState from_prompt(const std::int32_t* prompt_ids, std::size_t n,
                                                     std::int32_t open_id, std::int32_t close_id) {
        ThinkGuardState st;
        if (open_id < 0 && close_id < 0) return st;
        std::int64_t lo = -1;
        std::int64_t lc = -1;
        for (std::size_t i = (n > 32u) ? (n - 32u) : 0u; i < n; ++i) {
            if (open_id >= 0 && prompt_ids[i] == open_id)
                lo = static_cast<std::int64_t>(i);
            else if (close_id >= 0 && prompt_ids[i] == close_id)
                lc = static_cast<std::int64_t>(i);
        }
        st.phase = (lo > lc) ? ThinkPhase::Think : ThinkPhase::Visible;
        return st;
    }
};

struct ThinkGuardAction {
    std::vector<std::int32_t> tokens;
    bool rewritten = false;
    std::string event;
    std::string reason;
    std::string context;
};

class ThinkGuard {
public:
    explicit ThinkGuard(ThinkGuardConfig cfg = {}) : cfg_(std::move(cfg)) {}
    [[nodiscard]] const ThinkGuardConfig& config() const noexcept { return cfg_; }

    // Two-stage smooth progressive </think> logit ramp, strictly monotone in max_new_tokens.
    [[nodiscard]] float close_bias(const ThinkGuardState& st, std::int32_t max_new_tokens,
                                   bool ignore_eos = false) const noexcept {
        if (!cfg_.enabled || cfg_.soft_bias_max <= 0.0f || ignore_eos ||
            st.phase != ThinkPhase::Think) {
            return 0.0f;
        }
        auto bnd = [max_new_tokens](std::int32_t abs_v, double f) noexcept {
            return (max_new_tokens <= 0)
                       ? abs_v
                       : std::min(abs_v, static_cast<std::int32_t>(f * max_new_tokens));
        };
        const std::int32_t ts = bnd(cfg_.soft_start_abs, cfg_.soft_start_frac);
        const std::int32_t tm = std::max(bnd(cfg_.soft_end_abs, cfg_.soft_end_frac), ts + 1);
        const std::int32_t tf = std::max(bnd(cfg_.soft_firm_abs, cfg_.soft_firm_frac), tm + 1);
        if (st.think_tokens < ts) return 0.0f;
        if (st.think_tokens <= tm) {
            return (static_cast<float>(st.think_tokens - ts) / static_cast<float>(tm - ts)) *
                   cfg_.soft_bias_max;
        }
        const float firm = std::max(cfg_.soft_bias_max, cfg_.soft_firm_bias);
        const float frac =
            std::min(1.0f, static_cast<float>(st.think_tokens - tm) / static_cast<float>(tf - tm));
        return cfg_.soft_bias_max + frac * (firm - cfg_.soft_bias_max);
    }

    [[nodiscard]] ThinkGuardAction step(ThinkGuardState& st,
                                        const std::vector<std::int32_t>& emitted,
                                        std::int32_t max_new_tokens = 0,
                                        bool ignore_eos = false) const {
        return step(st, emitted.data(), emitted.size(), max_new_tokens, ignore_eos);
    }
    [[nodiscard]] ThinkGuardAction step(ThinkGuardState& st, const std::int32_t* emitted,
                                        std::size_t count, std::int32_t max_new_tokens = 0,
                                        bool ignore_eos = false) const {
        ThinkGuardAction act;
        step_into(st, emitted, count, act, max_new_tokens, ignore_eos);
        return act;
    }
    void step_into(ThinkGuardState& st, const std::int32_t* emitted, std::size_t count,
                   ThinkGuardAction& act, std::int32_t max_new_tokens = 0,
                   bool ignore_eos = false) const {
        act.rewritten = false;
        act.event.clear();
        act.reason.clear();
        act.context.clear();
        act.tokens.assign(emitted, emitted + count);
        if (!cfg_.enabled || count == 0u || st.stopped) return;
        if (st.total_out_tokens == 0 && cfg_.open_id >= 0 &&
            std::find(emitted, emitted + count, cfg_.open_id) != emitted + count) {
            st.phase = ThinkPhase::Think;
        }
        st.total_out_tokens += static_cast<std::int32_t>(count);
        StepCtx ctx{st, act, max_new_tokens, ignore_eos};
        if (st.phase == ThinkPhase::Visible) return handle_visible(ctx, emitted, count);
        const auto* ci = (cfg_.close_id >= 0) ? std::find(emitted, emitted + count, cfg_.close_id)
                                              : emitted + count;
        if (ci == emitted + count) return handle_think(ctx, emitted, count);
        const auto idx = static_cast<std::size_t>(ci - emitted);
        st.think_tokens += static_cast<std::int32_t>(idx + 1u);
        enter_visible(st, false);
        if (const std::size_t tail = count - (idx + 1u); tail > 0u) {
            handle_visible(ctx, emitted + idx + 1u, tail);
        }
    }

private:
    enum class Delim : std::uint8_t { None, ToolOpen, ToolClose, Fence };
    struct StepCtx {
        ThinkGuardState& st;
        ThinkGuardAction& act;
        std::int32_t max_new = 0;
        bool ignore_eos = false;
    };

    static void enter_visible(ThinkGuardState& st, bool forced) noexcept {
        st.phase = ThinkPhase::Visible;
        if (forced) st.forced_close = true;
        st.in_tool_call = false;
        st.in_code_fence = false;
        st.win.reset();
    }
    static void set_rewrite(ThinkGuardAction& act, std::int32_t tok, const char* ev,
                            std::string reason, const char* ctx) {
        if (tok >= 0) {
            act.tokens.back() = tok;
            act.rewritten = true;
        }
        act.event = ev;
        act.reason = std::move(reason);
        act.context = ctx;
    }
    [[nodiscard]] bool has_room(const StepCtx& c) const noexcept {
        return c.max_new == 0 || (c.max_new - c.st.total_out_tokens) >= 64;
    }
    [[nodiscard]] std::size_t find_stop(const std::int32_t* toks, std::size_t n,
                                        bool ignore_eos) const noexcept {
        if (ignore_eos) return n;
        for (std::size_t i = 0; i < n; ++i)
            if (cfg_.is_stop_token(toks[i])) return i;
        return n;
    }
    [[nodiscard]] bool budget_exceeded(const StepCtx& c, std::int32_t last) const noexcept {
        const bool bnd = cfg_.boundary_ids.contains(last);
        if (c.max_new >= 64) {
            const std::int32_t b = std::min(
                std::max<std::int32_t>(32, static_cast<std::int32_t>(cfg_.budget_frac * c.max_new)),
                cfg_.abs_max_think);
            return c.st.total_out_tokens >= b &&
                   (bnd || c.st.total_out_tokens >= b + cfg_.budget_grace ||
                    (c.max_new - c.st.total_out_tokens) <= 64);
        }
        return c.st.think_tokens >= cfg_.abs_max_think &&
               (bnd || c.st.think_tokens >= cfg_.abs_max_think + cfg_.budget_grace);
    }
    void handle_think(StepCtx& c, const std::int32_t* toks, std::size_t n) const {
        c.st.think_tokens += static_cast<std::int32_t>(n);
        const bool has_stop = find_stop(toks, n, c.ignore_eos) < n;
        if (has_stop && !c.st.forced_close && cfg_.close_id >= 0 && c.st.think_tokens >= 64 &&
            has_room(c)) {
            set_rewrite(c.act, cfg_.close_id, "premature_eos",
                        "premature_eos_at_" + std::to_string(c.st.total_out_tokens), "think");
            enter_visible(c.st, true);
            return;
        }
        const bool b_hit = budget_exceeded(c, toks[n - 1u]);
        const std::string rep = c.st.win.push_and_check(toks, n, RepMode::Think, cfg_);
        if ((b_hit || !rep.empty()) && cfg_.close_id >= 0 && (!has_stop || !c.st.forced_close)) {
            set_rewrite(c.act, cfg_.close_id, rep.empty() ? "budget" : "think_rep",
                        rep.empty() ? ("budget(out=" + std::to_string(c.st.total_out_tokens) +
                                       ",max=" + std::to_string(c.max_new) + ")")
                                    : rep,
                        "think");
            enter_visible(c.st, true);
            return;
        }
        if (has_stop) c.st.stopped = true;
    }
    void handle_visible(StepCtx& c, const std::int32_t* toks, std::size_t n) const {
        const std::size_t stop_idx = find_stop(toks, n, c.ignore_eos);
        if (stop_idx > 0u) {
            c.st.vis_tokens += static_cast<std::int32_t>(stop_idx);
            auto [rep, ctx] = push_visible(c.st, toks, stop_idx);
            if (!rep.empty()) {
                set_rewrite(c.act, c.ignore_eos ? -1 : cfg_.eos_id, "visible_rep", std::move(rep),
                            ctx.c_str());
                if (!c.ignore_eos) c.st.stopped = true;
                return;
            }
        }
        if (stop_idx >= n) return;
        if (stop_idx == n - 1u && c.st.forced_close && !c.st.rescued_post_close &&
            cfg_.nl2_id >= 0 && (c.st.vis_tokens + 1) <= 8 && has_room(c)) {
            set_rewrite(c.act, cfg_.nl2_id, "post_close_eos",
                        "post_close_eos_at_" + std::to_string(c.st.total_out_tokens), "visible");
            c.st.rescued_post_close = true;
            c.st.vis_tokens += 1;
            return;
        }
        c.st.stopped = true;
    }
    [[nodiscard]] static std::pair<RepMode, const char*> vis_mode(
        const ThinkGuardState& s) noexcept {
        if (s.in_tool_call) return {RepMode::Code, "tool_call"};
        if (s.in_code_fence) return {RepMode::Code, "code_fence"};
        return {RepMode::Prose, "prose"};
    }
    [[nodiscard]] Delim classify_delim(const ThinkGuardState& s, std::int32_t t) const noexcept {
        if (cfg_.tool_open_id >= 0 && t == cfg_.tool_open_id && !s.in_tool_call)
            return Delim::ToolOpen;
        if (cfg_.tool_close_id >= 0 && t == cfg_.tool_close_id && s.in_tool_call)
            return Delim::ToolClose;
        return (!s.in_tool_call && cfg_.fence_ids.contains(t)) ? Delim::Fence : Delim::None;
    }
    [[nodiscard]] std::pair<std::string, std::string> push_visible(ThinkGuardState& st,
                                                                   const std::int32_t* tokens,
                                                                   std::size_t n) const {
        std::size_t seg = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const Delim d = classify_delim(st, tokens[i]);
            if (d == Delim::None) continue;
            const auto [m, ctx] = vis_mode(st);
            if (std::string r = st.win.push_and_check(tokens + seg, i - seg, m, cfg_); !r.empty()) {
                return {std::move(r), ctx};
            }
            if (d == Delim::Fence)
                st.in_code_fence = !st.in_code_fence;
            else {
                st.in_tool_call = (d == Delim::ToolOpen);
                st.in_code_fence = false;
            }
            st.win.reset();
            seg = i + 1u;
        }
        const auto [m, ctx] = vis_mode(st);
        return {st.win.push_and_check(tokens + seg, n - seg, m, cfg_), ctx};
    }

    ThinkGuardConfig cfg_;
};

}  // namespace flash_loop
