#include "conductor/prefixindex/cache_layout.h"

#include <algorithm>
#include <array>
#include <string_view>
#include <vector>

namespace mooncake::conductor::prefixindex {
namespace {

// HF checkpoint basenames used by vLLM, vLLM-Ascend and SGLang. GLM-5.2/5.3
// use DSA/MLA with ordinary logical-prefix semantics; only the Flash variant
// mixes KDA with attention and pooled indexer state.
constexpr std::array<ModelCacheSpec, 10> kModels{{
    {"DeepSeek-V4", false, true, true},
    {"DeepSeek-V4.1-Flash", false, true, true},
    {"GLM-5.2", false, false, false},
    {"GLM-5.3", false, false, false},
    {"GLM-5.3-Flash", true, false, true},
    {"Kimi-K3", true, false, false},
    {"Kimi-K3.1", true, false, false},
    {"Qwen3-Next", true, false, false},
    {"Qwen3.5", true, false, false},
    {"Qwen3.6", true, false, false},
}};

struct ModelAlias {
    std::string_view name;
    size_t model;
};

constexpr std::array<ModelAlias, 13> kAliases{{
    {"deepseekv4", 0},
    {"deepseekv4flash", 0},
    {"deepseekv4pro", 0},
    {"deepseekv41flash", 1},
    {"glm52", 2},
    {"glm53", 3},
    {"glm53flash", 4},
    {"kimik3", 5},
    {"kimik31", 6},
    {"kimik31pro", 6},
    {"qwen3next", 7},
    {"qwen35", 8},
    {"qwen36", 9},
}};

std::string_view ExtractBasename(std::string_view name) {
    while (!name.empty() && (name.back() == '/' || name.back() == '\\'))
        name.remove_suffix(1);
    if (const auto slash = name.find_last_of("/\\");
        slash != std::string_view::npos)
        name.remove_prefix(slash + 1);
    return name;
}

std::string NormalizeModelName(std::string_view name) {
    name = ExtractBasename(name);
    std::string result;
    for (char ch : name) {
        if (ch == '-' || ch == '_' || ch == '.' || ch == ' ') continue;
        result.push_back(ch >= 'A' && ch <= 'Z' ? ch + ('a' - 'A') : ch);
    }
    // Known weight formats preserve the cache algorithm. Arbitrary suffix or
    // substring matching could incorrectly recognize a different model.
    for (auto suffix : {"fp8", "bf16", "w4a8", "w8a8", "nvfp4"}) {
        if (result.ends_with(suffix)) {
            result.resize(result.size() - std::string_view(suffix).size());
            break;
        }
    }
    return result;
}

bool IsParamCountToken(std::string_view token) {
    if (token.size() < 2) return false;
    const char unit = token.back();
    if (unit != 'b' && unit != 'm') return false;
    token.remove_suffix(1);
    if (token.starts_with('a')) token.remove_prefix(1);
    if (token.empty()) return false;
    bool seen_dot = false;
    bool seen_digit_after_dot = false;
    bool seen_digit_before_dot = false;
    bool seen_nonzero_digit = false;
    for (char ch : token) {
        if (ch >= '0' && ch <= '9') {
            if (ch != '0') seen_nonzero_digit = true;
            if (seen_dot) {
                seen_digit_after_dot = true;
            } else {
                seen_digit_before_dot = true;
            }
        } else if (ch == '.' && !seen_dot && seen_digit_before_dot) {
            seen_dot = true;
        } else {
            return false;
        }
    }
    return seen_nonzero_digit && seen_digit_before_dot &&
           (!seen_dot || seen_digit_after_dot);
}

bool IsKnownQwenVariantToken(std::string_view token) {
    if (IsParamCountToken(token)) return true;
    constexpr std::array<std::string_view, 25> kTags{{
        "instruct", "thinking", "base",  "chat",    "coder", "vl",   "omni",
        "plus",     "flash",    "pro",   "max",     "fp8",   "bf16", "fp16",
        "w4a8",     "w8a8",     "w4a16", "w8a16",   "nvfp4", "fp4",  "int4",
        "int8",     "awq",      "gptq",  "dynamic",
    }};
    for (auto tag : kTags) {
        if (token == tag) return true;
    }
    return false;
}

const ModelCacheSpec* FindQwenHybridFamilySpec(std::string_view model_name) {
    const std::string_view basename = ExtractBasename(model_name);
    if (basename.empty()) return nullptr;
    std::string lower;
    lower.reserve(basename.size());
    for (char ch : basename) {
        lower.push_back(ch >= 'A' && ch <= 'Z' ? ch + ('a' - 'A') : ch);
    }
    std::vector<std::string_view> tokens;
    size_t pos = 0;
    while (pos < lower.size()) {
        while (pos < lower.size() &&
               (lower[pos] == '-' || lower[pos] == '_' || lower[pos] == ' ')) {
            ++pos;
        }
        const size_t start = pos;
        while (pos < lower.size() && lower[pos] != '-' && lower[pos] != '_' &&
               lower[pos] != ' ') {
            ++pos;
        }
        if (pos > start) {
            tokens.push_back(
                std::string_view(lower).substr(start, pos - start));
        }
    }
    if (tokens.empty()) return nullptr;

    size_t model_index = kModels.size();
    size_t variant_start = 0;
    if (tokens[0] == "qwen3next") {
        model_index = 7;
        variant_start = 1;
    } else if (tokens.size() >= 2 && tokens[0] == "qwen3" &&
               tokens[1] == "next") {
        model_index = 7;
        variant_start = 2;
    } else if (tokens[0] == "qwen3.5") {
        model_index = 8;
        variant_start = 1;
    } else if (tokens.size() >= 2 && tokens[0] == "qwen3" && tokens[1] == "5") {
        model_index = 8;
        variant_start = 2;
    } else if (tokens[0] == "qwen3.6") {
        model_index = 9;
        variant_start = 1;
    } else if (tokens.size() >= 2 && tokens[0] == "qwen3" && tokens[1] == "6") {
        model_index = 9;
        variant_start = 2;
    } else {
        return nullptr;
    }

    if (variant_start == tokens.size()) return &kModels[model_index];
    // Suffix-bearing Qwen names must include a parameter-count token. This
    // keeps the family heuristic from classifying arbitrary fine-tune or
    // deployment aliases as hybrid checkpoints while still accepting common
    // family/weight variants such as `...-80B-A3B-Instruct` or `...-27B-FP8`.
    bool has_param_count = false;
    for (size_t i = variant_start; i < tokens.size(); ++i) {
        if (!IsKnownQwenVariantToken(tokens[i])) return nullptr;
        if (IsParamCountToken(tokens[i])) has_param_count = true;
    }
    if (!has_param_count) return nullptr;
    return &kModels[model_index];
}

}  // namespace

int64_t RequiredWindowTrailingBlocks(int64_t window_tokens,
                                     int64_t block_tokens) {
    if (window_tokens <= 0 || block_tokens <= 0) return 0;
    const int64_t reachable = window_tokens - 1;
    const int64_t blocks =
        reachable / block_tokens + (reachable % block_tokens != 0);
    return std::max<int64_t>(1, blocks);
}

const ModelCacheSpec* FindModelCacheSpec(std::string_view model_name) {
    const auto name = NormalizeModelName(model_name);
    for (const auto& alias : kAliases) {
        if (alias.name == name) return &kModels[alias.model];
    }
    return FindQwenHybridFamilySpec(model_name);
}

SourceLayout ResolveModelLayout(const common::ServiceConfig& service) {
    const auto* model = FindModelCacheSpec(service.model_name);
    if (!model || !model->RequiresGroupedMatching()) return {};

    auto layout = std::make_shared<CacheLayout>();
    layout->id = std::string(model->name);
    // Registration supplies the actual producer hash unit. Do not synthesize
    // a different hash chain from physical compression ratios or page sizes.
    layout->hash_unit_tokens = service.block_size;
    layout->alignment_tokens = service.block_size;
    const bool sglang = service.hash_profile.strategy == "sglang" ||
                        service.hash_profile.strategy == "sglang_bigram";
    if (sglang)
        layout->hash_domains = {HashDomain::kSglangStorage,
                                HashDomain::kSglangEvent};

    // A model identifies required algorithms, not deployed layer-to-group or
    // shard coverage. vLLM can split one attention type into multiple groups;
    // SGLang pages omit independent state changes; Mooncake keys do not list
    // all required parts/rank namespaces. Observed groups are not an inventory.
    layout->unavailable_reason =
        "existing events do not certify the complete deployed cache-group "
        "and recovery layout";

    SourceLayout result;
    result.layout = std::move(layout);
    switch (service.publisher_kind) {
        case common::PublisherKind::kVllm:
            result.source = LayoutSource::kVllm;
            break;
        case common::PublisherKind::kSglang:
            result.source = LayoutSource::kSglang;
            result.hash_domain = HashDomain::kSglangEvent;
            break;
        case common::PublisherKind::kMooncake:
            result.source = LayoutSource::kMooncake;
            result.hash_domain =
                sglang ? HashDomain::kSglangStorage : HashDomain::kRaw;
            break;
    }
    return result;
}

std::string ValidateCacheLayout(const CacheLayout& layout) {
    if (layout.id.empty() || layout.hash_unit_tokens <= 0 ||
        layout.alignment_tokens <= 0 ||
        layout.alignment_tokens % layout.hash_unit_tokens != 0 ||
        layout.max_records == 0 ||
        (layout.groups.empty() && layout.unavailable_reason.empty()))
        return "invalid cache layout geometry";
    if (layout.hash_domains.empty() ||
        std::set<HashDomain>(layout.hash_domains.begin(),
                             layout.hash_domains.end())
                .size() != layout.hash_domains.size())
        return "empty or duplicate hash domains";
    for (auto domain : layout.hash_domains) {
        if (domain != HashDomain::kRaw &&
            domain != HashDomain::kSglangStorage &&
            domain != HashDomain::kSglangEvent &&
            domain != HashDomain::kSglangDynamo)
            return "unsupported hash domain";
    }
    if (!layout.unavailable_reason.empty()) return "";
    std::set<std::string> ids;
    bool required = false;
    for (const auto& group : layout.groups) {
        if (group.id.empty() || !ids.insert(group.id).second)
            return "duplicate or empty group id";
        if (group.block_tokens <= 0 ||
            group.block_tokens % layout.hash_unit_tokens != 0 ||
            group.alignment_tokens <= 0 ||
            group.alignment_tokens % layout.hash_unit_tokens != 0)
            return "group geometry must align with the producer hash unit";
        if (group.window_tokens < 0 || group.trailing_blocks < 0 ||
            (group.match == MatchPolicy::kWindow) !=
                (group.window_tokens > 0 || group.trailing_blocks > 0))
            return "window groups require window_tokens or trailing_blocks";
        if (group.compression_ratio < 0 ||
            (group.compression_ratio > 0 &&
             (group.block_tokens % group.compression_ratio != 0 ||
              group.alignment_tokens % group.compression_ratio != 0 ||
              layout.alignment_tokens % group.compression_ratio != 0)))
            return "compressed group geometry must align with "
                   "compression_ratio";
        if (group.parts.empty()) return "group parts must not be empty";
        std::set<std::string> parts;
        for (const auto& part : group.parts) {
            if (part.empty() || !parts.insert(part).second)
                return "duplicate or empty part";
        }
        required = required || group.required;
    }
    return required ? "" : "layout has no required groups";
}

std::string ValidateLayoutProfile(const CacheLayout& layout,
                                  const common::ResolvedHashProfile& profile) {
    const bool sglang =
        profile.strategy == "sglang" || profile.strategy == "sglang_bigram";
    for (auto domain : layout.hash_domains) {
        if (sglang == (domain == HashDomain::kRaw))
            return "layout hash domains conflict with the registered hash "
                   "strategy";
    }
    return "";
}

}  // namespace mooncake::conductor::prefixindex
