#include "model_catalog.hpp"
#include "model_family.hpp"
#include "../models/qwen4/ht_config.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

namespace mi {
namespace {
namespace fs = std::filesystem;
using std::string;
using Shape = std::vector<int64_t>;

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// Permit local files and the conventional Hugging Face snapshots/<rev> -> blobs layout.
bool model_file(const fs::path& path) {
    if (!fs::is_regular_file(path)) return false;
    if (!fs::is_symlink(path)) return true;
    const auto dir = fs::canonical(path.parent_path());
    const auto target = fs::canonical(path).parent_path();
    return target == dir || (dir.parent_path().filename() == "snapshots" &&
                             target == dir.parent_path().parent_path() / "blobs");
}

// The Metal store mmaps the payload. Inspection reads just bounded JSON, even for multi-GB shards.
Json read_metadata(const fs::path& path, int64_t* payload = nullptr) {
    require(model_file(path), "catalog: expected a regular metadata or shard file");
    const auto size = fs::file_size(path);
    std::ifstream file;
    file.rdbuf()->pubsetbuf(nullptr, 0);
    file.open(path, std::ios::binary);
    uint64_t length = size;
    if (payload) {
        unsigned char prefix[8];
        require(bool(file.read(reinterpret_cast<char*>(prefix), 8)), "catalog: truncated shard prefix");
        length = 0;
        for (int i = 0; i < 8; ++i) length |= uint64_t(prefix[i]) << (8 * i);
        require(size > 8 && length < size - 8 && size <= INT64_MAX, "catalog: invalid shard length");
        *payload = static_cast<int64_t>(size - 8 - length);
    }
    require(length && length <= 64 * 1024 * 1024, "catalog: invalid metadata size");
    string bytes(length, '\0');
    require(bool(file.read(bytes.data(), length)), "catalog: truncated metadata");
    require(!payload || bytes.front() == '{', "catalog: invalid safetensors header");
    Json result = JsonParser(bytes, JsonParser::DEFAULT_MAX_VALUES, true).parse();
    require(result.is_object(), "catalog: expected JSON object");
    return result;
}

Json optional_json(const fs::path& path) {
    return fs::exists(fs::symlink_status(path)) ? read_metadata(path) : Json();
}

enum class Inventory { Strict, LocalMixed };

std::vector<string> locate(const fs::path& dir, const Json& index, Inventory inventory) {
    const auto& map = index["weight_map"];
    std::set<string> expected;
    if (!index.is_null()) {
        require(!map.as_object().empty(), "catalog: empty weight_map");
        for (const auto& [key, name] : map.as_object()) {
            require(!key.empty() && !name.as_string().empty(), "catalog: invalid index entry");
            expected.insert(name.as_string());
        }
    }
    // Never construct a path from the index. Match it against direct children only.
    std::set<string> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() != ".safetensors") continue;
        const auto name = entry.path().filename().string();
        // The local Metal loader follows weight_map and ignores separate draft weights.
        // Without an index it scans every non-MTP shard. Research catalogs stay exact.
        if (inventory == Inventory::LocalMixed &&
            (index.is_null() ? name.find("mtp") != string::npos : !expected.contains(name))) continue;
        if ((name == "model-mtp.safetensors" || name == "mtp.safetensors") && !expected.contains(name)) continue;
        require(model_file(entry.path()), "catalog: invalid shard file");
        files.insert(name);
    }
    require(!files.empty(), "catalog: missing weights");
    require(index.is_null() ? (inventory == Inventory::LocalMixed || files.size() == 1) : files == expected,
            "catalog: shard list mismatch");
    return {files.begin(), files.end()};
}

struct Tensor {
    string dtype;
    Shape shape;
};
using Tensors = std::map<string, Tensor>;

int width(const string& dtype) {
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "U8" || dtype == "I8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    throw std::runtime_error("catalog: unsupported tensor dtype");
}

Tensors scan(const fs::path& dir, Json::Object& out, Inventory inventory) {
    const auto index = optional_json(dir / "model.safetensors.index.json");
    const auto files = locate(dir, index, inventory);
    const auto& map = index["weight_map"];
    Tensors all;
    Json::Object dtypes;
    int64_t total = 0;
    for (const auto& file : files) {
        int64_t size;
        const auto header = read_metadata(dir / file, &size);
        std::vector<std::pair<int64_t, int64_t>> spans;
        for (const auto& [key, meta] : header.as_object()) {
            if (key == "__metadata__") {
                require(meta.is_object(), "catalog: invalid shard metadata");
                for (const auto& field : meta.as_object())
                    require(field.second.is_string(), "catalog: invalid shard metadata value");
                continue;
            }
            require(!key.empty() && key.find('\0') == string::npos && (index.is_null() || map[key].as_string() == file),
                    "catalog: invalid tensor name or shard assignment");
            const auto& range = meta["data_offsets"].as_array();
            require(range.size() == 2 && range[0].is_int() && range[1].is_int(), "catalog: invalid data offsets");
            const auto start = range[0].as_int(), end = range[1].as_int();
            require(start >= 0 && start <= end && end <= size, "catalog: tensor extent outside shard");
            const auto& shape = meta["shape"];
            require(shape.is_array() && shape.as_array().size() <= 16, "catalog: invalid tensor rank");
            Tensor tensor{meta["dtype"].as_string(), {}};
            int64_t bytes = width(tensor.dtype);
            for (const auto& dim : shape.as_array()) {
                const auto d = dim.as_int();
                require(dim.is_int() && d >= 0 && (!d || bytes <= INT64_MAX / d), "catalog: invalid tensor shape");
                bytes *= d;
                tensor.shape.push_back(d);
            }
            require(bytes == end - start, "catalog: tensor byte size mismatch");
            spans.emplace_back(start, end);
            auto& count = dtypes[tensor.dtype];
            count = count.as_int() + 1;
            require(all.emplace(key, std::move(tensor)).second, "catalog: duplicate tensor");
        }
        std::sort(spans.begin(), spans.end());
        int64_t cursor = 0;
        for (auto [start, end] : spans) {
            require(cursor == start, "catalog: gap or overlap in shard");
            cursor = end;
        }
        require(cursor == size && total <= INT64_MAX - size, "catalog: invalid payload length");
        total += size;
    }
    require(index.is_null() || map.as_object().size() == all.size(), "catalog: incomplete tensor index");
    const auto& declared = index["metadata"]["total_size"];
    require(declared.is_null() || (declared.is_int() && declared.as_int() == total), "catalog: wrong index total_size");
    out["shard_count"] = static_cast<int64_t>(files.size());
    out["indexed"] = !index.is_null();
    out["tensor_count"] = static_cast<int64_t>(all.size());
    out["tensor_bytes"] = total;
    out["dtypes"] = std::move(dtypes);
    return all;
}

string family_for(const string& type) {
    return string(model_family(type).config);
}

bool uses_code(const Json& cfg) {
    return !cfg["auto_map"].is_null() || !cfg["model_file"].is_null();
}

int64_t modalities(const Json& cfg, const Tensors& tensors, Json::Object& out) {
    int64_t vision = 0, audio = 0, text = 0, mtp = 0;
    for (const auto& [name, _] : tensors) {
        std::string_view key(name);
        if (key.starts_with("model.")) key.remove_prefix(6);
        if (key.starts_with("vision_tower.") || key.starts_with("visual.") || key.starts_with("embed_vision.") ||
            key.starts_with("vision_model.") || key.starts_with("multi_modal_projector.")) ++vision;
        else if (key.starts_with("audio_tower.") || key.starts_with("embed_audio.") || key.starts_with("audio_model."))
            ++audio;
        else if (key.starts_with("mtp.")) ++mtp;
        else ++text;
    }
    Json::Object m;
    m["text_tensors"] = text;
    m["mtp_tensors"] = mtp;
    m["vision_tensors"] = vision;
    m["audio_tensors"] = audio;
    m["vision_config"] = cfg["vision_config"].is_object();
    m["audio_config"] = cfg["audio_config"].is_object();
    out["modalities"] = std::move(m);
    return text;
}

bool matches(const Tensors& tensors, const string& name, const Shape& shape, const string& type) {
    auto it = tensors.find(name);
    return it != tensors.end() && it->second.shape == shape && it->second.dtype == type;
}

// This backend implements one export. Reject extra computation settings, including
// alternate RoPE spellings, instead of silently preferring one of two definitions.
bool only_gemma_fields(const Json& obj, std::initializer_list<std::string_view> allowed) {
    if (!obj.is_object()) return false;
    for (const auto& [key, _] : obj.as_object())
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) return false;
    return true;
}

bool gemma_e2b_config(const Json& cfg, const Json& gen) {
    const auto& t = cfg["text_config"];
    if (!only_gemma_fields(cfg, {"model_type", "architectures", "text_config", "audio_config", "vision_config",
                                 "dtype", "tie_word_embeddings", "transformers_version", "initializer_range",
                                 "audio_token_id", "boa_token_id", "boi_token_id", "eoa_token_id", "eoa_token_index",
                                 "eoi_token_id", "image_token_id", "video_token_id", "vision_soft_tokens_per_image",
                                 "eos_token_id"}) ||
        !only_gemma_fields(t, {"model_type", "dtype", "bos_token_id", "eos_token_id", "pad_token_id",
                               "num_hidden_layers", "hidden_size", "hidden_size_per_layer_input", "num_attention_heads",
                               "head_dim", "global_head_dim", "attention_bias", "attention_dropout", "attention_k_eq_v",
                               "use_bidirectional_attention", "layer_types", "sliding_window", "num_kv_shared_layers",
                               "num_key_value_heads", "num_global_key_value_heads", "rope_parameters",
                               "max_position_embeddings", "intermediate_size", "use_double_wide_mlp",
                               "hidden_activation", "rms_norm_eps", "initializer_range", "final_logit_softcapping",
                               "use_cache",
                               "vocab_size", "vocab_size_per_layer_input", "tie_word_embeddings", "enable_moe_block",
                               "expert_intermediate_size", "moe_intermediate_size", "num_experts", "top_k_experts"}) ||
        !only_gemma_fields(gen, {"bos_token_id", "pad_token_id", "eos_token_id", "do_sample", "temperature",
                                 "top_k", "top_p", "transformers_version"}))
        return false;
    auto integer = [](const Json& v, int i) { return v.is_int() && v.as_int() == i; };
    auto stops = [&](const Json& v) {
        return v.as_array().size() == 3 && integer(v[0], 1) && integer(v[1], 106) && integer(v[2], 50);
    };
    if (cfg["model_type"].as_string() != "gemma4" || cfg["architectures"].as_array().size() != 1 ||
        cfg["architectures"][0].as_string() != "Gemma4ForConditionalGeneration" ||
        !cfg["tie_word_embeddings"].as_bool() || cfg["dtype"].as_string() != "bfloat16" ||
        t["dtype"].as_string() != "bfloat16" || !stops(cfg["eos_token_id"]) || !stops(gen["eos_token_id"]) ||
        !integer(gen["bos_token_id"], 2) || !integer(gen["pad_token_id"], 0))
        return false;
    static constexpr std::pair<const char*, int> media_ids[] = {
        {"boi_token_id", 255999}, {"boa_token_id", 256000}, {"image_token_id", 258880}, {"audio_token_id", 258881},
        {"eoi_token_id", 258882}, {"eoa_token_id", 258883}, {"eoa_token_index", 258883}, {"video_token_id", 258884}};
    for (const auto& [key, id] : media_ids)
        if (cfg.contains(key) && !integer(cfg[key], id)) return false;
    for (auto key : {"num_global_key_value_heads", "use_bidirectional_attention", "num_experts", "top_k_experts",
                     "expert_intermediate_size", "moe_intermediate_size"})
        if (!t[key].is_null()) return false;
    const auto& rope = t["rope_parameters"];
    const auto& full = rope["full_attention"];
    const auto& sliding = rope["sliding_attention"];
    auto eq = [&](const char* key, int i) { return integer(t[key], i); };
    if (t["model_type"].as_string() != "gemma4_text" || !eq("bos_token_id", 2) || !eq("pad_token_id", 0) ||
        !eq("eos_token_id", 1) || !t["use_cache"].as_bool() || t["attention_dropout"].as_double(-1) != 0 ||
        !eq("hidden_size", 1536) || !eq("num_hidden_layers", 35) || !eq("num_kv_shared_layers", 20) ||
        !eq("num_attention_heads", 8) || !eq("num_key_value_heads", 1) || !eq("head_dim", 256) ||
        !eq("global_head_dim", 512) || !eq("hidden_size_per_layer_input", 256) || !eq("intermediate_size", 6144) ||
        !eq("sliding_window", 512) || !eq("max_position_embeddings", 131072) || !eq("vocab_size", 262144) ||
        !eq("vocab_size_per_layer_input", 262144) || !t["tie_word_embeddings"].as_bool() ||
        !t["use_double_wide_mlp"].as_bool() || t["enable_moe_block"].as_bool(true) ||
        t["attention_k_eq_v"].as_bool(true) || t["attention_bias"].as_bool(true) ||
        t["hidden_activation"].as_string() != "gelu_pytorch_tanh" || t["rms_norm_eps"].as_double() != 1e-6 ||
        t["final_logit_softcapping"].as_double() != 30 || t["layer_types"].as_array().size() != 35 ||
        rope.as_object().size() != 2 || full.as_object().size() != 3 || sliding.as_object().size() != 2 ||
        full["rope_type"].as_string() != "proportional" || full["rope_theta"].as_double() != 1e6 ||
        full["partial_rotary_factor"].as_double() != 0.25 || sliding["rope_type"].as_string() != "default" ||
        sliding["rope_theta"].as_double() != 1e4)
        return false;
    for (int i = 0; i < 35; ++i)
        if (t["layer_types"][i].as_string() != (i % 5 == 4 ? "full_attention" : "sliding_attention")) return false;
    return true;
}

bool gemma_e2b_controls(const Json& cfg, const Json& tok) {
    // Processor metadata can coexist with a text tokenizer. Check control
    // semantics, not the presence of optional audio/image aliases or a schema.
    static const std::map<string, string> roles = {
        {"pad_token", "<pad>"}, {"sot_token", "<|turn>"}, {"eot_token", "<turn|>"},
        {"soc_token", "<|channel>"}, {"eoc_token", "<channel|>"}, {"think_token", "<|think|>"},
        {"str_token", "<|tool_response>"}, {"etr_token", "<tool_response|>"},
        {"bos_token", "<bos>"}, {"eos_token", "<eos>"}, {"unk_token", "<unk>"}};
    const auto& aliases = cfg["model_specific_special_tokens"];
    if (!aliases.is_null() && !aliases.is_object()) return false;
    for (const auto* source : {&cfg, &aliases})
        for (const auto& [role, marker] : roles)
            if (source->contains(role) && (*source)[role].as_string() != marker) return false;
    if ((cfg.contains("backend") && cfg["backend"].as_string() != "tokenizers") ||
        cfg["add_bos_token"].as_bool() || cfg["add_eos_token"].as_bool() ||
        cfg["clean_up_tokenization_spaces"].as_bool() || !cfg["added_tokens_decoder"].is_null() ||
        (cfg.contains("extra_special_tokens") && (cfg["extra_special_tokens"].as_array().size() != 1 ||
                                                 cfg["extra_special_tokens"][0].as_string() != "<|video|>")) ||
        cfg["tokenizer_class"].as_string() != "GemmaTokenizer" || cfg["bos_token"].as_string() != "<bos>" ||
        cfg["eos_token"].as_string() != "<eos>" || cfg["unk_token"].as_string() != "<unk>" ||
        tok["model"]["type"].as_string() != "BPE") return false;
    static const std::map<int64_t, string> controls = {
        {0, "<pad>"}, {1, "<eos>"}, {2, "<bos>"}, {3, "<unk>"}, {4, "<mask>"},
        {46, "<|tool>"}, {47, "<tool|>"}, {48, "<|tool_call>"}, {49, "<tool_call|>"},
        {50, "<|tool_response>"}, {51, "<tool_response|>"}, {52, "<|\"|>"}, {98, "<|think|>"},
        {100, "<|channel>"}, {101, "<channel|>"}, {105, "<|turn>"}, {106, "<turn|>"},
        {255999, "<|image>"}, {256000, "<|audio>"}, {258880, "<|image|>"}, {258881, "<|audio|>"},
        {258882, "<image|>"}, {258883, "<audio|>"}, {258884, "<|video|>"}};
    const auto& added = tok["added_tokens"].as_array();
    if (added.size() != controls.size()) return false;
    std::set<int64_t> seen;
    for (const auto& entry : added) {
        const auto id = entry["id"].as_int(-1);
        const auto& name = entry["content"].as_string();
        const auto& word = tok["model"]["vocab"][name];
        if (!entry["id"].is_int() || !controls.contains(id) || controls.at(id) != name || !seen.insert(id).second ||
            !word.is_int() || word.as_int() != id || !entry["special"].as_bool() ||
            entry["single_word"].as_bool(true) || entry["lstrip"].as_bool(true) || entry["rstrip"].as_bool(true) ||
            entry["normalized"].as_bool(true))
            return false;
    }
    return true;
}

bool gemma_e2b_bpe(const Json& tok) {
    const auto& model = tok["model"];
    const auto& vocab = model["vocab"].as_object();
    const auto& merges = model["merges"].as_array();
    const auto& normal = tok["normalizer"];
    const auto& split = tok["pre_tokenizer"];
    const auto& post = tok["post_processor"];
    const auto& dec = tok["decoder"]["decoders"];
    if (vocab.size() != 262144 || merges.size() != 514906 || model["type"].as_string() != "BPE" ||
        model["unk_token"].as_string() != "<unk>" || !model["byte_fallback"].as_bool() ||
        !model["fuse_unk"].as_bool() || model["ignore_merges"].as_bool(true) || !model["dropout"].is_null() ||
        !model["end_of_word_suffix"].is_null() || !model["continuing_subword_prefix"].is_null() ||
        !tok["padding"].is_null() || !tok["truncation"].is_null() ||
        normal["type"].as_string() != "Replace" || normal["pattern"]["String"].as_string() != " " ||
        normal["content"].as_string() != "▁" || split["type"].as_string() != "Split" ||
        split["pattern"]["String"].as_string() != " " || split["behavior"].as_string() != "MergedWithPrevious" ||
        split["invert"].as_bool(true) || post["type"].as_string() != "TemplateProcessing" ||
        post["single"].as_array().size() != 1 || post["single"][0]["Sequence"]["id"].as_string() != "A" ||
        tok["decoder"]["type"].as_string() != "Sequence" || dec.as_array().size() != 3 ||
        dec[0]["type"].as_string() != "Replace" || dec[0]["pattern"]["String"].as_string() != "▁" ||
        dec[0]["content"].as_string() != " " || dec[1]["type"].as_string() != "ByteFallback" ||
        dec[2]["type"].as_string() != "Fuse") return false;
    std::vector<bool> seen(vocab.size());
    for (const auto& [_, id] : vocab) {
        const auto i = static_cast<size_t>(id.as_int(-1));
        if (!id.is_int() || i >= seen.size() || seen[i]) return false;
        seen[i] = true;
    }
    for (const auto& pair : merges)
        if (pair.as_array().size() != 2 || pair[0].as_string().empty() || pair[1].as_string().empty()) return false;
    return true;
}

// Even KV-sharing layers have on-disk K and V projections in this export.
bool gemma_e2b(const Tensors& tensors, int64_t text_count) {
    if (text_count != 600) return false;
    auto has = [&](const string& key, const Shape& shape) {
        return matches(tensors, "language_model.model." + key, shape, "BF16");
    };
    if (!has("embed_tokens.weight", {262144, 1536}) || !has("embed_tokens_per_layer.weight", {262144, 8960}) ||
        !has("norm.weight", {1536}) || !has("per_layer_model_projection.weight", {8960, 1536}) ||
        !has("per_layer_projection_norm.weight", {256}))
        return false;
    for (int i = 0; i < 35; ++i) {
        const bool global = i % 5 == 4;
        const string p = "layers." + std::to_string(i) + ".";
        const int d = global ? 512 : 256, ff = i < 15 ? 6144 : 12288;
        for (const char* name : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                                 "post_feedforward_layernorm", "post_per_layer_input_norm"})
            if (!has(p + name + ".weight", {1536})) return false;
        if (!has(p + "layer_scalar", {1}) || !has(p + "per_layer_input_gate.weight", {256, 1536}) ||
            !has(p + "per_layer_projection.weight", {1536, 256}) || !has(p + "mlp.up_proj.weight", {ff, 1536}) ||
            !has(p + "mlp.gate_proj.weight", {ff, 1536}) || !has(p + "mlp.down_proj.weight", {1536, ff}) ||
            !has(p + "self_attn.q_norm.weight", {d}) || !has(p + "self_attn.k_norm.weight", {d}) ||
            !has(p + "self_attn.q_proj.weight", {8 * d, 1536}) || !has(p + "self_attn.o_proj.weight", {1536, 8 * d}) ||
            !has(p + "self_attn.k_proj.weight", {d, 1536}) || !has(p + "self_attn.v_proj.weight", {d, 1536}))
            return false;
    }
    return true;
}

const Json& quantization(const Json& cfg, const Json& text, Json::Object& out) {
    const Json* declared = nullptr;
    for (const auto* parent : {&cfg, &text}) {
        for (const char* key : {"quantization", "quantization_config"}) {
            const auto& q = (*parent)[key];
            if (q.is_null()) continue;
            require(q.is_object(), "catalog: invalid quantization");
            if (!declared) declared = &q;
            else if (&q != declared) {
                for (auto field : {"bits", "group_size", "mode"})
                    require(q[field].is_null() || (*declared)[field].is_null() ||
                            q[field].dump() == (*declared)[field].dump(), "catalog: conflicting quantization");
            }
        }
    }
    const auto& q = declared ? *declared : cfg["quantization"];
    Json::Object summary;
    summary["mode"] = q.is_null() ? Json("undeclared") : q.contains("mode") ? q["mode"] :
                      q.contains("quant_method") ? q["quant_method"] : Json("affine");
    summary["bits"] = q["bits"];
    summary["group_size"] = q["group_size"];
    Json::Object overrides;
    for (const auto& [name, value] : q.as_object()) {
        if (!value.is_object()) continue;
        auto& n = overrides[value["bits"].is_int() ? std::to_string(value["bits"].as_int()) : "other"];
        n = n.as_int() + 1;
    }
    summary["overrides_by_bits"] = std::move(overrides);
    out["quantization"] = std::move(summary);
    return q;
}

void tokenizer_info(const fs::path& dir, const Json& cfg, const Json& text, const Json& tok_cfg, Json::Object& out) {
    const auto tok = read_metadata(dir / "tokenizer.json");
    const auto gen = optional_json(dir / "generation_config.json");
    const auto& eos = cfg.contains("eos_token_id") ? cfg["eos_token_id"] : text["eos_token_id"];
    const auto& name = tok_cfg["eos_token"];
    const auto& token = (name.is_object() ? name["content"] : name).as_string();
    out["eos_token_id"] = eos;
    out["generation_eos_token_id"] = gen["eos_token_id"];
    if (out["family"].as_string() == "gemma4") {
        out["gemma4_e2b_config_match"] = gemma_e2b_config(cfg, gen);
        out["gemma4_e2b_controls_match"] = gemma_e2b_controls(tok_cfg, tok);
        out["gemma4_e2b_bpe_match"] = gemma_e2b_bpe(tok);
    }
    out["chat_template"] = !tok_cfg["chat_template"].as_string().empty() ||
                           !tok_cfg["chat_template"].as_array().empty() || model_file(dir / "chat_template.jinja");
    out["terminator"] = "check manually";
    if (token.empty()) return;
    int64_t id = -1;
    for (const auto& t : tok["added_tokens"].as_array()) {
        if (t["content"].as_string() != token) continue;
        if (id != -1 || !t["special"].as_bool() || !t["id"].is_int() || t["id"].as_int() < 0) return;
        id = t["id"].as_int();
    }
    if (id < 0 || (!eos.is_int() && eos.as_array().empty())) return;
    auto same = [id](const Json& v) { return v.is_int() && v.as_int() == id; };
    const auto& added = tok["added_tokens"].as_array();
    if (std::count_if(added.begin(), added.end(), [&](const Json& t) { return same(t["id"]); }) != 1) return;
    out["tokenizer_eos_id"] = id;
    out["terminator"] = same(eos) || std::any_of(eos.as_array().begin(), eos.as_array().end(), same)
                            ? "listed" : "missing in model stop IDs";
}

bool dense_layout(const Json& t, const Tensors& all, Json::Object& out, Json::Array& notes) {
    const auto h = t["hidden_size"].as_int(), ff = t["intermediate_size"].as_int();
    const auto n = t["num_hidden_layers"].as_int(), k = t["full_attention_interval"].as_int(4);
    const auto heads = t["linear_num_value_heads"].as_int(), d = t["linear_value_head_dim"].as_int();
    require(h > 0 && h % 64 == 0 && ff > 0 && n > 0 && n <= 1024 && k > 0 && heads > 0 && d > 0 &&
            heads <= INT64_MAX / d, "catalog: invalid Qwen dense dimensions");
    require(t["linear_num_value_heads"].is_int() && t["linear_value_head_dim"].is_int() &&
            (!t.contains("full_attention_interval") || t["full_attention_interval"].is_int()),
            "catalog: non-integer Qwen dense dimensions");
    const string key = "layers.0.mlp.gate_proj.";
    string prefix;
    bool found = false;
    for (const string p : {"model.", "language_model.model.", "model.language_model.", ""}) {
        if (!all.contains(p + key + "weight")) continue;
        require(!found, "catalog: ambiguous Qwen gate");
        prefix = p;
        found = true;
    }
    require(found && matches(all, prefix + key + "weight", {ff, h / 8}, "U32") &&
            (matches(all, prefix + key + "scales", {ff, h / 64}, "BF16") ||
             matches(all, prefix + key + "scales", {ff, h / 64}, "F16")), "catalog: invalid Qwen gate");
    std::set<string> formats;
    for (int64_t i = 0; i < n; ++i) {
        const auto it = all.find(prefix + "layers." + std::to_string(i) + ".linear_attn.A_log");
        if ((i + 1) % k == 0) {
            require(it == all.end(), "catalog: unexpected recurrent tensor");
            continue;
        }
        require(it != all.end() && it->second.shape == Shape{heads}, "catalog: invalid recurrent tensor");
        formats.insert(it->second.dtype);
    }
    const auto count = std::count_if(all.begin(), all.end(), [](const auto& item) {
        return item.first.ends_with(".linear_attn.A_log") && !item.first.starts_with("mtp.");
    });
    require(count == n - n / k, "catalog: ambiguous recurrent tensors");
    out["alog_format"] = Json::Array(formats.begin(), formats.end());
    out["check_tiled_single_row"] = ff >= 6144 && heads * d < 6144;
    if (out["check_tiled_single_row"].as_bool()) notes.emplace_back("verify tiled single-row decode");
    if (formats.contains("F32"))
        notes.emplace_back("F32 A_log requires explicit in-memory BF16 conversion (LUNAMICA_HT36_ALOG_BF16=1)");
    return formats.empty() || (formats.size() == 1 && formats.contains("BF16"));
}

} // namespace

bool validate_local_config(const Json& cfg, bool needs_mixed) {
    const auto& text = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    require(model_family(cfg["model_type"].as_string()).id == Family::qwen4 && text.is_object() &&
            (!text.contains("model_type") || model_family(text["model_type"].as_string()).id == Family::qwen4),
            "本機模式僅支援 Qwen4 MoE。請選擇相容的 MLX 模型資料夾。");
    require(!text["tie_word_embeddings"].as_bool(), "Qwen4 需要獨立的 lm_head，請選擇未共用輸出層的權重。");
    if (text["layer_types"].as_array().empty() && text.contains("full_attention_interval")) {
        const auto& interval = text["full_attention_interval"];
        require(interval.is_int() && interval.as_int() > 0 && interval.as_int() <= INT32_MAX, "請核對 config.json 的 full_attention_interval，必須為正整數。");
    }
    // Only top-level declarations enable the mixed kernels. Original exports
    // may omit quantization or use higher precision routers normalized on load.
    const bool mixed = q4m::ht_mixed(cfg);
    for (const auto* parent : {&cfg, &text}) {
        for (const auto* key : {"quantization", "quantization_config"}) {
            const auto& q = (*parent)[key];
            if (q.is_null()) continue;
            auto method = q["quant_method"].as_string();
            std::transform(method.begin(), method.end(), method.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            require(method != "awq" && method != "gptq" && method != "bitsandbytes" &&
                    method != "mxfp4" && method != "nvfp4",
                    "Unsupported quantization. 請選擇 MLX affine 權重。");
            require(q.is_object() && (!q.contains("bits") || q["bits"].as_double() == (mixed ? 6 : 4)) &&
                    (!q.contains("group_size") || q["group_size"].as_double() == 64) &&
                    (!q.contains("mode") || q["mode"].as_string() == "affine"),
                    "請核對 config.json，僅支援 MLX affine 4-bit 或混合 6/8-bit，每組 64。混合設定須放在最外層。");
        }
    }
    require(!needs_mixed || mixed, "NPU 與輸出層補丁限混合 6/8-bit 模型。4-bit 請使用 GPU 並清除補丁。");
    return mixed;
}

std::vector<string> catalog_shards(const string& dir) {
    return locate(dir, optional_json(fs::path(dir) / "model.safetensors.index.json"), Inventory::Strict);
}

static Json inspect_catalog(const string& directory, Inventory inventory) {
    const fs::path dir(directory);
    const auto cfg = read_metadata(dir / "config.json");
    const auto& text = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    const auto& type = cfg["model_type"].as_string();
    const auto family = family_for(type);
    Json::Object out;
    out["model_type"] = type;
    out["family"] = family;
    out["declared_dtype"] = text.contains("dtype") ? text["dtype"] : text["torch_dtype"];
    out["local_candidate"] = Json(); // Separate packaged local policy from research backend recognition.
    out["automatic"] = false;
    out["load_approved"] = false;
    out["gemma4_e2b_text_layout"] = false;
    out["status"] = "unsupported";
    if (family == "unknown" || uses_code(cfg) || uses_code(text) || uses_code(cfg["vision_config"]) ||
        uses_code(cfg["audio_config"])) {
        out["conditions"] = Json::Array{"unknown architecture or custom loader"};
        return out;
    }
    require(text.is_object(), "catalog: invalid text_config");
    const auto tok_cfg = optional_json(dir / "tokenizer_config.json");
    if (uses_code(tok_cfg) || (text.contains("model_type") && family_for(text["model_type"].as_string()) != family)) {
        out["conditions"] = Json::Array{"custom tokenizer or conflicting text architecture"};
        return out;
    }
    for (auto key : {"num_hidden_layers", "hidden_size", "max_position_embeddings", "vocab_size",
                     "intermediate_size", "sliding_window", "num_kv_shared_layers", "num_experts",
                     "num_experts_per_tok", "num_attention_heads", "num_key_value_heads", "head_dim"}) {
        const auto& value = text[key];
        require(value.is_null() || (value.is_int() && value.as_int() >= 0), "catalog: invalid model dimensions");
        out[key] = value;
    }
    tokenizer_info(dir, cfg, text, tok_cfg, out);
    const auto& q = quantization(cfg, text, out);
    const bool local_mixed = inventory == Inventory::LocalMixed;
    if (local_mixed)
        require(family == "qwen4_moe", "expected local Qwen4 model");
    const auto tensors = scan(dir, out, inventory);
    const auto ntext = modalities(cfg, tensors, out);
    const auto& quant = out["quantization"];
    // Match ht_mixed exactly for numeric declarations. Never truncate fractional widths.
    const bool affine = quant["mode"].as_string() == "affine" &&
                        (local_mixed ? q["group_size"].as_double() == 64 && q["bits"].as_double() == 6
                                     : q["group_size"].is_int() && q["group_size"].as_int() == 64 && q["bits"].is_int());
    const bool q4 = affine && q["bits"].as_int() == 4 && quant["overrides_by_bits"].as_object().empty();
    Json::Array notes;
    if (out["terminator"].as_string() != "listed") notes.emplace_back("verify tokenizer and stop IDs");
    if (!out["chat_template"].as_bool()) notes.emplace_back("verify chat template");
    if (family == "gemma4") {
        const bool e2b = q.is_null() && out["gemma4_e2b_config_match"].as_bool() &&
                         out["gemma4_e2b_controls_match"].as_bool() && out["gemma4_e2b_bpe_match"].as_bool() &&
                         gemma_e2b(tensors, ntext);
        out["gemma4_e2b_text_layout"] = e2b;
        out["status"] = e2b ? "experimental_candidate" : "reference_only";
        notes.emplace_back(e2b ? "validate experimental text backend only. Vision and audio unverified"
                               : "outside the exact Gemma 4 E2B BF16 text profile");
    } else if (family == "lfm2") {
        out["status"] = "reference_only";
        notes.emplace_back("no native LFM2 backend");
    } else {
        bool candidate = false;
        const auto h = text["hidden_size"].as_int(local_mixed ? 2048 : 0), vocab = text["vocab_size"].as_int();
        auto packed = [&](const string& name, int bits) {
            return h > 0 && h % 64 == 0 && vocab > 0 &&
                   matches(tensors, name + ".weight", {vocab, h / (32 / bits)}, "U32") &&
                   (matches(tensors, name + ".scales", {vocab, h / 64}, "BF16") ||
                    matches(tensors, name + ".scales", {vocab, h / 64}, "F16"));
        };
        auto embedding = [&](int bits) {
            return packed("model.embed_tokens", bits) || packed("language_model.model.embed_tokens", bits) ||
                   packed("model.language_model.embed_tokens", bits);
        };
        if (family == "qwen3_5") {
            if (q4) {
                const bool ready = dense_layout(text, tensors, out, notes);
                candidate = ready && embedding(4);
                if (!ready && embedding(4) && out["alog_format"].as_array().size() == 1 &&
                    out["alog_format"][0].as_string() == "F32") out["status"] = "requires_opt_in";
            }
            notes.emplace_back("verify Qwen dense affine 4-bit g64 and output parity");
        } else if (family == "qwen4_moe") {
            if (!affine || (q["bits"].as_int() != 4 && q["bits"].as_int() != 6) || text["tie_word_embeddings"].as_bool()) {
                notes.emplace_back("requires Qwen4 affine 4-bit or mixed 6/8-bit g64 and an independent lm_head");
                out["conditions"] = std::move(notes);
                return out;
            }
            const bool mixed = validate_local_config(cfg, local_mixed);
            const int bits = mixed ? 8 : 4;
            // Match the loader's defaults for omitted dimensions, retaining the
            // original null values in the report. Check them against the tensors.
            const auto output_rows = text["vocab_size"].as_int(248320);
            const auto experts = text["num_experts"].as_int(256), k = text["num_experts_per_tok"].as_int(8);
            const auto layers = text["num_hidden_layers"].as_int(local_mixed ? 40 : 0);
            const auto ff = text["moe_intermediate_size"].as_int(512);
            // Original VLM exports can carry 8-bit routers. The loader normalizes
            // those, but the output and routed projection widths must match on disk.
            const string prefix = !mixed && tensors.contains("language_model.lm_head.weight") ? "language_model." : "";
            auto matrix = [&](const string& name, Shape rows, int width) {
                auto weights = rows;
                weights.push_back(h / 32 * width);
                rows.push_back(h / 64);
                return matches(tensors, prefix + name + ".weight", weights, "U32") &&
                       matches(tensors, prefix + name + ".scales", rows, "BF16") &&
                       matches(tensors, prefix + name + ".biases", rows, "BF16");
            };
            candidate = h > 0 && h % 64 == 0 && output_rows > 0 && layers > 0 && ff > 0 &&
                        k > 0 && k <= experts && matrix("model.embed_tokens", {output_rows}, bits) &&
                        matrix("lm_head", {output_rows}, bits);
            for (int64_t i = 0; candidate && i < layers; ++i)
                candidate = matrix("model.layers." + std::to_string(i) + ".mlp.switch_mlp.gate_proj",
                                   {experts, ff}, mixed ? 6 : 4);
            if (candidate) {
                out["local_candidate"] = mixed ? "qwen4_affine_6_8bit_g64" : "qwen4_affine_4bit_g64";
                notes.emplace_back(mixed ? "GPU or baseline. ANE requires a compatible lm_head PEFT. Verify v3.2 separately"
                                         : "GPU or baseline only. Omit --adapter");
            } else {
                notes.emplace_back("check Qwen4 affine g64 metadata, embedding, lm_head and routed gate projections");
            }
        } else if (family == "lfm3") {
            const auto& types = text["layer_types"].as_array();
            candidate = q4 && embedding(4) &&
                        static_cast<int64_t>(types.size()) == text["num_hidden_layers"].as_int() &&
                        std::all_of(types.begin(), types.end(), [](const Json& value) {
                            const auto& kind = value.as_string();
                            return kind == "conv" || kind == "full_attention" || kind == "sliding_attention";
                        });
            notes.emplace_back("verify LFM3 convolution, attention schedule and affine 4-bit g64");
        } else if (family == "inkling2_loop") {
            candidate = text["loop_config"].is_object() && (packed("model.llm.embed", 4) ||
                        matches(tensors, "model.llm.embed.weight", {vocab, h}, "BF16"));
            notes.emplace_back("verify Inkling2 loop bounds and per-tensor precision");
        }
        if (candidate && ntext > 0 && text["num_hidden_layers"].as_int() > 0 && text["hidden_size"].as_int() > 0)
            out["status"] = "native_candidate";
    }
    out["conditions"] = std::move(notes);
    return out;
}

Json inspect_model_catalog(const string& directory) {
    return inspect_catalog(directory, Inventory::Strict);
}

void validate_local_model(const string& directory, const Json& cfg, bool needs_mixed) {
    // Preserve the original 4-bit loader's legacy names and missing declarations.
    if (!validate_local_config(cfg, needs_mixed)) return;
    const auto report = inspect_catalog(directory, Inventory::LocalMixed);
    require(report["local_candidate"].as_string() == "qwen4_affine_6_8bit_g64",
            "需要 6-bit 專家、8-bit 詞嵌入和輸出層 (lm_head)。請選擇相容的混合 6/8-bit 權重。");
}

} // namespace mi
