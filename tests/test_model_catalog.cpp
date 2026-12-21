// Host-only metadata tests. The small fixtures contain no model data.
#include "model_catalog.hpp"

#include <cstdio>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
using mi::Json;
using std::string;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    fs::path dir;

    Fixture() {
        char name[] = "catalog-test-XXXXXX";
        check(mkdtemp(name) != nullptr, "cannot create fixture");
        dir = name;
        write("tokenizer.json", R"({"added_tokens":[{"content":"<|im_end|>","id":6,"special":true}]})");
        write("tokenizer_config.json", R"({"eos_token":"<|im_end|>","chat_template":"test"})");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    void write(const string& name, const string& data) const {
        std::ofstream file(dir / name, std::ios::binary);
        check(bool(file << data), "cannot write fixture");
    }
    void shard(string header, size_t bytes, const string& name = "model.safetensors") const {
        header.append((8 - header.size() % 8) % 8, ' ');
        string prefix;
        for (int i = 0; i < 8; ++i) prefix.push_back(static_cast<char>((header.size() >> (i * 8)) & 255));
        write(name, prefix + header + string(bytes, '\0'));
    }
    Json inspect(const string& config) const {
        write("config.json", config);
        auto result = mi::inspect_model_catalog(dir.string());
        check(result["automatic"].is_bool() && !result["automatic"].as_bool(), "automatic routing");
        check(result["load_approved"].is_bool() && !result["load_approved"].as_bool(), "load approved");
        return mi::parse_json(result.dump());
    }
    void rejects(const string& config) const {
        try {
            write("config.json", config);
            (void)mi::inspect_model_catalog(dir.string());
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("accepted malformed metadata");
    }
};

const string basic = R"({"model_type":"lfm2","num_hidden_layers":1,"hidden_size":2,"max_position_embeddings":512})";
const string first = R"({"model.layers.0.a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
const string second = R"({"model.visual.b":{"dtype":"F32","shape":[],"data_offsets":[0,4]}})";

void identity() {
    Fixture f;
    for (const auto* cfg : {R"({"model_type":"unknown_qwen4"})", R"({"model_type":"lfm2","auto_map":{"x":"run"}})",
                            R"({"model_type":"lfm2","text_config":{"model_file":"run.py"}})"}) {
        check(f.inspect(cfg)["status"].as_string() == "unsupported", "unsupported architecture or custom code");
    }
    f.rejects(R"({"model_type":"gemma4","model_type":"lfm2"})");
    f.rejects(basic);
    f.shard(first, 4);
    auto r = f.inspect(basic);
    check(r["family"].as_string() == "lfm2" && r["status"].as_string() == "reference_only", "LFM2");
    check(r["max_position_embeddings"].as_int() == 512 && r["tensor_bytes"].as_int() == 4, "geometry");
    for (const auto* family : {"qwen3_5", "qwen4_moe", "lfm3", "inkling2_loop", "gemma4"}) {
        for (const auto* text : {"", "_text"}) {
            auto report = f.inspect(string(R"({"model_type":")") + family + text +
                                    R"(","hidden_size":2,"num_hidden_layers":1})");
            check(report["family"].as_string() == family, "model family");
            check(report["status"].as_string() != "native_candidate", "incomplete model");
            check(!report["gemma4_e2b_text_layout"].as_bool(), "partial Gemma");
        }
    }
}

void index_and_layout() {
    Fixture f;
    f.shard(first, 4);
    f.shard(second, 4, "part.safetensors");
    f.rejects(basic);
    const string index = "model.safetensors.index.json";
    const string mapping = R"("model.layers.0.a":"model.safetensors","model.visual.b":"part.safetensors")";
    f.write(index, R"({"metadata":{"total_size":8},"weight_map":{)" + mapping + "}}");
    auto r = f.inspect(basic);
    check(r["shard_count"].as_int() == 2 && r["tensor_count"].as_int() == 2, "shard count");
    check(mi::catalog_shards(f.dir.string()) == std::vector<string>{"model.safetensors", "part.safetensors"},
          "ordered shard filenames");
    f.write("model-mtp.safetensors", "separate draft");
    check(f.inspect(basic)["shard_count"].as_int() == 2, "separate draft included");
    check(r["dtypes"]["BF16"].as_int() == 1 && r["dtypes"]["F32"].as_int() == 1, "real dtypes");
    check(r["modalities"]["vision_tensors"].as_int() == 1, "vision tensor count");
    f.shard(first, 4, "part.safetensors");
    f.rejects(basic);
    f.shard(second, 4, "part.safetensors");
    for (const auto& bad : {R"({"metadata":{"total_size":7},"weight_map":{)" + mapping + "}}",
                            R"({"weight_map":{)" + mapping + R"(,"ghost":"part.safetensors"}})",
                            string(R"({"weight_map":{"model.visual.b":"model.safetensors",
                                                     "model.layers.0.a":"part.safetensors"}})"),
                            string(R"({"weight_map":{"model.layers.0.a":"../other.safetensors"}})")}) {
        f.write(index, bad);
        f.rejects(basic);
    }
}

void malformed() {
    Fixture f;
    for (const auto* raw : {"", "short", "\xff\xff\xff\xff\xff\xff\xff\xff"}) {
        f.write("model.safetensors", raw);
        f.rejects(basic);
    }
    for (const auto* header : {
             R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,3]}})",
             R"({"a":{"dtype":"F32","shape":[true],"data_offsets":[0,4]}})",
             R"({"a":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}})",
             R"({"a":{"dtype":"BF16","shape":[9223372036854775807,2],"data_offsets":[0,4]}})",
             R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4.0]}})",
             R"({"a":{"dtype":"U8","shape":[3],"data_offsets":[1,4]}})",
             R"({"a":{"dtype":"U8","shape":[5],"data_offsets":[0,5]}})",
             R"({"a":{"dtype":"F32","dtype":"U8","shape":[4],"data_offsets":[0,4]}})",
             R"({"a":{"dtype":"UNKNOWN","shape":[4],"data_offsets":[0,4]}})",
             R"({"a":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
                 "b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}})"}) {
        f.shard(header, 4);
        f.rejects(basic);
    }
    f.shard(first, 5);
    f.rejects(basic);
    f.shard(first, 3);
    f.rejects(basic);
}

void dense() {
    Fixture f;
    const string cfg = R"({"model_type":"qwen3_5","quantization":{"bits":4,"group_size":64},"text_config":{
        "model_type":"qwen3_5_text","hidden_size":64,"num_hidden_layers":1,"intermediate_size":2,
        "linear_num_value_heads":16,"linear_value_head_dim":128,"full_attention_interval":4,"eos_token_id":4}})";
    const string header = R"({"model.layers.0.mlp.gate_proj.weight":{"dtype":"U32","shape":[2,8],"data_offsets":[0,64]},
        "model.layers.0.mlp.gate_proj.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[64,68]},
        "model.layers.0.linear_attn.A_log":{"dtype":"F32","shape":[16],"data_offsets":[68,132]}})";
    f.shard(header, 132);
    auto r = f.inspect(cfg);
    check(r["quantization"]["bits"].as_int() == 4 && r["quantization"]["mode"].as_string() == "affine", "MLX");
    check(r["alog_format"][0].as_string() == "F32", "A_log storage");
    check(r["status"].as_string() == "unsupported", "missing embedding gets no opt-in");
    const auto complete = string(cfg).replace(cfg.find("\"hidden_size\""), 0, "\"vocab_size\":2,");
    f.shard(header.substr(0, header.size() - 1) + R"(,
        "model.embed_tokens.weight":{"dtype":"U32","shape":[2,8],"data_offsets":[132,196]},
        "model.embed_tokens.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[196,200]}})", 200);
    check(f.inspect(complete)["status"].as_string() == "requires_opt_in", "F32 requires opt-in");
    f.shard(header, 132);
    check(r["terminator"].as_string() == "missing in model stop IDs", "EOS mismatch");
    check(f.inspect(string(cfg).replace(cfg.find(":4}}"), 2, ":[4,6]"))["terminator"].as_string() == "listed", "EOS");
    f.shard(string(header).replace(header.find("[16]"), 4, "[8,2]"), 132);
    f.rejects(cfg);
    f.shard(string(header).replace(header.find("[2,8]"), 5, "[1,16]"), 132);
    f.rejects(cfg);
    f.shard(header, 132);
    f.rejects(string(cfg).replace(cfg.find(":16,"), 4, ":16.5,"));
    f.rejects(string(cfg).replace(cfg.find(":4,"), 3, ":4,\"bits\":3,"));
    f.write("tokenizer_config.json", R"({"auto_map":{"AutoTokenizer":"other.type"}})");
    check(f.inspect(cfg)["status"].as_string() == "unsupported", "custom tokenizer");
}

void local_preflight() {
    const auto q4 = mi::parse_json(R"({"model_type":"qwen4_moe_text","text_config":{"model_type":"qwen4_moe"},
        "quantization_config":{"bits":4,"group_size":64,"model.layers.0.mlp.gate":{"bits":8,"group_size":64}}})");
    check(!mi::validate_local_config(q4, false), "original with quantized router");
    check(!mi::validate_local_config(mi::parse_json(R"({"model_type":"qwen4_moe"})"), false),
          "legacy layout must still reach the tensor loader");
    const auto mixed = mi::parse_json(R"({"model_type":"qwen4_moe","num_hidden_layers":2,
        "layer_types":["linear_attention","indexed_attention"],"quantization":{"bits":6,"group_size":64}})");
    check(mi::validate_local_config(mixed, true) && mi::validate_local_config(mixed, false),
          "packaged mixed fixture with or without PEFT");
    auto rejects = [](const Json& cfg, bool needs_mixed = false) {
        try {
            (void)mi::validate_local_config(cfg, needs_mixed);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("accepted invalid local configuration");
    };
    rejects(q4, true);
    for (const auto* bad : {
        R"({"model_type":"gemma4_text"})", R"({"model_type":"qwen3_5"})",
        R"({"model_type":"qwen4_moe","text_config":{"model_type":"gemma4"}})",
        R"({"model_type":"qwen4_moe","quantization":{"bits":8,"group_size":64}})",
        R"({"model_type":"qwen4_moe","quantization":{"bits":4,"group_size":32}})",
        R"({"model_type":"qwen4_moe","quantization":{"bits":4,"group_size":64,"quant_method":"AWQ"}})",
        R"({"model_type":"qwen4_moe","quantization":{"bits":4,"mode":"mxfp4"}})",
        R"({"model_type":"qwen4_moe","text_config":{"quantization":{"bits":6,"group_size":64}}})",
        R"({"model_type":"qwen4_moe","quantization":{"bits":6,"group_size":64,"layer":{"bits":8}}})",
        R"({"model_type":"qwen4_moe","quantization":{"bits":4},"quantization_config":{"bits":8}})",
        R"({"model_type":"qwen4_moe","full_attention_interval":0})"})
        rejects(mi::parse_json(bad));
}

void quantized() {
    Fixture f;
    auto weights = [&](int bits, int gate_bits, const string& prefix, int groups = 1, int layers = 1,
                       int head_bits = 0) {
        Json::Object header;
        int64_t offset = 0;
        auto tensor = [&](string name, string type, Json::Array shape) {
            int64_t size = type == "U32" ? 4 : 2;
            for (const auto& d : shape) size *= d.as_int();
            Json::Object meta;
            meta["dtype"] = type;
            meta["shape"] = shape;
            meta["data_offsets"] = Json::Array{offset, offset + size};
            header[prefix + name] = std::move(meta);
            offset += size;
        };
        for (string key : {"model.embed_tokens", "lm_head"}) {
            const int width = key == "lm_head" && head_bits ? head_bits : bits;
            tensor(key + ".weight", "U32", {2, width * 2 * groups});
            tensor(key + ".scales", "BF16", {2, groups});
            tensor(key + ".biases", "BF16", {2, groups});
        }
        for (int i = 0; i < layers; ++i) {
            const string gate = "model.layers." + std::to_string(i) + ".mlp.switch_mlp.gate_proj";
            tensor(gate + ".weight", "U32", {4, 1, gate_bits * 2 * groups});
            tensor(gate + ".scales", "BF16", {4, 1, groups});
            tensor(gate + ".biases", "BF16", {4, 1, groups});
        }
        f.shard(Json(header).dump(), offset);
        Json::Object map;
        for (const auto& [key, _] : header) map[key] = "model.safetensors";
        Json::Object index;
        index["weight_map"] = map;
        return Json(index).dump();
    };
    const string index = weights(8, 6, "");
    const string cfg = R"({"model_type":"qwen4_moe","num_hidden_layers":1,"hidden_size":64,"vocab_size":2,
        "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":1,"quantization":{"bits":6,"group_size":64,
        "model.embed_tokens":{"bits":8,"group_size":64},"lm_head":{"bits":8,"group_size":64}}})";
    auto r = f.inspect(cfg);
    check(r["status"].as_string() == "native_candidate", "mixed MoE preliminary candidate");
    check(r["quantization"]["overrides_by_bits"]["8"].as_int() == 2, "mixed precision overrides");
    check(r["local_candidate"].as_string() == "qwen4_affine_6_8bit_g64", "mixed local candidate");
    mi::validate_local_model(f.dir.string(), mi::parse_json(cfg), true);
    // The local GPU loader accepts equivalent metadata and ignores files outside the index.
    string failures;
    auto accept = [&](const string& config, const char* label) {
        f.write("config.json", config);
        try {
            mi::validate_local_model(f.dir.string(), mi::parse_json(config), false);
        } catch (const std::runtime_error& e) {
            failures += string(label) + ": " + e.what() + "\n";
        }
    };
    auto reject = [&](const string& config, const char* label) {
        f.write("config.json", config);
        try {
            mi::validate_local_model(f.dir.string(), mi::parse_json(config), false);
        } catch (const std::runtime_error&) { return; }
        throw std::runtime_error(label);
    };
    f.write("model.safetensors.index.json", index);
    f.write("draft.safetensors", "unrelated");
    accept(cfg, "indexed model with separate draft");
    f.rejects(cfg); // Research inspection still requires the exact shard inventory.
    fs::remove(f.dir / "draft.safetensors");
    f.write("model.safetensors.index.json", string(index).replace(index.find("model.safetensors"), 17, "missing.safetensors"));
    reject(cfg, "missing indexed shard");
    fs::remove(f.dir / "model.safetensors.index.json");
    f.shard(first, 4, "part-2.safetensors");
    accept(cfg, "unindexed model with multiple shards");
    f.rejects(cfg);
    fs::remove(f.dir / "part-2.safetensors");
    const string float_bits = string(cfg).replace(cfg.find(":6,"), 3, ":6.0,");
    accept(float_bits, "integral floating bits");
    check(f.inspect(float_bits)["local_candidate"].is_null(), "strict catalog requires integer bits");
    accept(string(cfg).replace(cfg.find("64", cfg.find("group_size")), 2, "64.0"), "integral floating group size");
    reject(string(cfg).replace(cfg.find(":6,"), 3, ":6.1,"), "fractional bits");
    reject(string(cfg).replace(cfg.find("64", cfg.find("group_size")), 2, "64.1"), "fractional group size");
    weights(8, 6, "", 32, 40);
    const auto begin = cfg.find("num_hidden_layers") - 1;
    const string defaults = string(cfg).erase(begin, cfg.find("vocab_size") - 1 - begin);
    accept(defaults, "default hidden size and layer count");
    weights(8, 6, "", 32, 39);
    reject(defaults, "missing last default layer");
    weights(8, 6, "", 1, 1, 6);
    reject(cfg, "6-bit lm_head");
    weights(6, 6, "", 1, 1, 8);
    reject(cfg, "6-bit embedding");
    if (!failures.empty()) throw std::runtime_error(failures);
    // A pure 6-bit export has exactly the same top-level width as the mixed
    // export. It must be rejected before constructing ANE projections.
    weights(6, 6, "");
    check(f.inspect(cfg)["local_candidate"].is_null(), "pure 6-bit must not match mixed");
    bool rejected = false;
    try {
        mi::validate_local_model(f.dir.string(), mi::parse_json(cfg), true);
    } catch (const std::runtime_error& e) {
        rejected = string(e.what()).find("8-bit") != string::npos;
    }
    check(rejected, "reject pure 6-bit before ANE startup");
    weights(8, 4, "");
    check(f.inspect(cfg)["local_candidate"].is_null(), "wrong routed gate width");
    reject(cfg, "local accepted a 4-bit routed gate");
    check(f.inspect(string(cfg).replace(cfg.find(":6,"), 3, ":8,"))["status"].as_string() == "unsupported",
          "unsupported 8-bit export must still have a report");
    auto wrong = string(cfg).replace(cfg.find(":6,"), 3, ":4,");
    check(f.inspect(wrong)["status"].as_string() == "unsupported", "incorrect packing");
    f.rejects(string(cfg).replace(cfg.rfind(":8,"), 3, ":3,"));
    const string original = R"({"model_type":"qwen4_moe","num_hidden_layers":1,"hidden_size":64,"vocab_size":2,
        "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":1,
        "quantization":{"bits":4,"group_size":64,"language_model.model.layers.0.mlp.gate":{"bits":8,"group_size":64}}})";
    weights(4, 4, "language_model.");
    check(f.inspect(original)["local_candidate"].as_string() == "qwen4_affine_4bit_g64", "original VLM router");
    check(f.inspect(cfg)["local_candidate"].is_null(), "mixed metadata on original tensors");
    const string mx = R"({"model_type":"gemma4_text","num_hidden_layers":42,"hidden_size":2560,
        "quantization_config":{"mode":"mxfp8","bits":8,"group_size":32}})";
    auto g = f.inspect(mx);
    check(g["local_candidate"].is_null(), "Gemma cannot run in local mode");
    check(g["status"].as_string() == "reference_only" && g["quantization"]["mode"].as_string() == "mxfp8" &&
          !g["gemma4_e2b_text_layout"].as_bool(), "MXFP8 mistaken for BF16");
}

// Test the export contract independently of the multi-GB tensor payload.
void gemma_config() {
    Fixture f;
    f.shard(first, 4);
    const string generation = R"({"bos_token_id":2,"pad_token_id":0,"eos_token_id":[1,106,50]})";
    f.write("generation_config.json", generation);
    const string tokenizer = R"({"tokenizer_class":"GemmaTokenizer","bos_token":"<bos>",
        "eos_token":"<eos>","unk_token":"<unk>"})";
    f.write("tokenizer_config.json", tokenizer);
    Json::Array added;
    Json::Object vocab;
    const auto table = mi::parse_json(R"({
            "<pad>":0,"<eos>":1,"<bos>":2,"<unk>":3,"<mask>":4,"<|tool>":46,"<tool|>":47,
            "<|tool_call>":48,"<tool_call|>":49,"<|tool_response>":50,"<tool_response|>":51,"<|\"|>":52,
            "<|think|>":98,"<|channel>":100,"<channel|>":101,"<|turn>":105,"<turn|>":106,
            "<|image>":255999,"<|audio>":256000,"<|image|>":258880,"<|audio|>":258881,"<image|>":258882,
            "<audio|>":258883,"<|video|>":258884})");
    for (const auto& [token, id] : table.as_object()) {
        auto entry = mi::parse_json(R"({"special":true,"single_word":false,"lstrip":false,
                                       "rstrip":false,"normalized":false})").as_object();
        entry["id"] = id;
        entry["content"] = token;
        added.emplace_back(entry);
        vocab[token] = id;
    }
    const string controls = R"({"model":{"type":"BPE","vocab":)" + Json(vocab).dump() +
                            R"(},"added_tokens":)" + Json(added).dump() + "}";
    f.write("tokenizer.json", controls);
    auto t = mi::parse_json(R"({
        "model_type":"gemma4_text","dtype":"bfloat16","bos_token_id":2,"pad_token_id":0,"eos_token_id":1,
        "hidden_size":1536,"hidden_size_per_layer_input":256,"intermediate_size":6144,
        "num_hidden_layers":35,"num_kv_shared_layers":20,"num_attention_heads":8,"num_key_value_heads":1,
        "head_dim":256,"global_head_dim":512,"vocab_size":262144,"vocab_size_per_layer_input":262144,
        "sliding_window":512,"max_position_embeddings":131072,"tie_word_embeddings":true,
        "attention_k_eq_v":false,"attention_bias":false,"attention_dropout":0,
        "enable_moe_block":false,"use_double_wide_mlp":true,"use_cache":true,
        "hidden_activation":"gelu_pytorch_tanh","rms_norm_eps":0.000001,"final_logit_softcapping":30,
        "rope_parameters":{"full_attention":{"rope_type":"proportional","rope_theta":1000000,
        "partial_rotary_factor":0.25},"sliding_attention":{"rope_type":"default","rope_theta":10000}}})").as_object();
    Json::Array layers;
    for (int i = 1; i <= 35; ++i) layers.emplace_back(i % 5 ? "sliding_attention" : "full_attention");
    t["layer_types"] = layers;
    auto cfg = mi::parse_json(R"({"model_type":"gemma4","dtype":"bfloat16","tie_word_embeddings":true,
        "architectures":["Gemma4ForConditionalGeneration"],"eos_token_id":[1,106,50]})").as_object();
    cfg["text_config"] = t;
    const auto good = Json(cfg).dump();
    const auto r = f.inspect(good);
    check(r["gemma4_e2b_config_match"].as_bool() && r["gemma4_e2b_controls_match"].as_bool(), "E2B metadata");
    check(!r["gemma4_e2b_text_layout"].as_bool(true) && !r["gemma4_e2b_bpe_match"].as_bool(true),
          "incomplete E2B fixture accepted");
    auto reject = [&](const Json& bad) {
        check(!f.inspect(bad.dump())["gemma4_e2b_config_match"].as_bool(true), "E2B config override accepted");
    };
    for (const auto key : {"rope_traditional", "rope_theta", "rope_scaling", "rotary_dim", "hidden_act",
                           "vocab_size", "vocab_size_per_layer_input", "num_kv_shared_layers", "eos_token_id",
                           "hidden_size", "head_dim", "use_double_wide_mlp", "num_experts"}) {
        auto changed = t;
        changed[key] = key == string("rope_traditional") ? Json(true) : Json(7);
        auto bad = cfg;
        bad["text_config"] = changed;
        reject(bad);
        bad = cfg;
        bad[key] = 7;
        reject(bad);
    }
    for (auto side : {"full_attention", "sliding_attention"}) {
        for (auto key : {"factor", "type", "rope_traditional", "rope_theta", "partial_rotary_factor"}) {
            auto rope = t["rope_parameters"].as_object();
            auto part = rope[side].as_object();
            part[key] = key == string("type") ? Json("default") : Json(2);
            rope[side] = part;
            auto changed = t;
            changed["rope_parameters"] = rope;
            auto bad = cfg;
            bad["text_config"] = changed;
            reject(bad);
        }
    }
    auto bad = cfg;
    bad["architectures"] = Json::Array{"OtherForCausalLM"};
    reject(bad);
    bad = cfg;
    bad["image_token_id"] = 106;
    reject(bad);
    auto wrong_schedule = t;
    layers[14] = "sliding_attention";
    wrong_schedule["layer_types"] = layers;
    bad = cfg;
    bad["text_config"] = wrong_schedule;
    reject(bad);
    for (auto stops : {"[1,106]", "[1,106,50.0]", "[1,50,50]", "[1,106,50,777]"}) {
        // Preserve invalid numeric types such as 50.0 rather than serializing them back as 50.
        const auto primary = string(good).replace(good.find("[1,106,50]"), 10, stops);
        check(!f.inspect(primary)["gemma4_e2b_config_match"].as_bool(true), "primary EOS override accepted");
        f.write("generation_config.json", string(generation).replace(generation.find("[1,106,50]"), 10, stops));
        reject(cfg);
        f.write("generation_config.json", generation);
    }
    for (auto [find, replacement] : {std::pair{R"("id":106)", R"("id":105)"},
                                     {R"("<|tool_response>":50)", R"("<|tool_response>":99)"},
                                     {R"("type":"BPE")", R"("type":"WordLevel")"},
                                     {R"("special":true)", R"("special":false)"}}) {
        f.write("tokenizer.json", string(controls).replace(controls.find(find), std::strlen(find), replacement));
        check(!f.inspect(good)["gemma4_e2b_controls_match"].as_bool(true), "E2B control override accepted");
    }
    f.write("tokenizer.json", controls);
    auto with_aliases = mi::parse_json(tokenizer).as_object();
    with_aliases["processor_class"] = "Gemma4Processor";
    with_aliases["backend"] = "tokenizers";
    with_aliases["eot_token"] = "<turn|>";
    with_aliases["response_schema"] = Json::Object{};
    f.write("tokenizer_config.json", Json(with_aliases).dump());
    check(f.inspect(good)["gemma4_e2b_controls_match"].as_bool(), "text-compatible processor metadata");
    Json::Object conflicting;
    conflicting["sot_token"] = "<turn|>";
    with_aliases["model_specific_special_tokens"] = std::move(conflicting);
    f.write("tokenizer_config.json", Json(with_aliases).dump());
    check(!f.inspect(good)["gemma4_e2b_controls_match"].as_bool(true), "conflicting control alias");
    f.write("tokenizer_config.json", string(tokenizer).replace(tokenizer.find("<eos>"), 5, "<turn|>"));
    check(!f.inspect(good)["gemma4_e2b_controls_match"].as_bool(true), "mismatched tokenizer EOS");
}

// Optional, read-only integration check against a caller-supplied local model.
void verify_e2b(const string& dir) {
    const auto r = mi::inspect_model_catalog(dir);
    check(r["gemma4_e2b_text_layout"].as_bool() && r["status"].as_string() == "experimental_candidate",
          "E2B BF16 text layout");
    check(r["modalities"]["text_tensors"].as_int() == 600 && r["num_kv_shared_layers"].as_int() == 20,
          "E2B layer metadata");
    check(!r["automatic"].as_bool(true) && !r["load_approved"].as_bool(true), "E2B load approval");
    check(static_cast<int64_t>(mi::catalog_shards(dir).size()) == r["shard_count"].as_int(), "E2B shard count");
}

} // namespace

int main(int argc, char** argv) {
    try {
        identity();
        index_and_layout();
        malformed();
        dense();
        local_preflight();
        quantized();
        gemma_config();
        check(argc <= 2, "expected at most one local E2B folder");
        if (argc == 2) verify_e2b(argv[1]);
        std::puts("model catalog checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "model catalog test failed: %s\n", e.what());
        return 1;
    }
}
