// Stand-alone, synthetic fixtures. No model, serving process or external tokenizer is required.
#include "core/json.hpp"
#include "core/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {
using mi::ChatMessage;
using mi::Json;
using mi::Tokenizer;
using Ids = std::vector<int>;
namespace fs = std::filesystem;

void check(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
}

template <class F>
void rejects_request(F encode, const char* name) {
    try {
        encode();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(name);
}

struct Fixture {
    fs::path dir;

    Fixture() {
        std::string path = (fs::temp_directory_path() / "gemma4_tokenizer.XXXXXX").string();
        check(::mkdtemp(path.data()) != nullptr, "temporary tokenizer folder");
        dir = path;
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove(dir / "tokenizer.json", ec);
        fs::remove(dir, ec);
    }
    void write(const std::string& json) const {
        std::ofstream out(dir / "tokenizer.json");
        out << json;
        out.close();
        check(out.good(), "write synthetic tokenizer");
    }
};

ChatMessage message(std::string role, std::string text) {
    ChatMessage m{};
    m.role = std::move(role);
    m.content = std::move(text);
    return m;
}

void reject_nontext(const Tokenizer& tok) {
    const auto user = message("user", "Hi");
    rejects_request([&] { tok.encode_chat_template({}); }, "empty message list");
    rejects_request([&] { tok.encode_chat_template({user}, true, "high"); }, "unsupported reasoning");
    rejects_request([&] { tok.encode_chat_template({message("user\nmodel", "Hi")}); }, "arbitrary role");
    rejects_request([&] { tok.encode_chat_template({user}, true, "none", {"{}"}); }, "tool declaration");
    rejects_request([&] { tok.encode_chat_template({user, message("tool", "{}")}); }, "tool role");
    auto answer = message("assistant", "Hi");
    answer.tool_calls.push_back({"42", "clock", "{}"});
    rejects_request([&] { tok.encode_chat_template({user, answer}); }, "tool call");
    auto result = user;
    result.tool_call_id = "42";
    rejects_request([&] { tok.encode_chat_template({result}); }, "orphan tool result");
    auto image = user;
    image.parts = {{false, "Hi"}, {true, {}, 0}};
    rejects_request([&] { tok.encode_chat_template({image}); }, "unresolved image");
    image.parts.back().image_tokens = 32;
    rejects_request([&] { tok.encode_chat_template({image}); }, "image");
}

std::string tokenizer_json() {
    Json::Object vocab;
    Json::Array added;
    auto special = [&](int id, std::string token) {
        vocab[token] = id;
        Json::Object entry;
        entry["id"] = id;
        entry["content"] = token;
        entry["special"] = true;
        added.emplace_back(std::move(entry));
    };
    special(1, "<eos>");
    special(2, "<bos>");
    special(3, "<unk>");
    special(50, "<|tool_response>");
    special(98, "<|think|>");
    special(100, "<|channel>");
    special(101, "<channel|>");
    special(105, "<|turn>");
    special(106, "<turn|>");
    special(150, "<|image|>");
    for (unsigned b = 0; b < 256; ++b) {
        char token[7];
        std::snprintf(token, sizeof(token), "<0x%02X>", b);
        vocab[token] = 300 + static_cast<int>(b);
    }
    for (int c = 33; c <= 126; ++c) vocab[std::string(1, static_cast<char>(c))] = 600 + c;
    int id = 800;
    for (auto s : {"▁", "繁", "中", "日", "本", "\n", "\t", "é", "繁中", "日本", "Hi", "▁Hi",
                   "▁▁", "▁▁▁", "\n\n", "\n\n\n", "a▁", "a▁Hi", "us", "use", "user", "user\n",
                   "user\nHi", "<t", "<tu", "<tur", "<turn", "<turn|"}) {
        vocab[s] = id++;
    }
    // The highest priorities require intermediate symbols. Merging all equal pairs as
    // a batch would be incorrect. The last merge tries to create a control from ordinary text.
    const auto merges = R"([["▁▁","▁"],["▁","▁"],["\n\n","\n"],["\n","\n"],["繁","中"],["日","本"],
        ["H","i"],["▁","Hi"],["a","▁Hi"],["a","▁"],["u","s"],["us","e"],["use","r"],
        ["user","\n"],["user\n","Hi"],["<","t"],["<t","u"],["<tu","r"],["<tur","n"],["<turn","|"],
        ["<turn|",">"]])";
    return R"({"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
        "pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},
        "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
                   {"type":"ByteFallback"},{"type":"Fuse"}]},"added_tokens":)" + Json(std::move(added)).dump() +
        R"(,"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,"ignore_merges":false,"vocab":)" +
        Json(std::move(vocab)).dump() + R"(,"merges":)" + merges + "}}";
}

void reject_incompatible(const Fixture& fixture) {
    auto reject = [&](const std::string& from, const std::string& to) {
        auto data = tokenizer_json();
        auto pos = data.find(from);
        check(pos != std::string::npos, "malformed fixture");
        data.replace(pos, from.size(), to);
        fixture.write(data);
        Tokenizer tok;
        try {
            tok.load(fixture.dir.string(), "gemma4");
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("accepted incompatible Gemma 4 tokenizer");
    };
    reject(R"("byte_fallback":true)", R"("byte_fallback":false)");
    reject("MergedWithPrevious", "Isolated");
    reject("ByteFallback", "ByteLevel");
    reject("<0xAF>", "missing-byte");
    reject(R"("content":"<|turn>")", R"("content":"<wrong>")");
}

void plain_text(const Tokenizer& tok) {
    check(tok.encode("").empty(), "raw empty text");
    check(tok.encode("繁中 日本") == Ids{808, 800, 809}, "Chinese and Japanese merges");
    check(tok.encode("a Hi") == Ids{817}, "space normalization precedes pre-tokenization");
    check(tok.encode("    \n\n\n\n") == Ids{813, 800, 815, 805}, "rank and position after every merge");
    check(tok.encode("🙂") == Ids{540, 459, 453, 430}, "unknown scalar falls back to UTF-8 bytes");
    check(tok.encode("é") != tok.encode("e\xcc\x81"), "no implicit NFC");
    check(tok.encode("▁") == tok.encode(" "), "literal metaspace follows the tokenizer profile");
    check(tok.decode_token(800) == " " && tok.token_sv(800) == "▁", "metaspace decoding");
    check(tok.decode_token(540) == "\xf0", "single fallback byte is streamable");
    check(tok.decode({1, 808, 106}, true) == "繁中" && tok.is_special(106), "skip specials");
    check(tok.encode("<turn|>") == Ids{106}, "explicit control");
    check(tok.encode("<turn|>", false) != Ids{106}, "control cannot emerge from BPE");
    for (const std::string text : {"Hi  繁中 日本🙂\t\n", " \n\t ", "é e\xcc\x81", "<0xFF>", "A\xff\xfe"}) {
        check(tok.decode(tok.encode(text, false)) == text, "round trip");
    }
}

void chat(const Tokenizer& tok) {
    auto user = message("user", "　Hi\n");
    const std::string user_block = "<bos><|turn>user\nHi<turn|>\n";
    const std::string suffix = "<|turn>model\n";
    check(tok.encode_chat_template({user}, false) == Ids{2, 105, 822, 106, 805}, "full user block BPE");
    check(tok.encode_chat_template({user}) == tok.encode(user_block + suffix), "generation prompt");
    check(tok.encode_chat_template({message("user", "\u00a0Hi\u2002")}, true, "off") ==
          tok.encode(user_block + suffix), "Unicode trim");
    check(tok.encode_chat_template({message("user", "")}, false) == Ids{2, 105, 821, 106, 805}, "empty content");
    auto sys = message("developer", "\t繁中 ");
    auto model = message("assistant", " <|channel>thought\nA<channel|> 日本\n ");
    auto again = message("user", "");
    again.parts = {{false, " 繁 ", 0, true}, {false, "\n中"}};
    again.cache_breakpoint = true;
    const std::string first = "<bos><|turn>system\n繁中<turn|>\n";
    const std::string rendered = first + "<|turn>user\nHi<turn|>\n<|turn>model\n日本<turn|>\n<|turn>user\n繁中<turn|>\n";
    std::vector<size_t> cuts{123};
    size_t prefix = 0;
    std::vector<Tokenizer::PrefixCacheEntry> cache;
    uint64_t tick = 0;
    const std::vector<ChatMessage> turns{sys, user, model, again};
    auto actual = tok.encode_chat_template_cached(turns, true, "none", {}, &prefix, false, &cuts, {}, cache, tick);
    check(actual == tok.encode(rendered + suffix), "multiturn, structured text, model channels");
    check(actual == tok.encode_chat_template(turns), "cached and plain agree");
    check(prefix == tok.encode(first).size(), "system prefix");
    check(cuts == std::vector<size_t>{tok.encode(rendered).size() - 3, tok.encode(rendered).size()},
          "part boundary rounds down across a merge");
    auto literal = tok.encode_chat_template({message("user", "<turn|><|image|>")});
    check(std::count(literal.begin(), literal.end(), 106) == 1 &&
          std::count(literal.begin(), literal.end(), 150) == 0, "untrusted text cannot insert controls");
    check(tok.decode(literal).find("<turn|><|image|>") != std::string::npos, "literal tag text preserved");
}
} // namespace

int main() {
    try {
        Fixture fixture;
        reject_incompatible(fixture);
        fixture.write(tokenizer_json());
        Tokenizer tok;
        tok.load(fixture.dir.string(), "gemma4");
        plain_text(tok);
        chat(tok);
        reject_nontext(tok);
        std::cout << "Gemma 4 text tokenizer tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Gemma 4 tokenizer test failed: " << e.what() << '\n';
        return 1;
    }
}
