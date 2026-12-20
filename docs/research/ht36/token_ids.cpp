// Produce Qwen3.5 user-turn IDs from stdin with the same host code as the CLI.
// Optionally verify an explicit document boundary at a UTF-8 byte offset.
#include "core/tokenizer.hpp"
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    try {
        mi::Tokenizer tok;
        tok.load(argv[1], "qwen38");
        const std::string text((std::istreambuf_iterator<char>(std::cin)), {});
        mi::ChatMessage msg{};
        msg.role = "user";
        msg.content = text;
        const auto ids = tok.encode_chat_template({msg}, true, "none");
        if (argc == 3) {
            size_t used = 0;
            const size_t pos = std::stoull(argv[2], &used);
            if (argv[2][used] || !pos || pos >= text.size() ||
                (static_cast<unsigned char>(text[pos]) & 0xc0) == 0x80) return 2;
            msg.content.clear();
            msg.parts = {{false, text.substr(0, pos), 0, true},
                         {false, text.substr(pos), 0, false}};
            msg.cache_breakpoint = true;
            std::vector<size_t> cuts;
            const auto marked = tok.encode_chat_template({msg}, true, "none", {},
                                                         nullptr, true, &cuts);
            if (ids != marked || cuts.empty() || cuts.front() >= ids.size()) {
                std::cerr << "Prompt changed or no document boundary\n";
                return 3;
            }
            std::cerr << cuts.front() << '\n';
        }
        std::cout << "[";
        for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
        std::cout << "]\n";
    } catch (const std::exception&) {
        std::cerr << "Could not encode local prompt\n";
        return 1;
    }
}
