// Offline Qwen4 preflight. One JSON request per line. No generation or network.
#include "chat_budget.hpp"
#include <charconv>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: lunamica_chat_budget MODEL_DIRECTORY CONTEXT_LENGTH DEFAULT_EFFORT QWEN4_TOOLS_0_OR_1\n";
        return 2;
    }
    const std::string_view s(argv[2]);
    size_t window = 0;
    auto end = s.data() + s.size();
    auto parsed = std::from_chars(s.data(), end, window);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !window) return 2;
    const std::string effort(argv[3]), tools(argv[4]);
    if ((tools != "0" && tools != "1") ||
        (effort != "none" && effort != "minimal" && effort != "low" && effort != "medium" &&
         effort != "high" && effort != "xhigh" && effort != "max")) return 2;
    try {
        mi::Tokenizer tok;
        tok.load(argv[1], "qwen4");
        std::string line;
        bool error = false;
        while (std::getline(std::cin, line)) {
            try {
                const auto b = mi::server_detail::qwen4_chat_budget(tok, mi::parse_json(line, 200000u), window,
                                                                   effort, tools == "1");
                std::cout << "{\"prompt\":" << b.prompt << ",\"reserve\":" << b.reserve
                          << ",\"window\":" << b.window << ",\"fits\":" << (b.fits() ? "true" : "false")
                          << "}" << std::endl;
            } catch (const std::exception&) {
                error = true;
                std::cout << "{\"error\":\"invalid_or_unsupported_request\"}" << std::endl;
            }
        }
        return std::cin.eof() && !error && std::cout.good() ? 0 : 1;
    } catch (const std::exception&) {
        std::cerr << "Unable to initialise the Qwen4 tokenizer.\n";
        return 1;
    }
}
