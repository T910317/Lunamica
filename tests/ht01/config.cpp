#include "ht_config.hpp"
#include <cassert>
int main() {
    using mi::parse_json;
    using q4m::ht_mixed;
    assert(!ht_mixed(parse_json("{}")));
    assert(!ht_mixed(parse_json(R"({"quantization":{"bits":4,"group_size":64}})")));
    assert(ht_mixed(parse_json(R"({"quantization":{"bits":6,"group_size":64,"mode":"affine","lm_head":{"bits":8,"group_size":64}}})")));
    for (auto str : {
        R"({"quantization":{"bits":6,"group_size":32}})",
        R"({"quantization":{"bits":6,"group_size":64,"mode":"mxfp4"}})",
        R"({"quantization_config":{"bits":6,"group_size":64,"model.a":{"bits":4,"group_size":64}}})",
        R"({"quantization":{"bits":6,"group_size":64},"quantization_config":{"bits":4}})",
        R"({"quantization":{"bits":6,"group_size":64,"model.a":{"bits":8,"group_size":128}}})"
    }) {
        try { (void)ht_mixed(parse_json(str)); return 1; }
        catch (const std::runtime_error&) {}
    }
}
