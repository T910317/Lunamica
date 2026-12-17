// Synthetic CPU-only embedding lookup. Run from the checkout root:
// mkdir -p build-ht
// clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc/core tests/ht_embed.mm src/core/safetensors.mm -framework Metal -framework Foundation -o build-ht/ht_embed
// build-ht/ht_embed
#include "safetensors.hpp"
#include <bit>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace {
constexpr uint32_t rows = 5, width = 2048;
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
std::string quoted_key(const std::string& s) { return "\"" + s + "\""; }
template<typename T>
void shard(const std::string& path, const std::string& key, const char* type, const std::vector<T>& data) {
    const size_t bytes = data.size() * sizeof(T);
    std::string hdr = "{" + quoted_key(key) + ":{\"dtype\":" + quoted_key(type) +
        ",\"shape\":[" + std::to_string(rows) + "," + std::to_string(data.size()/rows) +
        "],\"data_offsets\":[0," + std::to_string(bytes) + "]}}";
    while (hdr.size()%8) hdr += " ";
    const uint64_t len = hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&len),sizeof(len));
    f << hdr;
    f.write(reinterpret_cast<const char*>(data.data()),bytes);
    check(f.good(), "write shard");
}
uint32_t value(uint32_t row, uint32_t col, uint32_t bits) {
    return (row*17 + col*29 + 255) & ((1u << bits)-1);
}
float scale(uint32_t g) { return (int(g%7)-3)/16.f; }
float bias(uint32_t g) { return (int(g%11)-5)/4.f; }

void fixture(const std::string& dir, const std::string& prefix, uint32_t bits, uint32_t group, bool index) {
    std::vector<uint32_t> packed(rows*width*bits/32);
    if (bits==4 || bits==8) {
        auto* bytes = reinterpret_cast<uint8_t*>(packed.data());
        for (uint32_t j=0; j<rows*width; ++j)
            bytes[j*bits/8] |= uint8_t(value(j/width,j%width,bits) << (j*bits%8));
    }
    std::vector<uint16_t> scales(rows*width/group), biases(scales.size());
    for (uint32_t g=0; g<scales.size(); ++g) {
        scales[g] = uint16_t(std::bit_cast<uint32_t>(scale(g)) >> 16);
        biases[g] = uint16_t(std::bit_cast<uint32_t>(bias(g)) >> 16);
    }
    shard(dir+"/a.safetensors",prefix+".weight","U32",packed);
    shard(dir+"/b.safetensors",prefix+".scales","BF16",scales);
    shard(dir+"/c.safetensors",prefix+".biases","BF16",biases);
    if (index) {
        std::ofstream f(dir+"/model.safetensors.index.json");
        f << "{\"weight_map\":{" << quoted_key(prefix+".weight") << ":\"a.safetensors\","
          << quoted_key(prefix+".scales") << ":\"b.safetensors\","
          << quoted_key(prefix+".biases") << ":\"c.safetensors\"}}";
        check(f.good(),"write index");
    }
}

void run(const std::string& dir) {
    mi::CpuMmapQ4Weight reader;
    const std::string name = "model.embed_tokens", vlm = "language_model." + name;
    auto gather = [&](uint32_t bits, uint32_t group) {
        check(reader.in_dim()==width && reader.out_dim()==rows,"logical dimensions");
        const int tokens[] = {4,0,-1,1,2,5,3,4};
        std::vector<float> out(std::size(tokens)*width+2,1234.f);
        reader.gather_f32(tokens,int(std::size(tokens)),out.data()+1);
        check(out.front()==1234.f && out.back()==1234.f,"output bounds");
        for (uint32_t j=0; j<std::size(tokens)*width; ++j) {
            const uint32_t id = uint32_t(tokens[j/width]);
            const uint32_t row = id < rows ? id : 0;
            const uint32_t g = (row*width+j%width)/group;
            const float ref = value(row,j%width,bits)*scale(g)+bias(g);
            check(out[j+1]==ref,"row or group mismatch");
        }
        reader.close();
    };
    fixture(dir,name,4,64,false);
    check(reader.open(dir,name),"default Q4");
    gather(4,64);
    fixture(dir,vlm,8,64,true);
    check(!reader.open(dir,name,width),"wrong prefix accepted");
    check(reader.open(dir,vlm,width),"Q8 g64");
    gather(8,64);
    fixture(dir,name,4,128,true);
    check(reader.open(dir,name,width),"Q4 g128 after Q8");
    gather(4,128);
    fixture(dir,name,8,32,true);
    check(!reader.open(dir,name,width) && !reader.valid(),"Q8 g32 accepted");
    fixture(dir,name,6,64,true);
    check(!reader.open(dir,name,width) && !reader.valid(),"Q6 accepted");
}
}
int main() {
    char path[] = "build-ht/embed-XXXXXX";
    if (!mkdtemp(path)) return 2;
    int status = 0;
    try { run(path); std::puts("PASS Q8 g64, legacy Q4, prefix, index, invalid ids, unsupported formats"); }
    catch (const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); status=1; }
    std::filesystem::remove_all(path);
    return status;
}
