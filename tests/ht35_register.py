#!/usr/bin/env python3
"""Build and run an isolated alternate prefill PSO against the enabled HT35 TAIL baseline."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/models/qwen4"
CASES = {"skew": 20, "spread": 20, "uniform": 12, "short": 12}


def audit():
    """Recover each logical code from row-local bytes for both SIMD mappings."""
    for bits in (6, 8):
        mask = (1 << bits) - 1
        for seed in range(8):
            rows = [[(19*k + 13*n + 3*seed + (k ^ n ^ seed)) & mask for k in range(64)]
                    for n in range(8)]
            packed = [sum(v << (k*bits) for k, v in enumerate(row)).to_bytes(bits*8, "little")
                      for row in rows]
            seen = set()
            for lane in range(32):
                fm = ((lane >> 2) & 4) + ((lane >> 1) & 3)
                fn = ((lane >> 2) & 2)*2 + (lane & 1)*2
                for n in (fn, fn+1):
                    for q in range(4):
                        start = q*2*bits
                        chunk = packed[n][start:start+2*bits]
                        assert len(chunk) == 2*bits
                        for half in (0, 1):
                            k = 8*half+fm
                            owner = 4*n + 2*half + fm//4
                            back = int(bits == 6 and owner % 4 == 3)
                            offset = (owner % 4)*bits//2 - back
                            data = chunk[offset:offset+4]
                            assert len(data) == 4 and 0 <= owner < 32
                            quartet = int.from_bytes(data, "little") >> (8*back + bits*(fm%4))
                            word = int.from_bytes(chunk, "little") >> (bits*k)
                            assert (quartet & mask) == (word & mask) == rows[n][16*q+k]
                            seen.add((n, 16*q+k))
            assert len(seen) == 8*64


def source():
    # Reuse all original packed load helpers, kernel bindings, fixtures and exact checks.
    native = (SRC / "ht_moe_metal.hpp").read_text().split('R"HTMSL(')[1].split(')HTMSL"')[0]
    tile = (SRC / "ht_moe_tile.hpp").read_text().split('R"MSL(')[1].split(')MSL"')[0]
    tail = tile[tile.index("#if defined(HT35_TAIL)"):]
    tail = re.sub(r"    threadgroup float[^\n]+\n", "", tail)
    tail = tail.replace(", threadgroup float* g, threadgroup float* u", "")
    tail = tail.replace(",lane,g,u)", ",lane)")
    tail = re.sub(r",lane,slab,slab(?:\+512)?\)", ",lane)", tail)
    tail = tail.replace("#ifdef HT_BM64\n    if (sh)", "#if 1\n    if (sh)")
    assert "slab" not in tail and "threadgroup float" not in tail and tail.count("#if 1") == 2
    kernel = Path(__file__).with_suffix(".metal").read_text()
    probe = (ROOT / "tests/ht35_tail.mm").read_text()
    start = probe.index("    unsetenv(flag);")
    end = probe.index("    const auto w=tail_fixture(dev);")
    setup = r'''
    setenv(flag,"1",1);
    Core base,tail;
    base.init(dev,d);
    tail.init(dev,d);
    require(base.native.tail_enabled && tail.native.tail_enabled &&
            base.can_route_only(2048) && tail.can_route_only(2048),"TAIL and BM64 required");
    const std::string mode=std::getenv("HT35_REGISTER_TEST");
    const std::string layout=std::getenv("HT35_LAYOUT");
    const std::string src=R"HT35(
#include <metal_stdlib>
using namespace metal;
constant uint D=2048u,I=512u,E=256u,K=8u,HC=4u;
@REGISTER@
)HT35";
    auto install=[&](bool large) {
        const std::string tag=layout+(large?"ht35_register64":"ht35_register32");
        const char* define=large?"#define HT_BM64 1\n":"#define HT35_TAIL 1\n";
        const std::string option=layout=="quartet"?"#define Q6_QUARTET 1\n":"";
        id lib=mi::MetalContext::compile_source_cached(dev,tag,option+define+src);
        for (bool gate : {true,false}) {
            if ((mode=="gate" && !gate)||(mode=="down" && gate)) continue;
            auto pipe=(id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(
                dev,tag,lib,gate?"ht_tile_gu":"ht_tile_down");
            require(pipe && pipe.threadExecutionWidth==32 && pipe.maxTotalThreadsPerThreadgroup>=128,
                    "invalid register pipeline");
            require(pipe.staticThreadgroupMemoryLength==0,"register variant still consumes scratch memory");
            auto& m=tail.native;
            if (large && gate) m.tile64_gu=pipe;
            if (large && !gate) m.tile64_down=pipe;
            if (!large && gate) m.tile_gu=pipe;
            if (!large && !gate) m.tile_down=pipe;
        }
    };
    if(mode!="bm64") install(false);
    if(mode!="bm32") install(true);
'''
    probe = probe[:start] + setup.replace("@REGISTER@", native + kernel + tail) + probe[end:]
    probe = probe[:probe.index("    tail.init(dev,d);\n    require(!tail.native.tail_enabled")] + probe[probe.index('    std::fprintf(stderr,"PASS exact'):]
    probe = probe.replace("base_ms,tail_ms", "base_ms,register_ms")
    probe = probe.replace("round<rounds;", 'round<(std::getenv("HT35_SMOKE")?std::min(2u,rounds):rounds);')
    return probe


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    mm = directory / "register.mm"
    mm.write_text(source())
    subprocess.run(["clang++", "-std=c++20", "-fobjc-arc", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-Isrc", "-Isrc/core", "-Isrc/models/qwen4", "-Ishaders", "-Itests", mm,
                    "src/core/safetensors.mm", "src/core/metal_ctx.mm", "-framework", "Foundation",
                    "-framework", "Metal", "-o", directory / "register"], cwd=ROOT, check=True)


def summarize(rows):
    for key in CASES:
        group = [r for r in rows if r["case"] == key]
        a = [float(r["base_ms"]) for r in group]
        b = [float(r["register_ms"]) for r in group]
        gains = [100*(1-y/x) for x, y in zip(a, b)]
        print(key, len(a), *(round(statistics.median(v), 4) for v in (a,b,gains)),
              sum(g>0 for g in gains), round(100*(1-sum(b)/sum(a)), 4), file=sys.stderr)


def measure(directory, mode, repeats, smoke, layout):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LUNAMICA_","MOMETAL_","HT35_"))}
    env.update(MOMETAL_NO_BINARCHIVE="1", MOMETAL_SHADER_OVERRIDE_DIR=str(ROOT / "shaders"), HT35_REGISTER_TEST=mode)
    env["HT35_LAYOUT"]=layout
    if smoke:
        env["HT35_SMOKE"]="1"
    rows = []
    for i in range(repeats):
        run = subprocess.run([directory / "register"], cwd=ROOT, env=env, capture_output=True,
                             text=True, timeout=120)
        if run.returncode or "PASS exact" not in run.stderr:
            raise RuntimeError(run.stderr)
        batch = list(csv.DictReader(io.StringIO(run.stdout)))
        assert [(r["case"], int(r["round"])) for r in batch] == [
            (k,j) for k,n in CASES.items() for j in range(2 if smoke else n)]
        assert all(r["first"] == "AB"[int(r["round"])%2] for r in batch)
        rows.extend({"trial":i+1, "mode":mode, "layout":layout, **r} for r in batch)
        print("PASS", mode, i+1, "exact intermediates, slots, weighted outputs", file=sys.stderr)
        summarize(batch)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    summarize(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--mode",default="all",choices=("all","gate","down","bm32","bm64"))
    parser.add_argument("--repeat",type=int,choices=range(1,6),default=1)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--layout",choices=("word","quartet"),default="word")
    parser.add_argument("--build-only",action="store_true")
    parser.add_argument("--run-only",action="store_true")
    args=parser.parse_args()
    audit()
    directory=args.directory.resolve()
    if not args.run_only:
        build(directory)
    if not args.build_only:
        measure(directory,args.mode,args.repeat,args.smoke,args.layout)
