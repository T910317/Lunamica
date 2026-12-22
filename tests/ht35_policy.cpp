#include "../src/models/qwen4/ht35_policy.hpp"
#include <cstdio>
#include <stdexcept>

int main() {
    using q4m::Ht35Plan;
    auto test = [](bool ok) { if (!ok) throw std::runtime_error("bad HT35 policy"); };
    uint32_t slots[]={0,8,23};
    test(Ht35Plan::valid_slots(slots,3,3));
    slots[1]=7;  // same token, different position among its top eight
    test(!Ht35Plan::valid_slots(slots,3,3));
    slots[1]=24;
    test(!Ht35Plan::valid_slots(slots,3,3));
    test(!Ht35Plan::valid_slots(nullptr,1,1));
    test(!Ht35Plan::valid_slots(slots,4,3));
    uint32_t counts[256]={0};
    counts[0]=32; counts[1]=33; counts[2]=64; counts[3]=65;
    uint32_t items[]={1,1,2,1};
    test(Ht35Plan::valid_work(counts,items,65));
    items[2]=3;
    test(!Ht35Plan::valid_work(counts,items,65));
    items[2]=2; items[3]=0;
    test(!Ht35Plan::valid_work(counts,items,65));
    auto census = Ht35Plan::parse("census", 40);
    test(census.census && !census.split && census.rows == 0);
    auto s = Ht35Plan::parse("split/128/33/0:255,39:0", 40);
    test(s.split && s.expert[39] == 0 && s.expert[0] == 255 && s.expert[38] == -1);
    test(!s.eligible(0) && !s.eligible(32) && s.eligible(33) && s.eligible(128) && !s.eligible(129));
    auto p = Ht35Plan::parse("shadow/64/1/2:9", 40);
    test(!p.split && !p.census && p.expert[2] == 9 && p.eligible(1));
    auto sg=Ht35Plan::parse("split-sg/128/1/1:3@3",40);
    test(sg.split && sg.sg && !sg.cpu && sg.gain==3);
    sg=Ht35Plan::parse("shadow-sg/256/32/6:35",40);
    test(!sg.split && sg.sg && !sg.cpu && sg.gain==0);
    auto cpu=Ht35Plan::parse("cpu/128/1/0:7",40);
    test(cpu.cpu && !cpu.census && !cpu.split);
    auto h=Ht35Plan::parse("split/2048/512/6:35@5",40);
    test(h.blocks()==4 && h.gain==5 && h.eligible(1792) && !h.eligible(511));
    test(Ht35Plan::parse("shadow/1536/1/1:0",40).blocks()==3);
    for (auto bad : {"split/256/1/1:0@1", "split/1023/1/0:0", "split/2049/512/6:35",
                     "split/2048/512/6:35@7@3","shadow/2048/32/0:1@","", "split", "shadow/64/0/0:0", "shadow/64/65/0:0", "shadow/128/1/40:5",
                     "split/128/1/0:256", "split/128/1/1:0,1:1", "split/0/1/0:1", "split/33/1/2:3",
                     "census/", "split/128/1/0:-1", "split/128/1/0:1,", "split/128/1/1:1/s",
                     "split/128/1/1:1x", "split/128/1/1:2:3", "split/128/1/", "split/512/2/2:1,,1:3",
                     "shadow/64/1/0:2,1:3,2:6,3:0,4:1,5:2,6:2,7:4,8:6"}) {
        try { (void)Ht35Plan::parse(bad,40); } catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error(bad);
    }
    std::puts("PASS HT35 plan, overflow, threshold and expert isolation");
}
