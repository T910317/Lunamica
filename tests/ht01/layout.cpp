#include <initializer_list>
#include "ht_layout.hpp"
#include <cassert>
#include <stdexcept>
int main(){
    using q4m::affine_width;
    for (unsigned bits : {4,6,8}) {
        auto a=affine_width(2048/64,2048*bits/32);
        assert(a.bits==bits && a.in==2048);
    }
    for(auto cols : {-1,0,255,257,320,385,513}) {
        try { (void)affine_width(32,cols); return 1; }catch(const std::runtime_error&){}
    }
    try { (void)affine_width(0,0); return 1; }catch(const std::runtime_error&){}
}
