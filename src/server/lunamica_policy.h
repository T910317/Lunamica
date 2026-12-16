#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
uint8_t luna_short_v1(uint8_t eligible, uint64_t prompt, int64_t limit);
int32_t luna_first_v1(uint8_t waiting, int32_t prior, int32_t current, int64_t age_ms, int32_t rows);
int32_t luna_second_v1(int32_t first, int32_t end, int32_t cut);
uint8_t luna_bypass_v1(uint8_t enabled, int32_t remaining, int32_t rounds, int32_t drafted,
                       int32_t accepted, int32_t produced, int64_t clipped_us);
/* Only 1 permits writing. 0 off, -1 short, -2 over cap, -3 write budget,
   -4 low free space, -5 not worth it, -6 bad input.
   Zero cap or budget disables that limit. cap applies to this checkpoint,
   written counts bytes in this budget window. free_bytes must always cover
   bytes plus the min_free reserve. A zero reserve still requires room for bytes. */
int32_t luna_disk_v1(uint8_t enabled, uint64_t tokens, uint64_t min_tokens, uint64_t bytes,
                     uint64_t cap, uint64_t written, uint64_t budget, uint64_t free_bytes,
                     uint64_t min_free, uint32_t reuse, uint64_t prefill_us, uint64_t write_us,
                     uint64_t read_us);
#ifdef __cplusplus
}
#endif
