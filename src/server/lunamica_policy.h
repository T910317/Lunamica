#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
uint8_t luna_short_v1(uint8_t eligible, uint64_t prompt, int64_t limit);
uint8_t luna_interactive_v1(uint8_t mode, uint64_t prompt, int64_t limit);
uint8_t luna_tool_turn_v1(uint8_t eligible, uint8_t thinking, uint64_t prompt, int64_t limit);
uint8_t luna_auto_guest_v1(uint8_t enabled, uint8_t eligible, uint8_t thinking, uint8_t required,
                           uint64_t prompt, int64_t limit);
uint8_t luna_prompt_only_v1(uint8_t enabled, uint8_t timed, uint8_t extended,
                            uint8_t stored, uint8_t plain, uint8_t clean);
uint8_t luna_tool_prefix_v1(uint8_t eligible, int32_t start, int32_t cut, int32_t total);
uint8_t luna_cold_guest_v1(uint8_t eligible, int32_t start, int32_t cut, int32_t total, int32_t behind);
uint8_t luna_tool_span_v1(uint8_t eligible, int32_t start, int32_t cut, int32_t total);
int64_t luna_loan_us_v1(int32_t used, int64_t elapsed_us);
int64_t luna_spare_us_v1(int32_t initial, int32_t fresh, int32_t used, int64_t elapsed_us);
int64_t luna_early_us_v1(int32_t fresh, int32_t used, int64_t elapsed_us, int32_t initial);
int64_t luna_backlog_us_v1(int32_t fresh, int32_t used, int64_t elapsed_us, int32_t initial);
int64_t luna_last_us_v1(int32_t fresh, int32_t used, int64_t elapsed_us, int32_t initial);
uint8_t luna_timed_text_v1(int32_t initial, int32_t priority, int32_t left, int32_t waiting,
                           int32_t live, int32_t safe);
int64_t luna_progress_us_v1(int32_t fresh, int32_t used, int64_t elapsed_us, uint8_t mixed);
int64_t luna_advance_us_v1(int32_t fresh, int32_t span, int32_t used, int64_t elapsed_us, uint8_t mode);
int64_t luna_burst_us_v1(int32_t fresh, int32_t used, int64_t elapsed_us, uint8_t mixed, int32_t initial);
uint8_t luna_park_v1(uint8_t guest, int32_t generated, int64_t elapsed_us);
uint8_t luna_park_v2(uint8_t guest, int32_t generated, int64_t elapsed_us, int64_t loan_us);
int32_t luna_short3_v1(int32_t waiting);
uint8_t luna_recheck_v1(int32_t round, int32_t prev, int32_t pos, int32_t end, int32_t waiting);
uint8_t luna_admit8_v1(int32_t used, int64_t elapsed_us);
uint8_t luna_recheck8_v1(int32_t round, int32_t prev, int32_t pos, int32_t end, int32_t waiting);
uint8_t luna_extra_short_v1(int32_t waiting, int32_t served, int64_t elapsed_ms);
uint8_t luna_drain_v1(uint8_t eligible, int32_t round, int32_t prior, int32_t waiting,
                      int32_t served, int64_t elapsed_ms);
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
