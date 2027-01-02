#pragma once
#include <stddef.h>
#include <stdint.h>

// OS kind constants returned by tb_os_kind().
#define TB_OS_LINUX   1
#define TB_OS_MACOS   2
#define TB_OS_WINDOWS 3

// Cross-platform OS probe and dynamic library loading.
int32_t  tb_os_kind(void);
uint64_t tb_dlopen(const char *path, int32_t flags);
uint64_t tb_dlsym(uint64_t lib, const char *name);

// Metal compute backend C ABI (implemented in metal_bridge.m on macOS; stubbed elsewhere).
// Every int32_t function returns 0 on success and < 0 on failure; retrieve details via tb_metal_last_error.
uint64_t tb_metal_last_error(uint8_t *buf, size_t len);
int32_t  tb_metal_open(uint64_t *out_ctx, uint8_t *name_buf, size_t name_cap, uint64_t *out_name_len, uint64_t *out_rec_mem);
void     tb_metal_close(uint64_t ctx);
uint64_t tb_metal_allocated_bytes(uint64_t ctx);
int32_t  tb_metal_alloc(uint64_t ctx, uint64_t bytes, uint64_t *out_buf);
int32_t  tb_metal_upload_u8(uint64_t ctx, const uint8_t *src, size_t len, uint64_t *out_buf);
int32_t  tb_metal_upload_f32(uint64_t ctx, const float *src, size_t len, uint64_t *out_buf);
int32_t  tb_metal_write_u8(uint64_t ctx, uint64_t buf, const uint8_t *src, size_t len);
int32_t  tb_metal_write_f32(uint64_t ctx, uint64_t buf, const float *src, size_t len);
int32_t  tb_metal_download_f32(uint64_t ctx, uint64_t buf, float *dst, size_t len);
void     tb_metal_free(uint64_t ctx, uint64_t buf);
int32_t  tb_metal_sync(uint64_t ctx);
int32_t  tb_metal_sgemm_nt(uint64_t ctx, uint64_t a, uint64_t b, uint64_t c,
                           uint32_t m, uint32_t n, uint32_t k, float alpha, float beta);
int32_t  tb_metal_bf16_gemm(uint64_t ctx, uint64_t a, uint64_t b, uint64_t c,
                              uint32_t m, uint32_t n, uint32_t k, uint32_t trans_r);
int32_t  tb_metal_sdpa_gqa_bf16(uint64_t ctx, uint64_t q, uint64_t k, uint64_t v,
                                  uint64_t m, uint64_t o,
                                  uint32_t nkvh, uint32_t group, uint32_t seq, uint32_t hd);
int32_t  tb_metal_dispatch(uint64_t ctx, uint32_t kernel_id,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t tx, uint32_t ty, uint32_t tz,
                           const uint64_t *bufs, size_t n_bufs,
                           const uint32_t *params, size_t n_params);
