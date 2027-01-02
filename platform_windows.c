#include <string.h>
#include <windows.h>
#include "platform_bridge.h"

static const char *const TB_NO_METAL = "Metal backend is only available on macOS";

int32_t tb_os_kind(void) {
    return TB_OS_WINDOWS;
}

uint64_t tb_dlopen(const char *path, int32_t flags) {
    (void)flags;
    return (uint64_t)(uintptr_t)LoadLibraryA(path);
}

uint64_t tb_dlsym(uint64_t lib, const char *name) {
    return (uint64_t)(uintptr_t)GetProcAddress((HMODULE)(uintptr_t)lib, name);
}

uint64_t tb_metal_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(TB_NO_METAL);
    if (n > len) n = len;
    if (n > 0) memcpy(buf, TB_NO_METAL, n);
    return (uint64_t)n;
}

int32_t tb_metal_open(uint64_t *out_ctx, uint8_t *name_buf, size_t name_cap, uint64_t *out_name_len, uint64_t *out_rec_mem) {
    (void)out_ctx; (void)name_buf; (void)name_cap; (void)out_name_len; (void)out_rec_mem;
    return -1;
}

void tb_metal_close(uint64_t ctx) { (void)ctx; }
uint64_t tb_metal_allocated_bytes(uint64_t ctx) { (void)ctx; return 0; }

int32_t tb_metal_alloc(uint64_t ctx, uint64_t bytes, uint64_t *out_buf) {
    (void)ctx; (void)bytes; (void)out_buf;
    return -1;
}

int32_t tb_metal_upload_u8(uint64_t ctx, const uint8_t *src, size_t len, uint64_t *out_buf) {
    (void)ctx; (void)src; (void)len; (void)out_buf;
    return -1;
}

int32_t tb_metal_upload_f32(uint64_t ctx, const float *src, size_t len, uint64_t *out_buf) {
    (void)ctx; (void)src; (void)len; (void)out_buf;
    return -1;
}

int32_t tb_metal_write_u8(uint64_t ctx, uint64_t buf, const uint8_t *src, size_t len) {
    (void)ctx; (void)buf; (void)src; (void)len;
    return -1;
}

int32_t tb_metal_write_f32(uint64_t ctx, uint64_t buf, const float *src, size_t len) {
    (void)ctx; (void)buf; (void)src; (void)len;
    return -1;
}

int32_t tb_metal_download_f32(uint64_t ctx, uint64_t buf, float *dst, size_t len) {
    (void)ctx; (void)buf; (void)dst; (void)len;
    return -1;
}

void tb_metal_free(uint64_t ctx, uint64_t buf) { (void)ctx; (void)buf; }
int32_t tb_metal_sync(uint64_t ctx) { (void)ctx; return -1; }

int32_t tb_metal_sgemm_nt(uint64_t ctx, uint64_t a, uint64_t b, uint64_t c,
                          uint32_t m, uint32_t n, uint32_t k, float alpha, float beta) {
    (void)ctx; (void)a; (void)b; (void)c; (void)m; (void)n; (void)k; (void)alpha; (void)beta;
    return -1;
}

int32_t tb_metal_bf16_gemm(uint64_t ctx, uint64_t a, uint64_t b, uint64_t c,
                           uint32_t m, uint32_t n, uint32_t k, uint32_t trans_r) {
    (void)ctx; (void)a; (void)b; (void)c; (void)m; (void)n; (void)k; (void)trans_r;
    return -1;
}

int32_t tb_metal_sdpa_gqa_bf16(uint64_t ctx, uint64_t q, uint64_t k, uint64_t v,
                               uint64_t m, uint64_t o,
                               uint32_t nkvh, uint32_t group, uint32_t seq, uint32_t hd) {
    (void)ctx; (void)q; (void)k; (void)v; (void)m; (void)o;
    (void)nkvh; (void)group; (void)seq; (void)hd;
    return -1;
}

int32_t tb_metal_dispatch(uint64_t ctx, uint32_t kernel_id,
                          uint32_t gx, uint32_t gy, uint32_t gz,
                          uint32_t tx, uint32_t ty, uint32_t tz,
                          const uint64_t *bufs, size_t n_bufs,
                          const uint32_t *params, size_t n_params) {
    (void)ctx; (void)kernel_id; (void)gx; (void)gy; (void)gz;
    (void)tx; (void)ty; (void)tz; (void)bufs; (void)n_bufs; (void)params; (void)n_params;
    return -1;
}
