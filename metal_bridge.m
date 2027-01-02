#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dlfcn.h>
#include <string.h>
#include "platform_bridge.h"

#define TB_NUM_KERNELS 26

static const char tb_msl[] = {
#embed "metal_kernels.metal"
    , 0
};

static const char *const tb_kernel_names[TB_NUM_KERNELS] = {
    "f32_to_bf16",
    "f8_e4m3_to_bf16",
    "gemm_nt_bf16_f32",
    "add_bias_f32",
    "flash_attn_128",
    "rms_norm_f32",
    "adaln_mod_f32",
    "gated_residual_add_f32",
    "add_inplace_f32",
    "swiglu_inplace_f32",
    "silu_inplace_f32",
    "gelu_tanh_inplace_f32",
    "rope_1d_neox_apply_f32",
    "rope_3d_interleaved_apply_f32",
    "copy_slice_f32",
    "softmax_rows_f32",
    "channel_rms_norm_chw_f32",
    "im2col_3x3_pad1_tile_f32",
    "col_out_to_chw_tile_bias_f32",
    "chw_to_hwc_f32",
    "nearest_upsample_2x_chw_f32",
    "pack_sdpa_q_bf16",
    "pack_sdpa_kv_bf16",
    "build_sdpa_mask_bf16",
    "unpack_sdpa_gate_f32",
    "f8_e4m3_to_bf16_transpose",
};

static _Thread_local char tb_err[2048];

static int32_t tb_fail(const char *msg) {
    strlcpy(tb_err, msg ? msg : "unknown Metal error", sizeof(tb_err));
    return -1;
}

static int32_t tb_fail_ns(NSError *e, const char *fallback) {
    return tb_fail(e ? e.localizedDescription.UTF8String : fallback);
}

int32_t tb_os_kind(void) {
    return TB_OS_MACOS;
}

uint64_t tb_dlopen(const char *path, int32_t flags) {
    return (uint64_t)(uintptr_t)dlopen(path, flags);
}

uint64_t tb_dlsym(uint64_t lib, const char *name) {
    return (uint64_t)(uintptr_t)dlsym((void *)(uintptr_t)lib, name);
}

@interface TBMpsGemmPlan : NSObject {
@public
    MPSGraph *graph;
    MPSGraphTensor *tA;
    MPSGraphTensor *tB;
    MPSGraphTensor *tC;
}
@end

@implementation TBMpsGemmPlan
@end

@interface TBMpsSdpaPlan : NSObject {
@public
    MPSGraph *graph;
    MPSGraphTensor *tQ;
    MPSGraphTensor *tK;
    MPSGraphTensor *tV;
    MPSGraphTensor *tM;
    MPSGraphTensor *tO;
}
@end

@implementation TBMpsSdpaPlan
@end

@interface TBMetalCtx : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> psos[TB_NUM_KERNELS];
    MPSCommandBuffer *cb;
    id<MTLComputeCommandEncoder> enc;
    NSMutableArray<id<MTLBuffer>> *deferred_frees;
    NSMutableDictionary<NSString *, TBMpsGemmPlan *> *gemm_plans;
    NSMutableDictionary<NSString *, TBMpsSdpaPlan *> *sdpa_plans;
}
@end

@implementation TBMetalCtx
@end

static inline TBMetalCtx *as_ctx(uint64_t h) {
    return (__bridge TBMetalCtx *)(void *)(uintptr_t)h;
}

static inline id<MTLBuffer> as_buf(uint64_t h) {
    return (__bridge id<MTLBuffer>)(void *)(uintptr_t)h;
}

static inline uint64_t keep_obj(id o) {
    return (uint64_t)(uintptr_t)(__bridge_retained void *)o;
}

static void end_enc(TBMetalCtx *c) {
    if (c->enc != nil) {
        [c->enc endEncoding];
        c->enc = nil;
    }
}

static void ensure_cb(TBMetalCtx *c) {
    if (c->cb == nil) {
        c->cb = [MPSCommandBuffer commandBufferFromCommandQueue:c->queue];
    }
}

static void ensure_enc(TBMetalCtx *c) {
    ensure_cb(c);
    if (c->enc == nil) {
        c->enc = [c->cb computeCommandEncoder];
    }
}

static int32_t flush_and_wait(TBMetalCtx *c) {
    end_enc(c);
    if (c->cb == nil) {
        return 0;
    }
    MPSCommandBuffer *cb = c->cb;
    c->cb = nil;
    [cb commit];
    [cb waitUntilCompleted];
    [c->deferred_frees removeAllObjects];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return tb_fail_ns(cb.error, "Metal command buffer failed");
    }
    return 0;
}

uint64_t tb_metal_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(tb_err);
    if (n > len) n = len;
    if (n > 0) memcpy(buf, tb_err, n);
    return (uint64_t)n;
}

int32_t tb_metal_open(uint64_t *out_ctx, uint8_t *name_buf, size_t name_cap, uint64_t *out_name_len, uint64_t *out_rec_mem) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return tb_fail("no Metal device available");
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return tb_fail("failed to create Metal command queue");

        NSString *src = [[NSString alloc] initWithUTF8String:tb_msl];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) return tb_fail_ns(err, "failed to compile Metal shader library");

        TBMetalCtx *c = [TBMetalCtx new];
        c->dev = dev;
        c->queue = queue;
        c->lib = lib;
        c->cb = nil;
        c->enc = nil;
        c->deferred_frees = [NSMutableArray new];
        c->gemm_plans = [NSMutableDictionary new];
        c->sdpa_plans = [NSMutableDictionary new];

        for (uint32_t i = 0; i < TB_NUM_KERNELS; ++i) {
            NSString *kname = [NSString stringWithUTF8String:tb_kernel_names[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:kname];
            if (!fn) {
                char msg[256];
                snprintf(msg, sizeof(msg), "Metal kernel '%s' not found", tb_kernel_names[i]);
                return tb_fail(msg);
            }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                char msg[512];
                snprintf(msg, sizeof(msg), "Metal PSO '%s' failed: %s",
                         tb_kernel_names[i], err ? err.localizedDescription.UTF8String : "unknown");
                return tb_fail(msg);
            }
            c->psos[i] = pso;
        }

        const char *name = dev.name.UTF8String;
        size_t nlen = name ? strlen(name) : 0;
        if (nlen > name_cap) nlen = name_cap;
        if (nlen > 0) memcpy(name_buf, name, nlen);
        *out_name_len = (uint64_t)nlen;
        *out_rec_mem = (uint64_t)dev.recommendedMaxWorkingSetSize;
        *out_ctx = keep_obj(c);
        return 0;
    }
}

void tb_metal_close(uint64_t ctx) {
    if (ctx == 0) return;
    @autoreleasepool {
        TBMetalCtx *c = (__bridge_transfer TBMetalCtx *)(void *)(uintptr_t)ctx;
        (void)flush_and_wait(c);
        for (uint32_t i = 0; i < TB_NUM_KERNELS; ++i) c->psos[i] = nil;
        [c->gemm_plans removeAllObjects];
        c->gemm_plans = nil;
        [c->sdpa_plans removeAllObjects];
        c->sdpa_plans = nil;
        c->lib = nil;
        c->queue = nil;
        c->dev = nil;
    }
}

uint64_t tb_metal_allocated_bytes(uint64_t ctx) {
    if (ctx == 0) return 0;
    TBMetalCtx *c = as_ctx(ctx);
    return (uint64_t)c->dev.currentAllocatedSize;
}

int32_t tb_metal_alloc(uint64_t ctx, uint64_t bytes, uint64_t *out_buf) {
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        NSUInteger alloc_len = (bytes < 4) ? 4 : (NSUInteger)bytes;
        id<MTLBuffer> b = [c->dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!b) return tb_fail("Metal buffer allocation failed");
        *out_buf = keep_obj(b);
        return 0;
    }
}

int32_t tb_metal_upload_u8(uint64_t ctx, const uint8_t *src, size_t len, uint64_t *out_buf) {
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        NSUInteger alloc_len = (len < 4) ? 4 : (NSUInteger)len;
        id<MTLBuffer> b = [c->dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!b) return tb_fail("Metal upload_u8 allocation failed");
        if (len > 0) memcpy(b.contents, src, len);
        *out_buf = keep_obj(b);
        return 0;
    }
}

int32_t tb_metal_upload_f32(uint64_t ctx, const float *src, size_t len, uint64_t *out_buf) {
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        size_t bytes = len * sizeof(float);
        NSUInteger alloc_len = (bytes < 4) ? 4 : (NSUInteger)bytes;
        id<MTLBuffer> b = [c->dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!b) return tb_fail("Metal upload_f32 allocation failed");
        if (bytes > 0) memcpy(b.contents, src, bytes);
        *out_buf = keep_obj(b);
        return 0;
    }
}

int32_t tb_metal_write_u8(uint64_t ctx, uint64_t buf, const uint8_t *src, size_t len) {
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        int32_t rc = flush_and_wait(c);
        if (rc != 0) return rc;
        id<MTLBuffer> b = as_buf(buf);
        if (len > b.length) return tb_fail("Metal write_u8 overflow");
        if (len > 0) memcpy(b.contents, src, len);
        return 0;
    }
}

int32_t tb_metal_write_f32(uint64_t ctx, uint64_t buf, const float *src, size_t len) {
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        int32_t rc = flush_and_wait(c);
        if (rc != 0) return rc;
        id<MTLBuffer> b = as_buf(buf);
        size_t bytes = len * sizeof(float);
        if (bytes > b.length) return tb_fail("Metal write_f32 overflow");
        if (bytes > 0) memcpy(b.contents, src, bytes);
        return 0;
    }
}

int32_t tb_metal_download_f32(uint64_t ctx, uint64_t buf, float *dst, size_t len) {
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        int32_t rc = flush_and_wait(c);
        if (rc != 0) return rc;
        id<MTLBuffer> b = as_buf(buf);
        size_t bytes = len * sizeof(float);
        if (bytes > b.length) return tb_fail("Metal download_f32 overflow");
        if (bytes > 0) memcpy(dst, b.contents, bytes);
        return 0;
    }
}

void tb_metal_free(uint64_t ctx, uint64_t buf) {
    if (ctx == 0 || buf == 0) return;
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)(void *)(uintptr_t)buf;
        if (c->cb != nil) {
            [c->deferred_frees addObject:b];
        }
    }
}

int32_t tb_metal_sync(uint64_t ctx) {
    @autoreleasepool {
        return flush_and_wait(as_ctx(ctx));
    }
}

int32_t tb_metal_sgemm_nt(uint64_t ctx, uint64_t a, uint64_t b, uint64_t c_buf,
                          uint32_t m, uint32_t n, uint32_t k, float alpha, float beta) {
    if (m == 0 || n == 0 || k == 0) return 0;
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        end_enc(c);
        ensure_cb(c);
        id<MTLBuffer> bA = as_buf(a);
        id<MTLBuffer> bB = as_buf(b);
        id<MTLBuffer> bC = as_buf(c_buf);

        MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:k rowBytes:k * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:k rowBytes:k * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n rowBytes:n * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA];
        MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB];
        MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bC descriptor:dC];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:c->dev
                                                                        transposeLeft:NO
                                                                       transposeRight:YES
                                                                           resultRows:m
                                                                        resultColumns:n
                                                                      interiorColumns:k
                                                                                alpha:(double)alpha
                                                                                 beta:(double)beta];
        [mm encodeToCommandBuffer:c->cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        return 0;
    }
}

int32_t tb_metal_bf16_gemm(uint64_t ctx, uint64_t a, uint64_t b, uint64_t c_buf,
                           uint32_t m, uint32_t n, uint32_t k, uint32_t trans_r) {
    if (m == 0 || n == 0 || k == 0) return 0;
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        end_enc(c);
        ensure_cb(c);
        NSString *key = [NSString stringWithFormat:@"%u_%u_%u_%u", m, n, k, trans_r ? 1u : 0u];
        TBMpsGemmPlan *plan = c->gemm_plans[key];
        if (!plan) {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *tA = [g placeholderWithShape:@[@(m), @(k)] dataType:MPSDataTypeBFloat16 name:@"A"];
            MPSGraphTensor *tB = nil;
            MPSGraphTensor *tR = nil;
            if (trans_r) {
                tB = [g placeholderWithShape:@[@(n), @(k)] dataType:MPSDataTypeBFloat16 name:@"B"];
                tR = [g transposeTensor:tB dimension:0 withDimension:1 name:@"Bt"];
            } else {
                tB = [g placeholderWithShape:@[@(k), @(n)] dataType:MPSDataTypeBFloat16 name:@"B"];
                tR = tB;
            }
            MPSGraphTensor *prod = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:tR name:@"C"];
            MPSGraphTensor *tC = (prod.dataType == MPSDataTypeFloat32)
                ? prod
                : [g castTensor:prod toType:MPSDataTypeFloat32 name:@"Cf32"];
            plan = [TBMpsGemmPlan new];
            plan->graph = g;
            plan->tA = tA;
            plan->tB = tB;
            plan->tC = tC;
            c->gemm_plans[key] = plan;
        }
        MPSShape *shapeA = @[@(m), @(k)];
        MPSShape *shapeB = trans_r ? @[@(n), @(k)] : @[@(k), @(n)];
        MPSShape *shapeC = @[@(m), @(n)];
        MPSGraphTensorData *dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(a) shape:shapeA dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData *dB = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(b) shape:shapeB dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData *dC = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(c_buf) shape:shapeC dataType:MPSDataTypeFloat32];
        [plan->graph encodeToCommandBuffer:c->cb
                                       feeds:@{ plan->tA: dA, plan->tB: dB }
                            targetOperations:nil
                           resultsDictionary:@{ plan->tC: dC }
                         executionDescriptor:nil];
        return 0;
    }
}

int32_t tb_metal_sdpa_gqa_bf16(uint64_t ctx, uint64_t q_buf, uint64_t k_buf, uint64_t v_buf,
                               uint64_t m_buf, uint64_t o_buf,
                               uint32_t nkvh, uint32_t group, uint32_t seq, uint32_t hd) {
    if (nkvh == 0 || group == 0 || seq == 0 || hd == 0) return 0;
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        end_enc(c);
        ensure_cb(c);
        NSString *key = [NSString stringWithFormat:@"%u_%u_%u_%u", nkvh, group, seq, hd];
        TBMpsSdpaPlan *plan = c->sdpa_plans[key];
        if (!plan) {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *tQ = [g placeholderWithShape:@[@(nkvh), @(group), @(seq), @(hd)] dataType:MPSDataTypeBFloat16 name:@"Q"];
            MPSGraphTensor *tK = [g placeholderWithShape:@[@(nkvh), @(1), @(seq), @(hd)] dataType:MPSDataTypeBFloat16 name:@"K"];
            MPSGraphTensor *tV = [g placeholderWithShape:@[@(nkvh), @(1), @(seq), @(hd)] dataType:MPSDataTypeBFloat16 name:@"V"];
            MPSGraphTensor *tM = [g placeholderWithShape:@[@(1), @(1), @(1), @(seq)] dataType:MPSDataTypeBFloat16 name:@"M"];
            float scale = 1.0f / sqrtf((float)hd);
            MPSGraphTensor *prod = [g scaledDotProductAttentionWithQueryTensor:tQ
                                                                     keyTensor:tK
                                                                   valueTensor:tV
                                                                    maskTensor:tM
                                                                         scale:scale
                                                                          name:@"sdpa"];
            MPSGraphTensor *tO = (prod.dataType == MPSDataTypeFloat32)
                ? prod
                : [g castTensor:prod toType:MPSDataTypeFloat32 name:@"Of32"];
            plan = [TBMpsSdpaPlan new];
            plan->graph = g;
            plan->tQ = tQ;
            plan->tK = tK;
            plan->tV = tV;
            plan->tM = tM;
            plan->tO = tO;
            c->sdpa_plans[key] = plan;
        }
        MPSGraphTensorData *dQ = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(q_buf) shape:@[@(nkvh), @(group), @(seq), @(hd)] dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData *dK = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(k_buf) shape:@[@(nkvh), @(1), @(seq), @(hd)] dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData *dV = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(v_buf) shape:@[@(nkvh), @(1), @(seq), @(hd)] dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData *dM = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(m_buf) shape:@[@(1), @(1), @(1), @(seq)] dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData *dO = [[MPSGraphTensorData alloc] initWithMTLBuffer:as_buf(o_buf) shape:@[@(nkvh), @(group), @(seq), @(hd)] dataType:MPSDataTypeFloat32];
        [plan->graph encodeToCommandBuffer:c->cb
                                       feeds:@{ plan->tQ: dQ, plan->tK: dK, plan->tV: dV, plan->tM: dM }
                            targetOperations:nil
                           resultsDictionary:@{ plan->tO: dO }
                         executionDescriptor:nil];
        return 0;
    }
}

int32_t tb_metal_dispatch(uint64_t ctx, uint32_t kernel_id,
                          uint32_t gx, uint32_t gy, uint32_t gz,
                          uint32_t tx, uint32_t ty, uint32_t tz,
                          const uint64_t *bufs, size_t n_bufs,
                          const uint32_t *params, size_t n_params) {
    if (kernel_id >= TB_NUM_KERNELS) return tb_fail("invalid Metal kernel_id");
    if (gx == 0 || gy == 0 || gz == 0) return 0;
    @autoreleasepool {
        TBMetalCtx *c = as_ctx(ctx);
        ensure_enc(c);
        [c->enc setComputePipelineState:c->psos[kernel_id]];
        for (size_t i = 0; i < n_bufs; ++i) {
            [c->enc setBuffer:as_buf(bufs[i]) offset:0 atIndex:(NSUInteger)i];
        }
        if (n_params > 0) {
            [c->enc setBytes:params length:(NSUInteger)(n_params * sizeof(uint32_t)) atIndex:(NSUInteger)n_bufs];
        }
        MTLSize grid = MTLSizeMake(gx, gy, gz);
        MTLSize tgrp = MTLSizeMake(tx, ty, tz);
        [c->enc dispatchThreadgroups:grid threadsPerThreadgroup:tgrp];
        return 0;
    }
}
