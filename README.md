<div align="center">

<img src="assets/banner.svg" alt="tensor.blood" width="540">

**Pure-Blood dense tensor math primitives and GPU-resident `TensorBackend` service** for diffusion and vision models (built for [`krea2.blood`](https://github.com/jonathanhecl/krea2.blood)).

<p>
  <img src="https://img.shields.io/badge/Blood-0.0.30-dc1f3a?style=flat-square" alt="Blood 0.0.30">
  <img src="https://img.shields.io/badge/Pure_Blood-100%25-9b1128?style=flat-square" alt="Pure Blood 100%">
  <img src="https://img.shields.io/badge/CUDA-25_PTX_%2B_cuBLAS-ff4d67?style=flat-square" alt="25 PTX Kernels + cuBLAS">
  <img src="https://img.shields.io/badge/Metal-25_MSL_%2B_MPSGraph-dc1f3a?style=flat-square" alt="25 MSL Kernels + MPSGraph">
  <img src="https://img.shields.io/badge/Parity-CpuRef_Verified-9b1128?style=flat-square" alt="CpuRef Parity Verified">
</p>

[Architecture](#architecture) · [Operations](#supported-operations-opsblood) · [CUDA / PTX](#cuda--cublas-backend-cudablood) · [Metal / MPSGraph](#apple-silicon-metal-backend-metalblood) · [Benchmarks](#benchmarks) · [Build & Test](#build--test)

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%"></p>

## Architecture

| File | Purpose |
| --- | --- |
| `ops.blood` | `WeightSpec`, dtype decoders/encoders (`F32`, `BF16`, `F8_E4M3` + scale), norms, activations, 1D/3D RoPE, sinusoidal timestep embedding, causal Conv3d slice extraction, `im2col`, nearest upsampling, and deterministic Box-Muller RNG. |
| `backend.blood` | `TensorBackend` service with host-slice and GPU-resident `BufId` APIs (`linear_buf`, `linear_lora_add_buf`, `attention_gqa_128_buf`, `attention_gqa_128_batched_buf`, `rms_norm_weighted_buf`, `softmax_rows_inplace_buf`, `copy_f32_slice_buf`, `write_f32_buf`, `write_u8_buf`, `has_cached_weight`, `has_cached_bias`, `preload_weight`, `clear_cache`), zero-copy `linear_mapped_buf` over `safetensors.MappedFile`, and pure-Blood `CpuRef(CpuStore)` backed by `blas.Ref`. |
| `cuda.blood` | Dynamic Linux/Windows `CudaCublas` layer loading `libcuda.so.1`/`libcublas.so.13` (or `nvcuda.dll`/`cublas64_13.dll`/`12.dll`) via `tb_*` shims, with **25 embedded PTX kernels**, Tensor Core GQA attention, shared-input `BF16` activation caching, and a VRAM-aware `13.2 GB` raw weight cache with OOM auto-eviction. |
| `metal.blood` | Native Apple Silicon `MetalBackend` layer using unified-memory (`MTLResourceStorageModeShared`) buffers, cached `MPSGraph BF16→F32` GEMMs, packed BF16 GEMM GQA attention, **25 embedded MSL 3.1 kernels**, and explicit `preload_weight`. |
| `metal_bridge.m` | Objective-C ARC bridge for macOS (`Metal`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, `Foundation`) managing `MPSCommandBuffer`, cached `MPSGraph` plans (`tb_metal_bf16_gemm`), and MSL pipeline dispatch. |
| `metal_kernels.metal` | 25 embedded MSL 3.1 compute kernels including `vec4` `f32`/`f8_e4m3 → bf16` conversions, `simdgroup_bfloat8x8` fallback GEMM, GQA pack/softmax/unpack helpers, norms, activations, RoPE, and VAE ops. |
| `platform_bridge.h` / `platform_linux.c` / `platform_windows.c` | Cross-platform `tb_os_kind`, `tb_dlopen`, `tb_dlsym` C shims and Metal stubs on non-macOS targets. |
| `ops_tests.blood` | Unit tests for all math ops and `CpuRef`. |
| `cuda_tests.blood` | Parity tests comparing `CudaCublas` against `CpuRef` (skipped automatically on macOS). |
| `metal_tests.blood` | Parity tests comparing `MetalBackend` against `CpuRef` across `MPSGraph` BF16/FP8, GQA attention, `preload_weight`, LoRA, norms, softmax, and VAE ops (skipped automatically off macOS). |

<p align="center"><img src="assets/divider.svg" alt="" width="100%"></p>

## Supported Operations (`ops.blood`)

- **Normalization:** `rms_norm` (direct weight), `rms_norm_offset` (`weight + 1.0`), `rms_norm_heads_inplace`, `rms_norm_offset_heads_inplace`, `channel_rms_norm_chw` (`QwenImageRMS_norm`).
- **Activations:** `silu_inplace`, `gelu_tanh_inplace`, `sigmoid_inplace`, `swiglu`.
- **Embeddings & RoPE:** `rope_1d_neox_inplace` (split-half NeoX), `rope_3d_freqs` + `rope_3d_interleaved_inplace` (multi-axis `[t, h, w]`), `temb` (`[cos, sin]` sinusoidal timestep embedding).
- **Vision / VAE helpers:** `extract_causal_conv3d_kt_last`, `im2col_3x3_pad1`, `col_out_to_chw`, `nearest_upsample_2x_chw`.
- **RNG & Encoding:** `randn_seeded` (SplitMix64 + Box-Muller), `f32_to_le_bytes`, `f32_to_bf16_le_bytes`.

<p align="center"><img src="assets/divider.svg" alt="" width="100%"></p>

## CUDA / cuBLAS Backend (`cuda.blood`)

- **Dynamic loading:** Opens `libcuda.so.1` and `libcublas.so.13` (fallback `/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13`) on Linux, or `nvcuda.dll` and `cublas64_13.dll` / `cublas64_12.dll` on Windows — no CUDA Toolkit compile-time linking required.
- **25 embedded PTX kernels** (`.version 7.0`, `.target sm_70`, validated offline with `ptxas -arch=sm_80`):
  - **Conversion & bias:** `f32_to_bf16`, branchless 4-wide `f32_to_bf16_vec4`, `f8_e4m3_to_bf16`, branchless 4-wide `f8_e4m3_to_bf16_vec4` (`selp.u32` register-only decode), `add_bias_f32`.
  - **Attention:** `flash_attn_128` (8-warp `.shared`-memory tiled FlashAttention-2 with causal early-stop, GQA, mask, and fused `sigmoid(gate)`), plus Tensor Core GQA attention helpers (`pack_qkv_bf16`, warp-butterfly `masked_softmax_to_bf16` using `shfl.sync.bfly.b32` in `32 B` shared memory, `unpack_attn_gate_f32`).
  - **Resident Transformer ops:** `rms_norm_f32`, `adaln_mod_f32`, `gated_residual_add_f32`, `add_inplace_f32`, `swiglu_inplace_f32`, `silu_inplace_f32`, `gelu_tanh_inplace_f32`, `rope_1d_neox_apply_f32`, `rope_3d_interleaved_apply_f32`, `copy_slice_f32`, `softmax_rows_f32`.
  - **Resident VAE ops:** `channel_rms_norm_chw_f32`, `im2col_3x3_pad1_tile_f32`, `col_out_to_chw_tile_bias_f32`, `chw_to_hwc_f32`, `nearest_upsample_2x_chw_f32`.
- **Linear & LoRA dispatch:** `BF16` and `F8_E4M3` run via `cublasGemmEx` (`CUDA_R_16BF` inputs, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` output); `F32` and `matmul_nt_buf` run exact `cublasSgemm_v2`. LoRA `B` fuses `alpha = scale, beta = 1.0` directly into the GEMM call, and `last_x_bf16_ptr` caches quantized `BF16` activations across projections sharing the same input (with automatic invalidation on mutation/free).
- **Attention dispatch:** Bidirectional `head_dim = 128` GQA with `seq_len >= 256` and `seq_len % 8 == 0` dispatches to cuBLAS `BF16` Tensor Cores; shorter or causal sequences use the 8-warp `.shared`-memory tiled `flash_attn_128` kernel.
- **VRAM-aware cache & eviction:** `MAX_WEIGHT_CACHE_BYTES = 13_200_000_000` (13.2 GB) paired with `cuMemGetInfo_v2` headroom checks (`256 MiB` reserve), explicit `preload_weight`, and automatic LRU-style eviction on allocation pressure.
- **Lifecycle:** Uses immutable `CudaContext` paired with `std.sync.Shared<std.sync.Mutex<Option<GpuCache>>>`; callers register `defer ctx.close(move cache)` to release all GPU allocations, the cuBLAS handle, and pinned host memory.

<p align="center"><img src="assets/divider.svg" alt="" width="100%"></p>

## Apple Silicon Metal Backend (`metal.blood`)

- **Linear dispatch (`tb_metal_bf16_gemm`):** Routes `BF16` and `F8_E4M3` projections with `m, n, k >= 32` and `alpha = 1.0, beta = 0.0` through cached `MPSGraph BF16→F32` plans (since `MPSMatrixMultiplication` does not support `MPSDataTypeBFloat16`). Falls back to the MSL `simdgroup_bfloat8x8` `gemm_nt_bf16_f32` kernel for small shapes and LoRA `alpha`/`beta` accumulation, and uses `MPSMatrixMultiplication` for `F32`.
- **Attention dispatch (`run_attention_gqa_128_mps`):** For non-causal `head_dim = 128` GQA with `batch == 1` and `seq_len >= 64`, packs Q/K/V to `BF16` (`pack_q_group_bf16`, `pack_kv_head_bf16`), runs `Q_group @ K^T` and `P @ V` via cached `MPSGraph BF16→F32` GEMMs with `masked_softmax_to_bf16`, and unpacks with fused `sigmoid(gate)` (`unpack_o_group_gate_f32`). Shorter, causal, or batched sequences use `flash_attn_128`.
- **25 embedded MSL 3.1 kernels:** Includes `vec4` `f32_to_bf16` and `f8_e4m3_to_bf16` conversions, all resident Transformer/VAE kernels, and the 4 GQA attention pack/softmax/unpack helpers.
- **Unified-memory cache:** Caps cached weights at 75% of `recommendedMaxWorkingSetSize` (`25559 MiB` reported on 32 GB Apple M5) with LRU eviction and explicit `preload_weight`.

<p align="center"><img src="assets/divider.svg" alt="" width="100%"></p>

## Benchmarks

### Apple M5 (32 GB, Metal)

Kernel microbenchmarks on Krea 2 `1024×1024` DiT shapes:

| Operation | Shape | Baseline (MSL 3.1 `32×32` / scalar) | Optimized Path | Speedup |
| --- | --- | :---: | :---: | :---: |
| DiT `wq`/`wo` GEMM | `4608×6144×6144` (`347.9 GFLOPs`) | `289.02 ms` (`1.20 TFLOPS`) | **`32.44 ms` (`10.72 TFLOPS`)** *(MPSGraph BF16→F32)* | **`8.9×`** |
| DiT `mlp.gate`/`up` GEMM | `4608×6144×16384` (`927.7 GFLOPs`) | `761.45 ms` (`1.22 TFLOPS`) | **`149.50 ms` (`6.21 TFLOPS`)** *(MPSGraph BF16→F32)* | **`5.1×`** |
| DiT GQA Attention | `seq=4608, nh=48, nkvh=12, d=128` | `2028.48 ms/block` | **`180.94 ms/block`** *(MPP BF16 GQA reference)* | **`11.2×`** |

End-to-end `krea2.blood` (`1024×1024`, 8 steps, `--cfg 0.0`, `--mu 1.15`, `--seed 42`, base Turbo):

- **Load (one-time):** **`29.68 s`** (`4.86 s` text encoder + `1.55 s` fusion/schedule + `23.28 s` DiT weights `11592 MiB`)
- **Generation (per image):** **`213.22 s`** (`206.78 s` DiT [`25.85 s/step`] + `6.44 s` VAE decode & PNG)

<p align="center"><img src="assets/divider.svg" alt="" width="100%"></p>

## Dependencies

- `blas` (`source: .Blood`)
- [`blood-safetensors`](https://github.com/jonathanhecl/blood-safetensors) (`safetensors`)
- `verify` (`source: .Blood`, tests only)

## Build & Test

```bash
blood check
blood lint ops.blood backend.blood cuda.blood metal.blood ops_tests.blood cuda_tests.blood metal_tests.blood
blood test ops_tests.blood
blood test cuda_tests.blood    # Linux/Windows with NVIDIA GPU (skipped on macOS)
blood test metal_tests.blood   # macOS with Apple Silicon Metal (skipped off macOS)
blood test --release metal_tests.blood
```

<p align="center"><img src="assets/divider.svg" alt="" width="100%"></p>

## Next Optimizations

- **CUDA:** Native FP8 Tensor Core GEMMs via `cublasLtMatmul` to skip `f8_e4m3 -> bf16` weight staging.
- **Metal:** Native Metal 4 MPP `FP8×FP8` (`6.08–6.47 TFLOPS` verified OCP E4M3FN parity on Apple M5) and `MPSGraph` SDPA.
- **Both:** Fuse `adaln_mod` and `rms_norm` into a single pass over `[seq, dim]`.
