# tensor.blood

Pure-Blood dense tensor math primitives and pluggable `TensorBackend` service for diffusion and vision models (built for [`krea2.blood`](https://github.com/jonathanhecl/krea2.blood)). Zero Python dependencies.

## Architecture

| File | Purpose |
| --- | --- |
| `ops.blood` | `WeightSpec`, dtype decoders/encoders (`F32`, `BF16`, `F8_E4M3` + scale), norms, activations, 1D/3D RoPE, sinusoidal timestep embedding, causal Conv3d slice extraction, `im2col`, nearest upsampling, and deterministic Box-Muller RNG. |
| `backend.blood` | `TensorBackend` service (`linear`, `matmul_nt`, `attention_gqa_128`, `clear_cache`), zero-copy `linear_mapped` helper over `safetensors.MappedFile`, and pure-Blood `CpuRef` layer backed by `blas.Ref`. |
| `cuda.blood` | Dynamic Linux `CudaCublas` layer loading `libcuda.so.1` and `libcublas.so.13` via `dlopen`/`dlsym`, with 4 embedded PTX kernels and a bounded GPU raw weight cache. |
| `ops_tests.blood` | Unit tests for all math ops and `CpuRef`. |
| `cuda_tests.blood` | Rectangular-shape parity tests comparing `CudaCublas` against `CpuRef`. |

## Supported Operations (`ops.blood`)

- **Normalization:** `rms_norm` (direct weight), `rms_norm_offset` (`weight + 1.0`), `rms_norm_heads_inplace`, `rms_norm_offset_heads_inplace`, `channel_rms_norm_chw` (`QwenImageRMS_norm`).
- **Activations:** `silu_inplace`, `gelu_tanh_inplace`, `sigmoid_inplace`, `swiglu`.
- **Embeddings & RoPE:** `rope_1d_neox_inplace` (split-half NeoX), `rope_3d_freqs` + `rope_3d_interleaved_inplace` (multi-axis `[t, h, w]`), `temb` (`[cos, sin]` sinusoidal timestep embedding).
- **Vision / VAE helpers:** `extract_causal_conv3d_kt_last`, `im2col_3x3_pad1`, `col_out_to_chw`, `nearest_upsample_2x_chw`.
- **RNG & Encoding:** `randn_seeded` (SplitMix64 + Box-Muller), `f32_to_le_bytes`, `f32_to_bf16_le_bytes`.

## CUDA / cuBLAS Backend (`cuda.blood`)

- **Dynamic loading:** Opens `libcuda.so.1` and `libcublas.so.13` (fallback `/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13`) at runtime — no CUDA Toolkit compile-time linking required.
- **Embedded PTX kernels** (`.version 7.0`, `.target sm_70`):
  - `f32_to_bf16` — RNE `f32 -> bf16` conversion.
  - `f8_e4m3_to_bf16` — OCP `float8_e4m3fn` scaled decode (`* 0f7B800000 * scale`) to `bf16` matching `blood-safetensors`.
  - `add_bias_f32` — broadcast row bias addition.
  - `flash_attn_128` — 1-warp-per-`(q_idx, head_idx)` online-softmax attention for `head_dim = 128` with GQA, optional key-padding mask, causal masking, and fused `sigmoid(gate)`.
- **Linear dispatch:** `BF16` and `F8_E4M3` run via `cublasGemmEx` (`CUDA_R_16BF` inputs, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` output); `F32` and `matmul_nt` run exact `cublasSgemm_v2`.
- **VRAM cache cap:** `MAX_WEIGHT_CACHE_BYTES = 11_500_000_000` (11.5 GB) caches raw GPU weight buffers and streams overflow tensors through a reusable scratch buffer so 13 GB FP8 models fit cleanly on 16 GB GPUs.
- **Lifecycle:** Uses immutable `CudaContext` paired with `std.sync.Shared<std.sync.Mutex<Option<GpuCache>>>`; callers register `defer ctx.close(move cache)` to release all GPU allocations, the cuBLAS handle, and pinned host memory.

## Dependencies

- `blas` (`source: .Blood`)
- [`blood-safetensors`](https://github.com/jonathanhecl/blood-safetensors) (`safetensors`)
- `verify` (`source: .Blood`, tests only)

## Build & Test

```bash
blood check
blood lint ops.blood backend.blood cuda.blood ops_tests.blood cuda_tests.blood
blood test ops_tests.blood
blood test cuda_tests.blood
blood test --release cuda_tests.blood
```

`cuda_tests.blood` requires an NVIDIA GPU with `libcuda.so.1` and `libcublas.so.13`.

## Planned Optimizations

- Fuse `RMSNorm`, `RoPE`, `SwiGLU`, and `im2col` directly on GPU to cut host↔device transfers.
- Cache LoRA low-rank matrices in VRAM and explore native FP8 Tensor Core GEMMs.
