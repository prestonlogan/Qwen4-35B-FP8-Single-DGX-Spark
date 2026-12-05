# Theoretical Ceilings: Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark (GB10)

Computed 2026-12-05 from `config.json` and `model.safetensors.index.json` of `Qwen/Qwen4-35B-A3B-FP8` at revision `4d35041fcd017a5608bd83bb65388757919d029c` (`total_size: 60,156,564,986` bytes, 64,361 tensors, 33 shards).

## 1. Hardware Baseline and Precision Rule

- Unified LPDDR5X memory: 128 GB nominal (123 GiB OS total, ~117 GiB MemAvailable idle).
- Memory bandwidth: 273 GB/s theoretical spec; ~243 to 250 GB/s practical sustained copy bandwidth on GB10. We use **250 GB/s** as the practical bandwidth ceiling and **273 GB/s** as the spec ceiling.
- Operating safety floor: keep `MemAvailable >= 12 GiB` and `--gpu-memory-utilization <= 0.68` (default `0.60`, ~73.9 GiB GPU budget).
- **Precision rule (strict >= 8-bit):** no weight or activation below 8 bits on the target model or on the drafter. Allowed: FP8 (block, per-channel, or per-tensor), INT8, MXFP8, and FP8 KV / FP8 indexer KV. Forbidden: NVFP4, W4A16, Marlin NVFP4, or any 4-bit path anywhere.

## 2. Exact Stock Checkpoint Byte Breakdown

From `config.json` (`modules_to_not_convert`: 809 entries) and `model.safetensors.index.json`: ONLY the routed MoE experts (40 target layers + 1 MTP layer) and the PLE n-gram table are FP8 in the stock checkpoint. Every dense trunk projection (GDN, QSA, indexer, shared expert, hyper-connections, PLE dense, LM head, embed_tokens, vision tower, MTP dense) is BF16.

| Component | Dtype | Total Size (MB) | Placement | Read per 1-token Target Step (MB) |
|---|---|---:|---|---:|
| PLE n-gram table (layer 1/2) | FP8 E4M3 + scale | 20,480.46 | SSD via `disk_offload: true` | ~0.03 |
| PLE dense projections (conv1d, k/v proj) | BF16 | 42.06 | GPU | 42.06 |
| Routed MoE experts (40 layers, 256E, top-8, N=512) | 128x128 block-FP8 + FP32 scale_inv | 32,220.12 | GPU | 1,006.88 (8/256) |
| GDN linear attention (30 layers) | BF16 | 2,023.11 | GPU | 2,023.11 |
| Hyper-connections (40 layers, 4 streams, rank 256) | BF16 | 686.05 | GPU | 686.05 |
| QSA attention + indexer (10 layers) | BF16 | 571.49 | GPU | 571.49 |
| Shared expert + router gate (40 layers) | BF16 | 293.77 | GPU | 293.77 |
| Token embeddings (`embed_tokens`, 248,320 x 2048) | BF16 | 1,017.12 | GPU (1 row lookup) | ~0.004 |
| LM head (`lm_head`, 248,320 x 2048) | BF16 | 1,017.12 | GPU | 1,017.12 |
| MTP layer dense weights (1 layer) | BF16 | 106.64 | GPU (MTP draft only) | 0 (target) |
| MTP layer routed experts (256E, top-8) | 128x128 block-FP8 + scale_inv | 805.50 | GPU (MTP draft only) | 0 (target) |
| Vision tower (27 blocks) | BF16 | 893.14 | GPU (images only) | 0 (text decode) |
| **Total** | | **60,156.58** (56.03 GiB) | **36.95 GiB GPU** (with disk PLE) | **5,640.48** weights |

Note on `SURVEY.md`: `config.json` lists `self_attn.{q_proj,k_proj,v_proj,o_proj}` and `self_attn.indexer.index_qk_proj` inside `modules_to_not_convert`, and `model.safetensors.index.json` has zero `weight_scale_inv` tensors on `self_attn`. So QSA projections are BF16 in the stock checkpoint (same as NVFP4), leaving an extra ~282 MB/round to save via online `fp8_per_channel`.

## 3. State, KV Cache, and Memory Budget

- **GDN recurrent state (30 layers):** 60 MiB/seq -> **120 MB** read + write per step.
- **QSA sparse KV read cap (2,048 tokens across 10 layers):** **41.94 MB** (BF16 KV) or **20.97 MB** (FP8 KV).
- **Indexer K cache (10 layers, 1 head, dim 128, 4:1 block):** 640 B/tok (BF16) or 320 B/tok (FP8); at 100K context = 64 MB (BF16) or 32 MB (FP8).
- **Memory budget at `--gpu-memory-utilization 0.60` (73.9 GiB GPU budget) with `disk_offload: true`:**
  - Stock FP8 GPU weights = **36.95 GiB** (12.45 GiB larger than NVFP4's 24.5 GiB).
  - With DFlash2 drafter (~1.1 to 1.5 GiB) + CUDA graphs + activations (~3.5 GiB) = **~42 GiB** consumed.
  - Remaining GPU KV pool: **~31 to 32 GiB** (~1.5M tokens BF16 KV, ~2.8 to 3.0M tokens FP8 KV).
  - Remaining host `MemAvailable`: **~49 GiB**, far above the 12 GiB safety floor.

## 4. Single-Stream Decode Ceilings (250 GB/s Practical / 273 GB/s Spec)

### A. F00 Control (stock FP8 checkpoint, no spec, BF16 KV, disk PLE)

- Active bytes/tok: 3,616.5 MB (BF16 dense trunk) + 1,006.9 MB (8/256 block-FP8 experts) + 1,017.1 MB (BF16 lm_head) + 120.0 MB (GDN state) + ~41.9 MB (BF16 KV cap) = **5.80 GB/tok** (5.76 GB short context).
- Practical ceiling (250 GB/s): **43.1 tok/s** (273 GB/s spec: **47.1 tok/s**).
- Expected achieved (~70% BW efficiency, matching NVFP4 v1.0.0 and public FP8 no-spec 30.6 tok/s): **~30 to 31 tok/s**.

### B. Stock FP8 + MTP=1 (BF16 trunk and BF16 draft LM head)

- Target verify (2 positions, independent expert union `1 - (248/256)^2 = 6.152%` = 1,982.3 MB): `3,616.5 + 1,982.3 + 1,017.1 + 120 + 42 = 6.78 GB`.
- Draft (1 MTP layer: 106.6 dense + 25.2 FP8 experts + 1,017.1 lm_head): `1.15 GB`.
- Total: **7.93 GB/round**. At `a = 1.71`: 4.64 GB/tok -> **53.9 tok/s** practical ceiling (~43 to 48 tok/s achieved, matching public 42.8 to 51 tok/s).

### C. Full >=8-bit Optimized FP8 Stack (Online FP8 Trunk + FP8 Verifier Head + 98K FP8 Draft Head + FP8 Draft MLP/fc + FP8 KV + DFlash2)

Quantizing all BF16 trunk matmuls (GDN `in_proj_qkvz`/`out_proj`, QSA `qkv_proj`/`o_proj`, `shared_expert` `gate_up_proj`/`down_proj`) to FP8 per-channel (keeping HC BF16 initially) cuts dense trunk bytes from **3,616 MB -> ~1,860 MB** (-1,756 MB/round).
Quantizing the verifier LM head (248K) to FP8 cuts **1,017 MB -> 509 MB** (-508 MB/round).
DFlash2 drafter with FP8 MLP/fc + trimmed 98,304-row FP8 draft head reads **~560 MB/round** (vs ~1,650 MB in BF16).
State + FP8 KV reads **~141 MB/round**.
Non-expert bytes per DFlash2 round = `1,860 + 509 + 560 + 141` = **3.07 GB/round** (or ~2.73 GB if HC also quantizes cleanly to FP8).

Because FP8 routed experts are **32.22 GB** (1.78x larger than NVFP4's 18.12 GB), expert-union traffic dominates and changes the optimal speculation depth:

| Spec Depth | Verify Pos | Independent Expert Union (MB) | Typical Expert Union (~85% reuse, MB) | Total Round GB (indep / typical) | Typical `a` (realistic) | Practical Ceiling @ 250 GB/s (tok/s) | Spec Ceiling @ 273 GB/s (tok/s) |
|---|---:|---:|---:|---|---:|---:|---:|
| MTP=1 (FP8 draft head) | 2 | 1,982 | 1,800 | 5.61 / 5.43 | 1.71 | 76.2 to 78.7 | 83.2 to 86.0 |
| DFlash2 k=2 (M=3) | 3 | 2,926 | 2,520 | 6.00 / 5.59 | 2.25 | 93.8 to 100.6 | 102.4 to 109.9 |
| DFlash2 k=3 (M=4) | 4 | 3,841 | 3,265 | 6.91 / 6.34 | 2.66 | 96.2 to 104.9 | 105.1 to 114.5 |
| DFlash2 k=4 (M=5) | 5 | 4,730 | 3,950 | 7.80 / 7.02 | 2.95 | 94.6 to 105.1 | 103.3 to 114.7 |

## 5. Key FP8-Specific Optimization Implications

1. **Block-FP8 MoE backend is the #1 kernel lever:** at DFlash2 k=3, routed experts are **~50 to 55%** of total round bytes (vs ~31% on NVFP4). Benchmarking all >=8-bit MoE backends for 128x128 block-FP8 (`auto`, `triton`, `cutlass`, `deepgemm` if supported on sm_121, `marlin` FP8 W8A16 with `VLLM_MARLIN_USE_ATOMIC_ADD=1`) is high leverage.
2. **DFlash2 depth sweep (`k=2, 3, 4`) + MTP=1/2 comparison matters more on FP8:** the higher per-position expert cost (~915 MB/pos vs ~520 MB/pos on NVFP4) makes `k=2` and `k=3` much closer in ceiling, and makes prose-heavy turns sensitive to `k`.
3. **Online FP8 dense trunk + FP8 verifier LM head + 98K FP8 draft head together remove ~3.35 GB/round** while staying strictly >=8-bit everywhere.
4. **Realistic target:** at ~80 to 85% bandwidth efficiency on the optimized FP8 stack, realistic single-stream decode should land around **78 to 90 tok/s** (roughly **1.6x to 1.8x** the best public FP8 single-Spark figure of 48 to 51 tok/s).
