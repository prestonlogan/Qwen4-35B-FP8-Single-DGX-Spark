# How fast can vLLM serve Qwen4-35B-A3B-FP8 on one NVIDIA DGX Spark (GB10) without losing quality?

**Active, 2026-12-05 1:38 AM ET.** Goal switched from NVFP4 (paused at `T70b`, `106.49` tok/s) to the official `Qwen/Qwen4-35B-A3B-FP8` checkpoint at revision `4d35041fcd017a5608bd83bb65388757919d029c` (60.2 GB, 128x128 block-FP8 experts, FP8 PLE, BF16 dense trunk and LM head).

## Rules and Constraints

- **Precision rule (strict >= 8-bit):** no weight or activation below 8 bits on the target model or the drafter. FP8 (block, per-channel, per-tensor), INT8, MXFP8, FP8 KV, and FP8 indexer KV are allowed. NVFP4, W4A16, Marlin NVFP4, or any 4-bit path is forbidden.
- **Quality reference:** `F00` (minimal FP8 control: stock checkpoint, BF16 KV, no spec, disk_offload PLE, Rust frontend, util 0.60), benchmarked and gate-v2-tested twice, saved as `bench/fp8_f00_quality_v2_ref.json`. Every keep must pass gate v2 against `F00` (and we also report comparison against NVFP4 `v1.0.0_quality_v2_ref.json` for reference only).
- **Keep rule:** gain at least `max(3%, 2 sigma)` on realistic single-stream decode (`bench_realistic.py`), reproduced after a cold server start, and gate v2 passed against `F00`. Keeps named `F01`, `F02`, and so on.
- **Plateau rule:** after 5 trials or 4 hours without a keep, make a bigger move or write a stop recommendation. Re-survey public FP8 GB10 results every 6 hours. Check `../qwen4-35b-vllm-opt/COMPETITOR_INBOX.md` hourly.

## Current State

- **Updated:** 2026-12-05 7:06 AM ET (inbox checked through 2026-12-05 4:20 AM ET; acting on 7:05 AM user order to ship standalone private repo `prestonlogan/Qwen4-35B-FP8-Single-DGX-Spark` with `F02` as v1.0.0).
- **Best qualified FP8 keep (`F02`):** `F01` plus `--moe-backend triton` (`TritonExperts [w=float8_e4m3fn, a=float8_e4m3fn]`, native W8A8 block-FP8 MoE instead of `auto`/`TritonOrDeepGemmExperts`). Strictly >= 8-bit everywhere (zero 4-bit).
  - **Cold realistic:** **77.03 tok/s** median (**77.55** mean, tight sd **4.54**, turn2 **75.40**, tools **8/8**, deg 0) vs `F01` 63.42 (**+21.5%**) and `F00` 30.05 (**+156.3% / 2.56x F00**, and **+51% to +60%** faster than the best public single-Spark FP8 figure of 48 to 51 tok/s).
  - **Cold quick:** greedy prose/code/image **77.02 / 94.74 / 80.22** tok/s; sampled **66.42 / 93.21 / 73.85** tok/s.
  - **Cold matrix (4,008 / 32,004 / 99,949 actual tokens):** decode **97.10 / 100.23 / 81.99** tok/s, prefill **4,357 / 4,473 / 4,843** tok/s (100K TTFT 20.64s vs F00 33.52s), 3/3 needles found. Concurrency c4/c8: **141.8 / 207.1** aggregate tok/s. KV pool: **1,348,322 tokens** (5.14x at 262K). **9/9** functional checks.
  - **Gate v2 vs `F00` ref (binding):** **PASS (`rc=0`, 0 regressions, 0 warnings, 36/38 ok vs F00 35/38, 0 loops)**: chain 10/10, math 5/5, code **4/4**, tools **6/6**, needle 3/3, list300 **8/10** (**0.3627** vs F00 0.3340). **Also zero regressions / zero warnings vs NVFP4 `v1.0.0_quality_v2_ref.json` (`[[], []]`).**
  - **Note on `F02a` (`--moe-backend marlin` W8A16 + `VLLM_MARLIN_USE_ATOMIC_ADD=1`):** Screened 78.13 and cold-ran 80.04 realistic (mean 81.61, sd 10.31, c4/c8 153.0/207.9), and passed binding F00 gate (`rc=0`), but failed 1/9 functional check (`tool call: tool_calls=[]` on cold boot), dropped list300 to 4/10 (score 0.1313 vs Triton's 8/10 0.3627), had 2.3x higher realistic variance, and ran slower greedy prose/code (69.95/88.84 vs Triton's 77.02/94.74). Selected Triton (`F02d`) as the cleaner, higher-quality `F02` keep.
- **Last completed sweeps:**
  - `F03` (all DISCARD): `DFlash2 k=2` (71.42), `DFlash2 k=4` (72.89), native `MTP=1` (65.09), native `MTP=2` (67.16) all lost to `F02` `DFlash2 k=3` (77.03).
  - `F04` (stopped cleanly on 6:55 AM user order): `F04a` online `mxfp8` trunk 55.58 (DISCARD, -27.8%); `F04b` online `fp8_per_block` trunk 78.17 (+1.5% realistic within noise, slower code_t0 78.9, DEFERRED); `F04c` BF16 tap layers failed boot due to overlapping ignore/targets regex (DEFERRED); `F04d` `--moe-backend humming` 76.77 (DISCARD, tied); `F04e` `flashinfer_trtllm` unsupported on SM121 (BLOCKED); `F04f` `marlin` deterministic (`ATOMIC_ADD=0`) aborted mid-arm (DEFERRED).
- **Control (`F00`, frozen quality reference `bench/fp8_f00_quality_v2_ref.json`):** Reproduced cold twice (30.01 and **30.05 tok/s** realistic, 34/38 and **35/38 ok**, 0 loops, 1.43M KV).
- **Active step:** Packaging and fresh-clone-verifying standalone private repo `prestonlogan/Qwen4-35B-FP8-Single-DGX-Spark` (`F02` as `v1.0.0`, branch `recipe/initial`, PR to `main`; NVFP4 repo untouched).
- **Planned order next (after PR opened):**
  1. Resume FP8 optimization on `release/v1.1` of `Qwen4-35B-FP8-Single-DGX-Spark`: finish remaining `F04` arms (`F04f` marlin deterministic, `F04c` BF16 tap layers with clean regex).
  2. `F05`: Profile `F02` via `spark-job --kind profile` to measure exact kernel time breakdown (Triton MoE vs dense FP8 vs BF16 HC/indexer/draft attn vs LM heads), then target top bottlenecks (Triton MoE config tuning for E=256 N=512 M=4 on GB10, hyper-connections FP8, draft attention FP8, trimmed draft vocab size, CPU pinning / async scheduling depth, FlashInfer autotune).

[Ceilings](CEILINGS.md) | [Ledger](ledger.tsv)
