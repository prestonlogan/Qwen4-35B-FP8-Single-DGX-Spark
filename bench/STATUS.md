# How fast can vLLM serve Qwen4-35B-A3B-FP8 on one NVIDIA DGX Spark (GB10) without losing quality?

**Active, 2026-12-05 1:38 AM ET.** Goal switched from NVFP4 (paused at `T70b`, `106.49` tok/s) to the official `Qwen/Qwen4-35B-A3B-FP8` checkpoint at revision `4d35041fcd017a5608bd83bb65388757919d029c` (60.2 GB, 128x128 block-FP8 experts, FP8 PLE, BF16 dense trunk and LM head). Work stays in this notebook folder and Spark scratch `/home/plogan/experiments/qwen4-35b-fp8/`; no pushes to the public recipe repo.

## Rules and Constraints

- **Precision rule (strict >= 8-bit):** no weight or activation below 8 bits on the target model or the drafter. FP8 (block, per-channel, per-tensor), INT8, MXFP8, FP8 KV, and FP8 indexer KV are allowed. NVFP4, W4A16, Marlin NVFP4, or any 4-bit path is forbidden.
- **Quality reference:** `F00` (minimal FP8 control: stock checkpoint, BF16 KV, no spec, disk_offload PLE, Rust frontend, util 0.60), benchmarked and gate-v2-tested twice, saved as `bench/fp8_f00_quality_v2_ref.json`. Every keep must pass gate v2 against `F00` (and we also report comparison against NVFP4 `v1.0.0_quality_v2_ref.json` for reference only).
- **Keep rule:** gain at least `max(3%, 2 sigma)` on realistic single-stream decode (`bench_realistic.py`), reproduced after a cold server start, and gate v2 passed against `F00`. Keeps named `F01`, `F02`, and so on.
- **Plateau rule:** after 5 trials or 4 hours without a keep, make a bigger move or write a stop recommendation. Re-survey public FP8 GB10 results every 6 hours. Check `../qwen4-35b-vllm-opt/COMPETITOR_INBOX.md` hourly.

## Current State

- **Updated:** 2026-12-05 10:08 AM ET (inbox checked through 2026-12-05 7:40 AM ET; **`F03` qualified as `v1.1.0 (unreleased)` keep at 80.37 tok/s cold realistic / 160.4 c4 / gate v2 PASS 0 regressions vs both F00 & NVFP4 v1.0.0**).
- **Shipped release (`v1.0.0`, `F02`, `5fa6525`):** Public repo `prestonlogan/Qwen4-35B-FP8-Single-DGX-Spark` tagged `v1.0.0` (77.03 tok/s realistic, 141.8/207.1 c4/c8, 1.35M KV).
- **Best qualified FP8 keep (`F03` / `v1.1.0 unreleased`):** 100% deterministic W8A16 FP8 end-to-end: 241x `HummingFP8ScaledMMLinearKernel` (`fp8_per_block` on 160 dense trunk + 81 hyper-connection `input_mix_weight_up` layers) + 11x Humming W8A16 draft MLP/`fc` + 40x `MarlinExperts` W8A16 (`--moe-backend marlin`, `VLLM_MARLIN_USE_ATOMIC_ADD=0`) + 248K FP8 verifier & 65,536-row trimmed FP8 draft LM heads + FP8 main & indexer KV + prefix caching. Strictly >= 8-bit everywhere (zero 4-bit).
  - **Cold realistic:** **80.37 tok/s** median (**81.44** mean, sd 6.33, turn2 **77.06**, tools **8/8**, deg 0; screen **84.38** / **87.96** mean) vs `F02` (`v1.0.0`) 77.03 (**+4.3% median / +5.0% mean**) and `F00` 30.05 (**+167.5% / 2.67x F00**).
  - **Cold quick:** greedy prose/code/image **74.72 / 95.36 / 82.80** tok/s; sampled **73.00 / 82.05 / 78.23** tok/s (sampled prose +9.9% vs `v1.0.0`).
  - **Cold matrix:** concurrency c4/c8 **160.4 / 206.1** aggregate tok/s (**+13.1% at c4** vs `v1.0.0` 141.8); long-context (9,187 / 73,210 / 228,740 actual tokens) **105.92 / 83.62 / 87.29** tok/s, 3/3 needles found. KV pool: **1,335,430 tokens** (5.09x at 262K). **9/9** functional checks.
  - **Gate v2 vs `F00` ref (binding):** **PASS (`rc=0`, 0 regressions, 0 warnings, 35/38 ok, 0 loops)**: chain 10/10, math 5/5, code **4/4**, tools **6/6**, needle 3/3, list300 **7/10 (score 0.3617 vs F00 0.3340)**. **Also ZERO regressions and ZERO warnings vs NVFP4 `v1.0.0_quality_v2_ref.json` (`([], [])`).**
- **Control (`F00`, frozen quality reference `bench/fp8_f00_quality_v2_ref.json`):** Reproduced cold twice (30.01 and **30.05 tok/s** realistic, 34/38 and **35/38 ok**, 0 loops, 1.43M KV).
- **Active step:** Packaging and Compose-verifying `F03` (`v1.1.0 unreleased`) on `release/v1.1` of `prestonlogan/Qwen4-35B-FP8-Single-DGX-Spark` (including calibrated 4K/32K/100K matrix check), then pushing to `release/v1.1` (no tags/releases).
- **Planned order next (`F09+`):**
  1. Switch the 248K verifier + 65K trimmed draft LM heads (~642 MB/round!) from `CutlassFP8ScaledMMLinearKernel` W8A8 (`Fp8PtpcOnlineLinearMethod`) to **`HummingFP8ScaledMMLinearKernel` W8A16 (`Fp8PerBlockOnlineLinearMethod`)**!
  2. Profile `F03` via `spark-job --kind profile` to see remaining kernel bottlenecks after the Humming + Marlin W8A16 + HC-up shift.
  3. Test HC `input_mix_weight_down_block_inject` (340.8 MB BF16!), CPU pinning (`cpuset 5-9,15-19`), async scheduling depth, and 49K/32K trimmed draft vocab.

- **F03 calibrated context matrix (4,008 / 32,004 / 99,949 tokens):** decode **107.76 / 80.90 / 92.87** tok/s, prefill 4,030 / 4,491 / 4,461 tok/s, 3/3 needles; c4 158.7, c8 208.9 aggregate tok/s.
[Ceilings](CEILINGS.md) | [Ledger](ledger.tsv)
