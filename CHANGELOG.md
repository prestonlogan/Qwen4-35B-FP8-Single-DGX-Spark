# Changelog

## v1.1.0 (unreleased)

Faster across the board with the same strictly 8-bit or higher architecture
(internally `F03`):

- hyper-connection `input_mix_weight_up` projections (81 layers) are now FP8
  block-scaled too, via a hash-checked runtime patch in
  `tools/apply_dflash2_taps.py`, bringing the target dense trunk to 241 FP8
  layers served by the W8A16 `HummingFP8ScaledMMLinearKernel` (the fused BF16
  `hc_down_silu` kernel is deliberately kept for the down path)
- the routed experts move to fully deterministic W8A16 Marlin
  (`VLLM_MARLIN_USE_ATOMIC_ADD=0`), and `VLLM_DISABLED_KERNELS` pins the
  Humming FP8 linear kernel on target and drafter
- the trimmed draft LM head shrinks from 98K to 65K vocab (still FP8)
- draft MLP and fc layers move to `fp8_per_block` on the Humming kernel

Measured cold-start results vs v1.0.0 (and the stock F00 control):

- agent turns (sampled, thinking on, tool calls): 80.37 tok/s median vs 77.03
  in v1.0.0 (+4.3%) and 30.05 stock (2.67x), turn 2: 77.06, 8/8 valid tool
  calls, 0 degenerated runs
- greedy prose / code / image: 74.72 / 95.36 / 82.80 tok/s
- sampled prose / code / image: 73.00 / 82.05 / 78.23 tok/s (+9.9% prose vs
  v1.0.0)
- long prompts (actual tokens 4,008 / 32,004 / 99,949 calibrated): decode
  107.76 / 80.90 / 92.87 tok/s; plus the 9,187 / 73,210 / 228,740 token
  matrix: decode 105.92 / 83.62 / 87.29 tok/s, prefill 4,256 / 4,484 / 4,209
  tok/s, every needle found
- concurrency: 160.4 tok/s total at 4 requests (+13.1% vs v1.0.0), 206.1 tok/s
  total at 8 requests
- KV cache pool: 1,335,430 tokens (5.09 full 262K contexts)
- quality gate v2 vs the frozen F00 reference: PASS, 0 regressions, 0 warnings,
  35/38 ok, 0 thinking loops in 38 runs. 60-step chain 10/10, math 5/5, code
  4/4, tool calls 6/6, long-context needles 3/3, 300-item list copy 7/10
  (score 0.3617 vs F00 0.3340)
- functional checks: 9/9 pass
- launcher fixes: `start.sh` no longer clobbers shell environment overrides
  (such as `SPECULATIVE_CONFIG=off ./start.sh`), default-empty keys in `.env`
  and `.env.example` are commented out, and `tools/serve.sh` splits
  `EXTRA_VLLM_ARGS` with Python `shlex.split` so quoted JSON flags with spaces
  pass through intact
- repeatability: documented `temperature: 0` repeatability across v1.0.0
  Triton (8/8 bit-exact on short prompts), v1.1.0 Marlin+Humming (4/8), long
  prompts (>2,048 tokens with prefix caching and `persistent_topk` FP8 ties on
  SM121), and DFlash2 on vs off (`GDN_ATTN` lacks `VLLM_BATCH_INVARIANT=1`,
  while GDN/PLE/QSA speculative state rollback is wired in vLLM V1)

## v1.0.0 (2026-12-05)

Initial release. Serves the official `Qwen/Qwen4-35B-A3B-FP8` checkpoint on one
NVIDIA DGX Spark at 77.0 tok/s on agent turns, 2.56x faster than the stock FP8
baseline, with strictly 8-bit or higher precision everywhere: no 4-bit weights
or activations on any target layer, MoE expert, KV cache, indexer KV cache,
verifier LM head, or drafter layer.

The recipe (internally `F02`):

- official `Qwen/Qwen4-35B-A3B-FP8` checkpoint (128x128 block FP8 routed
  experts, FP8 PLE embedding, BF16 dense trunk) at pinned revision
  `4d35041fcd017a5608bd83bb65388757919d029c`
- `--moe-backend triton`: `TritonExperts` runs the block FP8 routed experts as
  true W8A8 (FP8 weights, FP8 activations), +21.5% realistic throughput over the
  `auto` backend pick and the cleanest quality of all working backends
- DFlash2 speculative decoding, k=3, probabilistic drafting with block
  rejection, on a hash-checked runtime patch (`tools/apply_dflash2_taps.py`)
  that enables auxiliary hidden-state taps in the pinned image
- FP8 verifier LM head (248K vocab) plus a 98K-vocab trimmed FP8 draft LM head
  (`QWEN4_DFLASH_TRIM_VOCAB=98304`), FP8 per-channel draft MLP and fc layers
- online FP8 per-channel quantization of 160 dense trunk layers (60 GDN
  projections, 80 shared expert projections, 20 attention projections)
- FP8 main KV cache and FP8 sparse-indexer KV cache
- prefix caching, engram disk offload, GB10 unified-memory freeze protection

Measured cold-start results vs the stock FP8 control (F00, same checkpoint,
BF16 KV, no speculation, no online quantization):

- agent turns (sampled, thinking on, tool calls): 77.03 tok/s median vs 30.05
  (2.56x), turn 2: 75.40, 8/8 valid tool calls, 0 degenerated runs
- greedy prose / code / image: 77.02 / 94.74 / 80.22 tok/s
- sampled prose / code / image: 66.42 / 93.21 / 73.85 tok/s
- long prompts (actual tokens 4,008 / 32,004 / 99,949): decode 97.10 / 100.23 /
  81.99 tok/s, prefill 4,357 / 4,473 / 4,843 tok/s, 100K TTFT 20.64 s vs 33.52 s
  stock, every needle found (3/3)
- concurrency: 141.8 tok/s total at 4 requests, 207.1 tok/s total at 8 requests
- KV cache pool: 1,348,322 tokens (5.14 full 262K contexts)
- quality gate v2 vs the frozen F00 reference: PASS, 0 regressions, 0 warnings,
  36/38 ok vs F00 35/38, 0 thinking loops in 38 runs. 60-step chain 10/10,
  math 5/5, code 4/4, tool calls 6/6, long-context needles 3/3, 300-item list
  copy 8/10 (score 0.3627 vs F00 0.3340). The same run also exactly matches the
  NVFP4 recipe's v1.0.0 quality reference with zero differences.
- functional checks: 9/9 pass

Rejected alternatives measured during development: `--moe-backend marlin`
(W8A16, 80.04 tok/s but failed 1/9 functional checks, list copy dropped to
4/10, 2.3x higher variance), `--moe-backend deep_gemm`/`auto` (64.87 tok/s),
`--moe-backend humming` (76.77 tok/s, tied realistic but slower on greedy prose and code), `--moe-backend
cutlass`, `flashinfer_cutlass`, `flashinfer_cutedsl`, and `flashinfer_trtllm`
(do not support this deployment on SM121), DFlash2 k=2 (71.42) and k=4
(72.89), native MTP k=1 (65.09) and k=2 (67.16), and online MXFP8 trunk
quantization (55.58 tok/s).
