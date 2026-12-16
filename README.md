<p align="center">
  <img alt="Qwen4-35B-A3B FP8 on one NVIDIA DGX Spark, v1.1.0: 80.4 tok/s on agent turns, 2.67x faster than stock FP8 with no 4-bit anywhere (stock FP8 30.1 tok/s, this recipe 80.4 tok/s). 75 tok/s on prose and 95 tok/s on code at temperature 0, 206 tok/s total across 8 concurrent requests." src="media/header.jpg">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#speed">Speed</a> · <a href="#quality">Quality</a> · <a href="CHANGELOG.md">Changelog</a>
</p>

# Qwen4-35B-A3B FP8 on a Single NVIDIA DGX Spark

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

Serve the official [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
checkpoint (35B total, 3B active MoE, natively multimodal, 262K context) on
**one NVIDIA DGX Spark (GB10, Grace Blackwell, 128 GB unified memory)** with
vLLM and **no 4-bit weights or activations anywhere**. Every target layer,
MoE expert, KV cache, indexer KV cache, verifier LM head, and DFlash2 drafter
layer stays 8-bit FP8 or BF16, exposed as an OpenAI-compatible API.

Want more speed and accept 4-bit? See
[prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark),
the faster NVFP4 recipe for the same model and hardware (103.3 tok/s on agent
turns).

Verified working: chat with thinking on/off, tool calls with round trip, SSE
streaming, and image input. Release history is in the [changelog](CHANGELOG.md).

## Speed

Output tokens per second for v1.1.0, one request at a time
unless noted. Stock FP8 (F00) is the same official checkpoint served with BF16
KV cache, no speculation, and no online quantization.

| Workload | Settings | This recipe (v1.1.0) | Stock FP8 (F00) | Speedup |
|---|---|---:|---:|---:|
| Agent turns | Sampled, thinking on, tool calls | **80.4** | 30.1 | 2.67× |
| Prose | Temperature 0 | **74.7** | 30.7 | 2.43× |
| Code | Temperature 0 | **95.4** | 30.6 | 3.12× |
| Prose about an image | Temperature 0 | **82.8** | 30.5 | 2.71× |
| Prose | Sampled, temperature 1.0 | **73.0** | 29.9 | 2.44× |
| Code | Sampled, temperature 1.0 | **82.1** | 29.8 | 2.75× |
| Prose about an image | Sampled, temperature 1.0 | **78.2** | 29.8 | 2.62× |
| 4 requests at once | Sampled, total of all 4 | **160.4** | 79.9 | 2.01× |
| 8 requests at once | Sampled, total of all 8 | **206.1** | 113.9 | 1.81× |
| 4K-token prompt | 4,008 tok, sampled | **107.8** | 29.3 | 3.68× |
| 32K-token prompt | 32,004 tok, sampled | **80.9** | 29.5 | 2.74× |
| 100K-token prompt | 99,949 tok, sampled | **92.9** | 29.1 | 3.19× |

## Quality

Quality must never drop below the stock FP8 control, which serves the official
checkpoint unchanged. This recipe matches it on every fixed test.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/quality-chart-dark.png">
  <img alt="Bar chart of quality tests passed: stock FP8, this recipe (FP8 v1.1.0), NVFP4 v1.6.0. 60-step chain 10, 10, 10 of 10. Math 5, 5, 5 of 5. Code 4, 4, 3 of 4. Tool calls 6, 6, 6 of 6. Long-context needle 3, 3, 3 of 3. 300-item list copy 7, 7, 8 of 10." src="media/quality-chart-light.png">
</picture>

The NVFP4 v1.6.0 bars come from the same gate on the same Spark (2026-12-04)
and are shown for comparison only; the FP8 pass bar is stock FP8.

Graded gate v2 (`bench/gate_quality.py`) against
`bench/fp8_f00_quality_v2_ref.json` (the frozen stock FP8 control F00):
**PASS (35/38 ok vs F00 35/38, 0 thinking loops, 0 regressions, 0 warnings)**.

| Test | This recipe | F00 control |
|---|---|---|
| 60-step chain | 10/10 | 10/10 |
| Math | 5/5 | 5/5 |
| Code | 4/4 | 4/4 |
| Tool calls | 6/6 | 6/6 |
| Long-context needles | 3/3 | 3/3 |
| 300-item list copy | 7/10 (score 0.3617) | 7/10 (score 0.3340) |

All 9/9 functional checks and 8/8 realistic tool calls pass. The KV cache pool
holds **1,335,430 tokens** (about 1.34M, 5.09 full 262K contexts).

<details><summary><b>How these were measured</b></summary>

Frozen, hash-checked bench in `bench/` (`FREEZE.sha256`), same Spark,
2026-12-05, after a cold restart. Prose, code and image: `bench_quick.py`,
first turn, median of runs. Agent turns: `bench_realistic.py`, multi-turn with
tool calls (8 of 8 valid). Concurrency and long prompts: `bench_matrix.py`,
reporting the API's actual prompt length; every long-context needle was
found. Quality: graded gate v2 (`gate_quality.py`), 10 sampled runs for the
chain and list tests, compared against a fresh F00 control run; 0 thinking
loops in 38 runs for both.
</details>

## Quickstart

```bash
cp .env.example .env   # optional; defaults work without edits
./start.sh             # download weights if needed, then start Compose
./tools/check.py       # verify every capability, exits nonzero on failure
```

The server listens on `http://127.0.0.1:8000/v1` (change `PORT` in `.env`).

The first start downloads the official FP8 checkpoint (about 60 GB) and the
pinned DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, about 0.8 GB) into
`HF_CACHE` unless they are already cached. Set `HF_HUB_OFFLINE=1` to run
offline from a complete cached snapshot.

## Settings

All knobs live in `.env`.

**Speculative decoding** (`SPECULATIVE_CONFIG`). Empty by default, which uses
the pinned DFlash2 drafter proposing 3 tokens per round, with an FP8 verifier
LM head, a 65K-vocab trimmed FP8 draft LM head, and FP8 block-scaled draft MLP
layers:

```json
{"method":"dflash","model":"<DFLASH_MODEL>","num_speculative_tokens":3,"draft_sample_method":"probabilistic","rejection_sample_method":"block","draft_lm_head_quantization":"fp8","quantization_config":{"targets":{"re:.*\\.mlp\\.(gate_up_proj|down_proj)$":"fp8_per_block","re:.*\\.fc$":"fp8_per_block"}}}
```

Set `SPECULATIVE_CONFIG=off` to disable speculation, or pass your own JSON.

**Online weight quantization** (`TARGET_QUANTIZATION_CONFIG`). Empty by
default, which applies FP8 block-scaled online quantization to 241 target
layers: the 60 GDN projections, 80 shared expert projections, 20 attention
projections, and 81 hyper-connection `input_mix_weight_up` projections (the
routed experts are already 128x128 block FP8 in the official checkpoint). On
GB10 these run on the W8A16 `HummingFP8ScaledMMLinearKernel`:

```json
{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"fp8_per_block","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"fp8_per_block","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_block","re:.*hyper_connection.*\\.input_mix_weight_up$":"fp8_per_block"}}
```

Set it to `off` to load the dense trunk weights unchanged (BF16).

**MoE backend** (`MOE_BACKEND`). `marlin` by default with
`VLLM_MARLIN_USE_ATOMIC_ADD=0`, which runs the block FP8 routed experts as
fully deterministic W8A16 (`MarlinExperts`, FP8 weights and BF16 activations).
`VLLM_DISABLED_KERNELS` pins the linear kernel choice to the Humming FP8
kernel. Set `auto` to let vLLM choose both.

**KV cache** (`KV_CACHE_DTYPE`, `INDEXER_KV_DTYPE`). Both `fp8` by default,
which is what makes the 1.35M token KV pool possible. Set both to `auto` for
BF16 caches.

**Prefix caching** (`ENABLE_PREFIX_CACHING`). On by default; set `0` to turn
it off.

Setting `SPECULATIVE_CONFIG=off`, `TARGET_QUANTIZATION_CONFIG=off`,
`KV_CACHE_DTYPE=auto`, `INDEXER_KV_DTYPE=bf16`, `MOE_BACKEND=auto` and
`ENABLE_PREFIX_CACHING=0` reproduces the stock F00 control settings. The v1.0.0
settings are the same except `MOE_BACKEND=triton` and the older `fp8_per_channel`
target quantization without hyper-connection layers.

### Repeatability at temperature 0

- **Short prompts (under ~8K tokens):** `MOE_BACKEND=triton` with `fp8_per_channel`
  (v1.0.0 settings) repeats bit-exact at `temperature: 0` on 8/8 fixed prompts
  (excluding opaque generated `tool_call.id` values), both with and without
  DFlash2. The faster v1.1.0 default (`MOE_BACKEND=marlin` with
  `VLLM_MARLIN_USE_ATOMIC_ADD=0` plus Humming W8A16) trades short-prompt
  bit-exactness (4/8 exact repeats) for +4.3% realistic and +13.1% 4-stream
  speed; set `MOE_BACKEND=triton`, `VLLM_DISABLED_KERNELS=`, and
  `fp8_per_channel` (v1.0.0 settings) if you need bit-exact short-prompt
  repeats.
- **Long prompts (>2,048 tokens, especially >8K tokens):** even with
  `MOE_BACKEND=triton`, warm prefix-cache hits can diverge from a cold prefill
  at `temperature: 0` (observed on 23.9K-token prompts in v1.0.0). Upstream
  vLLM aligns hybrid prefix caching to 2,176-token pages and re-runs
  `torch.ops._C.persistent_topk` (`qsa_indexer.py`) over >512 compressed blocks
  on SM121, where FP8 score ties and multi-CTA reduction order can vary across
  cold vs warm tails.
- **DFlash2 on vs off:** vLLM V1 rolls back GDN, PLE, and QSA speculative
  states on rejected DFlash2 drafts (`qwen_gdn_linear_attn.py`, `gdn_attn.py`,
  `mamba_hybrid.py`, `ple_layer.py`, `qsa_indexer.py`). Greedy outputs still
  differ on some short prompts between DFlash2 on and off (3/8 match on
  identical weights) because `M=4` verification kernels and `M=1` decode
  kernels are not batch-invariant (`VLLM_BATCH_INVARIANT=1` is not supported
  for `GDN_ATTN` in this image).

## Exact versions and pins

| Component | Pin |
|---|---|
| Image | `vllm/vllm-openai:qwen4-arm64-cu132` |
| Image digest | `sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67` |
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `4d35041fcd017a5608bd83bb65388757919d029c` |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| vLLM | `0.1.dev26393+gf247de72b` |
| PyTorch | 2.14.0+cu132 |
| CUDA | 13.2 |
| FlashInfer | 0.7.6 |
| Triton | 3.8.0 |
| Transformers | 5.24.1 |
| fastsafetensors | 0.5.0 |
| GPU | NVIDIA GB10, compute capability 12.1 (SM121) |
| Host driver / kernel | NVIDIA 580.178.04 / Linux 7.0.0-1025-nvidia (aarch64) |

`vllm/vllm-openai:qwen4` on arm64 resolves to the same digest; this recipe pins
the explicit `-arm64-cu132` tag plus digest anyway.

## API examples

### Chat, thinking on (default)

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "What is 17*23?"}],
  "max_tokens": 256
}'
```

Reasoning returns in `reasoning_content`; the answer returns in `content`.

### Thinking off

Either of these works:

```jsonc
{"chat_template_kwargs": {"enable_thinking": false}}
{"reasoning_effort": "none"}
```

### Tool calling

```jsonc
{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Schedule a dentist appointment on 2026-12-10 at 3pm."}],
  "tools": [{"type": "function", "function": {
    "name": "create_event",
    "description": "Create a calendar event",
    "parameters": {"type": "object",
      "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}},
      "required": ["title", "date"]}}}],
  "tool_choice": "auto"
}
```

`--enable-auto-tool-choice --tool-call-parser qwen4` is enabled by default.

### Image input

```jsonc
{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
    {"type": "text", "text": "Describe this image."}
  ]}]
}
```

Pass images as inline base64 `data:` URLs for offline and local use.

## GB10 unified memory safety

The GB10 has 128 GB of memory shared between CPU and GPU. Loading a 60 GB
checkpoint fills the page cache and can drive `MemFree` low enough to hard
freeze the host even while `MemAvailable` still looks fine. This recipe
therefore:

- refuses `GPU_MEMORY_UTILIZATION > 0.68` in `start.sh` (set `ALLOW_HIGH_UTIL=1`
  to override at your own risk; the default is 0.60)
- drops the Linux page cache before boot via `docker run --rm --privileged
  busybox:1` (no sudo needed; `docker pull busybox:1` once enables it)
- defaults `ENGRAM_DISK_OFFLOAD=true` so the PLE (engram) embedding table lives
  on host RAM and may spill to disk rather than GPU memory
- uses FP8 main and sparse-indexer KV caches, which fit a 1.35M token pool at
  utilization 0.60 alongside the FP8 weights

## Layout

- `compose.yaml`, `.env`, `.env.example`: the recipe and every knob
- `start.sh`: guarded one-command start
- `tools/serve.sh`: maps env vars to `vllm serve` flags
- `tools/apply_dflash2_taps.py`: hash-checked runtime patch enabling DFlash2 hidden-state taps, the FP8 verifier LM head, and the trimmed FP8 draft head inside the pinned image
- `tools/health.sh`: container healthcheck
- `tools/check.py`: stdlib-only functional verification
- `bench/`: frozen, hash-checked benchmark and quality gates
- `media/`: header image
- `CHANGELOG.md`: release notes with measured numbers
- `LICENSE`: MIT

## License

The files in this repo are released under the [MIT License](LICENSE). The model,
the drafter, vLLM and the container image are downloaded separately and keep
their own licenses, as do the short vLLM excerpts (Apache-2.0) that
`tools/apply_dflash2_taps.py` matches and patches.

## Follow along

Star or watch this repo for updates. Companion recipes for the same hardware:
[Qwen4-35B on a Single DGX Spark (NVFP4, faster, 4-bit)](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark)
and [Qwen3.8-Flash-Next on a Single DGX Spark](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast).

Keywords: Qwen4, Qwen4-35B, Qwen4-35B-A3B, Qwen4 FP8, Qwen 4, DGX Spark, NVIDIA DGX Spark, single DGX Spark, GB10, Grace Blackwell, local LLM, MoE, multimodal, FP8, Docker, OpenAI-compatible API, inference recipe.
