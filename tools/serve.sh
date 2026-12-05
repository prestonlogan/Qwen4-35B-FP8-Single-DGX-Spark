#!/usr/bin/env bash
# Serve Qwen4-35B-A3B FP8 on one DGX Spark via vllm serve.
# Strictly 8-bit or higher weights and activations everywhere.
# All knobs come from environment variables (see .env.example).
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
MODEL_REVISION="${MODEL_REVISION:-4d35041fcd017a5608bd83bb65388757919d029c}"
MODEL_PATH="${MODEL_PATH:-/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c}"
DFLASH_MODEL_ID="${DFLASH_MODEL_ID:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_MODEL_REVISION="${DFLASH_MODEL_REVISION:-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
DFLASH_MODEL_PATH="${DFLASH_MODEL_PATH:-/root/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
export QWEN4_DFLASH_TRIM_VOCAB="${QWEN4_DFLASH_TRIM_VOCAB:-65536}"
export QWEN4_DFLASH_TRIM_QUANT="${QWEN4_DFLASH_TRIM_QUANT:-fp8}"
export VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-0}"
TARGET_QUANTIZATION_CONFIG="${TARGET_QUANTIZATION_CONFIG:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.60}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
ENGRAM_DISK_OFFLOAD="${ENGRAM_DISK_OFFLOAD:-true}"
DISABLE_FLASHINFER_AUTOTUNE="${DISABLE_FLASHINFER_AUTOTUNE:-1}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

# DFlash2 speculative decoding (k=3, block rejection). Empty = recipe default;
# "off" disables it; any other value is passed verbatim as JSON.
if [ -z "${SPECULATIVE_CONFIG:-}" ]; then
  if [ -n "$DFLASH_MODEL_PATH" ] && [ -f "$DFLASH_MODEL_PATH/config.json" ]; then
    DFLASH_TARGET="$DFLASH_MODEL_PATH"
  else
    DFLASH_TARGET="$(python3 -c 'import os; from huggingface_hub import snapshot_download; print(snapshot_download(os.environ["DFLASH_MODEL_ID"], revision=os.environ["DFLASH_MODEL_REVISION"]))')"
  fi
  SPECULATIVE_CONFIG="{\"method\":\"dflash\",\"model\":\"${DFLASH_TARGET}\",\"num_speculative_tokens\":3,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"draft_lm_head_quantization\":\"fp8\",\"quantization_config\":{\"targets\":{\"re:.*\\\\.mlp\\\\.(gate_up_proj|down_proj)$\":\"fp8_per_block\",\"re:.*\\\\.fc$\":\"fp8_per_block\"}}}"
fi

# Prefer a local snapshot path when it exists; otherwise serve the hub id
# (vLLM downloads the exact pinned revision on first start).
args=()
if [ -n "$MODEL_PATH" ] && [ -f "$MODEL_PATH/config.json" ]; then
  MODEL_TARGET="$MODEL_PATH"
else
  MODEL_TARGET="$MODEL_ID"
  args+=(--revision "$MODEL_REVISION")
fi

args+=(
  "$MODEL_TARGET"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST" --port "$PORT"
  --trust-remote-code
  --dtype bfloat16
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN"
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)

if [ -n "$INDEXER_KV_DTYPE" ]; then
  args+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
fi
if [ "$ENGRAM_DISK_OFFLOAD" = "true" ] || [ "$ENGRAM_DISK_OFFLOAD" = "1" ]; then
  args+=(--engram-config '{"disk_offload":true}')
fi
if [ "$DISABLE_FLASHINFER_AUTOTUNE" = "1" ] || [ "$DISABLE_FLASHINFER_AUTOTUNE" = "true" ]; then
  args+=(--disable-flashinfer-autotune)
fi
if [ -z "$TARGET_QUANTIZATION_CONFIG" ]; then
  TARGET_QUANTIZATION_CONFIG='{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"fp8_per_block","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"fp8_per_block","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_block","re:.*hyper_connection.*\\.input_mix_weight_up$":"fp8_per_block"}}'
fi
if [[ "$SPECULATIVE_CONFIG" == *'"dflash"'* ]] || [[ "$TARGET_QUANTIZATION_CONFIG" == *input_mix_weight_up* ]]; then
  python3 /tools/apply_dflash2_taps.py
fi

case "$TARGET_QUANTIZATION_CONFIG" in
  ""|off|none|false|0) ;;
  *) args+=(--quantization-config "$TARGET_QUANTIZATION_CONFIG") ;;
esac
if [ "${ENABLE_PREFIX_CACHING:-1}" = "1" ] || [ "${ENABLE_PREFIX_CACHING:-1}" = "true" ]; then
  args+=(--enable-prefix-caching)
fi
if [ -n "${MOE_BACKEND:-marlin}" ] && [ "${MOE_BACKEND:-marlin}" != "auto" ]; then
  args+=(--moe-backend "${MOE_BACKEND:-marlin}")
fi
case "$SPECULATIVE_CONFIG" in
  off|none|false|0) ;;
  *) args+=(--speculative-config "$SPECULATIVE_CONFIG") ;;
esac
if [ -n "$EXTRA_VLLM_ARGS" ]; then
  # shlex-aware split so .env can carry quoted JSON and several flags.
  while IFS= read -r -d '' tok; do
    args+=("$tok")
  done < <(python3 -c 'import os, shlex, sys
for tok in shlex.split(os.environ["EXTRA_VLLM_ARGS"]):
    sys.stdout.buffer.write(tok.encode() + b"\0")')
fi

echo "serve.sh: exec vllm serve ${args[*]}"
exec vllm serve "${args[@]}"
