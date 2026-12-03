#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROBE_CKPT="${PROBE_CKPT:-$ROOT/token-probe-validation/deepseek-v4-identity}"
export SAVE_DIR="${SAVE_DIR:-$ROOT/token-probe-validation/deepseek-v4-outputs}"
export TP_SIZE="${TP_SIZE:-4}"
export LAYER_IDS="${LAYER_IDS:-[13,27,41]}"
# A short Identity run only needs kernels for the observed request shapes.
export SGLANG_JIT_DEEPGEMM_PRECOMPILE="${SGLANG_JIT_DEEPGEMM_PRECOMPILE:-0}"
# Reserve enough sliding-window pages in the launcher's 4096-token KV budget.
exec bash "$ROOT/scripts/token_probe/launch_identity.sh" \
  --trust-remote-code --disable-flashinfer-autotune --swa-full-tokens-ratio 0.5 "$@"
