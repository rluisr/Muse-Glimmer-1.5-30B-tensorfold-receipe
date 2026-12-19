#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
model=${MODEL_DIR:-$PWD/model}
key=${API_KEY_FILE:-$PWD/.key}
if [[ ! -s $key ]]; then
  echo 'Set API_KEY_FILE or create .key as described in README.md.' >&2
  exit 1
fi
export LD_LIBRARY_PATH="$PWD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUSE_NVFP4=1 MUSE_DRAFT="$PWD/assistant"
exec "$PWD/bin/tensorfold-native" serve "$model" --backend cuda --tp 1 \
  --name muse-glimmer-1.5-30b-abliterated-nvfp4 --host 127.0.0.1 --port 8080 \
  --api-key-file "$key" --require-api-key --no-pull --no-update-check \
  --context "${CONTEXT:-1048576}" --parallel 2 --kv-cache bf16 \
  --reasoning-effort low --max-tokens 16384 --snapshot-dir none --max-snapshots 0
