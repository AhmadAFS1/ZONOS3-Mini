#!/usr/bin/env bash
set -euo pipefail

coreml_scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$coreml_scripts/../.." && pwd)
weights="$repo/servers/ggml/gguf/backbone-ptq.gguf"
models="${ZONOS3_COREML_MODELS:-$repo/.local-runtime/coreml}"

exec "$repo/.venv/bin/python" "$coreml_scripts/serve.py" \
  --models-dir "$models" --components dense codec -- \
  "$weights" --host 127.0.0.1 --port 19494 --batch 1 \
  --studio-dir "$repo/studio/dist" \
  --tts-default-voices-dir "$repo/.local-runtime/voices" "$@"
