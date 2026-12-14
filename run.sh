#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f "artifacts/checkpoints/cognitone_fusion.pt" ]; then
  echo "Checkpoints not found. Training CogniTone AI models first..."
  python3 -m ml.train
fi

if [ ! -d "frontend/dist" ] && command -v npm >/dev/null 2>&1; then
  echo "Building frontend bundle..."
  (cd frontend && npm install && npm run build)
fi

echo "Launching SynAura at http://127.0.0.1:8092"
exec python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8092
