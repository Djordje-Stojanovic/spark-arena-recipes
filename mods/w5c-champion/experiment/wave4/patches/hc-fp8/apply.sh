#!/usr/bin/env bash
set -euo pipefail
patches=$(cd "$(dirname "$0")" && pwd)
site=${1:-$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')}
cd "$site"
if git apply -R --check "$patches/hc-fp8.diff" 2>/dev/null; then
  echo "hc-fp8.diff already applied"
else
  git apply --check "$patches/hc-fp8.diff"
  git apply "$patches/hc-fp8.diff"
  echo "hc-fp8.diff applied"
fi
sha256sum --check "$patches/replay.sha256"
