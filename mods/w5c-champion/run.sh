#!/usr/bin/env bash
# Applies the #8 W5C-CHAMPION patches to the vLLM in
# myllmbox/qwen4-35b-a3b-vllm@sha256:0ce8fa44... before `vllm serve` starts.
# Every bundle is checked against its SHA256SUMS first; the patched files are checked after.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ready=/var/tmp/w5c-champion-patched
[[ -e $ready ]] && { echo "[w5c-champion] already patched"; exit 0; }

# The recipe's S1_TRIM_MAP points at /experiment/wave4/vocab-maps/trim-32k.json.
mkdir -p /experiment
cp -r "$here/experiment/." /experiment/
cd /experiment

# The pinned image ships no git; every patch uses git apply.
command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq --no-install-recommends git >/dev/null; }
site=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')

bash wave3/patches/apply.sh S1-c "$site"
(cd "$site" && sha256sum -c /experiment/wave3/patches/replay.sha256)
patches=/experiment/wave4/patches
for bundle in hc-fp8 w5-02-split128 w5-06-screen-head w5-07-sync-fix w5-10-qsa-splitk; do
    (cd "$patches/$bundle" && sha256sum -c SHA256SUMS)
done
bash "$patches/hc-fp8/apply.sh" "$site"
python3 wave4/vocab-maps/apply_trim_map.py "$site"
bash "$patches/w5-02-split128/apply.sh" "$site"
(cd "$site" && git apply "$patches/w5-07-sync-fix/noobserve.diff")
bash "$patches/w5-10-qsa-splitk/apply.sh" "$site"
bash "$patches/w5-06-screen-head/apply.sh" "$site"
touch "$ready"
echo "[w5c-champion] all patches applied"
