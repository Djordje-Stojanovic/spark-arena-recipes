#!/usr/bin/env bash
# Apply W5-10 (GB10 QSA Split-K override: (32, 8, 4) for base_programs <= 24 ONLY, i.e., M <= 8 c1 verify).
# Env-var gated: W5_QSA_SPLITK=1 (unset/0 = stock dispatch). 100% lossless (<=0.00098 BF16 parity), 0 GiB.
set -euo pipefail

SITE="${1:-$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')}"
QSA="$SITE/vllm/models/qwen4_exp/nvidia/ops/qsa.py"

python3 - "$QSA" <<'PY'
import sys
p = sys.argv[1]
s = open(p, "r", encoding="utf-8").read()
if "W5_QSA_SPLITK" in s:
    print("[W5-10] qsa.py already patched; skipping.")
    sys.exit(0)

n1 = """    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 24:
            return 64, 64, 8"""
p1 = """    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if __import__("os").environ.get("W5_QSA_SPLITK") == "1" and base_programs <= 24:
            return 32, 8, 4
        if base_programs <= 24:
            return 64, 64, 8"""
assert n1 in s, "sm120 fp8 needle not found in qsa.py"
s = s.replace(n1, p1, 1)

n2 = """    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4"""
p2 = """    elif __import__("os").environ.get("W5_QSA_SPLITK") == "1" and base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 8, 4
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4"""
assert n2 in s, "default needle not found in qsa.py"
s = s.replace(n2, p2, 1)

compile(s, p, "exec")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("[W5-10] Patched qsa.py (bp <= 24 ONLY, M <= 8) OK.")
PY
