#!/usr/bin/env bash
# Apply W5-06 (SM121a screened verify lm_head: Q3 g64 default + Q2 g32 + Q4 g64)
# to vLLM site-packages. Env-var gated: W5_SCREEN_HEAD=1 (unset/0 = completely inert).
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "$0")" && pwd)"
SITE="${1:-$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')}"
ARCH="${W506_CUDA_ARCH:-sm_121a}"
INSTALL_DIR="$SITE/vllm/v1/worker/gpu/w506_screen_head"
MR="$SITE/vllm/v1/worker/gpu/model_runner.py"

echo "[W5-06] Bundle:  $BUNDLE_DIR"
echo "[W5-06] Site:    $SITE"
echo "[W5-06] Install: $INSTALL_DIR"

mkdir -p "$INSTALL_DIR"
cp "$BUNDLE_DIR/w506_screen_head_c.cu" "$INSTALL_DIR/w506_screen_head_c.cu"
cp "$BUNDLE_DIR/w506_v2_q3_q4.cu" "$INSTALL_DIR/w506_v2_q3_q4.cu"
cp "$BUNDLE_DIR/w506_vllm.py" "$INSTALL_DIR/w506_vllm.py"

echo "[W5-06] Compiling libw506_screen_head.so & libw506_v2_q3_q4.so (-arch=$ARCH)..."
nvcc -shared -Xcompiler -fPIC -O3 --use_fast_math -arch="$ARCH" -lineinfo \
  "$INSTALL_DIR/w506_screen_head_c.cu" \
  -o "$INSTALL_DIR/libw506_screen_head.so"
nvcc -shared -Xcompiler -fPIC -O3 --use_fast_math -arch="$ARCH" -lineinfo \
  "$INSTALL_DIR/w506_v2_q3_q4.cu" \
  -o "$INSTALL_DIR/libw506_v2_q3_q4.so"

echo "[W5-06] Patching $MR (idempotent)..."
python3 - "$MR" "$INSTALL_DIR" <<'PY'
import sys
mr_path, install_dir = sys.argv[1], sys.argv[2]
s = open(mr_path, "r", encoding="utf-8").read()
if "_w506_init_done" in s:
    # Ensure mode support if upgrading from v1 hook
    if "W5_SCREEN_MODE" not in s:
        s = s.replace(
            '_delta = float(_w5os.environ.get("W5_SCREEN_DELTA", "6.0"))\n'
            '                        _keep = int(_w5os.environ.get("W5_SCREEN_KEEP", "20"))\n'
            '                        _fcap = int(_w5os.environ.get("W5_SCREEN_FALLBACK_CAP", "0"))\n'
            '                        self._w506_head = W506ScreenHead(_w, keep=_keep, delta=_delta, fallback_cap=_fcap)',
            '_mode = _w5os.environ.get("W5_SCREEN_MODE", "q3")\n'
            '                        _d_env = _w5os.environ.get("W5_SCREEN_DELTA")\n'
            '                        _delta = float(_d_env) if _d_env else None\n'
            '                        _keep = int(_w5os.environ.get("W5_SCREEN_KEEP", "20"))\n'
            '                        _fcap = int(_w5os.environ.get("W5_SCREEN_FALLBACK_CAP", "0"))\n'
            '                        self._w506_head = W506ScreenHead(_w, mode=_mode, keep=_keep, delta=_delta, fallback_cap=_fcap)',
            1,
        )
        open(mr_path, "w", encoding="utf-8", newline="\n").write(s)
        print("[W5-06] Upgraded model_runner.py hook to v2 (Q3/Q4/Q2) OK.")
    else:
        print("[W5-06] model_runner.py already patched (v2); skipping.")
    sys.exit(0)

needle = (
    "            sample_hidden_states = hidden_states[input_batch.logits_indices]\n"
    "            logits = self.model_state.compute_sample_logits(sample_hidden_states)"
)
if needle not in s:
    raise SystemExit(f"[W5-06] ERROR: expected hook needle not found in {mr_path}")

patch = f"""            sample_hidden_states = hidden_states[input_batch.logits_indices]
            _logits_w506 = None
            if not getattr(self, "_w506_init_done", False):
                import os as _w5os, sys as _w5sys
                self._w506_init_done = True
                self._w506_head = None
                if _w5os.environ.get("W5_SCREEN_HEAD") == "1":
                    if {install_dir!r} not in _w5sys.path:
                        _w5sys.path.insert(0, {install_dir!r})
                    from w506_vllm import W506ScreenHead, find_lm_head_weight
                    _w = find_lm_head_weight(self.model)
                    if _w is not None:
                        _mode = _w5os.environ.get("W5_SCREEN_MODE", "q3")
                        _d_env = _w5os.environ.get("W5_SCREEN_DELTA")
                        _delta = float(_d_env) if _d_env else None
                        _keep = int(_w5os.environ.get("W5_SCREEN_KEEP", "20"))
                        _fcap = int(_w5os.environ.get("W5_SCREEN_FALLBACK_CAP", "0"))
                        self._w506_head = W506ScreenHead(_w, mode=_mode, keep=_keep, delta=_delta, fallback_cap=_fcap)
                    else:
                        print("[W5-06] WARNING: lm_head.weight [V, 2048] bf16 not found!", flush=True)
            _w5h = getattr(self, "_w506_head", None)
            if (
                _w5h is not None
                and grammar_output is None
                and self.masked_token_ids is None
                and self.sampler is not None
                and 1 <= sample_hidden_states.shape[0] <= 32
                and sample_hidden_states.dtype == torch.bfloat16
                and sample_hidden_states.shape[1] == 2048
                and self.sampler.get_logprobs_dims(input_batch.idx_mapping_np) is None
            ):
                _idx = input_batch.idx_mapping_np
                _st = self.sampler.sampling_states
                _temps = _st.temperature.np[_idx]
                _topks = _st.top_k.np[_idx]
                _pen_ok = True
                _ps = getattr(self.sampler, "penalties_state", None)
                if _ps is not None:
                    _u = getattr(_ps, "use_penalty", None)
                    if _u is not None and hasattr(_u, "np"):
                        _pen_ok = not bool(np.any(_u.np[_idx]))
                if _pen_ok and bool(np.all((_temps == 0.0) | ((_topks > 0) & (_topks <= _w5h.keep)))):
                    _logits_w506 = _w5h.forward(sample_hidden_states)
                else:
                    _w5h.fallbacks += 1
            elif _w5h is not None:
                _w5h.fallbacks += 1
            if _logits_w506 is not None:
                logits = _logits_w506
            else:
                logits = self.model_state.compute_sample_logits(sample_hidden_states)"""

s = s.replace(needle, patch, 1)
open(mr_path, "w", encoding="utf-8", newline="\n").write(s)
print("[W5-06] Patched model_runner.py OK (v2 Q3/Q4/Q2).")
PY

ls -lh "$INSTALL_DIR/libw506_screen_head.so" "$INSTALL_DIR/libw506_v2_q3_q4.so"
