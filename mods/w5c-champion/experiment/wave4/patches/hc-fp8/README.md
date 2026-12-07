# LA-35 Wave 4 `W4-15` FP8 HyperConnection Patch (`#72079` + `#72110`, no `#71783`)

Applies cleanly on top of `myllmbox/qwen4-35b-a3b-vllm:v1` (`vLLM 0.1.dev26393+gf247de72b`) + Wave 3 `S1-c` drafter patches (`5/5` `wave3/patches/replay.sha256` OK), preserving all `MBX 61` DFlash taps in `model.py`.

Excludes `#71783` (`hc_up_gate_mix_small_m` CuTeDSL on SM120), which regressed GB10 C3 by `-24.9%` (`208.2` vs `277.3` tok/s) in `W4C-15a-hc-bf16`.

## Apply

```bash
site=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')
bash experiments/spark-la35-serving/wave4/patches/hc-fp8/apply.sh "$site"
```

All 10 lines of `replay.sha256` must report `OK`.

## Required `vllm serve` Flag

Append to the `#6 S3-Kenway-S1c` launch command (merges online with Kenway `compressed-tensors` — no offline weight conversion needed):

```bash
--quantization-config '{"targets":{"re:.*_hyper_connection\\.input_mix_weight_(up|down_block_inject)$":"fp8_per_channel"}}'
```

**Do NOT use `fp8_per_channel_static`** (fails on SM121 with `self.stride(-1) must be 1`).

## Measured builds

The exported clean patch measured **2.1231× C0** on Spark 1 (`W4A-hc-control`, 199/218 tools, 40/40 with edits) and **2.0450×** on Spark 3 (`W4C-15c-no71783`, KLD 0.024667). The separate 2.1571× Spark 3 pass and KLD 0.025431 came from `W4C-15b-hc-fp8`, which also installed #71783.
