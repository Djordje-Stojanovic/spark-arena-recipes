# W5-07: skip the per-round `mbx_depth.observe` sync

With a DFlash2 drafter, `observe_verification` in `vllm/v1/worker/gpu/spec_decode/speculator.py` calls the compiled
`mbx_depth.observe(...)` every round. It copies a GPU tensor to the host and blocks the worker until the verify step ends.
`VLLM_GPU_SYNC_CHECK=warn` reports it and nothing else: 474 warnings in 400 tokens, all at `speculator.py:700`
(`wave4-runs/box-64385094/W5-SYNC/sync-warnings.txt`).

## Apply

```bash
site=$(python3 -c 'import vllm,os;print(os.path.dirname(os.path.dirname(vllm.__file__)))')
python3 make-noobserve.py "$site"        # asserts the two lines it replaces; writes noobserve.diff and noobserve.sha256 beside it
```

Then add `W5_NO_DEPTH_OBSERVE=1` to the server environment. Unset, the code path is the old one.
`noobserve.sha256` holds the file hash before and after on box 64385094 (S1-c + image `myllmbox/qwen4-35b-a3b-vllm:v1`).

Only for `MBX_DEPTH_MODE=off` (fixed K): an adaptive depth policy needs `observe`.

## Measured (box 64385094, `W4B-CHAMP` + the switch, 2 speed passes)

| | `W4B-CHAMP` (4 passes) | `W5-07` (2 passes) |
|---|---:|---:|
| Sync warnings | 474 per 400 tokens | **0** |
| ms/round short | 28.88 | **28.57 (−1.1%)** |
| ms/round long | 29.94 | 29.97 (0%) |
| Composite vs FP8 C0 | 2.0219 (geometric pool) | 2.0374 / 2.0303 |
| Draft tokens per round | 7 | 7 (18,571 / 2,653) |
| KLD (3 samples) | 0.02551 mean of 10 | 0.02458 / 0.02558 / 0.02423 |

The gain is 0.3 ms per round, not the 1.6–2.0 ms the idle bubble promised: removing the copy does not let the host run
ahead of the GPU. See `wave4-runs/box-64385094/SUMMARY.md`, section W5-07.
