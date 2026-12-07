# LA-35 Wave 5 `W5-06` Screened Verify `lm_head` (`Q3 g64` Default + `Q2 g32` + `Q4 g64`)

SM121a CUDA adaptation of BenGoldfeder17/Emerald (MIT) `head_proxy.cuh` + `q80_screen.cu` Mode V verify path (`vscore_mma<NG>` INT8 Tensor Core MMA + union-row exact BF16 `vrescore`), retargeted to Kenway BF16 `lm_head.weight` (`[248320, 2048]`). Includes Colab G2's next-gen 3-bit (`W5-06-Q3`, default) and 4-bit (`W5-06-Q4`) group-64 streaming MMA kernels with global 32-column union BF16 rescore.

Applies cleanly on top of `myllmbox/qwen4-35b-a3b-vllm:v1` + `S1-c` + `hc-fp8` + `W5-02 split128` + `W5-07` + `W5-10`. Completely inert unless `W5_SCREEN_HEAD=1`.

## Apply

```bash
bash experiments/spark-la35-serving/wave4/patches/w5-06-screen-head/apply.sh
```

Compiles both `libw506_screen_head.so` (`Q2`) and `libw506_v2_q3_q4.so` (`Q3`/`Q4`) for `sm_121a` and idempotently patches `vllm/v1/worker/gpu/model_runner.py`.

## Runtime Env Vars

- `W5_SCREEN_HEAD=1` — enables the screened verify head inside `model_runner.py:sample()`.
- `W5_SCREEN_MODE=q3` (default `q3`; `q2` and `q4` also supported).
- `W5_SCREEN_DELTA` — default `4.0` for `q3` (`+1.20`-nat margin above worst `2.805` nats across 7,713 positions), `6.0` for `q2` (`+1.10`-nat margin above `4.904`), `2.5` for `q4` (`+1.23`-nat margin above `1.274`).
- `W5_SCREEN_KEEP=20` (default `20`, matches official Qwen4 Thinking Mode `top_k=20`).

## Exact Safety Guards (Automatic Fallback to Untouched Full BF16 Head)

- `prompt_logprobs` and prefill never enter `sample()` (100% untouched).
- Automatically falls back to `compute_sample_logits` when: `M > 32`, `grammar_output is not None`, `masked_token_ids is not None`, completion `logprobs` requested, penalties active, or any non-greedy request has `top_k > W5_SCREEN_KEEP` (or `top_k <= 0`).
- Inside `RejectionSampler._verify` / `Sampler`, vLLM applies `top_k <= 20` BEFORE `softmax`, so sampling uses the BF16 scores of the retained candidates.

## Verified GB10 SM121a Results (`box-64404798`)

- **Standalone Q3 d=4.0:** the archived GB10 exactness JSON records 7,704/7,704 matching top-1 and top-20 sets, with maximum difference 0.125 (one BF16 ULP). The Q2 and Q4 timings below are separate speed measurements.
- **Drained GB10 CUDA-graph latency (real Kenway `lm_head.weight` `[248320, 2048]` BF16):**

| Shape | `cuBLAS` | `Q2 d=6.0` (`158.9 MB`) | **`Q3 d=4.0` (`206.6 MB`, default)** | `Q4 d=2.5` (`270.2 MB`) |
|---|---:|---:|---:|---:|
| `M=8` median union | `4.398 ms` | `0.858 ms` | **`0.985 ms`** (`4.46×`) | `1.204 ms` |
| `M=8` p95 union | `4.384 ms` | `1.790 ms` | **`1.124 ms`** (`-0.67 ms` vs Q2) | `1.246 ms` |
| `M=8` largest union (of 963) | `4.394 ms` | `2.944 ms` | **`1.429 ms`** (`-1.52 ms` vs Q2) | `1.305 ms` |
| `M=16` (C2) | `4.418 ms` | `1.112 ms` | **`1.068 ms`** | `1.260 ms` |
| `M=24` (C3) | `4.684 ms` | `1.209 ms` | **`1.147 ms`** (`4.08×`) | `1.310 ms` |
| `M=32` (C4) | `4.753 ms` | `2.140 ms` | **`1.297 ms`** (`-0.84 ms` vs Q2) | `1.385 ms` |

- **W5C-w506** (Q2 d=5.0) measured **2.3699× on one speed pass**, 203/218 tools, **KLD 0.026311** and **37/40** functional. No exact-edit replay was recorded.
- **#8 W5C-CHAMPION** (Q3 d=4.0) pooled **2.3169×** (2.3449× / 2.2892×). Paired C3/C4 medians were **312.9 / 346.5 tok/s**. Its 38/40 first-turn gate reached 40/40 with both exact edits. Tools scored 197 / 199 (mean 198.0/218).
- Locked prompt-logprobs bypass this head. The three-sample KLD mean of 0.024984 covers the rest of the stack. GB10 tested only full eight-row groups per language/category. This omitted the last 2 English, 3 tool JSON, 1 German, 1 Serbian Latin, 1 Serbian Cyrillic and 1 Chinese row. All 7,704 tested top-1 and top-20 sets matched. Colab tested all 7,713 rows, with 7,713 matching top-1, 7,711 identical top-20 sets and zero screen misses. Tied BF16 scores can change the set. Spark 1 saw 1,088/1,088 matching top-1 and 1,087 identical sets.
- The Q2-only wrapper archived in Spark 3's `w506_kernel` is superseded. The log shows Q3 d=4.0 active. The bundle contains the v2 wrapper also preserved on Spark 1. The installed Spark 3 wrapper was never hashed.
