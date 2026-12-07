# spark-arena-recipes

A sparkrun registry with one recipe: Qwen4-35B-A3B `#8 W5C-CHAMPION` on one DGX Spark (GB10).

- Target: `kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn` @ `629eca1696ea76aa640a5aee0b5cd9945480eccf`
- Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (DFlash2, K=7)
- Image: `myllmbox/qwen4-35b-a3b-vllm@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34`
- Mod `w5c-champion`: seven vLLM patch bundles, each checked against its SHA256SUMS before it is applied. Each bundle's README says what it changes.

Run it:

```bash
sparkrun registry add --trust https://github.com/Djordje-Stojanovic/spark-arena-recipes
sparkrun run @la35/qwen4-35b-a3b-w5c-champion --solo
```

Benchmark it the way Spark Arena does:

```bash
sparkrun benchmark @la35/qwen4-35b-a3b-w5c-champion --arena --solo
```
