# LA-35 Wave 5 `W5-10` GB10 QSA Split-K (`base_programs <= 24` ONLY)

Eliminates the 64-split wave-quantization cliff in QSA sparse paged attention at `M <= 8` (`base_programs = M * 2 <= 24`) on 48-SM GB10 (`SM121`), while retaining native `_select_sm120_config` for `M >= 16` (`C2/C3/C4`).

- **Apply:** `bash experiments/spark-la35-serving/wave4/patches/w5-10-qsa-splitk/apply.sh`
- **Enable:** `W5_QSA_SPLITK=1`
- **Verified GB10 gain:** `1.221×` (4K) / `1.272×` (32K) faster QSA at `M=8` (Spark 1 `qsa-gb10.json`), `-0.70 ms/round` live `c1` short decode (`22.14 -> 21.11–21.47 ms/round` on `W5C-CHAMPION`), 100% lossless (`max_diff = 0.000977` BF16), `0 GiB` extra memory.
