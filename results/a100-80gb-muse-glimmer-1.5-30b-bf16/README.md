# Muse-Glimmer-1.5-30B (Full `BF16`) on NVIDIA A100-SXM4-80GB (`llama.cpp b13810`, DFlash 2)

Hill-climb results, measured bare-metal ceilings, and lossless serving recipe for full unquantized **`Muse-Glimmer-1.5-30B-BF16.gguf`** (`55.726 GB`), retaining **`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`** (`3.853 GB` vision), **`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`** (`2.960 GB` lossless speculative drafter), and **2 × 256K** dedicated KV slots on a Colab **`NVIDIA A100-SXM4-80GB`** + `167 GiB` High-RAM host.

## Hardware & Engine
- **GPU:** `NVIDIA A100-SXM4-80GB` (`81,920 MiB` HBM2e), Driver `580.82.07`, Power limit `400 W`, steady `1410 MHz` SM / `51–55 °C` under load.
- **Measured bare-metal ceilings:** `1,747.6 GB/s` device copy bandwidth (`85.7%` of `2,039 GB/s` spec), `239.7 TFLOPS` BF16 GEMM (`8192³`) / `278.9 TFLOPS` FP16 GEMM (`8192³`).
- **Engine:** `llama.cpp b13810` (`commit 2bbde6cd1`, CUDA 12.8).
- **Constraints:** VRAM cap `< 78 GiB` (`79,872 MiB`), `262,144` (256K) per-slot context, retain BF16 target & BF16 `--mmproj`, lossless config levers only.

## Before → After Summary

Measured on `127.0.0.1:18080`, fresh server restart between configs, 2-call steady-state warmup, identical fixed 6-prompt short panel + fixed 48K document (`temperature=0.0, top_k=1, seed=42`), flanked by neighbouring controls (`0.1%–0.3%` control repeatability).

| Metric | Baseline (`n_max=7`, no `-bs`) | Winner (`n_max=15` + `-bs`) | Delta | Practical Ceiling |
| --- | ---: | ---: | ---: | ---: |
| **Short c1 decode (med / mean)** | `88.7` / `87.9 tok/s` | **`94.9`** / **`100.0 tok/s`** | **`+7.0%` / `+13.8%`** | `134.3 tok/s` (`a=4.51`, `74.5%`) |
| **48K warm decode (med / min)** | `78.2` / `73.4 tok/s` | **`89.4`** / **`74.8 tok/s`** | **`+14.3%` med** | `132.9 tok/s` (`a=4.51`) |
| **No-speculation BF16 reference** | `29.3 tok/s` | `29.3 tok/s` (`--spec-type none`) | Winner is **`3.4×`** faster | `31.4 tok/s` (`93.3%` copy BW) |
| **Cold prefill (`16K / 48K / 115K / 220K`)** | `3,272` / `3,088` / — / — | **`3,254`** / **`3,083`** / **`2,629`** / **`2,112 tok/s`** | Flat (`~81%` BF16 peak) | `~1,760–2,000` (50% peak) |
| **Concurrent `c2` aggregate decode** | — | **`103.8 tok/s`** (`55.0 + 48.8`) | 2 active 256K slots | — |
| **Peak VRAM (220K + vision + `c2`)** | `67,731 MiB` | **`67,811 MiB`** (`66.22 GiB`) | `+80 MiB` (`14.1 GiB` free) | `< 79,872 MiB` cap |

## Key Findings (4 Levers, 26 Runs)
- **Opposite optimal `n_max` vs INT4-Q4_K (`+7.0%` med / `+13.8%` mean / `+14.3%` 48K decode):** Unlike Q4_K on A100-40GB (where `n_max=7` beat `n_max=15`), full BF16 target weights (`55.73 GB`) cost `~33 ms` per verify and stay memory-bandwidth bound up to Ampere's BF16 ridge point (`M ≈ 137`). Verifying the full native DFlash block (`--spec-draft-n-max 15`, `block_size=16`) costs virtually the same as `n_max=7` while raising emitted tokens/step from `3.83` to `4.51`. Larger values (`23`, `31`) are clamped to `15`.
- **GPU-side sampling (`-bs --spec-draft-backend-sampling`):** Replicated across two independent bracketed levers (`+0.8%–1.1%` short decode, `+0.5%` 48K decode, bit-identical greedy output `c7780a22041f`, and verified compatible with non-greedy sampling + thinking + OpenAI tool calling).
- **Lossless draft quantization sweet spot (`Q8_0`):** Because the full BF16 target verifies every draft token, all draft quantizations are mathematically lossless (identical `head0_sha`). `Q8_0` (`2.96 GB`) beat both `Q4_K_M` (`1.88 GB`, lower acceptance outweighed `-1.08 GB` savings) and `BF16` (`5.56 GB`, `+2.60 GB` step cost without higher acceptance).
- **BF16 prefill saturation:** Native BF16 Tensor Core prefill already hit `3,254 tok/s` (`16K`) and `3,083 tok/s` (`48K`) at `-b 2048 -ub 512` (`~81%` of measured `239.7 TFLOPS` peak), ~50% faster than Q4_K on A100-40GB. Raising `-ub` to `1024`/`2048` gave `0%` gain while consuming `+0.8–2.0 GB` VRAM.
- **Rejected:** `Q4_K_M`/`BF16` drafts, `n_max=11/23/31`, `--spec-draft-p-min 0.15`, `-b 4096 -ub 1024/2048`, `GGML_CUDA_GRAPH_OPT=1` (`−5.7%` prefill), `GGML_CUDA_CACHE_OVERLAP=1` (`0%`), `--kv-unified` (`−1.8%` long decode), `--no-mmap` (removed in `b13810`).

## Winning Launch Command

```bash
llama-server \
  -m Muse-Glimmer-1.5-30B-BF16.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
  --image-max-tokens 4096 \
  --model-draft dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  -bs --spec-draft-backend-sampling \
  -ngl 999 -ngld 999 -fa on \
  -c 524288 -np 2 --cache-ram 65536 \
  -b 2048 -ub 512 --jinja --metrics
```

## Qualification Gates (5/5 PASS)
1. **~45% context (`115,225` tokens) 3-needle retrieval:** PASS (`ALPHA-7391, BRAVO-4826, CHARLIE-9054` exact; `2,628.5 tok/s` prefill, `152.1 tok/s` decode, `67,793 MiB` VRAM).
2. **~86% context (`220,224` tokens) 3-needle retrieval:** PASS (`DELTA-6142, ECHO-8295, FOXTROT-3719` exact; `2,112.3 tok/s` prefill, `137.3 tok/s` decode, `67,793 MiB` VRAM).
3. **Concurrent `c2` soak (`temp=0.7, top_p=0.95`):** PASS (`103.8 tok/s` aggregate = `55.0 + 48.8 tok/s`, `67,797 MiB` VRAM).
4. **BF16 Vision (`--mmproj`):** PASS (solid green PNG → `'Green'`, `67,811 MiB` VRAM).
5. **Non-greedy thinking + OpenAI tool calling:** PASS (`finish_reason=tool_calls`, `get_weather({"city":"Tokyo"})`, clean `reasoning_content`).
6. **Greedy equivalence:** Bit-identical `head0_sha = c7780a22041f` across `--spec-type none`, baseline (`n=7`), and winner (`n=15 + -bs`).

## Files
- [`THEORY.md`](THEORY.md): measured hardware bandwidth/FLOPS and decode/prefill ceilings.
- [`PLAN.md`](PLAN.md): full 4-lever experiment log with neighbouring controls and rejections.
- [`ledger.jsonl`](ledger.jsonl): machine-readable JSONL records for all 26 runs.
- [`best-config.json`](best-config.json): pinned winning configuration and gate summary.
