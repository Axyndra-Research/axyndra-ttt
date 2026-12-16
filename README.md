# `axyndra-ttt` (`v0.2.2`) — Geometric Test-Time Training & Static Cone-Debiased KV Compression for Local LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.2.2-blue)](https://github.com/Axyndra-Research/axyndra-ttt/releases/tag/v0.2.2)
[![Models](https://img.shields.io/badge/Verified-Qwen3%204B%E2%80%9330B--MoE%20%2B%20Qwen4--35B--A3B--FP8-brightgreen)](#headline-results)
[![Website](https://img.shields.io/badge/Axyndra%20Research-axyndra--research.org-6c5ce7)](https://axyndra-research.org/q-genesis/local-llm-ttt/)

> **Making local open-weight LLMs adapt selectively with 12.3× less forgetting and decode 2.36× faster at 256K context (4.9× smaller KV cache) on a single workstation GPU — with zero optimizer VRAM overhead, zero runtime SVD, and full 8 GB SHA-256 reset verification.**

Want the plain-English breakdown before diving into code? Read **[EXPLAINER.md](EXPLAINER.md)** — or dive straight into the full **[Qwen4-35B-A3B-FP8 Benchmark Report](QWEN4_35B_MOE_BENCHMARK_REPORT.md)**.

---

## One Geometric Principle, Two Local-AI Breakthroughs

Inside a Transformer, activations and KV caches do **not** spread evenly across all dimensions. Instead, they collapse into a narrow **anisotropic cone**: a handful of shared directions (`r = 4–16`) explain **`75%–94%`** of input activation energy and **`45%–53%+`** of Attention Key variance.

`axyndra-ttt` exploits that exact geometry in two composable, open-source subsystems:

1. **Track 1 — Geometric LoRA Test-Time Training (`src/ttt_minsr/`):**
   Adapts a model's weights on-the-fly for a hard problem, then resets cleanly with near-zero forgetting:
   - **`Focal-AdaMinSR + Nullspace`** (**ZERO optimizer states** — no Adam `m`/`v` buffers!): Diagonal RMS-whitened dual-space natural gradient (`N×N` exact FP64 Gram solve) + Focal-Polyak weighting ($w_i = \sqrt{\ell_i}$) + exact `4×4` FP64 Nullspace Anchoring ($G_{\text{anchor}} \delta\theta = 0$).
   - **`Nullspace-Cone-MinSR` + Streaming `X-SVD`**: Initializes LoRA's frozen `A` matrix directly onto the task's principal activation cone via streaming CPU FP64 covariance accumulation (with automatic `q/k/v` input deduplication & noise-floor shrinkage), shrinking weight distortion `||ΔW||_F` by **`5×–14×`** and forgetting by **`2.4×–5.6×`**.
   - **`v5b` (`X-SVD` + Exact `4×4` Nullspace-Projected `AdamW`)**: Best overall accuracy on small dense models (`4B`) where 2× optimizer RAM is cheap.
   - **Hybrid Sparse-MoE & Qwen4 Support (`qwen4_adapter.py`)**: Exact-name-matched BF16 LoRA injection strictly on shared `self_attn` + `Gated-DeltaNet` `linear_attn` projections (`~5.65M` params at `r=8`), completely bypassing all 128–256 routed experts (includes Blackwell `sm_121` QSA `bmm` patch so 256-expert FP8 autograd runs 18+ continuous hours with 0 CUDA errors!).

2. **Track 2 — Zero-SVD Streaming Static Cone-Debiased KV Cache (`CD-KV` & `CD-KV v3`):**
   Calibrates **one tiny static cone basis** $(\mu, U_r)$ offline on 4 text passages (`~0.47–2.3 MB` total for the entire model, **0.00 bits/token basis overhead, zero runtime SVD, 100% streaming $O(r \cdot d)$**).
   - **New in `v0.2.0` (`CD-KV v3` for Partial-RoPE Hybrid Models like `Qwen4-35B-A3B-FP8`):** Combines 4 strictly additive streaming upgrades — **(1) RoPE-split NoPE `[64:256]` Static `CD-KV`**, **(2) proportional cone rank `r=16` on `head_dim=256`**, **(3) `+0.00`-bit `p99` MSE-optimal ternary clipping**, and **(4) sliding `128`-token BF16 recent window** (`+0.025b` at 64K) — cutting `1.58-bit KIVI` WikiText-2 KL by **`-74.1%`** (`PPL 7.4034` vs `7.3744` BF16), hitting **`25/25 (100.0%)` NIAH from `4K → 64K` (`65,536` tokens)** at `2.86 bits/elem` (`5.59×` compression), and cutting `2-bit` KL by **`-81.4%`** (`PPL 7.3719`, matching BF16!).
   - **Zero-Recalibration TTT Invariance:** After full 40-layer TTT (`||ΔW||_F = 1.171`), the frozen pre-TTT `CD-KV v3` basis cuts post-TTT KL by **`-72.8%`** (`1.58b`) / **`-80.7%`** (`2b`) and preserves `5/5 (100%)` 4K NIAH.
   - **Ready-to-Port TensorFold Bundle (`results/tensorfold_qwen4_cdkv_v3/`):** Includes calibrated `472.3 KiB` `qwen4_35b_cdkv_v3_basis.safetensors`, machine-readable `tensorfold_cdkv_v3_spec.json`, and validated layer-3 `tensorfold_unit_vectors.safetensors`.

---

## Headline Results

All results below are backed by **44 raw JSON logs** in [`results/`](results/) and unit tests in [`tests/`](tests/). Every TTT arm is evaluated against matched-compute Frozen baselines on strictly untouched held-out slices or hidden test suites (**\$0 cloud spend**).

### 1. Track 1 — Geometric LoRA Test-Time Training (`4B → 35B Hybrid MoE`)

| Model & Precision | Benchmark (Untouched / Hidden) | Frozen Baseline | Strongest Prior (`AdamW` / `SC-8` / Repair) | **Our Method (`axyndra-ttt`)** | Key Efficiency / Safety Win |
|---|---|---:|---:|---:|---|
| **`Qwen3-4B`** (BF16) | Official `ARC-AGI-1` (`N=24`) | `4.17%` Pass@1 (`46.6%` acc) | `AdamW`: `29.17%` (`82.7%` acc) | **`v5b` (`X-SVD`+`Null-AdamW`): `37.50%` Pass@1 (`86.1%` acc)** | **`9×` Frozen**, `+8.33 pp` vs AdamW; causal ablation proves both `X-SVD` & Nullspace additive |
| **`Qwen3-14B` (4-bit NF4, Single RTX 4090)** | Official `ARC-AGI-1` (`N=24`) | `12.50%` BF16 / `16.7%` NF4 | Full **16-bit BF16** `AdamW` (`32 GiB`): `29.2%` (`77.5%` acc) | **`Focal-AdaMinSR + Null` (0 states): `33.33%` Pass@1 / `37.50%` Pass@2 (`81.0%` acc)** | **Beats Full 16-bit BF16 14B** at **`13.38 GiB` VRAM** (`2.4×` less VRAM, `4.84×` less forgetting!) |
| **`Qwen3-30B-A3B`** (128-Expert MoE) | Official `ARC-AGI-1` (`N=12`) | `8.33%` Pass@1 (`20.9%` acc) | `32v AdamW`: `25.00%` (`83.4%` MAJ acc) | **`Cone-MinSR v3`: `33.33%` Pass@1** / **`Focal-AdaMinSR`: `89.5%` MAJ (`91.1%` HYB acc)** | **ZERO optimizer states**; `14.3×` smaller `\|\|ΔW\|\|_F`, `-38%` to `-62%` less forgetting |
| **`Qwen4-35B-A3B-FP8`** (256-Expert Hybrid MoE) | Official `ARC-AGI-1` (`N=12`, exact match to 30B slice) | `25.00%` Pass@1 (`55.7%` HYB acc) | `Qwen3-30B-A3B`: `33.33%` P1 / `91.1%` HYB | **`Nullspace-Cone-MinSR` (P0-A `X-SVD`, 0 states): `41.67%` Pass@1 (`91.37%` HYB acc, `-61.7%` NLL)** | **ALL-TIME RECORD:** **`+16.67 pp` P1**, **`+35.69 pp` cell acc**, `5.2×` smaller `\|\|ΔW\|\|_F`, **`58.26 GiB` peak VRAM** |
| **`Qwen4-35B-A3B-FP8`** (256-Expert Hybrid MoE) | Official `GPQA Diamond` (ALL `198/198`, `effort=low`, `2048` tok) | All 198: `60.10%` P1<br>Non-trunc (`121`): `85.95%` | Qwen pub (`unlim`): `86.9%`<br>Matched `SC-8`: `78.28%` (`91.74%` non-trunc) | **Non-trunc (`121`): `92.56%`**<br>**Gated (`c≥2`): `78.79%` (`156/198`)**<br>*(Ungated: `77.78%`, `-0.50 pp`)* | Reproduces Qwen's `86.9%` (`85.95%` non-trunc) & lifts to **`92.56%`** (`0` gold labels, `\|drift\| = 0.105`); honest ungated truncation boundary preserved |
| **`Qwen4-35B-A3B-FP8`** (256-Expert Hybrid MoE) | `MATH-500` Level 5 (`N=30`, **Unsupervised**) | `66.67%` Pass@1 | `SC-4`/`SC-8`: `73.33%` | **`TTRL-MinSR`: `73.33%` (`22/30`)** | `+6.67 pp` vs Pass@1, **0 gold labels**, `\|drift\| = 0.0888` |
| **`Qwen4-35B-A3B-FP8`** (256-Expert Hybrid MoE) | `MBPP` (`30`) & `HumanEval` (`35`) (hidden tests) | `MBPP 86.7%` / `HE 91.4%` | `Frozen Repair`: `90.0%` / `88.6%` | **`Nullspace Signed-MinSR`: `90.0%` / `88.6%`** | Honest near-ceiling boundary (`\|drift\| = 0.125`) when base `Pass@1 > 91%` |
| **`Qwen3-4B`** (BF16) | Official `MBPP` (`30`) & `HumanEval` (`35`) (hidden tests) | `BoN-16`: `26.7%` / `57.1%` | `Signed-AdamW`: `33.3%` / `88.6%` | **`Signed-MinSR`: `40.0%` (`12/30`)** / **`Cone-MinSR`: `88.6%` (`31/35`)** | `+50%` vs BoN-16 on MBPP, `5.84×` smaller `\|\|ΔW\|\|_F` on HumanEval |
| **`Qwen3-4B`** (BF16) | Official `MATH-500` L3–L5 (`30` hard, **Unsupervised**) | `Frozen R2`: `12.50%` | `TTRL-AdamW`: `22.08%` | **`X-SVD TTRL-MinSR`: `24.17%`** (Level 5 `0% → 62.5%`) | **0 gold answers seen**, `2.51×` smaller `\|\|ΔW\|\|_F` |

### 2. Track 2 — Zero-SVD Static Cone-Debiased KV Cache (`CD-KV` & `CD-KV v3`)

| Model | BF16 PPL | `1.58b KIVI` KL | **`1.58b CD-KV` KL** | **`1.58b` KL Cut** | Long-Context Multi-Depth NIAH Highlight |
|---|---:|---:|---:|---:|---|
| **`Qwen3-4B`** | `10.58` | `0.354` | **`0.157`** | **`-55.7%`** | **8K NIAH:** `1.58b KIVI` collapses to **`0/5 (0%)`** → **`1.58b CD-KV` rescues `4/5 (80%)`**, matching BF16! |
| **`Qwen3-8B`** | `8.03` | `0.282` | **`0.123`** | **`-56.4%`** | `10/10 (100%)` passkey retrieval (`2b` KL cut `-38.8%`) |
| **`Qwen3-14B`** (BF16) | `6.79` | `0.206` | **`0.090`** | **`-56.2%`** | Rescues `9/10 → 10/10 (100%)` NIAH (`2b` KL cut `-42.3%`) |
| **`Qwen3-14B` (4-bit NF4)** | `8.67` | `0.173` | **`0.089`** | **`-48.2%`** | **8K NIAH (`12.37 GiB` VRAM):** `2b CD-KV` hits **`5/5 (100%)`** at `-33.3%` KL vs `2b KIVI` |
| **`Qwen3-30B-A3B` MoE** | `7.12` | `0.203` | **`0.094`** | **`-53.5%`** | Rescues `8/10 → 10/10 (100%)` NIAH (`2b` KL cut `-51.8%`) |
| **`Qwen4-35B-A3B-FP8` (`CD-KV v3`)** | `7.374` | `0.1577` | **`0.0409`** (`PPL 7.403`) | **`-74.1%`** (`2b`: **`-81.4%`**) | **`4K–64K` NIAH (`65,536` tok):** **`25/25 (100.0%)`** at `2.86 bits/elem` (`5.59×` compression; `1.58b KIVI` drops to `22/25 = 88%` with `80%` at `4K/32K/64K`). Post-TTT frozen basis cuts KL **`-72.8%`** (`1.58b`) / **`-80.7%`** (`2b`) with **zero recalibration!** |

#### `CD-KV v3` 4-Upgrade Causal Ablation Ladder (`Q13-QWEN4-E006b`, `Qwen4-35B-A3B-FP8`)

| Upgrade Step | WikiText-2 PPL | WikiText-2 KL | KL Cut vs `1.58b KIVI` | `64K` Bits | `4K–64K` NIAH |
|---|---:|---:|---:|---:|---:|
| `1.58b KIVI` (baseline) | `7.8120` | `0.15774` | `0.0%` | `1.773` | `22/25 (88.0%)` |
| `1.58b CD-KV v2 (r=8)` | `7.7069` | `0.10528` | `-33.3%` | `2.039` | `25/25 (100.0%)` |
| `+1. RoPE-Split NoPE [64:256] (r=8)` | `7.7401` | `0.08400` | **`-46.7%`** | `2.336` | `25/25 (100.0%)` |
| `+2. Proportional r=16 (head_dim=256)` | `7.6043` | `0.07580` | **`-51.9%`** | `2.836` | `25/25 (100.0%)` |
| `+3. +0.00b p99 MSE-Optimal Clip` | `7.5575` | `0.05659` | **`-64.1%`** *(beats `2b v2`!)* | `2.836` | `25/25 (100.0%)` |
| **`+4. 1.58b CD-KV v3 Full (p99+w128)`** | **`7.4034`** | **`0.04086`** | **`-74.1%`** | **`2.861`** | **`25/25 (100.0%)`** |
| **`2b CD-KV v3 Full (a085+w128)`** | **`7.3719`** | **`0.02937`** | **`-81.4%`** | **`3.276`** | **`25/25 (100.0%)`** |

#### NEW in `v0.2.2`: Preallocated `C3_ring_recent` + Fused Triton Exact `p99` (`256K = 2.36× BF16`) & Track 2B Selective Adaptation (`N=99` ARC, `12.3×` Drift Cut)

- **Promoted Default `CD-KV v3` Runtime ([`src/ttt_minsr/packed_cdkv_v3.py`](src/ttt_minsr/packed_cdkv_v3.py), `T2B-A08`, `T2B-A09`, `T2B-A10`):**
  - **Fused Triton Exact Top-3/Bottom-3 `p01/p99` Kernel (`group_size=128`):** Quantizes a 128-token flush across all 10 QSA layers in **`3.812 ms`** — **`1.64×` faster than `torch.quantile` (`6.249 ms`) and `7.3%` faster than `amin/amax` `alpha_085` (`4.110 ms`)**, with `1.43e-5` max raw error and `9/9` bit-identical 32-token greedy generations at `64K`.
  - **Exclusively Isolated `Qwen/Qwen4-35B-A3B-FP8` Scaling on Spark GB10:**
    - **`64K B=1` (`T2B-A08`):** **`23.76 tok/s`** (`+36.9%` vs BF16 `17.36`, `+17.0%` vs FP8 `20.31`), flush spike cut **`-41.2%`** (`+4.14 ms` vs `+10.23 ms`), `264.2 MB` KV (`55.90 GiB` peak).
    - **`64K B=2` (`T2B-A02`):** **`43.57 agg tok/s`** (`+67.5%` vs BF16 `26.01`, `+31.9%` vs FP8 `33.03`), completely eliminating `C0`'s `383.17 ms` allocator-reallocation stall (`24.5×` lower jitter).
    - **`128K B=1 (3×)` (`T2B-A10`):** **`22.94 tok/s`** (**`+72.7%` vs BF16 `13.28`**, **`+33.2%` vs FP8 `17.22`**), flush spike **`+2.00 ms`** (`3.95×` smaller than `C0`), **`183×` less decode copying** (`22.0` vs `4,018 MB`), `524.2 MB` KV (`56.17 GiB`).
    - **`256K B=1 (2× + headroom probe)` (`T2B-A10`):** **`21.41 tok/s`** (**`2.36×` BF16 `9.07`**, **`1.64×` FP8 `13.09`**), flush spike **`+1.77 ms`** (`7.3×` smaller than `C0`), **`277×` less copying** (`11.0` vs `3,048 MB`), **`1.02 GB` KV (`4.91×` smaller than `5.00 GB` BF16, saving `3.96 GiB` peak VRAM at `56.66 GiB`)**.
  - **Clean `16K/32K` Quality & Honest Boundaries (`T2B-A09`, 56 prompts):** `31/32` (`97%`) parity with BF16/FP8 on `MK-NIAH`, `Variable Tracking`, sandbox `Code`, and fixed `Multi-Doc QA`; on 24 dense arithmetic ledger-summation (`agg_qa`) prompts, BOTH FP8 (`1/24`) and 2-bit CD-KV (`0/24`) trail BF16 (`5/24`). Cold prefill carries `+13.5%–16.1%` overhead vs BF16 at 64K–256K (pays off for long outputs or prefix reuse).
- **Track 2B Selective Self-Gating & Retention Geometry (`Qwen3-4B`, `T2B-B02`, `B03`, `B06`, `B08`):**
  - **Full 8.04 GB SHA-256 Reset Verification (`T2B-B08`, [`src/ttt_minsr/weight_fingerprint.py`](src/ttt_minsr/weight_fingerprint.py)):** Verified bit-exact base weight invariance across all 398 tensors (`912022cbb3f1bfc9`), `0.00e+00` post-reset logit diff, and `10/10` forward-vs-reversed task-order invariance.
  - **`N=99` Disjoint Fresh ARC-AGI-1 (`T2B-B02`):** Zero-leakage `high_loo_gate` solves **`21/99 (21.21%)` HYB** vs uniform 3-step `15/99 (15.15%)` (**`+6.06 pp [+2.02, +11.11]`**, **`6W/0L/93T`**, `p=0.030` vs 200-seed random) in **`-40.9%` lower total wall-clock** and `1.91×` lower drift (strict OOS frozen threshold on held-out `N=75`: `+8.00 pp [+2.67, +14.67]`, `6W/0L`). *Honest boundary:* unweighted `MAJ` alone is inconclusive (`+1.01 pp [-3.03, +5.05]`), and cross-domain transfer exhibits an Inverted-U learnability window (`B05`/`B05b`).
  - **`Retention-GEP + SVD Anchors` (`T2B-B06`, 8-cell Basis × Anchor Matrix):** Cuts unseen retention NLL drift **`12.3×`** (`0.0141` vs `0.1735` for `X-SVD + No`) and fresh chat KL **`3.0×`** (`0.0112` vs `0.0331`) at `100%` (`6/6`) sandbox coding retention and top-tied `8/24` ARC solves.

#### `v0.2.1`: Hard Long-Context (`16K–64K`, `E007`) & Initial Packed `uint8` 2-Bit Triton Kernel (`E008`, Blackwell GB10)

Evaluated on `Qwen/Qwen4-35B-A3B-FP8` reusing our frozen `472 KiB` `qwen4_35b_cdkv_v3_basis.safetensors` (**zero recalibration**):
- **Hard Long-Context (`16K / 32K / 64K`, [`results/Q13-QWEN4-E007-HARD-LONGCTX-2BIT.json`](results/Q13-QWEN4-E007-HARD-LONGCTX-2BIT.json)):**
  - `MK-NIAH` (`4` needles × `9` prompts = `36` needles): **`100.0%`** across BF16, FP8, `2b KIVI`, and `2b CD-KV v3`.
  - `RULER VT` (5-var multi-hop tracking + 2 distractor chains): **`100.0%`** (`9/9`) across all 5 methods.
  - `AGG-QA` (6 scattered telemetry records: filter + count + sum + argmax): **`2b KIVI` drops to `11.1%` EM (`40.7%` sub-score)**, while **`2b CD-KV v3` holds `33.3%` EM (`55.6%` `a085` / `63.0%` `p99`), matching BF16 & FP8 (`33.3%` EM / `51.9%`)**.
  - `512`-Token Open-Ended Generation Diff (`Code + Reasoning`): `100%` (`3/3`) reasoning answer match; `2b CD-KV v3` stays bit-identical to BF16 **`1.87×` longer than `2b KIVI`** (`0.750` vs `0.668` seq sim; `98.6%` exact token match at `64K` reasoning for `a085` vs `93.2%` FP8 & `1.0%` KIVI), while FP8 (`8.06 bpp`) retains higher mean trajectory match (`0.816`).
- **Real Bit-Packed `uint8` (4 vals/byte) Fused Triton Decode Kernel ([`src/ttt_minsr/packed_cdkv_v3.py`](src/ttt_minsr/packed_cdkv_v3.py), [`results/Q13-QWEN4-E008-PACKED-2BIT-SPEED-VRAM.json`](results/Q13-QWEN4-E008-PACKED-2BIT-SPEED-VRAM.json)):**
  - Algebraic query/value factorization (`q_nope @ U_k` once/step; `(w @ C_v) @ U_v^T` once after Split-K reduction), exact parity on GB10 `sm_121` (`cos = 0.9999995`, `k_mse = 0.123786` vs `0.123785`).
  - **Real packed KV memory:** `204 B/tok/head` asymptotic (**`4.77×–4.91×` smaller than BF16**, **`2.40×–2.48×` smaller than FP8**; `8.34 GB` vs `40.96 GB` BF16 at `B=8, 256K`).
  - **10-Layer QSA Decode Speed on GB10** (vs saturated `243.6 GB/s` BF16 & native `229.8 GB/s` FP8): crosses over at **`B=1, 64K` (`1.82×` BF16, `1.07×` FP8)** and **`B=4, 16K` (`1.68×` BF16, `1.00×` FP8)**, scaling to **`3.58×` BF16 / `1.95×` FP8** (`177.2 GB/s` real DRAM bandwidth; Python eager dispatch floor of `~2.5 ms` makes `B=1, 16K–32K` `0.49×–0.93×` BF16 until C++/CUDA-graph dispatch).

---

## Quickstart

```bash
git clone https://github.com/Axyndra-Research/axyndra-ttt.git
cd axyndra-ttt
pip install -e .

# Run standalone unit tests (CPU or GPU — zero downloads required!)
python tests/test_q11_minsr_lora.py
python tests/test_q11_lora_v2.py
python tests/test_qwen4_cdkv_v3.py
python tests/test_packed_cdkv_v3_kernel.py
```

### TensorFold / Inference Engine Integration (`Qwen4-35B-A3B-FP8`)

Pre-calibrated `CD-KV v3` artifacts ready to load in C++ / CUDA / Python (`safetensors`):
- [`results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors`](results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors) (`472.3 KiB`, 60 tensors across the 10 QSA layers `3,7,...,39`)
- [`results/tensorfold_qwen4_cdkv_v3/tensorfold_cdkv_v3_spec.json`](results/tensorfold_qwen4_cdkv_v3/tensorfold_cdkv_v3_spec.json) (exact kernel specification & spectral audit)
- [`results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors`](results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors) (exact layer-3 reference vectors & MSE checksums)

---

## Honest Boundaries & Negative Results (Preserved!)

We publish our failure modes alongside our wins:
1. **Ungated `TTRL-MinSR` under hard 2048-token truncation (`GPQA Diamond` `E002`):** When a 4-rollout sample has zero consensus (1-of-4 truncation guesses), ungated `TTRL-MinSR` (`77.78%`) trails `Frozen SC-8` (`78.28%`) by `-0.50 pp`. Gating adaptation on `consensus ≥ 2` lifts all-198 to **`78.79%`** (beating `SC-8`), and on non-truncated questions (`121/198`) `TTRL-MinSR` hits **`92.56%`**.
2. **Near-ceiling single-turn code repair (`E004`):** Once a base model already exceeds `~87%–91%` Pass@1 (`Qwen4-35B`: `MBPP 86.7%`, `HumanEval 91.4%`), single-pass repair ties frozen repair (`90.0%` MBPP / `88.6%` HumanEval).
3. **Short-horizon code repair (`4` steps on `Qwen3-4B`):** Isotropic `Signed-MinSR` (`12/30` MBPP) beat whitened `Focal-AdaMinSR` (`10/30`).
4. **4-bit weight + 1.58-bit KV noise compounding:** On 4-bit NF4 `Qwen3-14B` (`Q12-E007`), `2-bit CD-KV` (`5/5 = 100%` at 8K) is the lossless choice over `1.58-bit`.
5. **Full reports:** See [`QWEN4_35B_MOE_BENCHMARK_REPORT.md`](QWEN4_35B_MOE_BENCHMARK_REPORT.md) (all 7 Qwen4 runs) and [`FULL_BENCHMARK_REPORT.md`](FULL_BENCHMARK_REPORT.md) (all 35 earlier `Q11`/`Q12` runs).

---

## Citation & Links

- **Website:** [https://axyndra-research.org/q-genesis/local-llm-ttt/](https://axyndra-research.org/q-genesis/local-llm-ttt/)
- **X / Updates:** [@axyndraresearch](https://x.com/axyndraresearch)
- **Author:** Christopher Aleman, Axyndra Research (2026) — MIT License.
