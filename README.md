# `axyndra-ttt` — Geometric Test-Time Training & Static Cone-Debiased KV Compression for Local LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Models](https://img.shields.io/badge/Verified-Qwen3%204B%E2%80%9330B--MoE%20%2B%20Qwen4--35B--A3B--FP8-brightgreen)](#headline-results)
[![Website](https://img.shields.io/badge/Axyndra%20Research-axyndra--research.org-6c5ce7)](https://axyndra-research.org/)

> **Making local open-weight LLMs think harder at test time and remember 6× more context on a single consumer GPU — with zero optimizer VRAM overhead and zero runtime SVD.**

Want the plain-English breakdown before diving into code? Read **[EXPLAINER.md](EXPLAINER.md)** — written to be genuinely technical without requiring a PhD to follow.

---

## One Geometric Principle, Two Local-AI Breakthroughs

Inside a Transformer, activations and KV caches do **not** spread evenly across all dimensions. Instead, they collapse into a narrow **anisotropic cone**: a handful of shared directions (`r = 4–16`) explain **`75%–94%`** of input activation energy and **`53%+`** of Attention Key variance.

`axyndra-ttt` exploits that exact geometry in two composable, open-source subsystems:

1. **Track 1 — Geometric LoRA Test-Time Training (`src/ttt_minsr/`):**
   Adapts a model's weights on-the-fly for a hard problem, then resets cleanly with near-zero forgetting:
   - **`Focal-AdaMinSR + Nullspace`** (**ZERO optimizer states** — no Adam `m`/`v` buffers!): Diagonal RMS-whitened dual-space natural gradient (`N×N` exact FP64 Gram solve) + Focal-Polyak weighting ($w_i = \sqrt{\ell_i}$) + exact `4×4` FP64 Nullspace Anchoring ($G_{\text{anchor}} \delta\theta = 0$).
   - **`Nullspace-Cone-MinSR` + Streaming `X-SVD`**: Initializes LoRA's frozen `A` matrix directly onto the task's principal activation cone via streaming CPU FP64 covariance accumulation (with automatic `q/k/v` input deduplication & noise-floor shrinkage), shrinking weight distortion `||ΔW||_F` by **`5×–14×`** and forgetting by **`2.4×–5.6×`**.
   - **`v5b` (`X-SVD` + Exact `4×4` Nullspace-Projected `AdamW`)**: Best overall accuracy on small dense models (`4B`) where 2× optimizer RAM is cheap.
   - **Hybrid Sparse-MoE & Qwen4 Support (`qwen4_adapter.py`)**: Exact-name-matched BF16 LoRA injection strictly on shared `self_attn` + `Gated-DeltaNet` `linear_attn` projections (`~5.65M` params at `r=8`), completely bypassing all 128–256 routed experts (works cleanly through frozen **FP8** and **4-bit NF4** weights!).

2. **Track 2 — Zero-SVD Streaming Static Cone-Debiased KV Cache (`CD-KV`):**
   Calibrates **one tiny static cone basis** $(\mu, U_r)$ offline on 4 text passages (`~0.3–2.3 MB` total for the entire model, **0.00 bits/token basis overhead, zero runtime SVD, 100% streaming $O(r \cdot d)$**). Subtracting the shared cone before `1.58-bit` (ternary) or `2-bit` KIVI quantization cuts KL divergence by **`-33%` to `-56%`** across every tested scale from **4B to Qwen4-35B-A3B-FP8**, rescues **total `1.58-bit KIVI` collapse at 8K context (`0% → 80%`)**, hits **`20/20 (100%)` at `2-bit` up to `32,768` tokens on Qwen4-35B**, and stays **invariant after Test-Time Training with zero recalibration**.

---

## Headline Results

All results below are backed by raw JSON logs in [`results/`](results/) (37 archived experiment runs) and unit tests in [`tests/`](tests/). Every TTT arm is evaluated against matched-compute Frozen baselines on strictly untouched held-out slices or hidden test suites.

### 1. Track 1 — Geometric LoRA Test-Time Training (`4B → 35B Hybrid MoE`)

| Model & Precision | Benchmark (Untouched / Hidden) | Frozen Baseline | Strongest Prior (`AdamW` / Repair) | **Our Method (`axyndra-ttt`)** | Key Efficiency / Safety Win |
|---|---|---:|---:|---:|---|
| **`Qwen3-4B`** (BF16) | Official `ARC-AGI-1` (`N=24`) | `4.17%` Pass@1 (`46.6%` acc) | `AdamW`: `29.17%` (`82.7%` acc) | **`v5b` (`X-SVD`+`Null-AdamW`): `37.50%` Pass@1 (`86.1%` acc)** | **`9×` Frozen**, `+8.33 pp` vs AdamW; causal ablation proves both `X-SVD` & Nullspace additive |
| **`Qwen3-14B` (4-bit NF4, Single RTX 4090)** | Official `ARC-AGI-1` (`N=24`) | `12.50%` BF16 / `16.7%` NF4 | Full **16-bit BF16** `AdamW` (`32 GiB`): `29.2%` (`77.5%` acc) | **`Focal-AdaMinSR + Null` (0 states): `33.33%` Pass@1 / `37.50%` Pass@2 (`81.0%` acc)** | **Beats Full 16-bit BF16 14B** at **`13.38 GiB` VRAM** (`2.4×` less VRAM, `4.84×` less forgetting!) |
| **`Qwen3-30B-A3B`** (128-Expert MoE) | Official `ARC-AGI-1` (`N=12`) | `8.33%` Pass@1 (`20.9%` acc) | `32v AdamW`: `25.00%` (`83.4%` MAJ acc) | **`Cone-MinSR v3`: `33.33%` Pass@1** / **`Focal-AdaMinSR`: `89.5%` MAJ (`91.1%` HYB acc)** | **ZERO optimizer states**; `14.3×` smaller `\|\|ΔW\|\|_F`, `-38%` to `-62%` less forgetting |
| **`Qwen4-35B-A3B-FP8`** (Hybrid DeltaNet + QSA + 256-Expert MoE) | Official `ARC-AGI-1` Pilot (`N=6`) | `33.33%` Pass@1 (`61.8%` acc) | *(Stage 2 `N=12` + `GPQA 198` running!)* | **`Focal-AdaMinSR + Null`: `50.00%` Pass@1 (`88.9%` acc)** / **`Cone-MinSR`: `88.3%` acc (`-42.4%` NLL)** | **`57.96 GiB` peak VRAM** (`+2.8 GiB` over FP8 weights!), `92.4%` cone energy captured |
| **`Qwen3-4B`** (BF16) | Official `MBPP-Sanitized` (`30` hard, hidden tests) | `BoN-16`: `8/30` (`26.7%`) | `Frozen Repair` & `Signed-AdamW`: `10/30` (`33.3%`) | **`Signed-MinSR`: `12/30` (`40.0%`)** | **`+50%` vs BoN-16**, **`+20%` vs AdamW**, `2.9×` smaller `\|\|ΔW\|\|_F` |
| **`Qwen3-4B`** (BF16) | Official `HumanEval` (`35` hard, hidden tests) | `BoN-16`: `20/35` (`57.1%`) | `Signed-AdamW`: `31/35` (`88.6%`) | **`Nullspace-Cone-MinSR`: `31/35` (`88.6%`)** | **`5.84×` smaller `\|\|ΔW\|\|_F`** (`0.054` vs `0.318`), rescued `HumanEval/39` |
| **`Qwen3-4B`** (BF16) | Official `MATH-500` L3–L5 (`30` hard, **Unsupervised**) | `Frozen R2`: `12.50%` | `TTRL-AdamW`: `22.08%` | **`X-SVD TTRL-MinSR`: `24.17%`** (Level 5 `0% → 62.5%`) | **0 gold answers seen**, `2.51×` smaller `\|\|ΔW\|\|_F` |

### 2. Track 2 — Zero-SVD Static Cone-Debiased KV Cache (`CD-KV`)

| Model | BF16 PPL | `1.58b KIVI` KL | **`1.58b CD-KV` KL** | **`1.58b` KL Cut** | Long-Context Multi-Depth NIAH Highlight |
|---|---:|---:|---:|---:|---|
| **`Qwen3-4B`** | `10.58` | `0.354` | **`0.157`** | **`-55.7%`** | **8K NIAH:** `1.58b KIVI` collapses to **`0/5 (0%)`** → **`1.58b CD-KV` rescues `4/5 (80%)`**, matching BF16! |
| **`Qwen3-8B`** | `8.03` | `0.282` | **`0.123`** | **`-56.4%`** | `10/10 (100%)` passkey retrieval (`2b` KL cut `-38.8%`) |
| **`Qwen3-14B`** (BF16) | `6.79` | `0.206` | **`0.090`** | **`-56.2%`** | Rescues `9/10 → 10/10 (100%)` NIAH (`2b` KL cut `-42.3%`) |
| **`Qwen3-14B` (4-bit NF4)** | `8.67` | `0.173` | **`0.089`** | **`-48.2%`** | **8K NIAH (`12.37 GiB` VRAM):** `2b CD-KV` hits **`5/5 (100%)`** at `-33.3%` KL vs `2b KIVI` |
| **`Qwen3-30B-A3B` MoE** | `7.12` | `0.203` | **`0.094`** | **`-53.5%`** | Rescues `8/10 → 10/10 (100%)` NIAH (`2b` KL cut `-51.8%`) |
| **`Qwen4-35B-A3B-FP8`** (Hybrid) | `7.48` | `0.158` | **`0.105`** | **`-33.4%`** | **4K–32K NIAH:** `2b CD-KV` hits **`20/20 (100%)` up to `32,768` tokens** (`PPL 7.55` vs `7.48` BF16); `1.58b CD-KV` hits **`15/15 (100%)` up to `16K`** and cuts post-TTT KL **`-36.05%`** with **zero recalibration!** |

> **Live Qwen4 Stage 2 Update (`v0.2.0` incoming):** Full 198-question `GPQA Diamond`, `ARC-AGI-1 N=12`, `MBPP 30 + HumanEval 35`, and `MATH-500` benchmarks on `Qwen/Qwen4-35B-A3B-FP8` are currently running on local Blackwell GB10 hardware and will be added directly to [`results/`](results/) as they finish.

---

## Quickstart

```bash
git clone https://github.com/Axyndra-Research/axyndra-ttt.git
cd axyndra-ttt
pip install -e .

# Run standalone unit tests (CPU or GPU — zero downloads required!)
python tests/test_q11_minsr_lora.py
python tests/test_q11_lora_v2.py
```

### Minimal Example: Zero-Optimizer-State `Focal-AdaMinSR + Nullspace`

```python
import torch
from src.ttt_minsr.minsr_lora import inject_lora, get_lora_params, apply_flat_delta, reset_all_lora
from src.ttt_minsr.lora_v2 import collect_per_example_trainable_grads, exact_adaminsr_step

# 1. Inject rank-8 LoRA strictly on attention projections (zero Adam m/v state allocated!)
lora_mods = inject_lora(model, target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
params = get_lora_params(lora_mods)

# 2. Collect 4x4 nullspace anchor gradients once on general-knowledge probes
G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)

# 3. Take exact FP64 dual-space Focal-AdaMinSR steps orthogonal to G_anchor
for step in range(8):
    G, losses = collect_per_example_trainable_grads(model, lora_mods, task_examples)
    delta, info = exact_adaminsr_step(
        G,
        losses.clamp_min(0.0).sqrt(),  # Focal-Polyak weighting
        G_anchor=G_anchor,
        anchor_weight=2.0,
        diag_shift=0.015,
        lr=0.65,
        max_step_norm=1.60,
        rms_power=1.0,
    )
    apply_flat_delta(params, delta)

# 4. Reset adapter instantaneously after answering
reset_all_lora(lora_mods)
```

For **`Qwen4-35B-A3B-FP8`** (Hybrid Gated-DeltaNet + QSA + 256 FP8 Experts), use `inject_qwen4_hybrid_lora`, `calibrate_qwen4_static_cone_basis`, and `clone_and_compress_qwen4_cache` from [`src/ttt_minsr/qwen4_adapter.py`](src/ttt_minsr/qwen4_adapter.py).

---

## Honest Boundaries & Negative Results (Preserved!)

We publish our failure modes alongside our wins:
1. **Short-horizon code repair (`4` steps) prefers isotropic `Signed-MinSR` over whitened `Focal-AdaMinSR`:** On `MBPP-Sanitized` (`Q11-E017`), diagonal RMS whitening (`10/30`) trailed isotropic `Signed-MinSR` (`12/30`) because small isotropic steps preserve syntax priors better when the model already writes valid Python.
2. **4-bit weight + 1.58-bit KV noise compounding:** When stacking quantized KV caches onto 4-bit NF4 weights (`Q12-E007`), `2-bit CD-KV` (`5/5 = 100%` at 8K) is the lossless choice over `1.58-bit`.
3. **32K `1.58-bit` boundary on Qwen4:** On `Qwen4-35B-A3B-FP8`, `1.58-bit CD-KV` holds `15/15 (100%)` through `16K` tokens and dips to `3/5 (60%)` at `32K`, whereas `2-bit CD-KV` holds **`20/20 (100%)`** through `32K`.
4. **Full details & all 35 earlier `Q11`/`Q12` runs:** See [`FULL_BENCHMARK_REPORT.md`](FULL_BENCHMARK_REPORT.md).

---

## Citation & Links

- **Website:** [https://axyndra-research.org/](https://axyndra-research.org/)
- **X / Updates:** [@axyndraresearch](https://x.com/axyndraresearch)
- **Author:** Christopher Aleman, Axyndra Research (2026) — MIT License.
