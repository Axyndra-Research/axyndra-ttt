# Qwen3 experiments in test-time training and KV-cache compression

**Q11 and Q12 · December 9–10, 2026 · [Raw results](results/) · [Method overview](EXPLAINER.md) · [Qwen4 follow-up](QWEN4_35B_MOE_BENCHMARK_REPORT.md)**

On a 24-puzzle subset of ARC-AGI-1, a Qwen3-4B adapter initialized from task activations and trained with projected AdamW solved nine puzzles on its first ranked candidate. Ordinary AdamW solved seven. In a separate cache study, preserving a few high-precision coefficients reduced divergence from a BF16 reference across four model sizes, at a higher storage cost than the corresponding low-bit baseline.

These are local exploratory comparisons. Several experiments reuse tasks. Small changes in the number of correct answers can move percentages substantially. The results leave open whether the same methods improve performance on new problems at equal compute or equal cache memory.

## How to read the results

- **MAJ and HYB** denote majority voting and hybrid ranking. On ARC, Pass@1 and Pass@2 score entire grids among the first one or two ranked candidates. Cell accuracy gives partial credit.
- **Moments** counts persistent Adam-style arrays for trainable parameters. A zero still allows memory for gradients, activations, adapters and temporary solves.
- **Update norm** is the Frobenius norm of the weight change. **Drift** measures changes on retention probes. Neither directly measures how many previously solved tasks the model can still solve.
- **NLL, PPL and KL** are negative log-likelihood, perplexity and divergence from reference predictions. Lower values are preferable for each within a matched comparison.

The Q11 study compared task-based initialization (X-SVD), projection against four anchor gradients, diagonal RMS scaling and focal weights $w_i = \sqrt{\ell_i}$. In the recorded activation measurements, 8–16 principal directions captured 74.6–82.1% of energy, about 240 times the random initialization reference in the reported comparison. This motivated the initialization experiment.

## Q11 · Test-time training

### Qwen3-4B on 24 puzzles

The slice `compact[44:68]` was separate from the initial Dev8 selection tasks `compact[0:8]`. The following experiments reused the same 24 problems. Adapted methods used an eight-step budget and shared-attention LoRA on the query, key, value and output projections. The frozen reference took no training steps.

| Exp ID | Method | Moments | MAJ Pass@1 | **HYB Pass@1** | **HYB Pass@2** | MAJ Cell Acc | **HYB Cell Acc** | Mean NLL | Update norm | Abs. drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q11-E009` | `Frozen TTA-8` | `0` | `4.17%` | `4.17%` (`1/24`) | `4.17%` | `46.60%` | `46.60%` | `0.506` | `0.00` | `0.000` |
| `Q11-E009` | `MinSR v1` (Iter 0) | `0` | `8.33%` | `8.33%` (`2/24`) | `16.67%` (`4/24`) | `69.16%` | `69.16%` | `0.266` | `0.41` | `0.064` |
| `Q11-E009` | `Nullspace-Cone-MinSR v3g` (Iter 2) | `0` | `8.33%` | `8.33%` (`2/24`) | `16.67%` (`4/24`) | `74.76%` | `72.42%` | `0.241` | **`0.09`** | **`0.0199`** |
| `Q11-E011b` | `AdaMinSR + X-SVD v4b` (Iter 4) | `0` | `8.33%` | `12.50%` (`3/24`) | `20.83%` (`5/24`) | `73.12%` | `75.45%` | `0.291` | `0.13` | `0.136` |
| `Q11-E013b` | **`Focal-AdaMinSR + Nullspace v5a` (Iter 5, no moments)** | **`0`** | `12.50%` | **`20.83%` (`5/24`)** | **`25.00%` (`6/24`)** | `68.20%` | **`76.87%`** | `0.433` | `1.40` | `0.074` |
| `Q11-E009` | `32-View AdamW + HYB` (Baseline) | `2×` | `25.00%` | `29.17%` (`7/24`) | `29.17%` (`7/24`) | `79.67%` | `82.67%` | `0.207` | `1.60` | `0.061` |
| `Q11-E013d` | `X-SVD + AdamW` (no projection) | `2×` | `25.00%` | `33.33%` (`8/24`) | **`41.67%` (`10/24`)** | `78.96%` | `84.51%` | `0.200` | `1.20` | `0.203` |
| `Q11-E013c` | **`v5b · X-SVD + Exact 4×4 Nullspace-AdamW`** | `2×` | **`33.33%`** | **`37.50%` (`9/24`)** | `37.50%` (`9/24`) | **`80.35%`** | **`86.10%`** | **`0.184`** | **`1.20`** | `0.124` |

**The ranking depends on the metric.** X-SVD with AdamW solved eight puzzles on the first candidate and ten within two candidates. Adding nullspace projection solved nine on either metric. Mean absolute drift dropped from 0.203 to 0.124, still above ordinary AdamW at 0.061. The reported projection overhead was below 0.05 ms per step. With a one-task difference in each direction, this comparison does not establish an additive gain from the two changes.

### Qwen3-14B on quantized and BF16 weights

**Slice A · 12 tasks on an RTX 4090 with 24 GiB.** All rows use 4-bit NF4 weights on `compact[20:32]`.

| Exp ID | Method (4-Bit NF4 `Qwen3-14B`) | Moments | HYB Pass@1 | **HYB Pass@2** | **HYB Cell Acc** | Train Time | Update norm | **Abs. drift** | **Peak VRAM** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q11-E008` | `Frozen NF4` | `0` | `16.67%` | `16.67%` | `43.57%` | `0.0s` | `0.00` | `0.000` | `9.29 GiB` |
| `Q11-E008` | `4-Bit QLoRA-AdamW + 32v + HYB` | `2×` | `41.67%` | `41.67%` | `68.76%` | `89.8s` | `2.16` | `0.0301` | `11.50 GiB` |
| `Q11-E008` | `Q-Cone-MinSR` (Isotropic) | `0` | `16.67%` | `25.00%` | `63.27%` | `112.0s` | `0.14` | `0.0188` | `19.86 GiB` |
| `Q11-E012` | `Q-AdaMinSR + Nullspace` (Polyak) | `0` | `25.00%` | `33.33%` | `70.54%` | `84.7s` | `1.12` | **`0.0112`** | `13.38 GiB` |
| `Q11-E016` | `4-Bit v5b (X-SVD + Null-AdamW)` | `2×` | `33.33%` | `41.67%` | `74.42%` | `115.4s` | `1.55` | `0.0859` | `19.34 GiB` |
| `Q11-E014` | **`4-Bit Focal-AdaMinSR + Nullspace`** | **`0`** | **`41.67%`** | **`50.00%` (`6/12`)** | **`75.15%`** | **`80.8s`** | `1.59` | **`0.0172`** | **`13.38 GiB`** |

**Slice B · 24 tasks on two devices.** The larger slice `compact[20:44]` includes all 12 tasks from slice A. The NF4 run used the RTX 4090 and BF16 runs used a GB10.

| Exp ID | Precision & Hardware | Method | Moments | Pass@1 (HYB) | **Pass@2 (HYB)** | **HYB Cell Acc** | **Abs. drift** | VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Q11-E002-14B` | BF16 (`GB10`) | `Frozen TTA-8` | `0` | `12.50%` | `12.50%` | `54.64%` | `0.000` | `~29 GiB` |
| `Q11-E002-14B` | BF16 (`GB10`) | `AdamW` | `2×` | `29.17%` | `29.17%` | `77.51%` | `0.0791` | `~32 GiB` |
| `Q11-E002-14B` | BF16 (`GB10`) | `Polyak-MinSR` | `0` | `33.33%` | `33.33%` | `80.51%` | `0.0284` | `~31 GiB` |
| `Q11-E014` | **4-Bit NF4 (`RTX 4090`)** | **`Focal-AdaMinSR + Nullspace`** | **`0`** | **`33.33%` (`8/24`)** | **`37.50%` (`9/24`)** | **`81.01%`** | **`0.0163`** | **`13.38 GiB`** |

NF4 with Focal-AdaMinSR and BF16 with Polyak-MinSR each solved eight puzzles on the first candidate. NF4 solved one more within two candidates. The NF4 run used about 42% of the peak memory of BF16 AdamW and had 0.0163 absolute drift versus 0.0791. These comparisons change optimizer, precision and hardware together.

### Qwen3-30B-A3B on 12 puzzles

This 30.5B-parameter mixture-of-experts model ran on Blackwell GB10. We trained 6.68–8.36 million parameters on shared attention projections and kept all 128 routed experts frozen. The slice `compact[44:56]` overlaps the 4B study.

| Exp ID | Method (`Qwen/Qwen3-30B-A3B`, 128-Expert Sparse MoE) | Moments | **HYB Pass@1** | **MAJ Pass@2** | **MAJ Cell Acc** | **HYB Cell Acc** | Update norm | **Abs. drift** | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q11-E009-30B` | `Frozen TTA-8` | `0` | `8.33%` (`1/12`) | `8.33%` | `20.94%` | `20.94%` | `0.00` | `0.000` | `0.0s` |
| `Q11-E009-30B` | `32-View AdamW + HYB` | `2×` | `25.00%` (`3/12`) | `25.00%` | `83.39%` | **`91.34%`** | `1.722` | `0.1859` | `355.3s` |
| `Q11-E009-30B` | **`MinSR v1` (Zero-State)** | **`0`** | **`33.33%` (`4/12`)** | **`33.33%`** | `85.25%` | `86.39%` | `0.520` | `0.0957` | `359.9s` |
| `Q11-E009-30B` | **`Nullspace-Cone-MinSR v3` (Zero-State)** | **`0`** | **`33.33%` (`4/12`)** | **`33.33%`** | `76.68%` | `78.06%` | **`0.1208`** | **`0.0711`** | `420.5s` |
| `Q11-E015` | **`Focal-AdaMinSR + Nullspace v5a` (Zero-State)** | **`0`** | `25.00%` (`3/12`) | **`33.33%`** | **`89.53%`** | `91.09%` | `1.505` | `0.1145` | `369.1s` |

Two MinSR variants solved four puzzles versus three for AdamW. Cone-MinSR had a 14.3× smaller update norm and lower drift than AdamW, but took longer and had lower hybrid cell accuracy. Focal-AdaMinSR had the highest majority-vote cell accuracy (89.53%). AdamW had the highest hybrid cell accuracy (91.34%).

### Qwen3-8B on an incomplete run

Q11-E010 completed 12 of 24 tasks on the RTX 3090 before a 12×12 grid exceeded the 23.56 GiB memory limit by 24 MiB. On the completed subset, frozen accuracy was 8.3% and AdamW, MinSR v1 and Cone-MinSR v3g each solved 25%. Hybrid cell accuracies were 64.6%, 73.18% and 69.07% for those three adapted methods. The update norm was 1.86 for AdamW and 0.142 for Cone-MinSR. The incomplete subset may differ systematically from the remaining tasks.

### Code and math on Qwen3-4B

| Benchmark & Exp ID | Evaluation Protocol | Frozen Baseline | Strongest Control | **Adapted** | Distortion & Drift |
|---|---|---|---|---|---|
| **`MBPP-Sanitized`** (`Q11-E003b`, `30` hard tasks) | Hidden test suites | `BoN-16`: `8/30 (26.7%)` | `Frozen Repair`: `10/30`<br>`Signed-AdamW`: `10/30` | **`Signed-MinSR`: `12/30 (40.0%, +50% vs BoN-16, +20% vs AdamW)`** (`Q11-E017` `Focal-AdaMinSR`: `10/30`, `0.021` drift) | `2.9×` smaller `dW` (`0.157` vs `0.453`) |
| **OpenAI `HumanEval`** (`Q11-E004` / `Q11-E004b`, `35` hard tasks) | Hidden test suites | `BoN-16`: `20/35 (57.1%)` | `Frozen Repair`: `30/35`<br>`Signed-AdamW`: `31/35 (88.6%)` | **`Nullspace-Cone-MinSR`: `31/35 (88.6%)`** (solved `HumanEval/39` where both AdamW & MinSR-v1 failed) | **`5.84×` smaller `dW`** (`0.0544` vs `0.3175`) |
| **`MATH-500` Levels 3–5** (`Q11-E006`, `30` hard tasks) | **Unsupervised TTRL** (0 gold answers seen) | `Frozen R2 exact`: `12.50%` | `TTRL-AdamW R2 exact`: `22.08%` | **`X-SVD TTRL-MinSR R2 exact`: `24.17%`** (Level-5 problems `0% → 62.5%`) | `2.51×` smaller `dW` (`0.134` vs `0.337`) |

The coding tasks use selected subsets with hidden tests. BoN denotes best-of-N generation. MATH-500 percentages describe the experiment's second-round solution rate, a different measure from whole-task Pass@1. Reference answers were excluded from adaptation.

## Q12 · Static cone-debiased cache compression

The initial analysis found stronger concentration in attention keys than values. In the reported 128-dimensional example, keys had mean cosine 0.519, rank-one energy 53.3% and effective rank 15.1. The effective rank of values was 60.7.

We calibrated a separate basis for each model on four WikiText-2 training passages and evaluated on WikiText-2 test passages and needle-in-a-haystack (NIAH) passkey retrieval. The saved table occupied about 0.3–2.3 MB. Projection reuses the table at inference with $O(rd)$ work per vector and no runtime singular value decomposition.

### Cache quality across four model sizes

The `1.58b` label describes three quantization levels, using the idealized cost log₂(3). The `2b` label describes four levels. Both refer to codes alone. CD-KV also retains projection coefficients. Compare full storage, including metadata and protected tokens, before treating a quality advantage as better compression at equal cost. The KIVI-style comparison uses this project's variants of the [asymmetric quantization method](https://arxiv.org/abs/2402.02750).

| Model (`Exp ID`) | BF16 PPL | `1.58b KIVI` PPL / KL / NIAH | **`1.58b CD-KV8-KIVI` PPL / KL / NIAH** | **`1.58b` KL Cut** | `2b KIVI` KL | **`2b CD-KV8-KIVI` KL** | **`2b` KL Cut** |
|---|---:|---|---|---:|---:|---:|---:|
| **`Qwen3-4B`** (`Q12-E002`) | `10.58` | `13.61` / `0.354` / `10/10` | **`11.71` / `0.157` / `10/10`** | **`-55.7%`** | `0.1065` | **`0.0615`** | **`-42.3%`** |
| **`Qwen3-8B`** (`Q12-E005`) | `8.03` | `9.65` / `0.282` / `10/10` | **`8.61` / `0.123` / `10/10`** | **`-56.4%`** | `0.0764` | **`0.0468`** | **`-38.8%`** |
| **`Qwen3-14B`** (`Q12-E003`) | `6.79` | `7.93` / `0.206` / `9/10` | **`7.27` / `0.090` / `10/10`** | **`-56.2%`** | `0.0563` | **`0.0325`** | **`-42.3%`** |
| **`Qwen3-30B-A3B` MoE** (`Q12-E004`) | `7.12` | `8.67` / `0.203` / `8/10` | **`7.56` / `0.094` / `10/10`** | **`-53.5%`** | `0.0743` | **`0.0359`** | **`-51.8%`** |
| **`4-Bit NF4 Qwen3-14B`** (`Q12-E007`) | `8.67` | `9.91` / `0.173` | **`9.44` / `0.089`** (`CD-K4`: `9.32` / `0.099`) | **`-48.2%`** | `0.0548` | **`0.0366`** | **`-33.3%`** |

Across the four standard-weight runs, the reported ternary KL reductions ranged from 53.5% to 56.4%. The NF4 run showed a smaller 48.2% reduction. The short passkey panels leave little room to distinguish methods when both score 10/10.

### Passkey retrieval at 8,192 tokens

| Model | Experiment | Outcome |
| --- | --- | --- |
| Qwen3-4B | Q12-E006 | Ternary RTN and KIVI each retrieved 0/5. Key-only CD-K4 at 2.03 effective bits retrieved 3/5. CD-KV8 at 2.37 bits and BF16 each retrieved 4/5. At two-bit code precision, KIVI retrieved 3/5 versus 4/5 for CD-KV8. |
| Qwen3-14B NF4 | Q12-E007 | Ternary KIVI retrieved 1/5 versus 2/5 for key-only CD-K4. Two-bit CD-KV8 and BF16 each retrieved 5/5. Peak memory reached 12.37 GiB. |

At 2.37 and 2.79 effective bits, the two example CD-KV8 storage estimates imply roughly 6.75× and 5.7× smaller caches than BF16. These estimates apply to the cache only. A match on five retrieval examples cannot establish lossless behavior.

### Does a fixed basis still work after adaptation?

In Q12-E006 part B, we reused the original WikiText basis after ARC adaptation. The initial key energy statistic was 0.3693.

| Adaptation | Key energy afterward | ARC test NLL, ternary KIVI | ARC test NLL, ternary CD-KV |
| --- | ---: | ---: | ---: |
| Nullspace-Cone-MinSR | 0.3690 | 0.421 | 0.354 |
| Focal-AdaMinSR | 0.3688 | 0.785 | 0.583 |
| AdamW | 0.3685 | 0.354 | 0.304 |

These energy measurements changed little. Equal energy can occur in different directions, so the table cannot establish that the subspace itself stayed fixed. Compare against recalibration and a matched random basis to test that hypothesis.

## Additional limits and follow-up

- **Q11-E009 to E013.** Isotropic MinSR produced a median NLL near 0.20 versus 0.085 for AdamW in the 32-view diagnostic. Focal weighting and RMS scaling improved first-choice accuracy in the 4B comparison. AdamW with projection still solved more tasks.
- **Q11-E017.** Four-step Focal-AdaMinSR solved 10/30 MBPP tasks (update norm 0.255) versus 12/30 for isotropic Signed-MinSR (0.157). The results leave the mechanism unresolved.
- **Q11-E012 and E016.** Activation collection for X-SVD coincided with peak memory of 19.3–19.9 GiB in some NF4 configurations, versus 13.38 GiB for Focal-AdaMinSR.
- **Q11-E013.** A hybrid of two Focal-AdaMinSR steps and six AdamW steps scored 70.37% on Dev8 versus 82.84% and 81.61% for the individual variants. Cold Adam moments are one possible explanation.

The campaign proposed testing shared-attention LoRA below 10 million trainable parameters on quantized Qwen4 and Qwen 3.8 Flash variants. Candidate v5a settings included rank 8, learning rate 0.65, diagonal shift 0.015, cap 1.60 and four FP64 anchors. The [Qwen4 follow-up](QWEN4_35B_MOE_BENCHMARK_REPORT.md) tested a specific FP8 model. Treat any NF4 or FP4 port as a separate experiment.

## Campaign record

The December 9–10 campaign recorded about ten hours across a local RTX 4090, RTX 3090 and DGX Spark GB10, with an earlier Colab A100-80GB pilot. The archive reported no additional cloud spend, 35 JSON artifacts across Q11-E001–E017 and Q12-E001–E007, and 14 passing unit tests in [the MinSR tests](tests/test_q11_minsr_lora.py) and [the LoRA v2 tests](tests/test_q11_lora_v2.py). These are historical counts.
