# Qwen4-35B-A3B-FP8 benchmark report

**Q13 · E001–E006b · December 2026 · [v0.2.0 experiments](https://github.com/Axyndra-Research/axyndra-ttt)**

These seven runs tested two questions on a single DGX Spark. Does adapting shared attention improve task performance? How closely can compressed attention caches follow a BF16 reference? See the [project guide](README.md) for subsequent packed-kernel and full-model runtime tests.

| Experiment | Result | Limit |
| --- | --- | --- |
| E001 · Pilot | Focal-AdaMinSR solved 3/6 ARC puzzles versus 2/6 frozen. Hybrid cell accuracy rose from 61.8% to 88.9%. On WikiText, ternary CD-KV reduced KL from 0.15801 to 0.10517 (33.4%). | The six puzzles recur in E003. Peak memory reached 57.96 GiB, 2.78 GiB above the base. |
| E002 · GPQA Diamond | Frozen eight-sample voting solved 155/198. Combined adaptation solved 154. A retrospective agreement gate solved 156. | The often-quoted 92.56% applies to a 121-question subset. |
| E003 · ARC-AGI-1 | Both adapted methods solved 5/12 on the first ranked candidate versus 3/12 frozen. | All three solved 5/12 when allowed two candidates. |
| E004 · Code | Adaptation and frozen repair both solved 27/30 MBPP and 31/35 HumanEval tasks. | Selected hard subsets. |
| E005 · MATH-500 | Adaptation and frozen voting each solved 22/30 selected level-5 problems. | Single frozen answers solved 20/30. |
| E006 · Cache v2 | At 32K, ternary v2 retrieved 3/5 passkeys. Two-bit v2 retrieved 5/5. | Results vary between runs. |
| E006b · Cache v3 | Full ternary v3 retrieved 25/25 passkeys across five lengths. The ternary baseline retrieved 22/25. | v2 also retrieved 25/25 in this run. Storage differed across methods. |

The model has 35B total and 3B active parameters, 256 routed FP8 experts, 30 Gated-DeltaNet layers and 10 sparse-attention layers. The local system used a Blackwell GB10 with 121.7 GiB unified memory, CUDA 13.0, PyTorch 2.13.0a0 and Transformers 5.28. The campaign recorded about 18.3 hours of execution, no CUDA errors after the workarounds below and no cloud spend.

## Cache quality and storage

E006b changes the key/value (KV) cache for sparse-attention layers 3, 7, 11, 15, 19, 23, 27, 31, 35 and 39. Each layer has two KV heads of width 256. The method leaves recurrent state unchanged.

- **Rotary key channels [0, 64).** Position encoding rotates these channels. Their mean cosine statistic was 0.2731. The split variant quantizes them directly.
- **Other key channels [64, 256).** These channels receive no rotary transform. Their measured effective rank was 95.0. Sixteen principal directions captured 45.49% of the centered variance. The split variant stores their coefficients and quantizes the residual.

### E006b before adaptation

**Read the two budgets separately.** WikiText-2 test perplexity (PPL) and KL divergence use the storage estimate in the WikiText column. Lower is better for both. The retrieval test placed passkeys at 10%, 30%, 50%, 70% and 90% of 4K, 8K, 16K, 32K and 64K contexts. The final storage column shows only the two longest retrieval contexts.

All storage figures are modeled bits per element for the full-attention cache. For ternary codes, `1.58b` denotes the ideal code length of log₂(3). Effective estimates include coefficient, metadata and protected-token costs. Physical allocation, whole-model memory and performance of later packed implementations require separate measurements.

| Variant | PPL (Δ vs BF16) | KL vs BF16 | KL change vs ternary KIVI | WikiText bits | 32K / 64K bits | Passkeys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 reference | 7.3744 (+0.0000) | 0.00000 | — | 16.000 | 16.000 / 16.000 | 25/25 |
| KIVI-style ternary | 7.8120 (+0.4376) | 0.15774 | 0.0% | 1.810 | 1.774 / 1.773 | 22/25 |
| CD-KV v2, rank 8 | 7.7069 (+0.3325) | 0.10528 | -33.3% | 2.075 | 2.040 / 2.039 | 25/25 |
| v3 split, rank 8 | 7.7401 (+0.3657) | 0.08400 | -46.7% | 2.371 | 2.337 / 2.336 | 25/25 |
| v3 split, rank 16 | 7.6043 (+0.2299) | 0.07580 | -51.9% | 2.869 | 2.837 / 2.836 | 25/25 |
| Rank 16 + α = 0.85 | 7.7449 (+0.3705) | 0.05649 | -64.2% | 2.869 | 2.837 / 2.836 | 25/25 |
| Rank 16 + p99 | 7.5575 (+0.1831) | 0.05659 | -64.1% | 2.869 | 2.837 / 2.836 | 25/25 |
| α = 0.85 + window | 7.4856 (+0.1112) | 0.04245 | -73.1% | 3.966 | 2.888 / 2.861 | 25/25 |
| p99 + window | 7.4034 (+0.0290) | 0.04086 | -74.1% | 3.966 | 2.888 / 2.861 | 25/25 |
| 2-bit v2, rank 8 | 7.5125 (+0.1381) | 0.06087 | -61.4% | 2.489 | 2.455 / 2.454 | 25/25 |
| 2-bit v3, α = 0.85 + window | 7.3719 (-0.0025) | 0.02937 | -81.4% | 4.346 | 3.301 / 3.276 | 25/25 |

The first nine rows use BF16 or ternary codes. The two clipping options are alternatives. The window retains the latest 128 tokens at BF16 precision. The p99 and α = 0.85 window variants use the same estimated storage, so the KL difference between those two is informative about clipping in this run.

Full ternary v3 with p99 lowered WikiText KL by 74.1% versus the ternary KIVI-style baseline while using **3.966 versus 1.810** modeled bits on that test. At 64K the corresponding retrieval costs were **2.861 versus 1.773** bits. The full two-bit v3 row used α = 0.85 and improved KL by 51.7% relative to two-bit v2. Comparing these configurations cannot isolate the effect of geometry at equal memory.

At 64K, the full ternary and two-bit estimates correspond to 5.59× and 4.88× smaller full-attention caches than BF16. The ternary baseline missed one passkey each at 4K, 32K and 64K. The retrieval ceiling for most variants makes this panel a weak discriminator between them.

### E006 and E006b under adaptation

In E006, two-bit v2 retrieved 20/20 passkeys across 4K–32K. Ternary v2 retrieved 15/15 through 16K and 3/5 at 32K. The [E006 log](results/Q13-QWEN4-E006-LONGCTX-JOINT-CDKV.json) records pre-adaptation PPL of 7.4033 for BF16 and 7.5657 for two-bit v2. KL was 0.06000 versus 0.07819 for two-bit KIVI. After adaptation, the fixed ternary v2 basis yielded KL of 0.12514 versus 0.19569 for the ternary baseline, a 36.1% reduction.

In E006b, we applied Focal-AdaMinSR with nullspace projection to shared attention projections across 40 layers on one ARC task, `62b74c02`. The update norm was 1.1714. We kept the original basis fixed and measured KL relative to the adapted BF16 model.

| Fixed basis after adaptation | PPL | KL | Change in KL from before adaptation | 4K passkeys |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 7.7606 | 0.00000 | 0 | 5/5 |
| Ternary KIVI-style | 8.0991 | 0.19436 | +0.03662 | 5/5 |
| Ternary v3, p99 + window | 7.7255 | 0.05295 | +0.01209 | 5/5 |
| Two-bit v3, α = 0.85 + window | 7.8379 | 0.03745 | +0.00808 | 5/5 |

The two v3 rows reduced post-adaptation KL by 72.76% and 80.73% relative to the ternary baseline. Both divergences rose after adaptation. The single task and five retrieval probes leave open whether recalibration would help.

## Task adaptation

### E003 · ARC-AGI-1

The `compact[44:56]` slice covers the same 12 tasks as the Qwen3-30B comparison and includes all six E001 pilot tasks. MAJ denotes voting by frequency and HYB denotes hybrid ranking. Pass@1 and Pass@2 count complete grids. Cell accuracy allows partial credit.

| Method | HYB Pass@1 | HYB Pass@2 | MAJ cells | HYB cells | Mean test NLL | Mean train time | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen TTA-8 | 3/12 | 5/12 | 62.06% | 55.68% | 0.42865 | — | — |
| Focal-AdaMinSR + nullspace | 5/12 | 5/12 | 74.60% | 90.01% | 0.37044 | 299.4 s | 58.18 GiB |
| Nullspace-Cone-MinSR with X-SVD | 5/12 | 5/12 | 81.92% | 91.37% | 0.16412 | 333.9 s | 58.26 GiB |

For Cone-MinSR, the first-choice difference was 16.67 percentage points, or two tasks. Hybrid cell accuracy rose 35.69 points and mean negative log-likelihood fell 61.7% versus frozen. Compared with Focal-AdaMinSR, its mean weight-update norm was 0.2977 versus 1.5456 and its mean absolute drift was 0.17091 versus 0.24626. The [Qwen3 comparison](FULL_BENCHMARK_REPORT.md) includes a 4/12 result on these tasks under a different architecture.

### E002 · GPQA Diamond

We used low reasoning effort and a 2,048-token limit per generation. SC-4 and SC-8 denote frozen self-consistency controls. The adapted result combines first- and second-round samples. For the 91 questions marked uncertain, the run logged mean absolute drift of 0.10493.

| Domain | Questions | Frozen first answer | SC-4 | SC-8 | Combined TTRL-MinSR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Physics | 86 | 79.07% | 87.21% | 90.70% | 89.53% |
| Biology | 19 | 47.37% | 73.68% | 73.68% | 73.68% |
| Chemistry | 93 | 45.16% | 65.59% | 67.74% | 67.74% |
| **All** | **198** | **60.10%** | **75.76%** | **78.28%** | **77.78%** |

Using the [per-question records](results/Q13-QWEN4-E002-GPQA-DIAMOND.json), we can reconstruct two diagnostics.

- **Agreement gate.** Select the combined prediction when at least two first-round answers agree on a letter. Otherwise use SC-8. This retrospective rule scored 156/198 (78.79%), one above SC-8. A fresh test would be needed to evaluate that rule prospectively.
- **Four usable first-round answers.** Restricting to rows with no missing first-round letters leaves 121/198 questions. First answers scored 104/121 (85.95%), SC-8 scored 111/121 (91.74%) and combined TTRL scored 112/121 (92.56%). This selection changes the denominator and cannot reproduce a published full-suite score such as 86.9%.

### E004 and E005 · Code repair and mathematics

| Selected tasks | Initial frozen | Frozen comparison | Adapted | Mean absolute drift |
| --- | ---: | --- | --- | ---: |
| MBPP-Sanitized, hidden tests | 26/30 | Repair 27/30 | Signed-MinSR with nullspace 27/30 | 0.127 |
| HumanEval, hidden tests | 32/35 | Repair 31/35 | Signed-MinSR with nullspace 31/35 | 0.124 |
| MATH-500, level 5 | 20/30 | SC-4 and SC-8 both 22/30 | TTRL-MinSR 22/30 | 0.0888 |

Both code subsets produced ties with frozen repair. For math, the log flags 14 uncertain tasks and records a nonzero update on 12. Those 12 updates had a mean norm of 0.660. Reference answers were used for scoring and excluded from adaptation.

## Implementation artifacts for TensorFold

The export provides inputs for porting and testing. The later [packed implementation](src/ttt_minsr/packed_cdkv_v3.py) credits Ash Hart of TensorFold for the algebraic query and value factorization. A local export check does not establish upstream integration.

- **Static Basis (`472.31 KiB` total, 60 tensors across the 10 full-attention layers `3,7,...,39`)** [`results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors`](results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors)
  - Each layer has two KV heads with `k_nope_mu [2, 1, 192]`, `k_nope_U [2, 192, 16]`, `v_mu [2, 1, 256]`, `v_U [2, 256, 16]` (plus full-dim `k_mu`/`k_U` for v2 compatibility).
- **Kernel specification** [`results/tensorfold_qwen4_cdkv_v3/tensorfold_cdkv_v3_spec.json`](results/tensorfold_qwen4_cdkv_v3/tensorfold_cdkv_v3_spec.json) (`format_version: "cdkv-v3-tensorfold-1.0"`, `rope_split=true`, `rank_k_nope=16`, `rank_v=16`, `clip_mode="p99"`, `sink_tokens=4`, `recent_window=128`, `group_size=128`, `linear_attn_layers_policy="preserve_bit_exact"`).
- **Reference Unit Test Vectors (`3.0 MiB`, `T=512` layer-3 `[1, 2, 512, 256]` inputs + exact `1.58b` & `2b` quantized/dequantized outputs)** [`results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors`](results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors) (`k_158b_mse = 0.269025`, `v_158b_mse = 0.270696`, `k_2b_mse = 0.123785`, `v_2b_mse = 0.124052`).

## GB10 implementation notes

The team used three workarounds in this environment. Test applicability against the installed versions before changing another system. See the [Qwen4 adapter](src/ttt_minsr/qwen4_adapter.py).

1. **QSA indexer.** A zero-stride `torch.matmul(q.float(), k.transpose(-1,-2).float().unsqueeze(1))` triggered `CUBLAS_STATUS_INTERNAL_ERROR` during gradient-checkpoint recomputation. The workaround used contiguous 3D `torch.bmm` inside `torch.no_grad()`.
2. **Backward pass.** Setting `use_kernels=False` avoided an inference-mode backward fault. Gated-DeltaNet used `fla-core 0.6.1` and cuDNN `F.conv1d` with FP8 expert weights.
3. **Unified memory.** The runs omitted `expandable_segments:True` from `PYTORCH_CUDA_ALLOC_CONF` after observing `cudaErrorIllegalAddress` following cache frees.

## Archived results

- [`Q13-QWEN4-E001-GONOGO-PILOT.json`](results/Q13-QWEN4-E001-GONOGO-PILOT.json)
- [`Q13-QWEN4-E002-GPQA-DIAMOND.json`](results/Q13-QWEN4-E002-GPQA-DIAMOND.json)
- [`Q13-QWEN4-E003-ARC-AGI-N12.json`](results/Q13-QWEN4-E003-ARC-AGI-N12.json)
- [`Q13-QWEN4-E004-CODING-SUITE.json`](results/Q13-QWEN4-E004-CODING-SUITE.json)
- [`Q13-QWEN4-E005-MATH500-TTRL.json`](results/Q13-QWEN4-E005-MATH500-TTRL.json)
- [`Q13-QWEN4-E006-LONGCTX-JOINT-CDKV.json`](results/Q13-QWEN4-E006-LONGCTX-JOINT-CDKV.json)
- [`Q13-QWEN4-E006B-CDKV-V3-32K64K-RESCUE.json`](results/Q13-QWEN4-E006B-CDKV-V3-32K64K-RESCUE.json)

The original campaign notes also proposed a joint preprint, a separate QOBLIB network comparison, an MLA latent-cache audit on GLM-5.3-Flash and local optimization runs. The seven logs above cover only the Qwen4 experiments.
