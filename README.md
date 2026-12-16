# Axyndra TTT

**Experiments in selective test-time training and long-context inference for local language models.**

[Axyndra Research](https://github.com/Axyndra-Research) · [Plain-language guide](EXPLAINER.md) · [Results](results/) · [Replication notes](#replicate-a-result) · [MIT license](LICENSE)

This repository asks two questions. Can a model identify which problems merit a few extra training steps? Can we compress its attention cache while keeping answers accurate and reducing the time a user waits?

The experiments use Qwen models and compare methods on the same inputs. Each table describes its own workload. The long-context timings, retrieval tests and puzzle scores come from separate runs.

![At 128K on one DGX Spark, CD-KV generated 22.94 tokens/s versus 13.28 for BF16, with 641.3 versus 565.0 seconds of prefill.](docs/cache-comparison.svg)

## Check a result without a GPU

Clone the repository, then run the Python example from its root using the same 128K runs shown in the chart. This example reads the saved timing measurements with Python’s standard library. It needs no model weights.

```sh
git clone https://github.com/Axyndra-Research/axyndra-ttt.git
cd axyndra-ttt
git rev-parse HEAD
```

```python
import json
from pathlib import Path

log = Path("results/T2B-A10-EXTREME-128K-256K-35B.json")
runs = json.loads(log.read_text(encoding="utf-8"))["scenarios"]
matched = runs["ctx_131072_b1_3x"]
cd = matched["C3_fast_p99"]
bf = matched["bf16_oracle"]
print(round(cd["decode_tok_s_med"] / bf["decode_tok_s_med"], 2))
print(round(cd["prefill_s_med"] - bf["prefill_s_med"], 1))
```

The compressed cache decoded **1.73×** as fast and took **76.3 seconds longer** to process the prompt. Each cache ran three times with 512 timed decode steps per run. This calculation checks the reported medians. A hardware replication requires a new run.

## Long-context inference

CD-KV v3 learns a small set of directions from calibration text. It stores high-precision coefficients for those directions and compresses the remaining signal. On Qwen4, the projection covers the 192 nonrotary key channels and all value channels. The 64 rotary key channels are quantized directly. [Calibration code](src/ttt_minsr/qwen4_adapter.py) · [Packed implementation](src/ttt_minsr/packed_cdkv_v3.py)

### Speed and memory

One DGX Spark GB10, Qwen4-35B-A3B-FP8, batch size one, fixed synthetic token sequences. The precision labels refer to the cache. Model weights were held fixed.

| Input tokens | Cache | Prefill (s) | Decode (tokens/s) | Valid KV (MiB)¹ | Runs |
| ---: | --- | ---: | ---: | ---: | ---: |
| 131,072 | BF16 | 565.0 | 13.28 | 2,570 | 3 |
| 131,072 | FP8 | 575.9 | 17.22 | 1,295 | 3 |
| 131,072 | CD-KV v3 | 641.3 | 22.94 | 524 | 3 |
| 262,144 | BF16 | 2,087.5 | 9.07 | 5,123 | 1 |
| 262,144 | FP8 | 2,188.8 | 13.09 | 2,581 | 1 |
| 262,144 | CD-KV v3 | 2,423.6 | 21.41 | 1,043 | 2 |

¹ Rounded from `valid_kv_mb` in the [A10 timing log](results/T2B-A10-EXTREME-128K-256K-35B.json). The [driver](experiments/t2b_a10_extreme_128k_256k_35b.py) divides the cache size in bytes by 1,048,576 to report MiB. The reported peak allocation at 256K fell from 60.62 to 56.66 GiB. The packed two-bit codes also require coefficients and quantization metadata.

**What changes the decision?** Short answers can finish sooner with BF16 because it processes the prompt faster. At 256K, the BF16 and FP8 probes each timed 128 decode steps in one run. CD-KV timed 256 steps in each of two runs. Repeat with equal output lengths and trial counts before comparing total request times.

The earlier compressed implementation (C0) already reached 21.40 tokens/s at 256K. Preallocated storage and fused clipping (C3) reduced the extra delay at a cache flush from 12.97 to 1.77 ms. The first 32 recorded token IDs did not match exactly between C0 and C3 in A10. See also the [64K kernel measurements](results/T2B-A08-TRITON-P99-SPEEDUP-35B.json).

### Answer quality

On the [A09 panel](results/T2B-A09-V4A-CLEAN-A03B-35B.json), 56 prompts tested retrieval, variable tracking, code, multi-document questions and ledger arithmetic at 16K and 32K.

| Cache | First four categories | Ledger arithmetic | Total |
| --- | ---: | ---: | ---: |
| BF16 | 32/32 | 5/24 | 37/56 |
| FP8 | 32/32 | 1/24 | 33/56 |
| CD-KV v3 (p99) | 31/32 | 0/24 | 31/56 |

The compressed cache missed one multi-document question and every dense ledger total. The full-precision cache also struggled with aggregation. Accuracy at 256K remains unestablished by these tests.

The [earlier Qwen4 report](QWEN4_35B_MOE_BENCHMARK_REPORT.md) includes ternary simulations and retrieval experiments. Compare effective storage including coefficients, scales and protected tokens. A nominal bit width alone cannot establish a quality advantage at equal memory.

## Selective adaptation

The high-LOO policy measures how surprising a withheld demonstration is to Qwen3-4B. It assigns six adaptation steps to 49 of 99 ARC-AGI-1 development puzzles and skips the rest. The five blocks contain 84 training tasks and 15 tasks from the evaluation split. These are exploratory comparisons on an RTX 3090.

| Policy | Training steps | Hybrid ranking | Majority vote | Replay time |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0 | 12/99 | 13/99 | 12.4 min |
| Three steps on every puzzle | 297 | 15/99 | 17/99 | 84.2 min |
| High-LOO | 294 | 21/99 | 18/99 | 49.7 min |
| Disagreement gate | 294 | 21/99 | 18/99 | 54.7 min |
| Six steps on every puzzle | 594 | 23/99 | 19/99 | 90.5 min |

Hybrid ranking uses model likelihood alongside votes. Against uniform three-step training, high-LOO gained six exact solves with hybrid ranking and one by majority vote. Most of the elapsed-time difference came from skipping setup. Times sum the logged per-task replay costs, including routing and setup.

[Block 1](results/T2B-B02-FRESH-BLK1-24-3090.json) · [Block 2](results/T2B-B02-FRESH-BLK2-24-3090.json) · [Block 3](results/T2B-B02-FRESH-BLK3-24-3090.json) · [Block 4](results/T2B-B02-FRESH-BLK4-12-3090.json) · [Block 5](results/T2B-B02-FRESH-BLK5-15-3090.json)

**Reset audit.** The original fingerprint in the B02 and B06 logs selected zero tensors. A [subsequent audit](results/T2B-B08-RESET-AUDIT-3090.json) checked all 398 base tensors and tested task order on ten cases. It verifies the audited run. The original per-task digests cannot be recovered from that check.

**Retention.** In [B06](results/T2B-B06-BASIS-ANCHOR-MATRIX-3090.json), adding SVD anchors with the retention basis held fixed reduced mean absolute drift in unseen text loss from 0.0355 to 0.0141. Both variants solved 8/24 puzzles. Chat divergence rose from 0.0086 to 0.0112. The larger 12.3× drift ratio compares configurations that changed both basis and anchors. Drift is a proxy for changes in behavior.

## Replicate a result

For component tests, use Python 3.10+ and a PyTorch build for your hardware. The Qwen4 tests also import `datasets` through a [calibration module](experiments/q12_e002_static_cone_kv_cache.py). From the repository root in a virtual environment, run the following commands.

```sh
python -m pip install -e . "datasets>=2.20.0"
python -m unittest discover -s tests -p "test_q11_minsr_lora.py"
python tests/test_q11_lora_v2.py
python tests/test_qwen4_cdkv_v3.py
python tests/test_packed_cdkv_v3_kernel.py
```

The packed GPU kernel check requires CUDA and Triton. Inspect skipped tests. To implement the codec independently, start with the [specification](results/tensorfold_qwen4_cdkv_v3/tensorfold_cdkv_v3_spec.json), [calibrated basis](results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors) and [reference vectors](results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors).

**Full replay limits at `ebd4be0`.** The [A10 driver](experiments/t2b_a10_extreme_128k_256k_35b.py) and A08 import the missing A01 helper. [A09](experiments/t2b_a09_v4a_clean_a03b_35b.py) imports the missing A03 helper. The [B08 audit](experiments/t2b_b08_c01_reset_audit.py) depends on Q14 and retention modules absent from this revision. The logs and component tests are available, but these drivers need their original dependencies for a complete rerun.

A useful independent comparison holds the model revision, token IDs, output length and cache state fixed. Report first-token latency, total time, peak allocation and exact answers. Include failures and the number of repeats. [Open a replication report](https://github.com/Axyndra-Research/axyndra-ttt/issues) with your commit, hardware, software versions, command and anonymized measurements.

## Methods and credit

The [packed kernel](src/ttt_minsr/packed_cdkv_v3.py) credits Ash Hart of [TensorFold](https://github.com/ashhart/TensorFold) for the query/value factorization. The reference bundle supports porting and comparison. It does not establish an upstream integration.

Related work includes [KIVI](https://arxiv.org/abs/2402.02750) on asymmetric quantization, [ResQ](https://arxiv.org/abs/2412.14363) on mixed precision, [eOptShrinkQ](https://arxiv.org/abs/2605.02905) on low-rank structure and residuals, and [MOB-KV](https://aclanthology.org/2026.emnlp-main.2017/) on offline key bases.

[Earlier benchmarks](FULL_BENCHMARK_REPORT.md) · [Qwen4 experiments](QWEN4_35B_MOE_BENCHMARK_REPORT.md) · [Lab website](https://axyndra-research.org/q-genesis/local-llm-ttt/) · [Updates](https://x.com/axyndraresearch)

Christopher Aleman · Axyndra Research · [MIT](LICENSE)
