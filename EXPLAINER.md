# How model geometry informs adaptation and cache compression

*Christopher Aleman · Axyndra Research · December 2026*

Suppose a model sees a few examples of a new puzzle. Can it use those examples to change how it solves the next one? Now suppose it reads a long document. How much information about each earlier token does it need to keep?

This repository studies both questions on local hardware. **Test-time training (TTT)** changes a small set of weights for one task. **Cone-debiased key/value compression (CD-KV)** changes how the model stores earlier tokens. One can work without the other.

| If you want to… | Start here |
| --- | --- |
| Inspect changes in accuracy, drift and peak memory | [Qwen3 experiments](FULL_BENCHMARK_REPORT.md) |
| Compare cache formats and adaptation on a hybrid model | [Qwen4 experiments](QWEN4_35B_MOE_BENCHMARK_REPORT.md) |
| Run local checks and see subsequent experiments | [Current project guide](README.md) |

## What does geometry mean here?

Inside a transformer, a token is represented by lists of numbers called vectors. Each direction in that space describes one way the numbers can vary together. If many vectors point roughly the same way, a few directions can capture a large share of their energy. We use *cone* as shorthand for this concentration.

In selected Qwen runs, 8–16 directions captured roughly 75–94% of the measured task activation energy. In one Qwen3 analysis, the leading key direction carried about 53% of the energy. The corresponding numbers vary by model, layer, head and input.

Energy measures the size of a signal. A small variation can still decide the answer, such as which digit in a document belongs to the requested account. The experiments below test what happens when we prioritize the largest directions.

## Can a model adapt to one problem?

Low-rank adaptation (LoRA) adds a small trainable update to a frozen weight matrix. At test time, we can fit that update on examples supplied with a task, generate a prediction and discard the update. Each new task needs a clean starting state.

The [adapter implementation](src/ttt_minsr/lora_v2.py) lets us vary the initialization, the update rule and the constraints on the update.

### Choose the starting directions

In `X-SVD`, the model first processes task examples. The implementation accumulates an input second-moment matrix in double precision on the CPU. Projections that share an input can reuse this work. We initialize LoRA's input factor with the leading right singular vectors of those activations. The aim is to start in directions that the current task uses frequently. This adds calibration work.

### Limit interference with other examples

We measure gradients on four separate anchor examples and use a small double-precision solve to project the proposed update away from those gradients. The target condition is

$$
G_{\text{anchor}}\,\delta\theta = 0.
$$

This constrains the *first-order* change in the anchor losses at the point where the gradients were measured. Finite steps can still change predictions, and unrelated tasks may behave differently. We therefore report drift on separate probes. A smaller drift alone cannot establish preserved capabilities.

### Choose an update rule

AdamW stores two running moments per trainable parameter. `Focal-AdaMinSR` computes a scale from the current batch and solves a system whose size depends on the number of examples. For a matrix of per-example gradients $G$, diagonal scaling $D^{-1}$, damping $\lambda$ and weights $w_i = \sqrt{\ell_i}$, the update without anchors or step clipping has the form

$$
\delta\theta = -\eta D^{-1} G^\top (G D^{-1} G^\top + \lambda I)^{-1}w.
$$

With 16 task examples, the system is 16 by 16. Adding four anchors expands it to 20 by 20. The [implementation](src/ttt_minsr/lora_v2.py) uses separate damping for anchor rows, so the anchor constraint is approximate. In both cases the optimizer avoids storing Adam moments. The gradients, temporary matrices, activations and adapters still need memory. The Qwen3-4B variant called `v5b` uses AdamW and therefore retains its optimizer state.

On the mixture-of-experts models, we adapt shared attention projections and leave the routed experts frozen. On Qwen4, this includes the linear-attention projections. That model has 256 routed experts and roughly 5.65 million trainable adapter parameters in this setup.

### What happened in the puzzle tests?

The table counts entirely correct grids on selected ARC-AGI-1 problems. Hybrid ranking selects a candidate from multiple views. A correct cell contributes to cell accuracy even when the whole grid is wrong.

| Model | Comparison | What to keep in mind |
| --- | --- | --- |
| Qwen3-4B | Frozen 1/24, AdamW 7/24, X-SVD with projected AdamW 9/24 | The gain over the trained control was two puzzles. |
| Qwen3-14B | 4-bit NF4 with Focal-AdaMinSR and BF16 with Polyak-MinSR both solved 8/24 | Peak memory was 13.38 versus about 31 GiB. Hardware and optimizer also differed. |
| Qwen3-30B-A3B | Cone-MinSR 4/12, AdamW 3/12 | The update norm was smaller, but so was hybrid cell accuracy. |
| Qwen4-35B-A3B-FP8 | Frozen 3/12, Cone-MinSR 5/12 | Peak memory reached 58.26 GiB. Six tasks also appeared in the pilot. |

Other tasks tell a different story. On all 198 GPQA Diamond questions, Qwen4's frozen eight-sample vote solved 155, the adapted comparison solved 154, and an exploratory agreement rule solved 156. The 92.56% figure sometimes associated with this run describes only 112 of 121 questions with four usable first-round answers. On the 30 selected MATH-500 problems, adaptation and frozen voting both solved 22. On the two Qwen4 code subsets, adaptation tied frozen repair.

## How much of the attention cache can we compress?

An attention layer compares a new query with earlier **keys** to decide what to retrieve. The corresponding **values** supply information for the response. Keeping more tokens usually means storing more keys and values.

CD-KV keeps a few coordinates at higher precision and rounds the remaining signal more aggressively. Here is how it works for a row vector $x$ of length $d$.

1. **Calibrate once per model.** Use sample text to estimate a mean $\mu$ and $r$ principal directions $U_r$ for each applicable layer and head. The Qwen3 runs used four WikiText-2 training passages and saved about 0.3–2.3 MB per model.
2. **Project each vector.** Compute $c = (x - \mu)U_r$ and write $\tilde{c}$ for the coefficients at their stored precision. The [Qwen3 v2 simulations](experiments/q12_e002_static_cone_kv_cache.py) used six bits per coefficient when projecting both keys and values, and four bits for key-only variants. [Qwen4 v3](src/ttt_minsr/qwen4_adapter.py) uses FP16. Projection costs $O(rd)$ per vector.
3. **Compress the remainder.** Form $e = (x - \mu) - \tilde{c} U_r^\top$ and quantize it. The reconstruction is $\hat{x} = \mu + \tilde{c} U_r^\top + Q(e)$. The [KIVI](https://arxiv.org/abs/2402.02750)-style variants quantize key residuals per channel and value residuals per token.

The offline calibration includes a matrix decomposition. Reusing its output avoids repeating that decomposition as each token arrives.

### What changed for Qwen4?

Of the 40 layers tested, 30 use recurrent state and 10 use sparse attention. In the latter, rotary position encoding acts on 64 of 256 key channels. CD-KV v3 quantizes those 64 directly and applies the centered rank-16 projection to the remaining 192. It also projects values. The full variant keeps a recent window of 128 tokens at BF16 precision.

The [packed kernel](src/ttt_minsr/packed_cdkv_v3.py) credits Ash Hart of TensorFold for the algebraic factorization that lets attention use the coefficients without reconstructing the entire cache. The [exported basis and reference vectors](results/tensorfold_qwen4_cdkv_v3/) support implementation checks.

**Two-bit codes describe only one part of the cache.** For an older token in a full group, the packed Qwen4 layout uses 128 bytes for key and value codes, 64 for FP16 coefficients and 12 for scales and offsets. That totals 204 bytes per KV head, or 3.1875 bits per element across 512 key and value elements. The full cache also includes high-precision tokens, partial groups and the shared basis. Model weights and working memory are separate costs.

### What did the quality tests show?

- Across four Qwen3 sizes, the ternary CD-KV runs reduced divergence from the BF16 reference by about 54–56% relative to a ternary KIVI-style baseline. The methods used different total storage.
- At 8,192 tokens on Qwen3-4B, the baseline retrieved 0/5 passkeys. CD-KV and BF16 each retrieved 4/5. On NF4 Qwen3-14B, two-bit CD-KV retrieved 5/5. Five examples cannot establish lossless compression.
- On Qwen4, the full ternary variant retrieved 25/25 passkeys across five context lengths and five positions, versus 22/25 for the ternary baseline. At 64K, the estimated cost was 2.861 versus 1.773 bits per element. The [Qwen4 report](QWEN4_35B_MOE_BENCHMARK_REPORT.md) separates these estimates from the WikiText quality measurements.

## Does the geometry survive learning?

After one Qwen4 puzzle adaptation, we reused the original compression basis. With the full ternary variant, divergence from the respective BF16 reference rose from 0.04086 to 0.05295. The adapted model still retrieved 5/5 passkeys at 4K. The baseline also retrieved 5/5.

The next experiment should compare the original basis with a newly calibrated basis and a random basis of the same rank, under equal storage. Repeating that test across tasks and checkpoints would help distinguish stable directions from a test that is simply too easy. Whether those directions can also help smaller models learn more efficiently remains an open question.

[Repository and MIT license](https://github.com/Axyndra-Research/axyndra-ttt) · [Research notes](https://axyndra-research.org/q-genesis/local-llm-ttt/) · [Updates](https://x.com/axyndraresearch)
