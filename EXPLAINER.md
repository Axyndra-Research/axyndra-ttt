# Making Local AI Smarter Without the Cloud: The Plain-English Technical Story Behind `axyndra-ttt`

*By Axyndra Research (Christopher Aleman) — December 2026*

If you run open-weight AI models on your own GPU instead of renting cloud APIs, you hit two brick walls almost immediately:

1. **The Reasoning Wall:** A frozen 4B–35B model can only "think" inside its context window. Once a problem gets genuinely hard — novel visual logic like ARC-AGI-1, tricky algorithmic code, or multi-step math — you want the model to actually *adapt its weights* to the problem for a few seconds (**Test-Time Training**, or TTT), solve it, and then reset cleanly. The catch? Standard optimizers like AdamW burn **2× extra VRAM** on optimizer state buffers, tend to wreck the model's general knowledge ("catastrophic forgetting"), and choke on quantized 4-bit or Mixture-of-Experts (MoE) checkpoints.
2. **The Memory Wall:** Long conversations, repositories, and documents bloat the **KV Cache** — the short-term working memory a Transformer keeps for every previous token. Compressing that KV cache down to **1.58 bits (ternary: `-1, 0, +1`)** or **2 bits** shrinks memory by **6×–8×**, so a single consumer GPU can hold huge context windows. The catch? Standard 1.58-bit quantizers (even strong ones like KIVI) completely fall apart at long context — dropping to **0% needle-in-a-haystack retrieval at 8,192 tokens**.

We set out to attack both walls from first principles on local hardware (an RTX 4090, an RTX 3090, and a DGX Spark GB10 — **\$0 in cloud API bills**). What surprised us was that **both walls had the exact same geometric cause — and the exact same geometric fix.**

---

## The Core Insight: The "Spectral Cone"

When people imagine a Transformer's internal vectors (hidden activations, attention keys, attention values), they picture a cloud of points pointing evenly in every direction of a 128- or 2,048-dimensional room.

**That picture is wrong.**

In real open-weight LLMs (we measured this across `Qwen3-4B`, `8B`, `14B`, `30B-A3B`, and `Qwen4-35B-A3B`), internal vectors are tightly bunched inside a **narrow cone** pointing along a tiny handful of shared directions:

- **Input activations (`X`)**: Just **8 to 16 directions** out of thousands capture **`75%–94%`** of the energy of a task's inputs (`240×` more concentrated than random initialization!).
- **Attention Keys (`K`)**: Even after RoPE positional rotations, keys share an extreme directional bias — a single rank-1 direction carries **`53%`** of the variance on Qwen3, with an effective rank of just **`15 / 128`**.

Once you see that cone, two huge inefficiencies jump off the page:

1. **Why standard LoRA-TTT wastes steps and forgets:** Standard LoRA starts from random noise (`Kaiming init`) pointing mostly *outside* the task's activation cone, then uses AdamW to shove weights around blindly — mutating directions the model needs for everyday knowledge while burning 2× memory on Adam momentum/variance tables.
2. **Why 1.58-bit KV quantization collapses:** When you quantize attention keys with only 3 levels (`-1, 0, +1`), almost all of your quantization range gets wasted encoding the **giant shared cone** that every token already has in common — leaving almost no resolution for the subtle token-to-token differences that actually tell the model *where the needle in the haystack is*.

---

## Breakthrough #1: Zero-Optimizer-State Geometric LoRA-TTT

Instead of throwing AdamW at random adapters, we combined four lightweight linear-algebra primitives (`src/ttt_minsr/lora_v2.py`):

### 1. Streaming `X-SVD` (Point LoRA Straight at the Cone)
Before taking a single gradient step, we run 4 task examples forward and accumulate a tiny streaming FP64 covariance matrix on CPU (automatically deduplicating `q_proj`/`k_proj`/`v_proj` since they share the exact same input tensor!). We initialize LoRA's `A` matrix directly to the top-$r$ right singular vectors of the task's activations.
- **What it does in plain English:** Instead of guessing where to aim for the first several steps, the adapter starts pre-aligned with **`75%–94%`** of the task's signal.

### 2. Exact `4×4` FP64 Nullspace Anchoring (Don't Forget What You Already Know)
Before adapting, we compute gradients on 4 tiny general-knowledge anchor probes (completely disjoint from our test probes). Then, at every single update step, we solve an exact **`4×4` linear system** in double precision (`< 0.05 milliseconds`) to project our weight update strictly **orthogonal** to those anchor gradients:
$$G_{\text{anchor}} \, \delta\theta = 0$$
- **What it does in plain English:** To first order, the model is **mathematically forbidden** from changing its answers on general knowledge while it learns the hard problem in front of it.

### 3. `Focal-AdaMinSR` (Second-Order Geometry with ZERO Optimizer Memory)
Why do you normally need AdamW's huge `m` and `v` memory buffers? Because raw gradients have wildly different scales across layers. Instead of storing stateful buffers across steps, `Focal-AdaMinSR` collects the per-example gradient matrix $G \in \mathbb{R}^{N \times P}$ for the current small batch ($N \approx 8\text{–}16$), computes a parameter-wise diagonal RMS preconditioner $D^{-1}$ on the fly, weights harder examples more strongly via **Focal-Polyak weighting** ($w_i = \sqrt{\ell_i}$), and solves the **exact dual-space $N \times N$ natural-gradient system** in FP64:
$$\delta\theta = -\eta \, D^{-1} G^\top \left( G D^{-1} G^\top + \lambda I \right)^{-1} w$$
Because $N$ is only `16` (not millions of parameters!), inverting that $16 \times 16$ Gram matrix takes **microseconds** and allocates **zero persistent optimizer states**.

### 4. Shared-Attention-Only MoE Bypass
On massive Sparse Mixture-of-Experts models (`Qwen3-30B-A3B` with 128 experts, and `Qwen4-35B-A3B-FP8` with 256 FP8 experts + 30 Gated-DeltaNet linear-attention layers + 10 sparse-attention layers), we inject LoRA **strictly on the BF16 shared attention / DeltaNet projections** (`~5.65M` trainable parameters) and leave **100% of the routed experts frozen**.
- **Result on `Qwen4-35B-A3B-FP8` (Full `ARC-AGI-1 N=12` Untouched):** Full autograd backward through 256 frozen FP8 experts runs at just **`58.26 GiB` peak VRAM** (`+3.08 GiB` above the `55.18 GiB` base weights!). `Nullspace-Cone-MinSR` (P0-A Streaming `X-SVD`, **0 optimizer states**) jumps frozen Pass@1 from **`25.00% → 41.67%` (`+16.67 pp` / `+66.7%` rel)** and HYB cell accuracy from **`55.68% → 91.37%` (`+35.69 pp`, `-61.7%` NLL)** — beating `Qwen3-30B-A3B` (`33.33%` P1 / `91.1%` HYB) with `5.2×` smaller weight perturbation than `Focal-AdaMinSR`!
- **Full `GPQA Diamond` (`198/198`) & `MATH-500` Level 5 (`N=30`, Unsupervised):** On non-truncated `GPQA Diamond` questions (`121/198`), `Frozen Pass@1` reproduces Qwen's published `86.9%` (`85.95%`) and `TTRL-MinSR` lifts it to **`92.56%`** (`+6.61 pp`, zero gold labels); agreement-gating (`consensus ≥ 2`) lifts all 198 to **`78.79%`** (beating `Frozen SC-8`'s `78.28%`). On `MATH-500` Level 5, unsupervised `TTRL-MinSR` lifts Pass@1 `66.67% → 73.33%` with `|drift| = 0.0888`.

### What This Unlocked Across Consumer & Workstation GPUs
- **4B Dense (`Qwen3-4B`, `N=24` untouched ARC-AGI-1):** Combining `X-SVD` + Exact `4×4` Nullspace Projection with AdamW (`v5b`) jumped frozen accuracy **9×** — from **`4.17% → 37.50%` Pass@1** (`46.6% → 86.1%` cell acc), beating 32-view AdamW (`29.17%`) by **`+8.33 pp`**.
- **4-Bit 14B on ONE RTX 4090 Beats Full 16-Bit BF16 14B (`N=24`):** Zero-state `Focal-AdaMinSR + Nullspace` on **4-bit NF4 `Qwen3-14B`** ran in **`13.38 GiB` peak VRAM** and hit **`33.33%` Pass@1 / `37.50%` Pass@2 / `81.01%` cell acc / `0.0163` drift** — **beating Full 16-bit BF16 `Qwen3-14B`** (`31–32 GiB` VRAM) at **`2.4×` less VRAM** and **`4.84×` less forgetting than BF16 AdamW**!
- **30B 128-Expert MoE (`Qwen3-30B-A3B`, `N=12`):** Zero-state `Cone-MinSR v3` beat 32-view AdamW outright (`33.33%` vs `25.00%` Pass@1) with **`14.3×` smaller weight perturbation** and **`2.6×` less forgetting**, while `Focal-AdaMinSR` set an **`89.5%` majority-vote (`91.1%` HYB) cell accuracy** record.
- **Executable Code & Unsupervised Math (`Qwen3-4B`):** On strictly hidden test suites, isotropic `Signed-MinSR` won **`12/30 (40.0%)` on `MBPP-Sanitized`** (vs `8/30` BoN-16 and `10/30` AdamW); `Nullspace-Cone-MinSR` hit **`31/35 (88.6%)` on `HumanEval`** at `5.84×` lower distortion; and **Unsupervised `X-SVD TTRL-MinSR`** (zero gold answers ever seen!) doubled `MATH-500` exact solutions (`12.5% → 24.2%`, Level-5 `0% → 62.5%`).

---

## Breakthrough #2: Zero-SVD Static Cone-Debiased KV Compression (`CD-KV`)

Our KV-cache compressor (`CD-KV`) applies the exact same cone geometry to long-context memory:

1. **One-Time Offline Calibration (45 seconds, once per model):** Run 4 short passages from `WikiText-2 TRAIN` through the model. For each attention layer & KV head, compute the mean vector $\mu$ and top-$r$ (`r = 4` or `8`) principal cone directions $U_r$. Save that tiny `~0.3–2.3 MB` static basis once.
2. **100% Streaming Compression at Inference (ZERO Runtime SVD!):** As each new token arrives:
   - Project it onto the tiny static basis: $c = (x - \mu) U_r$ (just 8 numbers in FP16 — $O(r \cdot d)$ dot product!).
   - Subtract the cone: $x_{\text{res}} = (x - \mu) - c U_r^\top$.
   - Quantize ONLY the de-biased residual $x_{\text{res}}$ to **1.58-bit ternary (`-1, 0, +1`)** or **2-bit** KIVI!

### Why It Works So Ridiculously Well
Because the giant shared cone is peeled off cleanly beforehand, the 3 ternary quantization levels finally spend 100% of their dynamic range on the *unique information carried by each token*:
- **Universal Scaling Law (`4B → 8B → 14B → 30B-A3B`):** Cuts **`1.58-bit` KIVI KL divergence by `-53.5%` to `-56.4%`** at every single scale and restores `10/10 (100%)` needle-in-a-haystack retrieval on `14B` and `30B-MoE`.
- **Rescues Total 8K Collapse:** On `Qwen3-4B` at `8,192` tokens, `1.58-bit KIVI` drops to **`0/5 (0.0%)`** — total memory wipeout. Adding Static `CD-KV` (`2.37` bits, **`6.75×` compression**) jumps retrieval straight back to **`4/5 (80.0%)`**, tying the unquantized 16-bit BF16 Oracle!
- **Breakthrough `CD-KV v3` Up to `65,536` Tokens (`64K`) on Hybrid `Qwen4-35B-A3B-FP8`:** Qwen4 uses partial RoPE (`64` rotated channels + `192` position-invariant NoPE channels on its 10 `head_dim=256` sparse-attention layers, plus 30 bit-exact Gated-DeltaNet layers). Applying Static `CD-KV` strictly to the 192 NoPE channels with proportional `r=16`, `+0.00`-bit `p99` ternary outlier clipping, and a `128`-token BF16 recent window cuts `1.58-bit KIVI` KL by **`-74.1%`** (`PPL 7.403` vs `7.374` BF16!) and achieves **`25/25 (100.0%)` NIAH from `4K → 64K`** at `2.86 bits/elem` (`5.59×` compression; while `1.58b KIVI` drops to `80%` at `4K`, `32K`, and `64K`). At `2-bit`, `CD-KV v3` hits **`PPL 7.372` (matching BF16!)** and `-81.4%` KL!
- **Zero-Recalibration Composition with Test-Time Training:** Even *after* running full 40-layer LoRA Test-Time Training on ARC-AGI-1 (`||ΔW||_F = 1.171`), the Attention Key Cone stays invariant — the exact same frozen `WikiText-2` `CD-KV v3` basis cuts post-TTT `1.58-bit` KL by **`-72.8%`** (`2-bit`: **`-80.7%`**) and keeps `5/5 (100%)` 4K NIAH with **zero recalibration**!

---

## Being Honest About Where It Doesn't Win

Good science publishes its boundaries, not just its highlight reel:
- **Ungated `TTRL` under hard token truncation (`GPQA Diamond`):** When all 4 rollouts truncate into 1-of-4 guesses, ungated `TTRL-MinSR` (`77.78%`) slightly trails `Frozen SC-8` (`78.28%`); gating on `consensus ≥ 2` beats `SC-8` (`78.79%`).
- **Near-ceiling single-turn code repair (`Qwen4-35B`):** Once base `Pass@1` already exceeds `~87%–91%` (`MBPP 86.7%`, `HumanEval 91.4%`), single-pass repair ties frozen repair (`90.0%` / `88.6%`).
- **Short 4-step code repair (`Qwen3-4B`):** Isotropic `Signed-MinSR` (`12/30` MBPP) beat RMS-whitened `Focal-AdaMinSR` (`10/30`). When a model already knows Python syntax and only needs a tiny bug-fix nudge, isotropic trust-region steps preserve syntax better than whitened steps.
- **Stacking 4-bit weights + 1.58-bit KV:** On 4-bit NF4 `Qwen3-14B`, double-quantization noise makes **`2-bit CD-KV`** (`5/5 = 100%` at 8K) the lossless production choice over `1.58-bit`.

---

## Try It Yourself (MIT Licensed)

Everything — all `src/ttt_minsr/` code, standalone unit tests, reproducible benchmark scripts, **42 raw JSON logs**, and the ready-to-port **`472 KiB` TensorFold `CD-KV v3` `.safetensors` basis + unit vectors** — is open source under the **MIT License**:

- **GitHub (`v0.2.0`):** [https://github.com/Axyndra-Research/axyndra-ttt](https://github.com/Axyndra-Research/axyndra-ttt)
- **Website:** [https://axyndra-research.org/q-genesis/local-llm-ttt/](https://axyndra-research.org/q-genesis/local-llm-ttt/)
- **Updates:** [@axyndraresearch](https://x.com/axyndraresearch)

*Next up: Paper #6 preprint + `GLM-5.3-Flash` MLA latent-cone audit!*
