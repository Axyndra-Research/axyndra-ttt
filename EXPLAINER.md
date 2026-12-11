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
- **Result on `Qwen4-35B-A3B-FP8`:** Full autograd backward through 256 frozen FP8 experts runs at just **`57.96 GiB` peak VRAM** (`+2.8 GiB` above the `55.18 GiB` base weights!), jumping `ARC-AGI-1` cell accuracy by **`+27.1 percentage points`** (`61.8% → 88.9%`) and Pass@1 from **`33.3% → 50.0%`** in our pilot!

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
- **Scales to `32,768` Tokens on Hybrid `Qwen4-35B-A3B-FP8`:** Keeping Qwen4's 30 Gated-DeltaNet recurrent layers bit-exact and compressing its 10 `head_dim=256` sparse-attention layers with Static `CD-KV` hits **`20/20 (100%)` passkey retrieval across `4K, 8K, 16K, and 32K`** at `2-bit` (`PPL 7.55` vs `7.48` BF16!) and **`15/15 (100%)` through `16K`** at `1.58-bit` (`-33.4%` KL vs KIVI).
- **Zero-Recalibration Composition with Test-Time Training:** Even *after* running full LoRA Test-Time Training on ARC-AGI-1, the Attention Key Cone stays **`99.8%–99.9%` invariant** — on `Qwen4-35B-A3B-FP8`, the exact same frozen `WikiText-2` basis cuts post-TTT `1.58-bit` KL by **`-36.05%`** and keeps `5/5 (100%)` 4K NIAH with **zero recalibration**!

---

## Being Honest About Where It Doesn't Win

Good science publishes its boundaries, not just its highlight reel:
- **Short 4-step code repair:** Isotropic `Signed-MinSR` (`12/30` MBPP) beat RMS-whitened `Focal-AdaMinSR` (`10/30`). When a model already knows Python syntax and only needs a tiny bug-fix nudge, isotropic trust-region steps preserve syntax better than whitened steps.
- **Stacking 4-bit weights + 1.58-bit KV:** On 4-bit NF4 `Qwen3-14B`, double-quantization noise makes **`2-bit CD-KV`** (`5/5 = 100%` at 8K) the lossless production choice over `1.58-bit`.
- **32K at `1.58-bit` on Qwen4:** `1.58-bit CD-KV` holds `100%` up to `16K` and dips to `60%` at `32K`, where `2-bit CD-KV` holds `100%`.

---

## Try It Yourself (MIT Licensed)

Everything — all `src/ttt_minsr/` code, standalone unit tests, reproducible benchmark scripts, and all 37 raw JSON logs — is open source under the **MIT License**:

- **GitHub:** [https://github.com/Axyndra-Research/axyndra-ttt](https://github.com/Axyndra-Research/axyndra-ttt)
- **Website:** [https://axyndra-research.org/](https://axyndra-research.org/)
- **Updates:** [@axyndraresearch](https://x.com/axyndraresearch)

*Next up (`v0.2.0`): Full 198-question `GPQA Diamond`, `ARC-AGI-1 N=12`, `MBPP + HumanEval`, and `MATH-500` results on `Qwen4-35B-A3B-FP8` + full technical preprint!*
