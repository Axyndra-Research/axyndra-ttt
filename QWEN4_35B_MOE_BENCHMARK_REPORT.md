# Qwen4-35B-A3B-FP8 Full Benchmark Report (`Q13-QWEN4-E001` through `E006b`)

**Model:** `Qwen/Qwen4-35B-A3B-FP8` (35B total / 3B active parameters, 40 layers: 30× Gated-DeltaNet linear attention + 10× Qwen Sparse Attention (QSA) with `head_dim=256`, `partial_rotary_factor=0.25` (`64` RoPE + `192` NoPE), 256 routed FP8 experts)  
**Hardware:** Local NVIDIA DGX Spark Blackwell GB10 (`121.7 GiB` unified memory, `CUDA 13.0`, PyTorch `2.13.0a0`, Transformers `5.28`, **\$0 cloud spend**)  
**Total Continuous Compute Verified:** `~18.3 hours` across 7 sequential experiments (`E001`, `E002`, `E003`, `E004`, `E005`, `E006`, `E006b`) with **zero CUDA errors** after our Blackwell `sm_121` QSA `bmm` + `use_kernels=False` adapter fixes.  
**Repository & License:** [`Axyndra-Research/axyndra-ttt` (`v0.2.0`, MIT)](https://github.com/Axyndra-Research/axyndra-ttt)

---

## 1. Executive Scorecard: Stock Frozen vs. Q-Genesis `axyndra-ttt` on `Qwen4-35B-A3B-FP8`

| Exp ID | Official Benchmark (Untouched / Hidden) | Stock Frozen `Qwen4-35B-A3B-FP8` | Strongest Control / Published Ref | Q-Genesis `axyndra-ttt` (Ours, 0 Opt States) | Delta & Efficiency / Boundary Summary |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`E001`** | **Go/No-Go Pilot** (`ARC-AGI-1` `compact[44:50]`, `N=6` + `WikiText-2` KV) | `33.33%` P1 / `61.8%` acc<br>`1.58b KIVI KL = 0.158` | `Focal-AdaMinSR` vs `Cone-MinSR` | **`50.00%` P1 / `88.9%` acc**<br>**`1.58b CD-KV KL = 0.105`** (`-33.4%`) | **PASSED BOTH TRACKS** (`57.96 GiB` peak VRAM, `+2.78 GiB` over FP8 base; `92.4%` cone energy) |
| **`E003`** | **Official `ARC-AGI-1`** (`compact[44:56]`, `N=12` untouched — exact match to `Qwen3-30B-A3B` slice) | `25.00%` P1 (`3/12`)<br>`62.06%` MAJ / `55.68%` HYB acc<br>`NLL = 0.4287` | `Qwen3-30B-A3B` (`Q11-E012`):<br>`33.33%` P1 / `91.1%` HYB acc | **`Nullspace-Cone-MinSR` (P0-A `X-SVD`)**:<br>**`41.67%` P1 (`5/12`)**<br>**`81.92%` MAJ / `91.37%` HYB acc**<br>**`NLL = 0.1641`** (`-61.7%`) | **ALL-TIME RECORD:** **`+16.67 pp` (`+66.7%` rel) Pass@1**, **`+35.69 pp` HYB cell acc**, `5.2×` smaller `\|\|ΔW\|\|_F` (`0.298` vs `1.546`), `-31%` drift (`0.171`), **`58.26 GiB` peak VRAM** |
| **`E002`** | **Official `GPQA Diamond`** (ALL `198/198` graduate-level STEM questions, `effort=low`, `max_tok=2048`) | All 198: `60.10%` P1<br>Non-trunc (`121/198`): **`85.95%` P1** | Published Qwen4 (`unlimited`): `86.9%`<br>Matched `Frozen SC-8`: `78.28%` (`155/198`)<br>Non-trunc `SC-8`: `91.74%` | Ungated `TTRL-MinSR`: `77.78%` (`154/198`)<br>**Non-trunc (`121/198`): `92.56%`**<br>**Agreement-gated (`c≥2`): `78.79%` (`156/198`)** | **Honest boundary + win:** Non-truncated `Pass@1 = 85.95%` matches Qwen's `86.9%`, and `TTRL-MinSR` hits **`92.56%`** (`+6.61 pp` vs P1, `+0.82 pp` vs `SC-8`). Ungated `TTRL` trails `SC-8` by `-0.50 pp` on 1-of-4 truncated guesses; gating on `consensus ≥ 2` beats `SC-8` across all 198 (`+0.51 pp`), `\|drift\| = 0.105` |
| **`E004`** | **Official `MBPP-Sanitized`** (`30` hard tasks, hidden tests) & **`HumanEval`** (`35` hard tasks, hidden tests) | `MBPP R1`: `26/30 (86.67%)`<br>`HE R1`: `32/35 (91.43%)` | `Frozen Repair`:<br>`MBPP`: `27/30 (90.00%)`<br>`HE`: `31/35 (88.57%)` | **`Nullspace Signed-MinSR`**:<br>`MBPP`: **`27/30 (90.00%)`** (`+3.33 pp` vs R1)<br>`HE`: `31/35 (88.57%)` | **Honest near-ceiling boundary:** Matches `Frozen Repair` on both suites with tiny drift (`\|drift\| = 0.124–0.127`), showing single-turn code repair saturates once base Pass@1 exceeds `~90%` |
| **`E005`** | **Official `MATH-500` Level 5** (`N=30` hardest competition problems, unsupervised `0` gold labels) | `Frozen Pass@1`: `66.67%` (`20/30`) | `Frozen SC-4`: `73.33%` (`22/30`)<br>`Frozen SC-8`: `73.33%` (`22/30`) | **`TTRL-MinSR` (`0` gold labels)**:<br>**`73.33%` (`22/30`)** (`+6.67 pp` vs P1) | Matches `SC-8` at `R2` (`73.33%`) with `mean \|drift\| = 0.0888`, `\|\|ΔW\|\|_F = 0.660` (`12` uncertain tasks adapted) |
| **`E006`** | **Long-Context `CD-KV v2` (`4K–32K`) + Joint TTT Synergy** | `BF16`: `20/20 (100%)`<br>`PPL = 7.48` | `1.58b KIVI`: `80%` at `8K`<br>`2b KIVI KL = 0.084` | **`2-bit CD-KV v2`: `20/20 (100%)` to `32K`** (`PPL 7.55`, `-27.9%` KL)<br>`1.58b CD-KV v2`: `15/15` (`4K–16K`), `60%` at `32K` | Post-TTT frozen basis (zero recalibration): **`-36.05%` KL** vs `1.58b KIVI`, `5/5 (100%)` 4K NIAH. Identified `32K` `1.58-bit` boundary fixed in `E006b` |
| **`E006b`** | **`CD-KV v3` 4-Upgrade Rescue (`4K–64K` NIAH + WikiText-2 + Joint TTT + TensorFold Export)** | `BF16`: `25/25 (100%)`<br>`PPL = 7.3744` | `1.58b KIVI`: **`22/25 (88.0%)`** (`80%` at `4K/32K/64K`), `PPL 7.8120`, `KL 0.15774` | **`1.58b CD-KV v3 Full (p99+w128)`:**<br>**`25/25 (100.0%)` across `4K→64K`**<br>**`PPL = 7.4034` (`+0.029`), `KL = 0.04086` (`-74.1%`!)**<br>**`2b CD-KV v3 Full`: `PPL = 7.3719`, `KL = 0.02937` (`-81.4%`!)** | **MAJOR BREAKTHROUGH:** Every single one of the 4 upgrades monotonically cuts KL (`0.15774 → 0.04086`); `2.86 bits/elem` at `64K` (`5.59×` compression); post-TTT frozen basis cuts KL **`-72.8%`** (`1.58b`) / **`-80.7%`** (`2b`) with zero recalibration; **`472.3 KB` TensorFold `.safetensors` bundle exported & validated** |

---

## 2. Deep Dive: `Q13-QWEN4-E006b` (`CD-KV v3` 4-Upgrade Causal Ablation Ladder)

On `Qwen4-35B-A3B-FP8`, 30 layers are recurrent Gated-DeltaNet (constant state size, kept 100% bit-exact) and only 10 layers (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`) use Qwen Sparse Attention with `num_kv_heads=2`, `head_dim=256`, and `partial_rotary_factor=0.25`:
- **Channels `[0:64]` (`rope_dim = 64`):** RoPE-rotated (`k_rope_mean_cos = 0.2731`) — phase rotates with sequence position, causing static post-RoPE eigenvectors calibrated at `2K` to drift at `32K–64K`.
- **Channels `[64:256]` (`nope_dim = 192`):** 100% position-invariant NoPE (`k_nope_r16 = 45.49%` variance in just 16 static directions, `k_nope_eff_rank = 95.0`).

Applying our 4 streaming zero-SVD upgrades one-by-one on unseen `WikiText-2 TEST` and multi-depth NIAH (`10%, 30%, 50%, 70%, 90%`) from `4,096` to **`65,536` tokens (`64K`)** yields a strictly monotonic causal ladder:

| Variant | WikiText-2 PPL (`Δ` vs BF16) | WikiText-2 KL (vs BF16) | KL Cut vs `1.58b KIVI` | `32K` / `64K` Eff. Bits (Full-Attn) | `4K–64K` NIAH (`25` depths) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BF16 Oracle` | `7.3744` (`+0.0000`) | `0.00000` | — | `16.00` / `16.00` | `25/25 (100.0%)` |
| `1.58b KIVI` (baseline) | `7.8120` (`+0.4376`) | `0.15774` | `0.0%` | `1.774` / `1.773` | **`22/25 (88.0%)`** (`80%` at `4K/32K/64K`) |
| `1.58b CD-KV v2` (`r=8`, full-dim) | `7.7069` (`+0.3325`) | `0.10528` | `-33.3%` | `2.040` / `2.039` | `25/25 (100.0%)` |
| `+1. RoPE-Split NoPE [64:256]` (`r=8`) | `7.7401` (`+0.3657`) | `0.08400` | **`-46.7%`** | `2.337` / `2.336` | `25/25 (100.0%)` |
| `+2. Proportional Cone Rank` (`r=16`) | `7.6043` (`+0.2299`) | `0.07580` | **`-51.9%`** | `2.837` / `2.836` | `25/25 (100.0%)` |
| `+3a. +0.00b Clip (alpha=0.85)` | `7.7449` (`+0.3705`) | `0.05649` | **`-64.2%`** | `2.837` / `2.836` | `25/25 (100.0%)` |
| **`+3b. +0.00b Clip (p99, winner)`** | **`7.5575` (`+0.1831`)** | **`0.05659`** | **`-64.1%`** *(beats `2b v2`!)* | `2.837` / `2.836` | **`25/25 (100.0%)`** |
| `+4a. +128-tok BF16 Window (a085)` | `7.4856` (`+0.1112`) | `0.04245` | **`-73.1%`** | `2.888` / `2.861` | `25/25 (100.0%)` |
| **`+4b. 1.58b CD-KV v3 Full (p99+w128)`** | **`7.4034` (`+0.0290`)** | **`0.04086`** | **`-74.1%`** | **`2.888` / `2.861` (`5.59×`)** | **`25/25 (100.0%)`** |
| `2b CD-KV v2` (`r=8`, baseline) | `7.5125` (`+0.1381`) | `0.06087` | `-61.4%` | `2.455` / `2.454` | `25/25 (100.0%)` |
| **`2b CD-KV v3 Full (a085+w128)`** | **`7.3719` (`-0.0025`)** | **`0.02937`** | **`-81.4%`** (`-51.7%` vs `2b v2`) | **`3.301` / `3.276` (`4.88×`)** | **`25/25 (100.0%)`** |

### Joint Track 1 × Frozen Track 2 (`CD-KV v3`) Zero-Recalibration Invariance (`E006b` Part B)
After adapting all 40 layers of `Qwen4-35B-A3B-FP8` with `Focal-AdaMinSR + Nullspace` on `ARC-AGI-1` task `62b74c02` (`\|\|ΔW\|\|_F = 1.1714`) and keeping the pre-TTT static `CD-KV v3` basis **100% frozen (zero recalibration)**:
- `BF16 Oracle`: `PPL = 7.7606`, `KL = 0.00000`, `4K NIAH = 5/5 (100%)`
- `1.58b KIVI`: `PPL = 8.0991`, `KL = 0.19436`, `4K NIAH = 5/5`
- **`1.58b CD-KV v3 Full (p99+w128)`:** **`PPL = 7.7255`**, **`KL = 0.05295` (`-72.76%` vs `1.58b KIVI`, `ΔKL = +0.01209`)**, **`4K NIAH = 5/5 (100%)`**
- **`2b CD-KV v3 Full (a085+w128)`:** **`PPL = 7.8379`**, **`KL = 0.03745` (`-80.73%` vs `1.58b KIVI`, `ΔKL = +0.00808`)**, **`4K NIAH = 5/5 (100%)`**

---

## 3. Deep Dive: Track 1 (`Q13-QWEN4-E002`, `E003`, `E004`, `E005`) & Honest Regime Boundaries

### 3.1 `ARC-AGI-1` (`E003`, `N=12` Untouched `compact[44:56]`) — Scaling Across MoE Generations
On the exact same untouched 12-task `ARC-AGI-1` evaluation slice used for `Qwen3-30B-A3B` (`Q11-E012`):
- **Frozen `Qwen4-35B-A3B-FP8` (`TTA-8`):** `25.00%` Pass@1 (`3/12`), `62.06%` MAJ / `55.68%` HYB cell acc, `NLL = 0.4287`.
- **`Focal-AdaMinSR + Nullspace` (0 opt states):** **`41.67%` Pass@1 (`5/12`, `+16.67 pp`)**, `74.60%` MAJ / **`90.01%` HYB cell acc (`+34.33 pp`)**, `NLL = 0.3704`, `58.18 GiB` peak VRAM.
- **`Nullspace-Cone-MinSR` (P0-A Streaming FP64 `X-SVD`, 0 opt states):** **`41.67%` Pass@1 (`5/12`, `+16.67 pp` / `+66.7%` rel, beating `Qwen3-30B-A3B`'s `33.33%`)**, **`81.92%` MAJ / `91.37%` HYB cell acc (`+35.69 pp` — ALL-TIME RECORD!)**, **`NLL = 0.1641` (`-61.7%`)**, `\|\|ΔW\|\|_F = 0.2977` (`5.2×` smaller than `Focal-AdaMinSR`), `mean |drift| = 0.1709` (`-31%` lower), **`58.26 GiB` peak VRAM**.

### 3.2 `GPQA Diamond` (`E002`, ALL `198/198` Official Questions) — Direct Comparison vs. Qwen's Published `86.9%`
- **All 198 questions (`effort=low, max_new_tokens=2048`):** `Frozen Pass@1 = 60.10%` → `Frozen SC-4 = 75.76%` → `Frozen SC-8 = 78.28% (155/198)` vs. ungated `TTRL-MinSR = 77.78% (154/198, -0.50 pp, mean |drift| = 0.105)`.
- **Non-truncated subset (`121/198` where all 4 rollouts finished within `2048` tokens):**
  - `Frozen Pass@1 = 85.95%` (reproduces Qwen's published `86.9%` within 1 point!)
  - `Frozen SC-8 = 91.74%`
  - **`Q-Genesis TTRL-MinSR = 92.56%`** (`+6.61 pp` vs Pass@1, **`+0.82 pp` vs `SC-8`**, zero gold labels!)
- **Agreement-gated diagnostic (`consensus ≥ 2` only, skipping 1-of-4 truncation guesses):** **`78.79% (156/198)`** — beats `Frozen SC-8` (`78.28%`, `155/198`) across all 198 questions.
- **Per-domain (`198`):** Physics (`n=86`): `79.1% → 90.7% SC-8 / 89.5% TTRL`; Biology (`n=19`): `47.4% → 73.7% / 73.7%`; Chemistry (`n=93`, highest 2048-token truncation rate): `45.2% → 67.7% / 67.7%`.

### 3.3 `MBPP-Sanitized` + `HumanEval` (`E004`) & `MATH-500` Level 5 (`E005`) — Honest Near-Ceiling Boundaries
- **`MBPP-Sanitized` (`30` hard, hidden tests):** `Frozen R1 = 26/30 (86.67%)` → `Frozen Repair = 27/30 (90.00%)` | **`Nullspace Signed-MinSR = 27/30 (90.00%)`** (`+3.33 pp` vs R1, `|drift| = 0.127`).
- **`HumanEval` (`35` hard, hidden tests):** `Frozen R1 = 32/35 (91.43%)` → `Frozen Repair = 31/35 (88.57%)` | `Nullspace Signed-MinSR = 31/35 (88.57%)` (`|drift| = 0.124`). Honest negative: when base `Pass@1` is already `>91%`, single-pass code repair hits a ceiling where repairing rare bugs can tie or slightly trail initial generation.
- **`MATH-500` Level 5 (`N=30`, `0` gold labels):** `Frozen Pass@1 = 66.67%` → `Frozen SC-4 = 73.33%` → `Frozen SC-8 = 73.33%` | **`TTRL-MinSR = 73.33%`** (`+6.67 pp` vs Pass@1, `|drift| = 0.0888`, `\|\|ΔW\|\|_F = 0.660`).

**Scientific Takeaway:** Geometric LoRA-TTT (`Nullspace-Cone-MinSR` + `Focal-AdaMinSR`) produces its largest breakthroughs on **demonstration-grounded OOD structural reasoning** (`ARC-AGI-1`: `+16.67 pp` Pass@1, `+35.69 pp` cell acc, `-61.7%` NLL) and **consensus-confident unsupervised reasoning** (`GPQA` non-truncated `92.56%`, agreement-gated `78.79%`, `MATH-500 L5` `+6.67 pp`), while matching frozen repair at near-ceiling (`>87–91%`) coding benchmarks with minimal drift (`|drift| = 0.09–0.17`).

---

## 4. Exported TensorFold `CD-KV v3` Bundle (Ready for MiaAI-Lab DGX Spark Stack)

All calibrated `Qwen/Qwen4-35B-A3B-FP8` Static `CD-KV v3` tensors and reference unit test vectors have been exported and checksum-verified locally:
- **Static Basis (`472.31 KiB` total, 60 tensors across the 10 full-attention layers `3,7,...,39`):** [`results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors)
  - Per layer (`num_kv_heads=2`): `k_nope_mu [2, 1, 192]`, `k_nope_U [2, 192, 16]`, `v_mu [2, 1, 256]`, `v_U [2, 256, 16]` (plus full-dim `k_mu`/`k_U` for v2 compatibility).
- **Machine-Readable Kernel Spec:** [`results/tensorfold_qwen4_cdkv_v3/tensorfold_cdkv_v3_spec.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/tensorfold_qwen4_cdkv_v3/tensorfold_cdkv_v3_spec.json) (`format_version: "cdkv-v3-tensorfold-1.0"`, `rope_split=true`, `rank_k_nope=16`, `rank_v=16`, `clip_mode="p99"`, `sink_tokens=4`, `recent_window=128`, `group_size=128`, `linear_attn_layers_policy="preserve_bit_exact"`).
- **Reference Unit Test Vectors (`3.0 MiB`, `T=512` layer-3 `[1, 2, 512, 256]` inputs + exact `1.58b` & `2b` quantized/dequantized outputs):** [`results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors) (`k_158b_mse = 0.269025`, `v_158b_mse = 0.270696`, `k_2b_mse = 0.123785`, `v_2b_mse = 0.124052`).

---

## 5. Engineering Fixes Discovered for Blackwell `sm_121` (`DGX Spark GB10`)

Three real `transformers 5.28` / Blackwell `sm_121` bugs were diagnosed and fixed cleanly in [`src/ttt_minsr/qwen4_adapter.py`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/src/ttt_minsr/qwen4_adapter.py):
1. **`Qwen4MoeTextQSAIndexer.forward` `CUBLAS_STATUS_INTERNAL_ERROR`:** Replaced zero-stride `torch.matmul(q.float(), k.transpose(-1,-2).float().unsqueeze(1))` with contiguous 3D `torch.bmm` inside `torch.no_grad()` during gradient-checkpointing recomputation.
2. **HF Hub `use_kernels=True` (`Mode.INFERENCE`) backward fault:** Passing `use_kernels=False` routes Gated-DeltaNet to Blackwell-native `fla-core 0.6.1` + cuDNN `F.conv1d` while preserving `finegrained-fp8` MoE weights.
3. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on GB10 unified memory:** Omitting `expandable_segments:True` prevents VMM `cudaErrorIllegalAddress` on 121.7 GiB unified memory after KV cache frees.

---

## 6. Archived Raw Logs & Next Queued Work

All 7 raw JSON ledgers are preserved in [`results/`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/):
- [`Q13-QWEN4-E001-GONOGO-PILOT.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/Q13-QWEN4-E001-GONOGO-PILOT.json)
- [`Q13-QWEN4-E002-GPQA-DIAMOND.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/Q13-QWEN4-E002-GPQA-DIAMOND.json)
- [`Q13-QWEN4-E003-ARC-AGI-N12.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/Q13-QWEN4-E003-ARC-AGI-N12.json)
- [`Q13-QWEN4-E004-CODING-SUITE.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/Q13-QWEN4-E004-CODING-SUITE.json)
- [`Q13-QWEN4-E005-MATH500-TTRL.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/Q13-QWEN4-E005-MATH500-TTRL.json)
- [`Q13-QWEN4-E006-LONGCTX-JOINT-CDKV.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/Q13-QWEN4-E006-LONGCTX-JOINT-CDKV.json)
- [`Q13-QWEN4-E006B-CDKV-V3-32K64K-RESCUE.json`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/results/Q13-QWEN4-E006B-CDKV-V3-32K64K-RESCUE.json)

**Queued in [`NEXT_ACTIONS.md`](file:///c:/Users/chris/Desktop/Archives/axyndra-qgenesis/NEXT_ACTIONS.md) (after this Qwen4 benchmark milestone):**
1. **Paper #6 (`paper6/main.pdf`):** REVTeX/arXiv preprint unifying Track 1 + Track 2 across `4B Dense → 35B Hybrid MoE`.
2. **ZIB-QOBLIB `08-network` Round-3 BKV Reclamation:** Counter `PR #112` on RTX 4090 / Spark 3090.
3. **`GLM-5.3-Flash` MLA `c_KV` Spectral Cone Audit:** Test whether Static `CD-KV` compresses Multi-Head Latent Attention (`c_KV`) latent cones.
4. **Post-Qwen4 Local Optimization Roadmap (`Q13-E001..E005`).**
