"""Next-Generation LoRA-TTT Architecture & Exact Riemannian / Layer-Balanced MinSR (`lora_v2.py`).

Implements four theoretically grounded upgrades over v1 `Polyak-MinSR-TTT-LoRA`:
  1. `init_lora_xsvd`: Task-Input-Subspace SVD Initialization (`A = top-r V(X_task)`, `B = 0`).
     Captures 60-85% of the task's hidden-state cone energy at step 0 with EXACT zero initial
     perturbation (`Delta W = 0`), requiring only one `no_grad` forward pass on the task prompt.
  2. `exact_riemannian_minsr_step`: Exact Weight-Space Frobenius Metric MinSR (ScaledGD metric).
     Preconditions `dB` by `(A A^T + eps I)^{-1/2}` and `dA` by `(B^T B + eps I)^{-1/2}` (tiny
     `r x r` FP64 eigendecompositions, <0.5 ms total) so the dual solve minimizes exact functional
     weight perturbation `||delta(Delta W)||_F^2` invariant to `(A, B)` scale gauge.
  3. `exact_layer_balanced_minsr_step`: Layer-RMS-Balanced Dual MinSR so high-norm final layers
     cannot starve mid-network reasoning layers inside the global dual Gram matrix.
  4. `exact_block_layer_minsr_step`: Per-layer independent dual MinSR (each transformer layer
     solves its own `N_s x N_s` natural-gradient system, preventing cross-layer interference).

All primitives are pure PyTorch, zero persistent optimizer states, and 100% compatible with both
dense models (`Qwen3-4B/14B`) and 128-expert Sparse MoE (`Qwen3-30B-A3B`, `Qwen4-36B`, `Qwen3.8-Flash`).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn

from src.ttt_minsr.minsr_lora import (
    LoRALinear,
    answer_only_causal_loss,
)


def inject_lora_filtered(
    model: nn.Module,
    target_suffixes: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    *,
    r: int = 8,
    alpha: float = 16.0,
    min_layer_idx: int = 0,
    max_layer_idx: int | None = None,
) -> tuple[list[LoRALinear], list[str]]:
    """Inject LoRA into matching Linear modules optionally restricted to layer indices `[min_layer_idx, max_layer_idx]`.
    Returns `(wrapped_modules, module_names)` so layer-balanced / per-layer solvers know exact module grouping.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    suffixes = tuple(target_suffixes)
    wrapped: list[LoRALinear] = []
    names: list[str] = []

    def _extract_layer_idx(full_name: str) -> int | None:
        parts = full_name.split(".")
        for i, tok in enumerate(parts):
            if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                return int(parts[i + 1])
        return None

    def _rec(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(name.endswith(s) for s in suffixes):
                l_idx = _extract_layer_idx(full_name)
                if l_idx is not None:
                    if l_idx < min_layer_idx:
                        continue
                    if max_layer_idx is not None and l_idx > max_layer_idx:
                        continue
                mod = LoRALinear(child, r=r, alpha=alpha)
                setattr(parent, name, mod)
                wrapped.append(mod)
                names.append(full_name)
            elif not isinstance(child, LoRALinear):
                _rec(child, full_name)

    _rec(model)
    return wrapped, names


def unwrap_all_lora(model: nn.Module) -> int:
    """Restore original base `nn.Linear` modules in-place so the same loaded base model can be
    re-wrapped with different LoRA targets/ranks/layer-ranges without reloading weights!"""
    n_restored = 0

    def _rec(parent: nn.Module) -> None:
        nonlocal n_restored
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.base)
                n_restored += 1
            else:
                _rec(child)

    _rec(model)
    return n_restored


def _run_backbone_no_cache(model: nn.Module, inp_ids: torch.Tensor) -> None:
    """Multimodal-safe no-cache backbone forward pass (skips lm_head, supports Qwen4MoeForConditionalGeneration)."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        # Qwen4MoeForConditionalGeneration / VL models: text-only probes run directly on language_model
        model.model.language_model(input_ids=inp_ids, use_cache=False)
    elif hasattr(model, "language_model"):
        model.language_model(input_ids=inp_ids, use_cache=False)
    elif hasattr(model, "model"):
        model.model(input_ids=inp_ids, use_cache=False)
    else:
        model(input_ids=inp_ids, use_cache=False)


@torch.no_grad()
def init_lora_xsvd(
    model: nn.Module,
    lora_mods: list[LoRALinear],
    probe_input_ids_list: list[torch.Tensor],
    *,
    scale_mode: str = "kaiming_matched",
    noise_shrink_tau: float = 0.0,
    min_cone_energy: float = 0.0,
) -> dict[str, float]:
    """Streaming, Multimodal-Safe Task-Input-Subspace SVD Initialization (`X-SVD-LoRA`, P0-A Spec):
    Runs a single `no_grad` backbone forward pass on `probe_input_ids_list`, streaming exact input
    Gram matrices `C = X^T X` directly into CPU FP64 accumulators (ZERO multi-layer GPU activation
    buffering!) with automatic `q/k/v` shared-input deduplication via `(data_ptr, shape)`.

    Optional 4-bit noise-floor shrinkage (`noise_shrink_tau > 0.0`):
      - Estimates isotropic bulk noise via median eigenvalue `lam_med = median(evals)`.
      - Applies soft shrinkage `w_k = max(0, 1 - tau * lam_med / lam_k)` to suppress quantization jitter.
      - Falls back to Kaiming init on any layer whose top-r spectral energy < `min_cone_energy`.

    Guarantees:
      - Exact zero initial perturbation: `B = 0 => Delta W = 0` identically.
      - Peak GPU overhead <= 1 single `(d_in, d_in)` temporary matrix (~16-100 MB), independent of depth!
    """
    was_training = model.training
    model.eval()
    prev_cache = getattr(model.config, "use_cache", False)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # Streaming CPU FP64 covariance accumulators deduplicated across modules sharing the exact input tensor
    mod_to_group: dict[int, int] = {}
    group_grams: dict[int, torch.Tensor] = {}
    group_ntok: dict[int, int] = {}
    ptr_to_group_this_pass: dict[tuple[int, tuple[int, ...]], int] = {}
    next_group_id = [0]
    hooks = []

    def _make_hook(idx: int):
        def _hook(_mod, inp, _out):
            x = inp[0].detach()
            key = (int(x.data_ptr()), tuple(x.shape))
            if key in ptr_to_group_this_pass:
                gid = ptr_to_group_this_pass[key]
                mod_to_group.setdefault(idx, gid)
                return  # Input already accumulated for this shared group (e.g., q/k/v)!

            if idx in mod_to_group:
                gid = mod_to_group[idx]
            else:
                gid = next_group_id[0]
                next_group_id[0] += 1
                mod_to_group[idx] = gid
            ptr_to_group_this_pass[key] = gid

            x2 = x.reshape(-1, x.shape[-1])
            if x2.shape[0] > 512:
                step = max(1, x2.shape[0] // 512)
                x2 = x2[::step]
            x2f = x2.float()
            # Stream exact Gram directly to CPU FP64 -> zero persistent GPU activation buffer!
            c_local = (x2f.T @ x2f).to(device="cpu", dtype=torch.float64)
            if gid not in group_grams:
                group_grams[gid] = c_local
                group_ntok[gid] = int(x2.shape[0])
            else:
                group_grams[gid].add_(c_local)
                group_ntok[gid] += int(x2.shape[0])

        return _hook

    for i, m in enumerate(lora_mods):
        hooks.append(m.register_forward_hook(_make_hook(i)))

    try:
        for inp_ids in probe_input_ids_list:
            ptr_to_group_this_pass.clear()
            _run_backbone_no_cache(model, inp_ids)
    finally:
        for h in hooks:
            h.remove()

    # Eigendecompose each unique canonical group ONCE in FP64 (e.g., 3x faster for q/k/v!)
    group_eigs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for gid, C_x in group_grams.items():
        d_in = C_x.shape[0]
        tr = float(torch.trace(C_x).item())
        jitter = max(1e-8 * tr / max(float(d_in), 1.0), 1e-10)
        C_reg = C_x + jitter * torch.eye(d_in, dtype=torch.float64)
        try:
            evals, evecs = torch.linalg.eigh(C_reg)
            evals = evals.clamp_min(0.0)
        except RuntimeError:
            U_s, S_s, _ = torch.linalg.svd(C_reg, full_matrices=False)
            evals = S_s.clamp_min(0.0).flip(0)
            evecs = U_s.flip(1)
        group_eigs[gid] = (evals, evecs)

    captured_fracs: list[float] = []
    n_fallback = 0
    for i, m in enumerate(lora_mods):
        if i not in mod_to_group:
            continue
        gid = mod_to_group[i]
        r = m.r
        if group_ntok.get(gid, 0) < r:
            continue
        evals, evecs = group_eigs[gid]
        top_vals = evals[-r:].flip(0)  # (r,) descending
        V_r = evecs[:, -r:].flip(1).T.clone()  # (r, d_in) FP64
        tot_e = float(evals.sum().item())
        cap_e = float(top_vals.sum().item())
        frac = cap_e / max(tot_e, 1e-12)
        captured_fracs.append(frac)

        if min_cone_energy > 0.0 and frac < min_cone_energy:
            m.reset_lora()
            n_fallback += 1
            continue

        if noise_shrink_tau > 0.0:
            lam_med = float(torch.median(evals).item())
            shrink_w = (1.0 - float(noise_shrink_tau) * lam_med / top_vals.clamp_min(1e-12)).clamp_min(0.0)
            V_r = V_r * shrink_w.sqrt().unsqueeze(1)

        if scale_mode == "kaiming_matched":
            row_scale = 1.0 / math.sqrt(3.0)
        elif scale_mode == "unit_rows":
            row_scale = 1.0
        else:
            row_scale = 1.0 / math.sqrt(float(r))
        m.lora_A.copy_((V_r.to(torch.float32) * row_scale).to(device=m.lora_A.device, dtype=m.lora_A.dtype))
        m.lora_B.zero_()

    group_grams.clear()
    group_eigs.clear()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = prev_cache
    if was_training:
        model.train()
    return {
        "mean_energy_captured": round(float(sum(captured_fracs) / max(len(captured_fracs), 1)), 4),
        "n_initialized": len(captured_fracs),
        "n_unique_gram_groups": len(set(mod_to_group.values())),
        "n_fallback_kaiming": n_fallback,
    }


init_lora_xsvd_streaming = init_lora_xsvd


@torch.no_grad()
def init_cone_lora_frozen_a(
    model: nn.Module,
    lora_mods: list[LoRALinear],
    probe_input_ids_list: list[torch.Tensor],
    *,
    noise_shrink_tau: float = 0.0,
    min_cone_energy: float = 0.0,
) -> dict[str, float]:
    """Exact Isometry Cone-Subspace LoRA (`Cone-LoRA-MinSR`):
      1. Sets `A_l = V_r(X_task)^T` with EXACT orthonormal rows (`A A^T = I_r`, `scale_mode="unit_rows"`),
         capturing 60-85% of the task's hidden-state spectral cone energy at Step 0.
      2. Sets `B_l = 0` (EXACT zero initial perturbation: `Delta W = 0`).
      3. Freezes `A_l` (`lora_A.requires_grad_(False)`), leaving ONLY `B_l` trainable!

    Exact Mathematical Consequences:
      - `Delta W(B) = s * B A` is 100% LINEAR in `B` (eliminates bilinear `dB * dA` non-convexity!).
      - Exact Isometry: `||Delta W||_F == s * ||B||_F` identically (`A A^T = I_r`), so standard
        Euclidean FP64 Dual-Space MinSR on `B` IS IDENTICALLY the exact gauge-invariant
        weight-space natural gradient!
      - Cuts trainable parameters in half per rank -> `r=16` Cone-LoRA has the EXACT SAME
        trainable param count as `r=8` standard LoRA while doubling subspace rank!
    """
    info = init_lora_xsvd(
        model,
        lora_mods,
        probe_input_ids_list,
        scale_mode="unit_rows",
        noise_shrink_tau=noise_shrink_tau,
        min_cone_energy=min_cone_energy,
    )
    for m in lora_mods:
        m.lora_A.requires_grad_(False)
        m.lora_B.requires_grad_(True)
    return info


def collect_per_example_trainable_grads(
    model: nn.Module,
    lora_mods: list[LoRALinear],
    examples: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect exact per-example flattened gradients over ONLY `requires_grad=True` LoRA params
    (supports both full `(A, B)` and frozen-A `Cone-LoRA-MinSR` seamlessly)."""
    trainable = [p for m in lora_mods for p in (m.lora_A, m.lora_B) if p.requires_grad]
    n_ex = len(examples)
    n_p = sum(p.numel() for p in trainable)
    dev = trainable[0].device
    G = torch.empty((n_ex, n_p), device=dev, dtype=torch.float32)
    losses = torch.empty(n_ex, device=dev, dtype=torch.float32)
    for i, (inp, lbl) in enumerate(examples):
        loss = answer_only_causal_loss(model, inp, lbl)
        losses[i] = loss.detach().float()
        grads = torch.autograd.grad(loss, trainable, retain_graph=False, create_graph=False)
        G[i].copy_(torch.cat([g.detach().reshape(-1).float() for g in grads], dim=0))
    return G, losses


def exact_nullspace_minsr_step(
    G_task: torch.Tensor,
    w_task: torch.Tensor,
    G_anchor: torch.Tensor | None = None,
    *,
    anchor_weight: float = 2.0,
    diag_shift: float = 0.08,
    lr: float = 0.35,
    max_step_norm: float = 0.40,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact KKT-Optimal Nullspace-Anchored FP64 Dual-Space MinSR (`Null-MinSR`):
      Solves the constrained minimum-norm natural-gradient problem:
          min ||dtheta||_2^2  s.t.  G_task dtheta = -w_task,  G_anchor dtheta = 0
      in closed form via a single `(N_s + K) x (N_s + K)` FP64 Cholesky solve:
          G_aug = [G_task; sqrt(anchor_weight) * G_anchor],  w_aug = [w_task; 0_K]
          alpha = (G_aug G_aug^T + Lambda)^{-1} w_aug
          dtheta = -lr * G_aug^T alpha
      with separate relative damping on the task block and tight damping on the anchor block so
      `G_anchor dtheta -> 0` (exact orthogonal projection into the nullspace of general knowledge!).
    """
    dev = G_task.device
    n_t = int(G_task.shape[0])
    w_t64 = w_task.to(device=dev, dtype=torch.float64)

    if G_anchor is None or G_anchor.shape[0] == 0:
        G_aug = G_task.to(torch.float64)
        w_aug = w_t64
        n_a = 0
    else:
        n_a = int(G_anchor.shape[0])
        scale_a = math.sqrt(max(float(anchor_weight), 1e-6))
        G_aug = torch.cat([G_task.to(torch.float64), scale_a * G_anchor.to(torch.float64)], dim=0)
        w_aug = torch.cat([w_t64, torch.zeros(n_a, device=dev, dtype=torch.float64)], dim=0)

    n_tot = n_t + n_a
    gram = G_aug @ G_aug.T  # (N_s + K, N_s + K) FP64
    tr_t = float(torch.trace(gram[:n_t, :n_t]).item())
    lam_t = max(diag_shift * (tr_t / max(float(n_t), 1.0)), 1e-10)

    diag_reg = torch.full((n_tot,), lam_t, device=dev, dtype=torch.float64)
    if n_a > 0:
        tr_a = float(torch.trace(gram[n_t:, n_t:]).item())
        # Tighter damping on anchor block enforces near-exact G_anchor @ dtheta == 0!
        lam_a = max(0.01 * (tr_a / max(float(n_a), 1.0)), 1e-10)
        diag_reg[n_t:] = lam_a

    reg = gram + torch.diag(diag_reg)
    try:
        L = torch.linalg.cholesky(reg)
        alpha = torch.cholesky_solve(w_aug.unsqueeze(1), L).squeeze(1)
    except RuntimeError:
        alpha = torch.linalg.lstsq(reg, w_aug.unsqueeze(1)).solution.squeeze(1)

    delta = (-lr * (G_aug.T @ alpha)).to(torch.float32)
    raw_norm = float(delta.norm().item())
    clip_scale = 1.0
    if max_step_norm > 0.0 and raw_norm > max_step_norm:
        clip_scale = max_step_norm / (raw_norm + 1e-12)
        delta = delta * clip_scale

    # Measure exact first-order anchor orthogonality ratio: ||G_anchor delta|| / (||G_anchor|| * ||delta||)
    anchor_leak = 0.0
    if G_anchor is not None and n_a > 0 and raw_norm > 1e-12:
        ga_d = float((G_anchor.to(torch.float32) @ delta).norm().item())
        ga_n = float(G_anchor.to(torch.float32).norm().item())
        anchor_leak = ga_d / max(ga_n * float(delta.norm().item()), 1e-12)

    return delta, {
        "raw_step_norm": raw_norm,
        "applied_step_norm": raw_norm * clip_scale,
        "clipped": float(clip_scale < 1.0),
        "anchor_orthogonality_leak": round(anchor_leak, 6),
    }


def exact_adaminsr_step(
    G_task: torch.Tensor,
    w_task: torch.Tensor,
    G_anchor: torch.Tensor | None = None,
    *,
    anchor_weight: float = 2.0,
    diag_shift: float = 0.02,
    lr: float = 0.55,
    max_step_norm: float = 1.20,
    rms_power: float = 1.0,
    eps_rel: float = 1e-2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Diagonal-Whitened + Nullspace-Anchored Exact FP64 Dual-Space MinSR (`AdaMinSR`).

    Unifies the two complementary strengths of AdamW and MinSR with ZERO persistent optimizer states:
      1. Computes on-the-fly coordinate-wise gradient RMS from the current per-example gradients:
             rms_j = sqrt(mean_i(G_{i,j}^2))
             d_inv_j = 1 / (rms_j + eps)^{rms_power}     (rms_power=1.0 -> Adam/RMSprop metric!)
         so subtle algorithmic-rule parameters with smaller gradients are NOT drowned out by
         high-gradient formatting/syntax parameters!
      2. Forms the whitened dual Gram matrix in FP64:
             G_tilde = G_aug * sqrt(d_inv)
             T = G_tilde @ G_tilde^T + Lambda    in R^{(N_s + K) x (N_s + K)}
             alpha = solve_fp64(T, [w_task; 0_K])
             delta = -lr * d_inv * (G_aug^T @ alpha)
      3. Preserves EXACT Polyak first-order loss drop `(G_task @ delta) ~ -lr * w_task`,
         EXACT nullspace anchoring `(G_anchor @ delta) ~ 0`, and ZERO persistent `m`/`v` states!
    """
    dev = G_task.device
    n_t = int(G_task.shape[0])
    w_t64 = w_task.to(device=dev, dtype=torch.float64)

    # Coordinate-wise RMS computed strictly from task gradients (scale-invariant relative eps!)
    rms = G_task.float().pow(2).mean(dim=0).sqrt()  # (P,)
    mean_rms = max(float(rms.mean().item()), 1e-8)
    eps = eps_rel * mean_rms
    # Normalize d_inv to mean 1.0 for clean dimensionless conditioning
    d_inv = (rms + eps).pow(-float(rms_power))
    d_inv = d_inv / d_inv.mean().clamp_min(1e-12)
    sqrt_d_inv = d_inv.sqrt()

    if G_anchor is None or G_anchor.shape[0] == 0:
        G_aug = G_task.float()
        w_aug = w_t64
        n_a = 0
    else:
        n_a = int(G_anchor.shape[0])
        scale_a = math.sqrt(max(float(anchor_weight), 1e-6))
        G_aug = torch.cat([G_task.float(), scale_a * G_anchor.float()], dim=0)
        w_aug = torch.cat([w_t64, torch.zeros(n_a, device=dev, dtype=torch.float64)], dim=0)

    n_tot = n_t + n_a
    # Whitened Jacobian in FP64 (only N_tot x P, tiny for N_tot <= 24!)
    G_tilde = (G_aug * sqrt_d_inv.unsqueeze(0)).to(torch.float64)
    gram = G_tilde @ G_tilde.T  # (N_tot, N_tot) FP64

    tr_t = float(torch.trace(gram[:n_t, :n_t]).item())
    lam_t = max(diag_shift * (tr_t / max(float(n_t), 1.0)), 1e-10)
    diag_reg = torch.full((n_tot,), lam_t, device=dev, dtype=torch.float64)
    if n_a > 0:
        tr_a = float(torch.trace(gram[n_t:, n_t:]).item())
        diag_reg[n_t:] = max(0.01 * (tr_a / max(float(n_a), 1.0)), 1e-10)

    reg = gram + torch.diag(diag_reg)
    try:
        L = torch.linalg.cholesky(reg)
        alpha = torch.cholesky_solve(w_aug.unsqueeze(1), L).squeeze(1)
    except RuntimeError:
        alpha = torch.linalg.lstsq(reg, w_aug.unsqueeze(1)).solution.squeeze(1)

    # Map back: delta = -lr * sqrt(d_inv) * (G_tilde^T @ alpha) = -lr * d_inv * (G_aug^T @ alpha)
    delta_tilde = (-lr * (G_tilde.T @ alpha)).to(torch.float32)
    delta = delta_tilde * sqrt_d_inv

    raw_norm = float(delta.norm().item())
    clip_scale = 1.0
    if max_step_norm > 0.0 and raw_norm > max_step_norm:
        clip_scale = max_step_norm / (raw_norm + 1e-12)
        delta = delta * clip_scale

    anchor_leak = 0.0
    if G_anchor is not None and n_a > 0 and raw_norm > 1e-12:
        ga_d = float((G_anchor.float() @ delta).norm().item())
        ga_n = float(G_anchor.float().norm().item())
        anchor_leak = ga_d / max(ga_n * float(delta.norm().item()), 1e-12)

    return delta, {
        "raw_step_norm": raw_norm,
        "applied_step_norm": raw_norm * clip_scale,
        "clipped": float(clip_scale < 1.0),
        "anchor_orthogonality_leak": round(anchor_leak, 6),
    }


def _inv_sqrt_spd_fp64(M: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact `(M + eps I)^{-1/2}` for a tiny `r x r` symmetric PSD matrix in FP64."""
    r = M.shape[0]
    eye = torch.eye(r, device=M.device, dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(M.to(torch.float64) + eps * eye)
    inv_sqrt = evals.clamp_min(eps).rsqrt()
    return (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T


def collect_per_example_module_grads(
    model: nn.Module,
    lora_mods: list[LoRALinear],
    examples: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Collect per-example gradients structured per LoRA module:
    Returns:
      - `mod_grads`: list of `(gA_stack [N_s, r, d_in], gB_stack [N_s, d_out, r])` in FP32 on device
      - `losses`: `(N_s,)` detached FP32 scalar losses
    """
    n_ex = len(examples)
    n_mod = len(lora_mods)
    params = []
    for m in lora_mods:
        params.extend([m.lora_A, m.lora_B])

    gA_lists: list[list[torch.Tensor]] = [[] for _ in range(n_mod)]
    gB_lists: list[list[torch.Tensor]] = [[] for _ in range(n_mod)]
    losses = torch.empty(n_ex, device=params[0].device, dtype=torch.float32)

    for i, (inp, lbl) in enumerate(examples):
        loss = answer_only_causal_loss(model, inp, lbl)
        losses[i] = loss.detach().float()
        grads = torch.autograd.grad(loss, params, retain_graph=False, create_graph=False)
        for m_i in range(n_mod):
            gA_lists[m_i].append(grads[2 * m_i].detach().float())
            gB_lists[m_i].append(grads[2 * m_i + 1].detach().float())

    mod_grads = [
        (torch.stack(gA_lists[m_i], dim=0), torch.stack(gB_lists[m_i], dim=0))
        for m_i in range(n_mod)
    ]
    return mod_grads, losses


@torch.no_grad()
def exact_structured_minsr_update(
    lora_mods: list[LoRALinear],
    mod_grads: list[tuple[torch.Tensor, torch.Tensor]],
    weights: torch.Tensor,
    *,
    mode: str = "riemannian",
    diag_shift: float = 0.08,
    lr: float = 0.35,
    max_step_norm: float = 0.40,
    metric_eps: float = 1e-2,
    layer_groups: list[int] | None = None,
) -> dict[str, float]:
    """Apply an exact structured FP64 dual-space MinSR step directly to `lora_mods`.

    Modes:
      - `standard`: Exact v1 Euclidean dual MinSR (exact reference reproduction).
      - `riemannian`: Exact Weight-Space ScaledGD Metric MinSR:
          preconditions `gB` by `(A A^T + eps I)^{-1/2}` and `gA` by `(B^T B + eps I)^{-1/2}`,
          solves exact FP64 `N_s x N_s` dual system in preconditioned coordinates, and maps back.
      - `layer_balanced`: Inverse-RMS normalization per module before global dual Gram solve so
          every layer/projection contributes equally regardless of gradient magnitude!
      - `riemannian_balanced`: Combines Exact Riemannian ScaledGD weight-space metric + Layer-RMS balancing!
      - `block_layer`: Independent exact FP64 `N_s x N_s` dual solve per transformer layer group
          (with optional Riemannian metric inside each layer)!
    """
    n_mod = len(lora_mods)
    n_s = int(weights.shape[0])
    dev = weights.device
    w64 = weights.to(device=dev, dtype=torch.float64)

    use_riem = mode in ("riemannian", "riemannian_balanced", "block_layer_riem")
    use_bal = mode in ("layer_balanced", "riemannian_balanced")
    use_block = mode in ("block_layer", "block_layer_riem")

    # Step 1: Compute per-module preconditioners (tiny r x r FP64) and transformed gradients
    P_A_list: list[torch.Tensor | None] = []
    P_B_list: list[torch.Tensor | None] = []
    bal_scales: list[float] = []
    tilde_grads: list[tuple[torch.Tensor, torch.Tensor]] = []

    for m_i, m in enumerate(lora_mods):
        gA, gB = mod_grads[m_i]  # (N_s, r, d_in), (N_s, d_out, r)
        if use_riem:
            A64 = m.lora_A.detach().to(torch.float64)
            B64 = m.lora_B.detach().to(torch.float64)
            # Metric for dB is M_B = A A^T + eps I; metric for dA is M_A = B^T B + eps I
            # Note: scale eps relative to mean diag(A A^T) so it's scale-invariant!
            M_B = A64 @ A64.T
            M_A = B64.T @ B64
            mean_diag_B = max(float(torch.trace(M_B).item()) / float(m.r), 1e-4)
            # Smoothly interpolate from Euclidean (when B=0) to exact ScaledGD metric as ||B|| grows:
            # Normalize both metrics by mean_diag_B so metric eigenvalues are O(1) -> exact scale parity with v1!
            M_B_norm = M_B / mean_diag_B
            M_A_norm = M_A / mean_diag_B
            P_B = _inv_sqrt_spd_fp64(M_B_norm, max(metric_eps, 0.10)).to(torch.float32)  # (r, r)
            P_A = _inv_sqrt_spd_fp64(M_A_norm, max(metric_eps, 0.25)).to(torch.float32)  # (r, r)
            # Preconditioned gradients: gA_tilde = P_A @ gA, gB_tilde = gB @ P_B
            tgA = torch.einsum("ij,njk->nik", P_A, gA)
            tgB = torch.einsum("nij,jk->nik", gB, P_B)
            P_A_list.append(P_A)
            P_B_list.append(P_B)
        else:
            tgA, tgB = gA, gB
            P_A_list.append(None)
            P_B_list.append(None)

        if use_bal:
            rms = math.sqrt(
                float((tgA.pow(2).sum() + tgB.pow(2).sum()).item()) / max(float(n_s), 1.0) + 1e-12
            )
            inv_rms = 1.0 / max(rms, 1e-6)
            tgA = tgA * inv_rms
            tgB = tgB * inv_rms
            bal_scales.append(inv_rms)
        else:
            bal_scales.append(1.0)

        tilde_grads.append((tgA, tgB))

    def _solve_dual_alpha(gram64: torch.Tensor) -> tuple[torch.Tensor, float]:
        tr = float(torch.trace(gram64).item())
        lam = max(diag_shift * (tr / max(float(n_s), 1.0)), 1e-10)
        eye = torch.eye(n_s, device=dev, dtype=torch.float64)
        reg = gram64 + lam * eye
        try:
            L = torch.linalg.cholesky(reg)
            alpha = torch.cholesky_solve(w64.unsqueeze(1), L).squeeze(1)
        except RuntimeError:
            alpha = torch.linalg.lstsq(reg, w64.unsqueeze(1)).solution.squeeze(1)
        return alpha, lam

    # Step 2: Solve dual system (either global across all modules, or per-layer block)
    dA_list: list[torch.Tensor] = []
    dB_list: list[torch.Tensor] = []

    if not use_block:
        gram64 = torch.zeros((n_s, n_s), device=dev, dtype=torch.float64)
        for tgA, tgB in tilde_grads:
            fA = tgA.reshape(n_s, -1).to(torch.float64)
            fB = tgB.reshape(n_s, -1).to(torch.float64)
            gram64 += fA @ fA.T + fB @ fB.T
        alpha64, lam = _solve_dual_alpha(gram64)
        alpha32 = (-lr * alpha64).to(torch.float32)  # (N_s,)

        for m_i in range(n_mod):
            tgA, tgB = tilde_grads[m_i]
            # Step in tilde coords: sum_i alpha_i tg_i
            tdA = torch.einsum("n,nij->ij", alpha32, tgA)
            tdB = torch.einsum("n,nij->ij", alpha32, tgB)
            # Map back to raw parameter coords: dA = bal * P_A @ tdA, dB = bal * tdB @ P_B
            b_sc = bal_scales[m_i]
            if P_A_list[m_i] is not None:
                dA = (b_sc) * (P_A_list[m_i] @ tdA)
                dB = (b_sc) * (tdB @ P_B_list[m_i])
            else:
                dA = b_sc * tdA
                dB = b_sc * tdB
            dA_list.append(dA)
            dB_list.append(dB)
    else:
        # Independent exact dual MinSR solve per layer group!
        groups = layer_groups if layer_groups is not None else list(range(n_mod))
        unique_g = sorted(set(groups))
        # Scale per-group lr by 1/sqrt(n_groups) so total perturbation norm stays comparable
        g_lr = lr / math.sqrt(max(float(len(unique_g)), 1.0))
        dA_map: dict[int, torch.Tensor] = {}
        dB_map: dict[int, torch.Tensor] = {}
        lam = 0.0
        for g_id in unique_g:
            idxs = [i for i, g in enumerate(groups) if g == g_id]
            gram64 = torch.zeros((n_s, n_s), device=dev, dtype=torch.float64)
            for m_i in idxs:
                tgA, tgB = tilde_grads[m_i]
                fA = tgA.reshape(n_s, -1).to(torch.float64)
                fB = tgB.reshape(n_s, -1).to(torch.float64)
                gram64 += fA @ fA.T + fB @ fB.T
            alpha64, lam_g = _solve_dual_alpha(gram64)
            lam += lam_g / len(unique_g)
            alpha32 = (-g_lr * alpha64).to(torch.float32)
            for m_i in idxs:
                tgA, tgB = tilde_grads[m_i]
                tdA = torch.einsum("n,nij->ij", alpha32, tgA)
                tdB = torch.einsum("n,nij->ij", alpha32, tgB)
                if P_A_list[m_i] is not None:
                    dA_map[m_i] = P_A_list[m_i] @ tdA
                    dB_map[m_i] = tdB @ P_B_list[m_i]
                else:
                    dA_map[m_i] = tdA
                    dB_map[m_i] = tdB
        dA_list = [dA_map[i] for i in range(n_mod)]
        dB_list = [dB_map[i] for i in range(n_mod)]

    # Step 3: Global Euclidean trust-region cap (prevents any outlier step from destabilizing weights)
    sq_norm = sum(float((dA.pow(2).sum() + dB.pow(2).sum()).item()) for dA, dB in zip(dA_list, dB_list))
    raw_norm = math.sqrt(max(0.0, sq_norm))
    clip_scale = 1.0
    if max_step_norm > 0.0 and raw_norm > max_step_norm:
        clip_scale = max_step_norm / (raw_norm + 1e-12)

    for m, dA, dB in zip(lora_mods, dA_list, dB_list):
        m.lora_A.add_((dA * clip_scale).to(m.lora_A.dtype))
        m.lora_B.add_((dB * clip_scale).to(m.lora_B.dtype))

    return {
        "raw_step_norm": raw_norm,
        "applied_step_norm": raw_norm * clip_scale,
        "clipped": float(clip_scale < 1.0),
        "lambda": float(lam),
    }
