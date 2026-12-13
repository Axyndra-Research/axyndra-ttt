"""Qwen4-35B-A3B Hybrid Sparse-MoE Adaptation Layer for Track 1 (Q11 LoRA-TTT) & Track 2 (Q12 Static CD-KV).

Designed specifically for Qwen4's hybrid architecture (`Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM`):
  - 40 layers total: 30 `linear_attention` (Gated DeltaNet) + 10 `full_attention` (QSA, `num_kv_heads=2, head_dim=256`).
  - 256 routed MoE experts per layer (left 100% frozen, whether FP8, NF4, or BF16!).
  - Vision encoder (`model.visual`), QSA sparse indexer (`indexer`), and MTP heads left 100% frozen.

Provides:
  1. `inject_qwen4_hybrid_lora(...)`: Exact name-matched LoRA injection strictly inside the text backbone's
     BF16 shared attention + Gated DeltaNet projections (~5.65M params at r=8, ZERO optimizer states!).
  2. `calibrate_qwen4_static_cone_basis(...)`: One-time offline static cone calibration + spectral cone audit
     strictly across Qwen4's 10 `full_attention` (`DynamicCompressedLayer`) KV layers.
  3. `clone_and_compress_qwen4_cache(...)`: Preserves all 30 `LinearAttentionLayer` recurrent/conv states
     bit-identically while compressing the 10 `full_attention` KV caches with Zero-SVD Static `CD-KV` / `KIVI` / `RTN`.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from experiments.q12_e002_static_cone_kv_cache import compress_tensor_v2
from src.ttt_minsr.minsr_lora import LoRALinear

QWEN4_FULL_ATTN_PROJS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
QWEN4_LINEAR_ATTN_PROJS = frozenset({"in_proj_qkv", "out_proj"})
QWEN4_HYBRID_ATTN_PROJS = QWEN4_FULL_ATTN_PROJS | QWEN4_LINEAR_ATTN_PROJS
QWEN4_EXCLUDED_PARENTS = frozenset({"visual", "indexer", "mtp", "experts", "shared_expert", "ple"})


def get_qwen4_text_backbone(model: nn.Module) -> nn.Module:
    """Return the text backbone (`language_model` for VL models, `model` for CausalLM)."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model"):
        return model.model
    return model


def enable_qwen4_safe_fp8_backward() -> bool:
    """Patch Qwen4's `Qwen4MoeTextQSAIndexer.forward` to avoid Blackwell `sm_121`
    `cublasSgemmStridedBatched(strideb=0)` `CUBLAS_STATUS_INTERNAL_ERROR` during
    gradient-checkpointing recomputation.

    Replaces the 4D broadcast matmul `(B, T, H, D) @ (B, 1, D, G)` with an exact
    2D/3D `torch.bmm` `(B, T*H, D) @ (B, D, G)` inside `torch.no_grad()` (valid
    because the QSA indexer outputs discrete integer top-k indices with zero gradient).
    """
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod

        if getattr(q4_mod.Qwen4MoeTextQSAIndexer, "_qgenesis_bmm_patched", False):
            return True

        def _safe_indexer_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            cache: Any = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            with torch.no_grad():
                batch_size, seq_length, _ = hidden_states.shape
                hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
                group_size = self.compress_ratio
                tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None

                cos, sin = position_embeddings
                qk = self.index_qk_proj(hidden_states)
                q, k = torch.split(
                    qk,
                    [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
                    dim=-1,
                )

                q = self.q_layernorm(q.reshape(*hidden_shape))
                q = q4_mod.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
                k = k.reshape(*hidden_shape).squeeze(2)

                rope_dim = cos.shape[-1]
                states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
                groups, tail = q4_mod.prepare_compression_groups(
                    states, attention_mask, group_size=group_size, tail=tail, **kwargs
                )
                keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)

                k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
                k = q4_mod.apply_rotary_pos_emb(
                    k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
                ).squeeze(2)

                if cache is not None:
                    k = cache.update_compressed_states(
                        k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
                    )

                # Exact replacement for broadcast `torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))`
                # Avoids cublasSgemmStridedBatched(strideb=0) fault on Blackwell sm_121!
                q_2d = q.float().reshape(batch_size, seq_length * self.index_n_heads, self.index_head_dim).contiguous()
                k_t = k.float().transpose(-1, -2).contiguous()
                scores = torch.bmm(q_2d, k_t).reshape(batch_size, seq_length, self.index_n_heads, -1)
                scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)

                return q4_mod.select_compression_indices(
                    scores, attention_mask, self.token_budget, group_size=group_size, **kwargs
                )

        q4_mod.Qwen4MoeTextQSAIndexer.forward = _safe_indexer_forward
        q4_mod.Qwen4MoeTextQSAIndexer._qgenesis_bmm_patched = True
        return True
    except Exception:
        return False


def inject_qwen4_hybrid_lora(
    model: nn.Module,
    *,
    mode: str = "hybrid_attn",
    r: int = 8,
    alpha: float = 16.0,
) -> tuple[list[LoRALinear], list[str]]:
    """Freeze all base weights and inject exact-name-matched LoRA strictly on Qwen4 shared attention layers.

    Args:
      mode:
        - "hybrid_attn": wraps both 10 `full_attention` (`q/k/v/o_proj`) AND 30 `linear_attention`
          (`in_proj_qkv`, `out_proj`) BF16 projections (~5.65M params at r=8).
        - "full_attn_only": wraps only the 10 `full_attention` (`q/k/v/o_proj`) projections (~1.72M params).
    """
    enable_qwen4_safe_fp8_backward()
    for p in model.parameters():
        p.requires_grad_(False)

    if mode == "hybrid_attn":
        target_names = QWEN4_HYBRID_ATTN_PROJS
    elif mode == "full_attn_only":
        target_names = QWEN4_FULL_ATTN_PROJS
    else:
        raise ValueError(f"Unknown Qwen4 LoRA mode: {mode!r}")

    backbone = get_qwen4_text_backbone(model)
    wrapped: list[LoRALinear] = []
    names: list[str] = []

    def _recurse(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            if child_name in QWEN4_EXCLUDED_PARENTS:
                continue
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and child_name in target_names:
                lora_mod = LoRALinear(child, r=r, alpha=alpha)
                setattr(parent, child_name, lora_mod)
                wrapped.append(lora_mod)
                names.append(full_name)
            elif not isinstance(child, LoRALinear):
                _recurse(child, full_name)

    _recurse(backbone, "")
    return wrapped, names


def _is_full_attn_cache_layer(layer_obj: Any) -> bool:
    return getattr(layer_obj, "keys", None) is not None and getattr(layer_obj, "values", None) is not None


@torch.no_grad()
def calibrate_qwen4_static_cone_basis(
    model: nn.Module,
    calib_passages: list[torch.Tensor],
    *,
    max_rank: int = 16,
    sink_tokens: int = 4,
    rope_dim: int | None = None,
) -> tuple[dict[str, dict[int, dict[str, torch.Tensor]]], dict[str, Any]]:
    """Calibrate ONE universal static cone basis strictly on Qwen4's full-attention KV layers,
    including both full-dim `(mu, U)` (v2 compat) and RoPE-split position-invariant NoPE
    `(mu_nope, U_nope)` on `K[..., rope_dim:]` (CD-KV v3), plus a full spectral-cone audit."""
    acc_k: dict[int, list[torch.Tensor]] = {}
    acc_v: dict[int, list[torch.Tensor]] = {}
    full_attn_indices: list[int] = []

    # Infer partial rotary dim from model config (Qwen4-35B: head_dim=256, partial_rotary_factor=0.25 -> 64)
    if rope_dim is None:
        tcfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        hd = getattr(tcfg, "head_dim", None)
        prf = getattr(tcfg, "partial_rotary_factor", None)
        if prf is None:
            rp = getattr(tcfg, "rope_parameters", None)
            if isinstance(rp, dict):
                prf = rp.get("partial_rotary_factor")
        if hd is not None and prf is not None and 0.0 < float(prf) < 1.0:
            rope_dim = int(round(int(hd) * float(prf)))
        else:
            rope_dim = 0

    for ctx in calib_passages:
        out = model(input_ids=ctx, use_cache=True)
        pkv = out.past_key_values
        for l_idx, lay in enumerate(pkv.layers):
            if _is_full_attn_cache_layer(lay):
                if l_idx not in acc_k:
                    acc_k[l_idx] = []
                    acc_v[l_idx] = []
                    full_attn_indices.append(l_idx)
                acc_k[l_idx].append(lay.keys[0, :, sink_tokens:, :].float().cpu())
                acc_v[l_idx].append(lay.values[0, :, sink_tokens:, :].float().cpu())
        del out, pkv
        torch.cuda.empty_cache()

    dev = next(model.parameters()).device
    basis: dict[str, dict[int, dict[str, torch.Tensor]]] = {"key": {}, "value": {}}
    audit_stats: dict[str, list[float]] = {
        "k_mean_cos": [], "v_mean_cos": [],
        "k_r1": [], "k_r4": [], "k_r8": [], "k_r16": [], "k_eff_rank": [],
        "v_r1": [], "v_r4": [], "v_r8": [], "v_r16": [], "v_eff_rank": [],
        "k_rope_mean_cos": [], "k_nope_mean_cos": [],
        "k_nope_r1": [], "k_nope_r8": [], "k_nope_r16": [], "k_nope_eff_rank": [],
    }

    def _fit_cone(X_sub: torch.Tensor, r_max: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        H_s, _T_s, D_s = X_sub.shape
        Xn = X_sub / X_sub.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        m_cos = float((Xn.mean(dim=1).pow(2).sum(dim=-1)).mean().item())
        mu_s = X_sub.mean(dim=1, keepdim=True)
        Xc = X_sub - mu_s
        cov = torch.bmm(Xc.transpose(1, 2), Xc)
        evals, evecs = torch.linalg.eigh(cov)
        r_use = min(r_max, D_s)
        U_s = evecs[:, :, -r_use:].flip(-1)
        ev_pos = evals.clamp_min(0.0)
        ev_desc = ev_pos.flip(-1)
        tot = ev_pos.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = ev_pos / tot
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
        e_rank = float(ent.exp().mean().item())
        cov_unc = torch.bmm(X_sub.transpose(1, 2), X_sub)
        ev_unc = torch.linalg.eigvalsh(cov_unc).clamp_min(0.0).flip(-1)
        stats = {
            "mean_cos": m_cos,
            "r1": float((ev_unc[:, 0] / ev_unc.sum(dim=-1).clamp_min(1e-12)).mean().item()),
            "r4": float((ev_desc[:, : min(4, D_s)].sum(dim=-1) / tot.squeeze(-1)).mean().item()),
            "r8": float((ev_desc[:, : min(8, D_s)].sum(dim=-1) / tot.squeeze(-1)).mean().item()),
            "r16": float((ev_desc[:, : min(16, D_s)].sum(dim=-1) / tot.squeeze(-1)).mean().item()),
            "eff_rank": e_rank,
        }
        return mu_s, U_s, stats

    head_dim_seen = 0
    num_kv_heads_seen = 0
    eff_rope_dim = 0
    for l_idx in sorted(full_attn_indices):
        for kind, acc_map in (("key", acc_k), ("value", acc_v)):
            X = torch.cat(acc_map[l_idx], dim=1)  # (H, T_calib, D) on CPU
            num_kv_heads_seen, _T, head_dim_seen = X.shape
            mu, U, st = _fit_cone(X, max_rank)

            pfx = "k" if kind == "key" else "v"
            audit_stats[f"{pfx}_mean_cos"].append(st["mean_cos"])
            audit_stats[f"{pfx}_r1"].append(st["r1"])
            audit_stats[f"{pfx}_r4"].append(st["r4"])
            audit_stats[f"{pfx}_r8"].append(st["r8"])
            audit_stats[f"{pfx}_r16"].append(st["r16"])
            audit_stats[f"{pfx}_eff_rank"].append(st["eff_rank"])

            entry: dict[str, Any] = {
                "mu": mu.to(dev),
                "U": U.to(dev),
                "frac_r4": st["r4"],
                "frac_r8": st["r8"],
                "frac_r16": st["r16"],
            }

            if kind == "key" and 0 < rope_dim < head_dim_seen:
                eff_rope_dim = rope_dim
                _, _, st_rope = _fit_cone(X[:, :, :rope_dim], min(max_rank, rope_dim))
                mu_nope, U_nope, st_nope = _fit_cone(X[:, :, rope_dim:], max_rank)
                audit_stats["k_rope_mean_cos"].append(st_rope["mean_cos"])
                audit_stats["k_nope_mean_cos"].append(st_nope["mean_cos"])
                audit_stats["k_nope_r1"].append(st_nope["r1"])
                audit_stats["k_nope_r8"].append(st_nope["r8"])
                audit_stats["k_nope_r16"].append(st_nope["r16"])
                audit_stats["k_nope_eff_rank"].append(st_nope["eff_rank"])
                entry["rope_dim"] = int(rope_dim)
                entry["mu_nope"] = mu_nope.to(dev)
                entry["U_nope"] = U_nope.to(dev)
                entry["frac_nope_r8"] = st_nope["r8"]
                entry["frac_nope_r16"] = st_nope["r16"]

            basis[kind][l_idx] = entry

    audit = {
        "n_full_attn_layers": len(full_attn_indices),
        "full_attn_layer_indices": sorted(full_attn_indices),
        "head_dim": int(head_dim_seen),
        "num_kv_heads": int(num_kv_heads_seen),
        "rope_dim": int(eff_rope_dim),
        "nope_dim": int(head_dim_seen - eff_rope_dim) if eff_rope_dim > 0 else 0,
        **{k: round(float(np.mean(v)), 4) for k, v in audit_stats.items() if v},
    }
    return basis, audit


def _quant_dequant_group128_clipped(
    x: torch.Tensor,
    *,
    n_levels: int,
    is_key: bool,
    group_size: int = 128,
    clip_mode: str = "minmax",
) -> torch.Tensor:
    """Group-128 asymmetric KIVI quant/dequant with optional +0.00-bit MSE-optimal outlier clipping.

    Args:
      x: `(B, H, T, D)` float32 tensor.
      is_key: True -> per-channel along group tokens (KIVI Key); False -> per-token across channels (KIVI Value).
      clip_mode: `"minmax"` (raw amin/amax), `"alpha_085"` (0.85x midpoint-centered clipping), `"p99"` (1%/99% quantiles).
    """
    B, H, T, D = x.shape
    if T == 0 or D == 0 or n_levels <= 1:
        return x
    max_q = float(n_levels - 1)

    if is_key:
        # Per-channel over groups of `group_size` tokens
        pad = (group_size - (T % group_size)) % group_size
        x_in = torch.cat([x, x[:, :, -1:, :].expand(B, H, pad, D)], dim=2) if pad else x
        n_grp = x_in.shape[2] // group_size
        xg = x_in.reshape(B, H, n_grp, group_size, D)
        if clip_mode == "p99":
            lo = torch.quantile(xg, 0.01, dim=3, keepdim=True)
            hi = torch.quantile(xg, 0.99, dim=3, keepdim=True)
        else:
            lo = xg.amin(dim=3, keepdim=True)
            hi = xg.amax(dim=3, keepdim=True)
            if clip_mode == "alpha_085":
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * 0.85
                lo, hi = mid - half, mid + half
            elif clip_mode != "minmax":
                raise ValueError(f"Unknown clip_mode: {clip_mode!r}")
        scale = (hi - lo).clamp_min(1e-8) / max_q
        q = torch.round((xg.clamp(lo, hi) - lo) / scale).clamp(0.0, max_q)
        deq = (q * scale + lo).reshape(B, H, n_grp * group_size, D)
        return deq[:, :, :T, :]
    else:
        # Per-token over groups of `group_size` channels (or full D if D <= group_size)
        g = min(group_size, D)
        pad = (g - (D % g)) % g
        x_in = torch.cat([x, x[:, :, :, -1:].expand(B, H, T, pad)], dim=3) if pad else x
        n_grp = x_in.shape[3] // g
        xg = x_in.reshape(B, H, T, n_grp, g)
        if clip_mode == "p99":
            lo = torch.quantile(xg, 0.01, dim=4, keepdim=True)
            hi = torch.quantile(xg, 0.99, dim=4, keepdim=True)
        else:
            lo = xg.amin(dim=4, keepdim=True)
            hi = xg.amax(dim=4, keepdim=True)
            if clip_mode == "alpha_085":
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * 0.85
                lo, hi = mid - half, mid + half
            elif clip_mode != "minmax":
                raise ValueError(f"Unknown clip_mode: {clip_mode!r}")
        scale = (hi - lo).clamp_min(1e-8) / max_q
        q = torch.round((xg.clamp(lo, hi) - lo) / scale).clamp(0.0, max_q)
        deq = (q * scale + lo).reshape(B, H, T, n_grp * g)
        return deq[:, :, :, :D]


@torch.no_grad()
def compress_tensor_cdkv_v3(
    x: torch.Tensor,
    *,
    is_key: bool,
    n_levels: int,
    static_entry: dict[str, Any] | None,
    rope_split: bool = True,
    rank: int = 16,
    clip_mode: str = "alpha_085",
    sink_tokens: int = 4,
    recent_window: int = 128,
    group_size: int = 128,
) -> tuple[torch.Tensor, float]:
    """Zero-SVD Streaming Static `CD-KV v3` quant/dequant with exact effective bit accounting.

    Combines:
      1. RoPE-Split Static `CD-KV`: applies static cone debiasing strictly to position-invariant
         NoPE key channels `[rope_dim:D]`, leaving RoPE channels `[0:rope_dim]` on pure per-channel KIVI.
      2. Proportional cone rank (`rank=16` on `head_dim=256`).
      3. MSE-optimal ternary clipping (`clip_mode="alpha_085"` or `"p99"`, `+0.00` bits).
      4. Sliding BF16 recent window (`recent_window=128` trailing tokens + `sink_tokens=4` initial tokens).
    """
    if n_levels <= 0:
        return x.clone(), 16.0
    orig_dtype = x.dtype
    B, H, T, D = x.shape
    n_keep_front = min(sink_tokens, T)
    n_keep_back = min(recent_window, max(0, T - n_keep_front))
    t_mid = T - n_keep_front - n_keep_back
    if t_mid <= 0:
        return x.clone(), 16.0

    xf = x.float()
    front = xf[:, :, :n_keep_front, :]
    mid = xf[:, :, n_keep_front : T - n_keep_back if n_keep_back > 0 else T, :]
    back = xf[:, :, T - n_keep_back :, :] if n_keep_back > 0 else None

    base_bits = math.log2(n_levels)
    meta_bits = 32.0 / float(min(group_size, D) if not is_key else group_size)
    coeff_bits = 0.0

    if rank <= 0 or static_entry is None:
        mid_hat = _quant_dequant_group128_clipped(
            mid, n_levels=n_levels, is_key=is_key, group_size=group_size, clip_mode=clip_mode
        )
    elif is_key and rope_split and "mu_nope" in static_entry and "U_nope" in static_entry:
        r_dim = int(static_entry["rope_dim"])
        mid_rope = mid[:, :, :, :r_dim]
        mid_nope = mid[:, :, :, r_dim:]

        # RoPE slice [0:rope_dim]: pure per-channel KIVI (zero calibration phase drift!)
        rope_hat = _quant_dequant_group128_clipped(
            mid_rope, n_levels=n_levels, is_key=True, group_size=group_size, clip_mode=clip_mode
        )
        # NoPE slice [rope_dim:D]: Zero-SVD static cone debiasing + KIVI residual
        mu_n = static_entry["mu_nope"].to(device=xf.device, dtype=torch.float32).unsqueeze(0)  # (1, H, 1, D_n)
        U_n_full = static_entry["U_nope"].to(device=xf.device, dtype=torch.float32)  # (H, D_n, R_max)
        r_use = min(rank, U_n_full.shape[-1])
        U_n = U_n_full[:, :, :r_use]  # (H, D_n, r_use)
        centered = mid_nope - mu_n
        # Project & quantize low-rank coefficients in FP16
        coeffs = torch.einsum("bhtd,hdr->bhtr", centered, U_n).to(torch.float16).float()
        recon_cone = torch.einsum("bhtr,hdr->bhtd", coeffs, U_n)
        res = centered - recon_cone
        res_hat = _quant_dequant_group128_clipped(
            res, n_levels=n_levels, is_key=True, group_size=group_size, clip_mode=clip_mode
        )
        nope_hat = mu_n + recon_cone + res_hat
        mid_hat = torch.cat([rope_hat, nope_hat], dim=-1)
        coeff_bits = (16.0 * float(r_use)) / float(D)
    else:
        mu = static_entry["mu"].to(device=xf.device, dtype=torch.float32).unsqueeze(0)  # (1, H, 1, D)
        U_full = static_entry["U"].to(device=xf.device, dtype=torch.float32)  # (H, D, R_max)
        r_use = min(rank, U_full.shape[-1])
        U = U_full[:, :, :r_use]
        centered = mid - mu
        coeffs = torch.einsum("bhtd,hdr->bhtr", centered, U).to(torch.float16).float()
        recon_cone = torch.einsum("bhtr,hdr->bhtd", coeffs, U)
        res = centered - recon_cone
        res_hat = _quant_dequant_group128_clipped(
            res, n_levels=n_levels, is_key=is_key, group_size=group_size, clip_mode=clip_mode
        )
        mid_hat = mu + recon_cone + res_hat
        coeff_bits = (16.0 * float(r_use)) / float(D)

    parts = [front, mid_hat] + ([back] if back is not None else [])
    out = torch.cat(parts, dim=2).to(orig_dtype)
    mid_bits = base_bits + meta_bits + coeff_bits
    bf16_frac = float(n_keep_front + n_keep_back) / float(T)
    eff_bits = bf16_frac * 16.0 + (1.0 - bf16_frac) * mid_bits
    return out, eff_bits


@torch.no_grad()
def clone_and_compress_qwen4_cache(
    base_cache: Any,
    basis: dict[str, dict[int, dict[str, torch.Tensor]]],
    *,
    method: str,
    n_levels: int,
    sink_tokens: int = 4,
    group_size: int = 128,
) -> tuple[Any, float]:
    """Clone Qwen4's hybrid `DynamicCache`, preserving all 30 `LinearAttentionLayer` recurrent states
    bit-identically while compressing the 10 `full_attention` KV caches with Static `CD-KV` / `KIVI` / `RTN`."""
    cloned = copy.deepcopy(base_cache)
    bits_list: list[float] = []

    for l_idx, lay in enumerate(cloned.layers):
        if _is_full_attn_cache_layer(lay):
            k_c, bk = compress_tensor_v2(
                lay.keys,
                method=method,
                n_levels=n_levels,
                is_key=True,
                static_entry=basis["key"].get(l_idx),
                sink_tokens=sink_tokens,
                group_size=group_size,
            )
            v_c, bv = compress_tensor_v2(
                lay.values,
                method=method,
                n_levels=n_levels,
                is_key=False,
                static_entry=basis["value"].get(l_idx),
                sink_tokens=sink_tokens,
                group_size=group_size,
            )
            lay.keys = k_c
            lay.values = v_c
            bits_list.append(0.5 * (bk + bv))

    eff_bits = float(np.mean(bits_list)) if bits_list else 16.0
    return cloned, eff_bits


@torch.no_grad()
def clone_and_compress_qwen4_cache_v3(
    base_cache: Any,
    basis: dict[str, dict[int, dict[str, torch.Tensor]]],
    *,
    n_levels: int,
    rope_split: bool = True,
    rank_k: int = 16,
    rank_v: int = 16,
    clip_mode: str = "alpha_085",
    sink_tokens: int = 4,
    recent_window: int = 128,
    group_size: int = 128,
) -> tuple[Any, float]:
    """Clone Qwen4's hybrid `DynamicCache` and apply Zero-SVD Streaming `CD-KV v3` strictly to
    the 10 `full_attention` layers, leaving all 30 `LinearAttentionLayer` recurrent states bit-exact."""
    cloned = copy.deepcopy(base_cache)
    bits_list: list[float] = []

    for l_idx, lay in enumerate(cloned.layers):
        if _is_full_attn_cache_layer(lay):
            k_c, bk = compress_tensor_cdkv_v3(
                lay.keys,
                is_key=True,
                n_levels=n_levels,
                static_entry=basis["key"].get(l_idx),
                rope_split=rope_split,
                rank=rank_k,
                clip_mode=clip_mode,
                sink_tokens=sink_tokens,
                recent_window=recent_window,
                group_size=group_size,
            )
            v_c, bv = compress_tensor_cdkv_v3(
                lay.values,
                is_key=False,
                n_levels=n_levels,
                static_entry=basis["value"].get(l_idx),
                rope_split=False,
                rank=rank_v,
                clip_mode=clip_mode,
                sink_tokens=sink_tokens,
                recent_window=recent_window,
                group_size=group_size,
            )
            lay.keys = k_c
            lay.values = v_c
            bits_list.append(0.5 * (bk + bv))

    eff_bits = float(np.mean(bits_list)) if bits_list else 16.0
    return cloned, eff_bits


@torch.no_grad()
def export_qwen4_cdkv_v3_bundle(
    basis: dict[str, dict[int, dict[str, Any]]],
    audit: dict[str, Any],
    out_dir: str | Any,
    *,
    model_id: str = "Qwen/Qwen4-35B-A3B-FP8",
    rank_k: int = 16,
    rank_v: int = 16,
    clip_mode: str = "alpha_085",
    sink_tokens: int = 4,
    recent_window: int = 128,
    group_size: int = 128,
) -> dict[str, Any]:
    """Export calibrated `CD-KV v3` static basis (`.safetensors`), TensorFold spec JSON, and
    deterministic unit-test vectors + MSE/bit-cost checksums for cross-engine CUDA/C++ porting."""
    import json
    from pathlib import Path
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    layer_indices = sorted(basis["key"].keys())
    for l_idx in layer_indices:
        ek = basis["key"][l_idx]
        ev = basis["value"][l_idx]
        tensors[f"layer_{l_idx}.k_mu"] = ek["mu"].detach().to(device="cpu", dtype=torch.float16).contiguous()
        tensors[f"layer_{l_idx}.k_U"] = ek["U"].detach().to(device="cpu", dtype=torch.float16).contiguous()
        if "mu_nope" in ek and "U_nope" in ek:
            tensors[f"layer_{l_idx}.k_nope_mu"] = ek["mu_nope"].detach().to(device="cpu", dtype=torch.float16).contiguous()
            tensors[f"layer_{l_idx}.k_nope_U"] = ek["U_nope"].detach().to(device="cpu", dtype=torch.float16).contiguous()
        tensors[f"layer_{l_idx}.v_mu"] = ev["mu"].detach().to(device="cpu", dtype=torch.float16).contiguous()
        tensors[f"layer_{l_idx}.v_U"] = ev["U"].detach().to(device="cpu", dtype=torch.float16).contiguous()

    basis_file = out_path / "qwen4_35b_cdkv_v3_basis.safetensors"
    save_file(tensors, str(basis_file))
    basis_bytes = basis_file.stat().st_size

    # Deterministic reference unit vectors on first full-attention layer for TensorFold verification
    l0 = layer_indices[0]
    ek0, ev0 = basis["key"][l0], basis["value"][l0]
    H = int(ek0["mu"].shape[0])
    D = int(ek0["mu"].shape[-1])
    gen = torch.Generator(device="cpu").manual_seed(20261210)
    k_in = torch.randn((1, H, 512, D), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    v_in = torch.randn((1, H, 512, D), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    # Inject synthetic cone component so unit vector exercises real projection math
    if "mu_nope" in ek0:
        rd = int(ek0["rope_dim"])
        k_in[:, :, :, rd:] += ek0["mu_nope"].cpu().to(torch.bfloat16).unsqueeze(0)
    v_in += ev0["mu"].cpu().to(torch.bfloat16).unsqueeze(0)

    k_ref_158, bk_158 = compress_tensor_cdkv_v3(
        k_in, is_key=True, n_levels=3, static_entry={k: (v.cpu() if torch.is_tensor(v) else v) for k, v in ek0.items()},
        rope_split=True, rank=rank_k, clip_mode=clip_mode,
        sink_tokens=sink_tokens, recent_window=recent_window, group_size=group_size,
    )
    v_ref_158, bv_158 = compress_tensor_cdkv_v3(
        v_in, is_key=False, n_levels=3, static_entry={k: (v.cpu() if torch.is_tensor(v) else v) for k, v in ev0.items()},
        rope_split=False, rank=rank_v, clip_mode=clip_mode,
        sink_tokens=sink_tokens, recent_window=recent_window, group_size=group_size,
    )
    k_ref_2b, bk_2b = compress_tensor_cdkv_v3(
        k_in, is_key=True, n_levels=4, static_entry={k: (v.cpu() if torch.is_tensor(v) else v) for k, v in ek0.items()},
        rope_split=True, rank=rank_k, clip_mode=clip_mode,
        sink_tokens=sink_tokens, recent_window=recent_window, group_size=group_size,
    )
    v_ref_2b, bv_2b = compress_tensor_cdkv_v3(
        v_in, is_key=False, n_levels=4, static_entry={k: (v.cpu() if torch.is_tensor(v) else v) for k, v in ev0.items()},
        rope_split=False, rank=rank_v, clip_mode=clip_mode,
        sink_tokens=sink_tokens, recent_window=recent_window, group_size=group_size,
    )

    uv_file = out_path / "tensorfold_unit_vectors.safetensors"
    save_file(
        {
            "k_in": k_in.contiguous(),
            "v_in": v_in.contiguous(),
            "k_ref_158b": k_ref_158.contiguous(),
            "v_ref_158b": v_ref_158.contiguous(),
            "k_ref_2b": k_ref_2b.contiguous(),
            "v_ref_2b": v_ref_2b.contiguous(),
        },
        str(uv_file),
    )

    spec = {
        "format_version": "cdkv-v3-tensorfold-1.0",
        "model_id": model_id,
        "basis_file": basis_file.name,
        "basis_size_bytes": basis_bytes,
        "unit_vectors_file": uv_file.name,
        "unit_vector_layer_idx": int(l0),
        "architecture": {
            "full_attn_layer_indices": layer_indices,
            "num_kv_heads": H,
            "head_dim": D,
            "rope_dim": int(ek0.get("rope_dim", 0)),
            "nope_dim": int(D - int(ek0.get("rope_dim", 0))) if ek0.get("rope_dim", 0) else 0,
            "linear_attn_layers_policy": "preserve_bit_exact",
        },
        "recommended_config": {
            "rope_split": True,
            "rank_k_nope": rank_k,
            "rank_v": rank_v,
            "clip_mode": clip_mode,
            "sink_tokens": sink_tokens,
            "recent_window": recent_window,
            "group_size": group_size,
            "coeff_dtype": "float16",
            "n_levels_ternary": 3,
            "n_levels_2bit": 4,
        },
        "spectral_audit": audit,
        "unit_vector_checksums": {
            "k_158b_mse": round(float((k_in.float() - k_ref_158.float()).pow(2).mean().item()), 6),
            "v_158b_mse": round(float((v_in.float() - v_ref_158.float()).pow(2).mean().item()), 6),
            "k_158b_eff_bits": round(bk_158, 4),
            "v_158b_eff_bits": round(bv_158, 4),
            "k_2b_mse": round(float((k_in.float() - k_ref_2b.float()).pow(2).mean().item()), 6),
            "v_2b_mse": round(float((v_in.float() - v_ref_2b.float()).pow(2).mean().item()), 6),
            "k_2b_eff_bits": round(bk_2b, 4),
            "v_2b_eff_bits": round(bv_2b, 4),
        },
    }
    spec_file = out_path / "tensorfold_cdkv_v3_spec.json"
    spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return {
        "basis_file": str(basis_file),
        "basis_size_kb": round(basis_bytes / 1024.0, 2),
        "spec_file": str(spec_file),
        "unit_vectors_file": str(uv_file),
        "checksums": spec["unit_vector_checksums"],
    }


@torch.no_grad()
def load_qwen4_cdkv_v3_basis(
    basis_path: str | Any,
    *,
    rope_dim: int = 64,
    device: torch.device | str = "cuda",
) -> dict[str, dict[int, dict[str, Any]]]:
    """Load an exported `qwen4_35b_cdkv_v3_basis.safetensors` directly into the `basis` dict
    used by `clone_and_compress_qwen4_cache_v3` and packed Triton kernels (zero recalibration)."""
    from safetensors.torch import load_file

    raw = load_file(str(basis_path), device="cpu")
    dev = torch.device(device)
    layer_indices = sorted({int(k.split(".")[0].split("_")[1]) for k in raw.keys() if k.startswith("layer_")})
    basis: dict[str, dict[int, dict[str, Any]]] = {"key": {}, "value": {}}
    for l_idx in layer_indices:
        k_entry: dict[str, Any] = {
            "mu": raw[f"layer_{l_idx}.k_mu"].to(device=dev, dtype=torch.float32),
            "U": raw[f"layer_{l_idx}.k_U"].to(device=dev, dtype=torch.float32),
        }
        if f"layer_{l_idx}.k_nope_mu" in raw and f"layer_{l_idx}.k_nope_U" in raw:
            k_entry["mu_nope"] = raw[f"layer_{l_idx}.k_nope_mu"].to(device=dev, dtype=torch.float32)
            k_entry["U_nope"] = raw[f"layer_{l_idx}.k_nope_U"].to(device=dev, dtype=torch.float32)
            d_full = int(k_entry["mu"].shape[-1])
            d_nope = int(k_entry["mu_nope"].shape[-1])
            k_entry["rope_dim"] = int(d_full - d_nope) if d_full > d_nope else int(rope_dim)
        v_entry: dict[str, Any] = {
            "mu": raw[f"layer_{l_idx}.v_mu"].to(device=dev, dtype=torch.float32),
            "U": raw[f"layer_{l_idx}.v_U"].to(device=dev, dtype=torch.float32),
        }
        basis["key"][l_idx] = k_entry
        basis["value"][l_idx] = v_entry
    return basis


@torch.no_grad()
def quant_dequant_fp8_e4m3_kv(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Stock FP8 E4M3 KV cache quantization (per-token, per-head dynamic absmax scaling).

    Matches standard FP8 E4M3 KV serving (scale = max(|x|) / 448.0 stored in FP16 per (B, H, T) vector).
    Effective bits = 8.0 + 16 / head_dim (= 8.0625 bpp for head_dim=256).
    """
    orig_dtype = x.dtype
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 448.0).to(torch.float16).float().clamp_min(1e-12)
    q_fp8 = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    deq = (q_fp8.float() * scale).to(orig_dtype)
    eff_bits = 8.0 + 16.0 / float(x.shape[-1])
    return deq, eff_bits


@torch.no_grad()
def clone_and_compress_qwen4_cache_fp8(base_cache: Any) -> tuple[Any, float]:
    """Clone Qwen4's hybrid `DynamicCache`, keeping all 30 Gated-DeltaNet layers bit-exact
    and applying stock FP8 E4M3 KV quantization to the 10 `full_attention` layers."""
    cloned = copy.deepcopy(base_cache)
    bits_list: list[float] = []
    for lay in cloned.layers:
        if _is_full_attn_cache_layer(lay):
            k_c, bk = quant_dequant_fp8_e4m3_kv(lay.keys)
            v_c, bv = quant_dequant_fp8_e4m3_kv(lay.values)
            lay.keys = k_c
            lay.values = v_c
            bits_list.append(0.5 * (bk + bv))
    return cloned, float(np.mean(bits_list)) if bits_list else 16.0
