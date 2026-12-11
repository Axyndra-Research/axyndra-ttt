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
) -> tuple[dict[str, dict[int, dict[str, torch.Tensor]]], dict[str, Any]]:
    """Calibrate ONE universal static cone basis strictly on Qwen4's full-attention KV layers,
    and return a full spectral-cone audit (mean cosine, rank-1/4/8 energy, effective rank)."""
    acc_k: dict[int, list[torch.Tensor]] = {}
    acc_v: dict[int, list[torch.Tensor]] = {}
    full_attn_indices: list[int] = []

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
        "k_r1": [], "k_r4": [], "k_r8": [], "k_eff_rank": [],
        "v_r1": [], "v_r4": [], "v_r8": [], "v_eff_rank": [],
    }

    for l_idx in sorted(full_attn_indices):
        for kind, acc_map in (("key", acc_k), ("value", acc_v)):
            X = torch.cat(acc_map[l_idx], dim=1)  # (H, T_calib, D) on CPU
            H, T, D = X.shape
            # Mean pairwise cosine similarity via normalized mean vector: E[cos(u,v)] ~ ||mean(u_hat)||^2
            Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            mean_cos = float((Xn.mean(dim=1).pow(2).sum(dim=-1)).mean().item())

            mu = X.mean(dim=1, keepdim=True)  # (H, 1, D)
            Xc = X - mu
            cov = torch.bmm(Xc.transpose(1, 2), Xc)  # (H, D, D)
            evals, evecs = torch.linalg.eigh(cov)
            r_eff_max = min(max_rank, D)
            U = evecs[:, :, -r_eff_max:].flip(-1)  # (H, D, r_eff_max)

            # Uncentered energy for rank-1 cone audit, centered for residual spectrum
            ev_pos = evals.clamp_min(0.0)
            ev_desc = ev_pos.flip(-1)
            tot = ev_pos.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            probs = ev_pos / tot
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            eff_rank = float(ent.exp().mean().item())

            # Also uncentered total energy (includes mu cone)
            cov_unc = torch.bmm(X.transpose(1, 2), X)
            ev_unc = torch.linalg.eigvalsh(cov_unc).clamp_min(0.0).flip(-1)
            r1_unc = float((ev_unc[:, 0] / ev_unc.sum(dim=-1).clamp_min(1e-12)).mean().item())
            r4_c = float((ev_desc[:, : min(4, D)].sum(dim=-1) / tot.squeeze(-1)).mean().item())
            r8_c = float((ev_desc[:, : min(8, D)].sum(dim=-1) / tot.squeeze(-1)).mean().item())

            pfx = "k" if kind == "key" else "v"
            audit_stats[f"{pfx}_mean_cos"].append(mean_cos)
            audit_stats[f"{pfx}_r1"].append(r1_unc)
            audit_stats[f"{pfx}_r4"].append(r4_c)
            audit_stats[f"{pfx}_r8"].append(r8_c)
            audit_stats[f"{pfx}_eff_rank"].append(eff_rank)

            basis[kind][l_idx] = {
                "mu": mu.to(dev),
                "U": U.to(dev),
                "frac_r4": r4_c,
                "frac_r8": r8_c,
            }

    audit = {
        "n_full_attn_layers": len(full_attn_indices),
        "full_attn_layer_indices": sorted(full_attn_indices),
        "head_dim": int(X.shape[-1]) if full_attn_indices else 0,
        "num_kv_heads": int(X.shape[0]) if full_attn_indices else 0,
        **{k: round(float(np.mean(v)), 4) for k, v in audit_stats.items() if v},
    }
    return basis, audit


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
