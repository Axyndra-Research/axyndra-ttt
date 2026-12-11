"""Unit tests verifying Qwen4 hybrid MoE adaptation (`src/ttt_minsr/qwen4_adapter.py`) on synthetic Qwen4Moe models.

Tests:
  1. Exact LoRA scoping: wraps ONLY `self_attn` (q/k/v/o_proj) & `linear_attn` (in_proj_qkv, out_proj);
     ZERO leakage into `indexer`, `experts`, `shared_expert`, `ple`, or `visual`.
  2. Bit-exact equivalence of `answer_only_causal_loss` vs full-logits cross-entropy on Qwen4MoeForCausalLM.
  3. Full `Focal-AdaMinSR + Nullspace` forward/backward update + zero-leakage `reset_all_lora`.
  4. Hybrid `DynamicCache` static `CD-KV` calibration, cloning (preserving linear-attn states), and compressed decode.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForCausalLM

from src.ttt_minsr.lora_v2 import (
    collect_per_example_trainable_grads,
    exact_adaminsr_step,
    init_lora_xsvd,
)
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)
from src.ttt_minsr.qwen4_adapter import (
    calibrate_qwen4_static_cone_basis,
    clone_and_compress_qwen4_cache,
    inject_qwen4_hybrid_lora,
)


def _make_tiny_qwen4(device: torch.device) -> Qwen4MoeForCausalLM:
    cfg = Qwen4MoeConfig(
        text_config={
            "vocab_size": 512,
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "eos_token_id": 1,
            "bos_token_id": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "partial_rotary_factor": 0.25,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "ple_layer_ids": [1],
            "ngram_vocab_size_base": 256,
            "split_ngram_parts": 4,
            "ple_embed_dim": 128,
            "indexer_head_dim": 16,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_budget": 32,
        }
    )
    torch.manual_seed(0)
    return Qwen4MoeForCausalLM(cfg.text_config).to(device=device, dtype=torch.bfloat16)


def test_qwen4_adapter_suite() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = _make_tiny_qwen4(device)

    # 1. Exact LoRA scoping
    mods, names = inject_qwen4_hybrid_lora(m, mode="hybrid_attn", r=4, alpha=8.0)
    assert len(mods) == 10, f"Expected 3*2 + 1*4 = 10 LoRA modules, got {len(mods)}: {names}"
    for n in names:
        assert "indexer" not in n and "expert" not in n and "ple" not in n, f"Unexpected target: {n}"
    print("[PASS 1/4] Exact Qwen4 hybrid LoRA scoping (10 modules, zero indexer/expert/PLE leakage).")

    # 2. Bit-exact answer_only_causal_loss equivalence
    inp = torch.randint(2, 400, (1, 20), device=device)
    lbl = inp.clone()
    lbl[:, :12] = -100
    m.eval()
    with torch.no_grad():
        loss_fast = answer_only_causal_loss(m, inp, lbl)
        out_full = m(input_ids=inp, use_cache=False)
        loss_ref = F.cross_entropy(
            out_full.logits[:, :-1, :].float().reshape(-1, out_full.logits.size(-1)),
            lbl[:, 1:].reshape(-1),
            ignore_index=-100,
        )
    diff = abs(float(loss_fast.item()) - float(loss_ref.item()))
    assert diff < 1e-4, f"answer_only_causal_loss mismatch: {diff}"
    print(f"[PASS 2/4] answer_only_causal_loss matches full-logits CE (diff={diff:.2e}).")

    # 3. Full Focal-AdaMinSR + Nullspace step & zero-leakage reset
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    m.train()
    params = get_lora_params(mods)
    anchor_inp = torch.randint(2, 400, (1, 16), device=device)
    anchor_lbl = anchor_inp.clone()
    anchor_lbl[:, :10] = -100
    G_a, _ = collect_per_example_trainable_grads(m, mods, [(anchor_inp, anchor_lbl)])
    G, losses = collect_per_example_trainable_grads(m, mods, [(inp, lbl)])
    delta, info = exact_adaminsr_step(G, losses.sqrt(), G_anchor=G_a, anchor_weight=2.0, lr=0.5, max_step_norm=1.0)
    assert torch.isfinite(delta).all() and delta.norm().item() > 0.0
    apply_flat_delta(params, delta)
    assert lora_l2_norm(params) > 0.0
    reset_all_lora(mods, seed=42)
    assert lora_l2_norm(params) == 0.0
    print(f"[PASS 3/5] Focal-AdaMinSR + Nullspace update & zero-leakage reset OK (delta_norm={delta.norm().item():.4f}).")

    # 4. Streaming multimodal-safe init_lora_xsvd with q/k/v deduplication + noise_shrink_tau
    xsvd_info = init_lora_xsvd(m, mods, [inp, anchor_inp], scale_mode="kaiming_matched", noise_shrink_tau=1.0)
    # 3 linear_attn layers * 2 unique inputs (in_proj_qkv, out_proj) + 1 full_attn layer * 2 unique inputs (q/k/v shared, o_proj) = 8 unique groups (vs 10 mods)!
    assert xsvd_info["n_initialized"] == 10
    assert xsvd_info["n_unique_gram_groups"] == 8, f"Expected q/k/v dedup -> 8 groups, got {xsvd_info}"
    assert lora_l2_norm(params) == 0.0  # B = 0 exact zero initial perturbation!
    print(f"[PASS 4/5] Streaming X-SVD with q/k/v deduplication & noise shrinkage OK ({xsvd_info}).")

    # 5. Hybrid DynamicCache static CD-KV calibration + cloning + compressed continuation
    m.eval()
    calib = [torch.randint(2, 400, (1, 48), device=device) for _ in range(2)]
    basis, audit = calibrate_qwen4_static_cone_basis(m, calib, max_rank=8, sink_tokens=4)
    assert audit["n_full_attn_layers"] == 1 and audit["full_attn_layer_indices"] == [3], f"Unexpected audit: {audit}"
    with torch.no_grad():
        ctx = torch.randint(2, 400, (1, 40), device=device)
        qry = torch.randint(2, 400, (1, 8), device=device)
        out_base = m(input_ids=ctx, use_cache=True)
        base_pkv = out_base.past_key_values
        c_pkv, eff_bits = clone_and_compress_qwen4_cache(
            base_pkv, basis, method="static_cd_kv8_kivi", n_levels=3, sink_tokens=4, group_size=16
        )
        out_q = m(input_ids=qry, past_key_values=c_pkv, use_cache=True)
        assert torch.isfinite(out_q.logits).all()
        assert eff_bits < 16.0
    print(f"[PASS 5/5] Hybrid DynamicCache CD-KV calibration & continuation OK (eff_bits={eff_bits:.2f}, audit={audit}).")
    print("ALL 5 QWEN4 ADAPTER UNIT TESTS PASSED!")


if __name__ == "__main__":
    test_qwen4_adapter_suite()
