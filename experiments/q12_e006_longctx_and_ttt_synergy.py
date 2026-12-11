"""Q12-E006: Long-Context (4K & 8K) Static CD-KV Stress Test + Joint TTT-LoRA x Static CD-KV Synergy Audit.

Unites Track 1 (`Q11` Zero-Forgetting Nullspace-TTT) and Track 2 (`Q12` Zero-SVD Static `CD-KV`):
  Part A — Long-Context Multi-Depth NIAH (4,096 & 8,192 tokens, depths 10%/30%/50%/70%/90%):
    Tests whether a SINGLE WikiText-2-train calibrated Static `CD-KV` basis maintains passkey retrieval
    at 4K and 8K context under 1.58-bit Ternary (3-level) and 2-bit (4-level) quantization vs KIVI & RTN.
  Part B — Joint Track 1 + Track 2 Synergy (`Does TTT LoRA break pre-calibrated Static CD-KV?`):
    Runs real ARC-AGI-1 Test-Time Training (`Nullspace-Cone-MinSR` vs `AdamW-32v`) on the model, then
    evaluates the EXACT SAME frozen pre-calibrated WikiText-2 Static `CD-KV` (WITHOUT re-calibration!)
    to measure:
      1. Attention Key Cone spectral stability (captured r=4 / r=8 cone energy before vs after TTT).
      2. 1.58-bit & 2-bit `CD-KV` vs `KIVI` KL divergence, PPL, and NIAH passkey retention AFTER TTT.
      3. Direct ARC-AGI-1 test-grid NLL fidelity under 1.58-bit / 2-bit `CD-KV` vs BF16 KV cache!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from experiments.q11_e007_lora_v3_iter2 import NULLSPACE_ANCHORS, tokenize_pair
from experiments.q12_e002_static_cone_kv_cache import (
    _get_kv,
    calibrate_static_cone_basis,
    compress_tensor_v2,
)
from src.ttt_minsr.arc_agi import build_loo_ttt_examples, ensure_arc_agi_tasks
from src.ttt_minsr.lora_v2 import (
    collect_per_example_trainable_grads,
    exact_adaminsr_step,
    exact_nullspace_minsr_step,
    init_cone_lora_frozen_a,
    inject_lora_filtered,
    unwrap_all_lora,
)
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


@torch.no_grad()
def eval_longctx_niah(
    model,
    tokenizer,
    basis: dict[str, list[dict[str, torch.Tensor]]],
    filler_ids: list[int],
    *,
    target_ctx_len: int,
    methods: list[tuple[str, int, str]],
    depths: list[float] = [0.10, 0.30, 0.50, 0.70, 0.90],
    device: torch.device,
) -> dict[str, Any]:
    """Multi-depth passkey retrieval at `target_ctx_len` tokens (4096 or 8192)."""
    rng = np.random.default_rng(7000 + target_ctx_len)
    n_layers = model.config.num_hidden_layers
    results: dict[str, dict[str, Any]] = {
        label: {"hits": 0, "total": 0, "bits": [], "by_depth": {}}
        for label, _, _ in methods
    }

    for d_idx, depth in enumerate(depths):
        passkey = str(int(rng.integers(100000, 999999)))
        needle = f"\n\nThe secret verification passkey for archive vault #{d_idx + 1} is {passkey}. Remember this exact 6-digit number.\n\n"
        query = f"\n\nQuestion: What is the exact 6-digit secret verification passkey for archive vault #{d_idx + 1}? Answer with only the 6 digits:"
        needle_ids = tokenizer.encode(needle, add_special_tokens=False)
        query_ids = tokenizer.encode(query, add_special_tokens=False)

        n_filler = max(256, target_ctx_len - len(needle_ids) - len(query_ids) - 4)
        start_pos = (d_idx * 3137) % max(1, len(filler_ids) - n_filler - 1)
        f_chunk = filler_ids[start_pos : start_pos + n_filler]
        ins = int(round(depth * len(f_chunk)))
        ctx_list = f_chunk[:ins] + needle_ids + f_chunk[ins:]
        ctx_ids = torch.tensor([ctx_list], dtype=torch.long, device=device)
        q_ids = torch.tensor([query_ids], dtype=torch.long, device=device)

        # Prefill context ONCE in BF16, clone per method
        out_base = model(input_ids=ctx_ids, use_cache=True)
        base_pkv = out_base.past_key_values
        base_kv = [
            (_get_kv(base_pkv, l)[0].clone(), _get_kv(base_pkv, l)[1].clone())
            for l in range(n_layers)
        ]
        del out_base, base_pkv
        torch.cuda.empty_cache()

        for label, n_levels, method in methods:
            cache = DynamicCache()
            bits_list = []
            for l_idx in range(n_layers):
                k_orig, v_orig = base_kv[l_idx]
                k_c, bk = compress_tensor_v2(
                    k_orig, method=method, n_levels=n_levels, is_key=True,
                    static_entry=basis["key"][l_idx],
                )
                v_c, bv = compress_tensor_v2(
                    v_orig, method=method, n_levels=n_levels, is_key=False,
                    static_entry=basis["value"][l_idx],
                )
                cache.update(k_c, v_c, l_idx)
                bits_list.append(0.5 * (bk + bv))

            # Run query tokens against compressed cache, then greedy decode 10 tokens
            out_q = model(input_ids=q_ids, past_key_values=cache, use_cache=True)
            next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
            gen_ids = [int(next_tok.item())]
            pkv_cur = out_q.past_key_values
            for _ in range(11):
                out_s = model(input_ids=next_tok, past_key_values=pkv_cur, use_cache=True)
                next_tok = out_s.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(int(next_tok.item()))
                pkv_cur = out_s.past_key_values
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            hit = passkey in pred

            rec = results[label]
            rec["hits"] += int(hit)
            rec["total"] += 1
            rec["bits"].append(float(np.mean(bits_list)))
            rec["by_depth"][f"{int(depth*100)}%"] = {"hit": hit, "passkey": passkey, "pred": pred[:24]}
            del cache, out_q, pkv_cur
            torch.cuda.empty_cache()

        del base_kv
        torch.cuda.empty_cache()

    out_summary = {}
    for label, rec in results.items():
        out_summary[label] = {
            "passkey_pct": round(100.0 * rec["hits"] / max(rec["total"], 1), 1),
            "hits": rec["hits"],
            "total": rec["total"],
            "eff_bits": round(float(np.mean(rec["bits"])), 3),
            "by_depth": rec["by_depth"],
        }
        print(
            f"  LongCtx[{target_ctx_len:4d}] {label:26s}: "
            f"{rec['hits']}/{rec['total']} ({out_summary[label]['passkey_pct']:5.1f}%) | "
            f"bits={out_summary[label]['eff_bits']:.2f}",
            flush=True,
        )
    return out_summary


@torch.no_grad()
def measure_static_cone_and_kv_on_passages(
    model,
    basis: dict[str, list[dict[str, torch.Tensor]]],
    test_chunks: list[tuple[torch.Tensor, torch.Tensor]],
    methods: list[tuple[str, int, str]],
) -> dict[str, Any]:
    """Measure (a) how much Key energy the FROZEN WikiText-2 static basis still captures, and
    (b) exact PPL & KL divergence under 1.58-bit & 2-bit CD-KV vs KIVI."""
    n_layers = model.config.num_hidden_layers
    r4_energies, r8_energies = [], []
    stats: dict[str, dict[str, list[float]]] = {
        label: {"nll": [], "kl": [], "bits": []} for label, _, _ in methods
    }

    for ctx_ids, eval_ids in test_chunks:
        out_base = model(input_ids=ctx_ids, use_cache=True)
        base_pkv = out_base.past_key_values
        base_kv = [
            (_get_kv(base_pkv, l)[0].clone(), _get_kv(base_pkv, l)[1].clone())
            for l in range(n_layers)
        ]
        # Measure Key-cone energy captured by FROZEN WikiText-2 basis
        for l_idx in range(n_layers):
            k_body = base_kv[l_idx][0][0, :, 4:, :].float()  # (H, T, D)
            mu = basis["key"][l_idx]["mu"]
            U = basis["key"][l_idx]["U"]  # (H, D, 16)
            kc = k_body - mu
            tot = (kc * kc).sum(dim=(1, 2)).clamp_min(1e-12)
            c4 = torch.bmm(kc, U[:, :, :4])
            c8 = torch.bmm(kc, U[:, :, :8])
            r4_energies.append(float(((c4 * c4).sum(dim=(1, 2)) / tot).mean().item()))
            r8_energies.append(float(((c8 * c8).sum(dim=(1, 2)) / tot).mean().item()))

        # BF16 reference logits on eval_ids
        ref_cache = DynamicCache()
        for l_idx in range(n_layers):
            ref_cache.update(base_kv[l_idx][0].clone(), base_kv[l_idx][1].clone(), l_idx)
        out_ref = model(input_ids=eval_ids, past_key_values=ref_cache, use_cache=False)
        ref_logits = out_ref.logits[:, :-1, :].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = ref_logp.exp()
        del out_base, base_pkv, ref_cache, out_ref

        for label, n_levels, method in methods:
            cache = DynamicCache()
            b_list = []
            for l_idx in range(n_layers):
                k_c, bk = compress_tensor_v2(
                    base_kv[l_idx][0], method=method, n_levels=n_levels, is_key=True,
                    static_entry=basis["key"][l_idx],
                )
                v_c, bv = compress_tensor_v2(
                    base_kv[l_idx][1], method=method, n_levels=n_levels, is_key=False,
                    static_entry=basis["value"][l_idx],
                )
                cache.update(k_c, v_c, l_idx)
                b_list.append(0.5 * (bk + bv))
            out_m = model(input_ids=eval_ids, past_key_values=cache, use_cache=False)
            logits = out_m.logits[:, :-1, :].float()
            targets = eval_ids[:, 1:]
            nll = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item())
            logp = F.log_softmax(logits, dim=-1)
            kl = float((ref_p * (ref_logp - logp)).sum(dim=-1).mean().item())
            stats[label]["nll"].append(nll)
            stats[label]["kl"].append(kl)
            stats[label]["bits"].append(float(np.mean(b_list)))
            del cache, out_m

        del base_kv, ref_logits, ref_logp, ref_p
        torch.cuda.empty_cache()

    res = {
        "static_key_cone_energy_r4": round(float(np.mean(r4_energies)), 4),
        "static_key_cone_energy_r8": round(float(np.mean(r8_energies)), 4),
        "methods": {},
    }
    for label, d in stats.items():
        mnll = float(np.mean(d["nll"]))
        res["methods"][label] = {
            "ppl": round(math.exp(mnll), 4),
            "kl": round(float(np.mean(d["kl"])), 5),
            "eff_bits": round(float(np.mean(d["bits"])), 3),
        }
    return res


@torch.no_grad()
def eval_arc_test_nll_under_kv(
    model,
    basis: dict[str, list[dict[str, torch.Tensor]]],
    arc_prompt_ids: torch.Tensor,
    arc_target_ids: torch.Tensor,
    methods: list[tuple[str, int, str]],
) -> dict[str, Any]:
    """Measure ARC-AGI-1 test-grid exact NLL when the entire few-shot ARC prompt KV-cache is compressed
    with frozen WikiText-2 Static CD-KV (zero re-calibration!) vs KIVI vs BF16!"""
    n_layers = model.config.num_hidden_layers
    out_base = model(input_ids=arc_prompt_ids, use_cache=True)
    base_pkv = out_base.past_key_values
    base_kv = [
        (_get_kv(base_pkv, l)[0].clone(), _get_kv(base_pkv, l)[1].clone())
        for l in range(n_layers)
    ]
    last_prompt_tok = arc_prompt_ids[:, -1:]
    # Evaluate NLL of arc_target_ids conditioned on compressed prefix KV cache
    # Prefix is arc_prompt_ids[:, :-1]; eval sequence is [last_prompt_tok, arc_target_ids]
    del out_base, base_pkv
    out_pre = model(input_ids=arc_prompt_ids[:, :-1], use_cache=True)
    pre_pkv = out_pre.past_key_values
    pre_kv = [
        (_get_kv(pre_pkv, l)[0].clone(), _get_kv(pre_pkv, l)[1].clone())
        for l in range(n_layers)
    ]
    del out_pre, pre_pkv, base_kv

    eval_seq = torch.cat([last_prompt_tok, arc_target_ids], dim=1)
    out = {}
    for label, n_levels, method in methods:
        cache = DynamicCache()
        for l_idx in range(n_layers):
            k_c, _ = compress_tensor_v2(
                pre_kv[l_idx][0], method=method, n_levels=n_levels, is_key=True,
                static_entry=basis["key"][l_idx],
            )
            v_c, _ = compress_tensor_v2(
                pre_kv[l_idx][1], method=method, n_levels=n_levels, is_key=False,
                static_entry=basis["value"][l_idx],
            )
            cache.update(k_c, v_c, l_idx)
        res_m = model(input_ids=eval_seq, past_key_values=cache, use_cache=False)
        logits = res_m.logits[:, :-1, :].float()
        nll = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), arc_target_ids.reshape(-1)).item())
        out[label] = round(nll, 5)
        del cache, res_m
    del pre_kv
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q12-E006-LONGCTX-AND-TTT-SYNERGY.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q12-E006: Long-Context (4K & 8K) Static CD-KV + Joint TTT x CD-KV Synergy ({args.model}) on {gpu_name} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map={"": device}
        )
    model.eval()

    # Load WikiText-2 TRAIN (strictly for static cone calibration) & TEST (strictly for evaluation + NIAH filler)
    ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    train_text = "\n".join(x for x in ds_train["text"] if len(x.strip()) > 40)
    test_text = "\n".join(x for x in ds_test["text"] if len(x.strip()) > 40)
    train_ids = tokenizer.encode(train_text, add_special_tokens=False)
    test_ids = tokenizer.encode(test_text, add_special_tokens=False)

    calib_passages = [
        torch.tensor([train_ids[i * 1536 : (i + 1) * 1536]], dtype=torch.long, device=device)
        for i in range(4)
    ]
    print("Calibrating ONE universal static cone basis on 4 WikiText-2 TRAIN passages...", flush=True)
    basis = calibrate_static_cone_basis(model, calib_passages, max_rank=16, sink_tokens=4)

    # Part A: Long-Context Multi-Depth NIAH at 4,096 and 8,192 tokens!
    methods_long = [
        ("bf16_oracle", 0, "bf16_oracle"),
        ("1.58b_rtn_token", 3, "rtn_per_token"),
        ("1.58b_kivi", 3, "kivi_per_channel"),
        ("1.58b_cd_k4_kivi", 3, "static_cd_k4_kivi"),
        ("1.58b_cd_kv8_kivi", 3, "static_cd_kv8_kivi"),
        ("2b_rtn_token", 4, "rtn_per_token"),
        ("2b_kivi", 4, "kivi_per_channel"),
        ("2b_cd_k8_token", 4, "static_cd_k8_token"),
        ("2b_cd_kv8_kivi", 4, "static_cd_kv8_kivi"),
    ]
    print("\n--- PART A: LONG-CONTEXT MULTI-DEPTH NIAH (4,096 & 8,192 TOKENS) ---", flush=True)
    niah_4k = eval_longctx_niah(
        model, tokenizer, basis, test_ids, target_ctx_len=4096, methods=methods_long, device=device
    )
    niah_8k = eval_longctx_niah(
        model, tokenizer, basis, test_ids, target_ctx_len=8192, methods=methods_long, device=device
    )

    # Part B: Joint Track 1 (TTT-LoRA) + Track 2 (Frozen Pre-Calibrated Static CD-KV) Synergy!
    print("\n--- PART B: JOINT TRACK 1 (TTT-LoRA) x TRACK 2 (FROZEN STATIC CD-KV) SYNERGY ---", flush=True)
    test_chunks = []
    for i in range(4):
        s = i * 1792
        ctx = torch.tensor([test_ids[s : s + 1536]], dtype=torch.long, device=device)
        ev = torch.tensor([test_ids[s + 1536 : s + 1792]], dtype=torch.long, device=device)
        test_chunks.append((ctx, ev))

    methods_syn = [
        ("bf16_oracle", 0, "bf16_oracle"),
        ("1.58b_kivi", 3, "kivi_per_channel"),
        ("1.58b_cd_kv8_kivi", 3, "static_cd_kv8_kivi"),
        ("2b_kivi", 4, "kivi_per_channel"),
        ("2b_cd_kv8_kivi", 4, "static_cd_kv8_kivi"),
    ]

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    arc_tasks = compact[44:48]  # 4 strictly untouched held-out ARC tasks

    # Prepare ARC test prompt + target token tensors
    from src.ttt_minsr.arc_agi import format_arc_prompt, grid_to_str
    arc_eval_pairs = []
    for t in arc_tasks:
        p_txt = format_arc_prompt(t["train"], t["test"][0]["input"])
        y_txt = grid_to_str(t["test"][0]["output"]) + "\n\n"
        p_ids = torch.tensor([tokenizer.encode(p_txt, add_special_tokens=False)], dtype=torch.long, device=device)
        y_ids = torch.tensor([tokenizer.encode(y_txt, add_special_tokens=False)], dtype=torch.long, device=device)
        arc_eval_pairs.append((t["task_id"], p_ids, y_ids))

    # 1. Base Frozen Model (before any TTT)
    synergy: dict[str, Any] = {}
    base_wt = measure_static_cone_and_kv_on_passages(model, basis, test_chunks, methods_syn)
    base_arc = {
        tid: eval_arc_test_nll_under_kv(model, basis, p_ids, y_ids, methods_syn)
        for tid, p_ids, y_ids in arc_eval_pairs
    }
    synergy["base_frozen"] = {"wikitext_kv": base_wt, "arc_kv_nll": base_arc}
    print(f"  Base Frozen    | KeyCone r8={base_wt['static_key_cone_energy_r8']:.4f} | 1.58b KIVI KL={base_wt['methods']['1.58b_kivi']['kl']:.4f} vs CD-KV KL={base_wt['methods']['1.58b_cd_kv8_kivi']['kl']:.4f}", flush=True)

    # Enable grad checkpointing for TTT arms
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]

    for arm in ("nullspace_cone_minsr", "focal_adaminsr_null", "adamw_32v"):
        arc_kv_per_task = {}
        wt_snapshots = []
        dws = []
        for idx, t in enumerate(arc_tasks):
            tid, p_ids, y_ids = arc_eval_pairs[idx]
            exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
            exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

            unwrap_all_lora(model)
            if arm == "nullspace_cone_minsr":
                lora_mods, _ = inject_lora_filtered(model, ATTN, r=16, alpha=32.0)
                init_cone_lora_frozen_a(model, lora_mods, [exs_a[i][0] for i in range(4)])
                params = [p for p in get_lora_params(lora_mods) if p.requires_grad]
                model.config.use_cache = False
                model.train()
                G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
                for st in range(8):
                    exs = exs_b if st >= 4 else exs_a
                    G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                    if float(losses.mean().item()) < 0.005:
                        break
                    delta, _ = exact_nullspace_minsr_step(
                        G, losses, G_anchor, anchor_weight=2.0, lr=0.45, max_step_norm=1.20
                    )
                    apply_flat_delta(params, delta)
                del G_anchor
            elif arm == "focal_adaminsr_null":
                lora_mods, _ = inject_lora_filtered(model, ATTN, r=8, alpha=16.0)
                reset_all_lora(lora_mods, seed=4000 + idx)
                params = get_lora_params(lora_mods)
                model.config.use_cache = False
                model.train()
                G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
                for st in range(8):
                    exs = exs_b if st >= 4 else exs_a
                    G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                    if float(losses.mean().item()) < 0.005:
                        break
                    w_focal = losses.clamp_min(0.0).sqrt()
                    delta, _ = exact_adaminsr_step(
                        G, w_focal, G_anchor=G_anchor, anchor_weight=2.0,
                        diag_shift=0.015, lr=0.65, max_step_norm=1.60, rms_power=1.0,
                    )
                    apply_flat_delta(params, delta)
                del G_anchor
            else:
                lora_mods, _ = inject_lora_filtered(model, ATTN, r=8, alpha=16.0)
                reset_all_lora(lora_mods, seed=4000 + idx)
                params = get_lora_params(lora_mods)
                model.config.use_cache = False
                model.train()
                opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=0.01)
                for st in range(8):
                    exs = exs_b if st >= 4 else exs_a
                    opt.zero_grad(set_to_none=True)
                    for inp, lbl in exs:
                        (answer_only_causal_loss(model, inp, lbl) / float(len(exs))).backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                del opt

            dw = lora_l2_norm(get_lora_params(lora_mods))
            dws.append(dw)
            model.eval()
            model.config.use_cache = True
            torch.cuda.empty_cache()

            # Evaluate BOTH ARC test-grid NLL AND WikiText-2 KV fidelity using the FROZEN pre-TTT Static CD-KV basis!
            arc_kv_per_task[tid] = eval_arc_test_nll_under_kv(model, basis, p_ids, y_ids, methods_syn)
            if idx == 0:
                wt_snapshots.append(measure_static_cone_and_kv_on_passages(model, basis, test_chunks, methods_syn))
            print(
                f"  [{arm}] {tid} dW={dw:.3f} | ARC NLL: BF16={arc_kv_per_task[tid]['bf16_oracle']:.4f} | "
                f"1.58b KIVI={arc_kv_per_task[tid]['1.58b_kivi']:.4f} vs CD-KV={arc_kv_per_task[tid]['1.58b_cd_kv8_kivi']:.4f} | "
                f"2b KIVI={arc_kv_per_task[tid]['2b_kivi']:.4f} vs CD-KV={arc_kv_per_task[tid]['2b_cd_kv8_kivi']:.4f}",
                flush=True,
            )

        mean_arc = {
            m: round(float(np.mean([arc_kv_per_task[tid][m] for tid in arc_kv_per_task])), 5)
            for m, _, _ in methods_syn
        }
        synergy[arm] = {
            "mean_dw": round(float(np.mean(dws)), 4),
            "wikitext_kv_after_ttt": wt_snapshots[0],
            "arc_kv_nll_mean": mean_arc,
            "arc_kv_nll_per_task": arc_kv_per_task,
        }
        print(
            f"  >>> SUMMARY [{arm}]: dW={synergy[arm]['mean_dw']:.3f} | "
            f"Post-TTT KeyCone r8={wt_snapshots[0]['static_key_cone_energy_r8']:.4f} | "
            f"ARC Mean NLL: BF16={mean_arc['bf16_oracle']:.4f}, 1.58b KIVI={mean_arc['1.58b_kivi']:.4f} vs CD-KV={mean_arc['1.58b_cd_kv8_kivi']:.4f}, "
            f"2b KIVI={mean_arc['2b_kivi']:.4f} vs CD-KV={mean_arc['2b_cd_kv8_kivi']:.4f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": "Q12-E006-LONGCTX-AND-TTT-SYNERGY",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "part_a_longctx_niah": {
            "ctx_4096": niah_4k,
            "ctx_8192": niah_8k,
        },
        "part_b_ttt_cdkv_synergy": synergy,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Q12-E006 to {out_path} ({payload['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
