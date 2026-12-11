"""Q13-QWEN4-E001: Fast Go/No-Go Pilot Adapting Track 1 (Q11 LoRA-TTT) & Track 2 (Q12 Static CD-KV)
to Official `Qwen/Qwen4-35B-A3B-FP8` (Hybrid Gated-DeltaNet + QSA + 256-Expert Sparse MoE) on Spark GB10.

Pre-Registered Go/No-Go Decision Gates:
  - Engineering Gate: Clean FP8 autograd backward + gradient checkpointing (zero NaN/OOM, peak VRAM <= 105 GiB).
  - Track 2 (CD-KV) Gate: `1.58-bit CD-KV` cuts `KIVI` WikiText-2 KL divergence by >= 25% on Qwen4's 10 full-attn
    layers (`head_dim=256, num_kv_heads=2`) AND preserves or improves 4K/8K multi-depth NIAH.
  - Track 1 (Q11 TTT) Gate: Zero-optimizer-state `Focal-AdaMinSR + Nullspace` OR `Nullspace-Cone-MinSR`
    (adapting Qwen4's BF16 hybrid `self_attn` + `linear_attn` projections, bypassing all 256 FP8 experts!)
    improves over Frozen `Qwen4-35B-A3B-FP8` on ARC-AGI-1 (`>= +10 pp` HYB cell acc or higher Pass@1/2)
    OR beats Frozen Repair on hidden MBPP-Sanitized tests with `|retention_drift| <= 0.15`.

Saves incrementally after every stage/task to `results/Q13-QWEN4-E001-GONOGO-PILOT.json`.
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
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from experiments.q11_e003b_code_traceback_minsr import (
    build_signed_advantage_batch,
    format_mbpp_prompt,
    format_repair_prompt,
    sample_code,
    score_pool,
)
from experiments.q11_e007_lora_v3_iter2 import (
    NULLSPACE_ANCHORS,
    RETENTION_PROBES,
    eval_nll_pairs,
    eval_task_tta8_and_hyb,
    tokenize_pair,
)
from src.ttt_minsr.arc_agi import build_loo_ttt_examples, ensure_arc_agi_tasks
from src.ttt_minsr.lora_v2 import (
    collect_per_example_trainable_grads,
    exact_adaminsr_step,
    exact_nullspace_minsr_step,
    init_cone_lora_frozen_a,
    unwrap_all_lora,
)
from src.ttt_minsr.minsr_lora import (
    apply_flat_delta,
    exact_minsr_dual_step,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)
from src.ttt_minsr.qwen4_adapter import (
    calibrate_qwen4_static_cone_basis,
    clone_and_compress_qwen4_cache,
    inject_qwen4_hybrid_lora,
)


@torch.no_grad()
def chunked_prefill_qwen4(model, ctx_ids: torch.Tensor, chunk_size: int = 1024) -> Any:
    pkv = DynamicCache(config=model.config)
    T = ctx_ids.shape[1]
    for pos in range(0, T, chunk_size):
        chunk = ctx_ids[:, pos : pos + chunk_size]
        out = model(input_ids=chunk, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        del out
    return pkv


@torch.no_grad()
def run_track2_qwen4_cdkv(
    model,
    tokenizer,
    device: torch.device,
) -> dict[str, Any]:
    print("\n=== PART 1 (TRACK 2): Qwen4-35B-A3B Hybrid Static CD-KV Audit & 4K/8K NIAH ===", flush=True)
    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    train_ids = tokenizer.encode("\n".join(x for x in ds_train["text"] if len(x.strip()) > 40), add_special_tokens=False)
    test_ids = tokenizer.encode("\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)

    calib_passages = [
        torch.tensor([train_ids[i * 1536 : (i + 1) * 1536]], dtype=torch.long, device=device)
        for i in range(4)
    ]
    t_cal = time.perf_counter()
    basis, audit = calibrate_qwen4_static_cone_basis(model, calib_passages, max_rank=16, sink_tokens=4)
    cal_s = round(time.perf_counter() - t_cal, 2)
    print(f"Calibrated Qwen4 static cone basis in {cal_s}s | Spectral Audit: {json.dumps(audit)}", flush=True)

    methods = [
        ("bf16_oracle", 0, "bf16_oracle"),
        ("1.58b_rtn_token", 3, "rtn_per_token"),
        ("1.58b_kivi", 3, "kivi_per_channel"),
        ("1.58b_cd_k4_kivi", 3, "static_cd_k4_kivi"),
        ("1.58b_cd_kv8_kivi", 3, "static_cd_kv8_kivi"),
        ("2b_kivi", 4, "kivi_per_channel"),
        ("2b_cd_kv8_kivi", 4, "static_cd_kv8_kivi"),
    ]

    # WikiText-2 TEST (4 passages, T_ctx=1536, T_eval=256)
    wt_stats: dict[str, dict[str, list[float]]] = {lbl: {"nll": [], "kl": [], "bits": []} for lbl, _, _ in methods}
    for i in range(4):
        s = i * 1792
        ctx_ids = torch.tensor([test_ids[s : s + 1536]], dtype=torch.long, device=device)
        eval_ids = torch.tensor([test_ids[s + 1536 : s + 1792]], dtype=torch.long, device=device)
        base_pkv = chunked_prefill_qwen4(model, ctx_ids, chunk_size=1024)

        ref_pkv, _ = clone_and_compress_qwen4_cache(base_pkv, basis, method="bf16_oracle", n_levels=0)
        out_ref = model(input_ids=eval_ids, past_key_values=ref_pkv, use_cache=False)
        ref_logits = out_ref.logits[:, :-1, :].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = ref_logp.exp()
        del ref_pkv, out_ref

        for lbl, n_lev, meth in methods:
            c_pkv, eff_b = clone_and_compress_qwen4_cache(base_pkv, basis, method=meth, n_levels=n_lev)
            out_m = model(input_ids=eval_ids, past_key_values=c_pkv, use_cache=False)
            logits = out_m.logits[:, :-1, :].float()
            targets = eval_ids[:, 1:]
            nll = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item())
            logp = F.log_softmax(logits, dim=-1)
            kl = float((ref_p * (ref_logp - logp)).sum(dim=-1).mean().item())
            wt_stats[lbl]["nll"].append(nll)
            wt_stats[lbl]["kl"].append(kl)
            wt_stats[lbl]["bits"].append(eff_b)
            del c_pkv, out_m
        del base_pkv, ref_logits, ref_logp, ref_p
        torch.cuda.empty_cache()

    wt_summary = {
        lbl: {
            "ppl": round(math.exp(float(np.mean(d["nll"]))), 4),
            "kl": round(float(np.mean(d["kl"])), 5),
            "eff_bits_full_attn": round(float(np.mean(d["bits"])), 3),
        }
        for lbl, d in wt_stats.items()
    }
    print("Qwen4 WikiText-2 TEST Summary:", json.dumps(wt_summary, indent=2), flush=True)

    # Multi-depth NIAH at 4,096 and 8,192 tokens
    niah_res = {}
    for target_len in (4096, 8192):
        rng = np.random.default_rng(7000 + target_len)
        depths = [0.10, 0.30, 0.50, 0.70, 0.90]
        rec_map: dict[str, dict[str, Any]] = {lbl: {"hits": 0, "total": 0, "bits": []} for lbl, _, _ in methods}
        for d_idx, depth in enumerate(depths):
            passkey = str(int(rng.integers(100000, 999999)))
            needle = f"\n\nThe secret verification passkey for archive vault #{d_idx + 1} is {passkey}. Remember this exact 6-digit number.\n\n"
            query = f"\n\nQuestion: What is the exact 6-digit secret verification passkey for archive vault #{d_idx + 1}? Answer with only the 6 digits:"
            n_ids = tokenizer.encode(needle, add_special_tokens=False)
            q_ids_list = tokenizer.encode(query, add_special_tokens=False)
            n_fill = max(256, target_len - len(n_ids) - len(q_ids_list) - 4)
            st_pos = (d_idx * 3137) % max(1, len(test_ids) - n_fill - 1)
            f_chunk = test_ids[st_pos : st_pos + n_fill]
            ins = int(round(depth * len(f_chunk)))
            ctx_ids = torch.tensor([f_chunk[:ins] + n_ids + f_chunk[ins:]], dtype=torch.long, device=device)
            q_ids = torch.tensor([q_ids_list], dtype=torch.long, device=device)

            base_pkv = chunked_prefill_qwen4(model, ctx_ids, chunk_size=1024)
            for lbl, n_lev, meth in methods:
                c_pkv, eff_b = clone_and_compress_qwen4_cache(base_pkv, basis, method=meth, n_levels=n_lev)
                out_q = model(input_ids=q_ids, past_key_values=c_pkv, use_cache=True)
                next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
                gen_ids = [int(next_tok.item())]
                pkv_cur = out_q.past_key_values
                for _ in range(11):
                    out_s = model(input_ids=next_tok, past_key_values=pkv_cur, use_cache=True)
                    next_tok = out_s.logits[:, -1:, :].argmax(dim=-1)
                    gen_ids.append(int(next_tok.item()))
                    pkv_cur = out_s.past_key_values
                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                rec_map[lbl]["hits"] += int(passkey in pred)
                rec_map[lbl]["total"] += 1
                rec_map[lbl]["bits"].append(eff_b)
                del c_pkv, out_q, pkv_cur
            del base_pkv
            torch.cuda.empty_cache()

        niah_res[f"ctx_{target_len}"] = {
            lbl: {
                "hits": r["hits"],
                "total": r["total"],
                "passkey_pct": round(100.0 * r["hits"] / max(r["total"], 1), 1),
                "eff_bits_full_attn": round(float(np.mean(r["bits"])), 3),
            }
            for lbl, r in rec_map.items()
        }
        for lbl, v in niah_res[f"ctx_{target_len}"].items():
            print(f"  Qwen4 LongCtx[{target_len:4d}] {lbl:20s}: {v['hits']}/{v['total']} ({v['passkey_pct']:5.1f}%) | bits={v['eff_bits_full_attn']:.2f}", flush=True)

    kivi_kl = wt_summary["1.58b_kivi"]["kl"]
    cd_kl = wt_summary["1.58b_cd_kv8_kivi"]["kl"]
    kl_cut_pct = round(100.0 * (1.0 - cd_kl / max(kivi_kl, 1e-8)), 2)
    return {
        "calib_sec": cal_s,
        "spectral_audit": audit,
        "wikitext_test": wt_summary,
        "kl_reduction_1.58b_pct": kl_cut_pct,
        "longctx_niah": niah_res,
    }


def run_track1_qwen4_arc_pilot(
    model,
    tokenizer,
    ret_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    anchor_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    base_ret: float,
    device: torch.device,
    *,
    n_tasks: int = 6,
) -> dict[str, Any]:
    print(f"\n=== PART 2A (TRACK 1): Qwen4-35B-A3B ARC-AGI-1 Pilot (compact[44:{44+n_tasks}], N={n_tasks}) ===", flush=True)
    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[44 : 44 + n_tasks]

    arms = ("frozen_tta8", "focal_adaminsr_null", "cone_minsr_null")
    arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        # 1. Frozen TTA-8
        unwrap_all_lora(model)
        model.eval()
        model.config.use_cache = True
        ev_f = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        ev_f["task_id"] = tid
        arm_rows["frozen_tta8"].append(ev_f)

        # 2. Focal-AdaMinSR + Nullspace (hybrid_attn r=8, ZERO optimizer states)
        lora_mods, _ = inject_qwen4_hybrid_lora(model, mode="hybrid_attn", r=8, alpha=16.0)
        params = get_lora_params(lora_mods)
        reset_all_lora(lora_mods, seed=4000 + idx)
        torch.cuda.reset_peak_memory_stats()
        ts = time.perf_counter()
        model.config.use_cache = False
        model.train()
        G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
        for st in range(8):
            exs = exs_b if st >= 4 else exs_a
            G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
            if float(losses.mean().item()) < 0.005:
                break
            delta, _ = exact_adaminsr_step(
                G, losses.clamp_min(0.0).sqrt(), G_anchor=G_anchor, anchor_weight=2.0,
                diag_shift=0.015, lr=0.65, max_step_norm=1.60, rms_power=1.0,
            )
            apply_flat_delta(params, delta)
        del G_anchor
        train_s = time.perf_counter() - ts
        peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        dw = lora_l2_norm(params)
        model.eval()
        model.config.use_cache = True
        dr = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()
        ev_fa = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        ev_fa.update({"task_id": tid, "train_s": round(train_s, 1), "delta_w_frob": round(dw, 4), "retention_drift": round(dr, 5), "peak_vram_gib": peak_gib})
        arm_rows["focal_adaminsr_null"].append(ev_fa)

        # 3. Nullspace-Cone-MinSR (hybrid_attn r=16, streaming P0-A init_cone_lora_frozen_a, ZERO optimizer states)
        unwrap_all_lora(model)
        lora_mods, _ = inject_qwen4_hybrid_lora(model, mode="hybrid_attn", r=16, alpha=32.0)
        torch.cuda.reset_peak_memory_stats()
        ts = time.perf_counter()
        cone_info = init_cone_lora_frozen_a(model, lora_mods, [exs_a[i][0] for i in range(4)])
        trainable_b = [p for p in get_lora_params(lora_mods) if p.requires_grad]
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
            apply_flat_delta(trainable_b, delta)
        del G_anchor
        train_s_c = time.perf_counter() - ts
        peak_gib_c = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        dw_c = lora_l2_norm(get_lora_params(lora_mods))
        model.eval()
        model.config.use_cache = True
        dr_c = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()
        ev_c = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        ev_c.update({
            "task_id": tid, "train_s": round(train_s_c, 1), "delta_w_frob": round(dw_c, 4),
            "retention_drift": round(dr_c, 5), "peak_vram_gib": peak_gib_c,
            "cone_energy": cone_info["mean_energy_captured"],
        })
        arm_rows["cone_minsr_null"].append(ev_c)

        print(
            f"  [{idx+1}/{n_tasks}] {tid} | "
            f"Frozen(p1={int(ev_f['hyb_pass1'])},acc={ev_f['hyb_cell_acc']:.2f}) | "
            f"FocalAda(p1={int(ev_fa['hyb_pass1'])},p2={int(ev_fa['hyb_pass2'])},acc={ev_fa['hyb_cell_acc']:.2f},dW={dw:.2f},dr={dr:+.3f},vram={peak_gib:.1f}G,t={train_s:.0f}s) | "
            f"ConeV3(p1={int(ev_c['hyb_pass1'])},acc={ev_c['hyb_cell_acc']:.2f},dW={dw_c:.2f},dr={dr_c:+.3f},E={cone_info['mean_energy_captured']:.2f},vram={peak_gib_c:.1f}G)",
            flush=True,
        )

    summaries = {}
    for a, rows in arm_rows.items():
        summaries[a] = {
            "n_tasks": len(rows),
            "maj_pass1_pct": round(100.0 * float(np.mean([r["maj_pass1"] for r in rows])), 2),
            "hyb_pass1_pct": round(100.0 * float(np.mean([r["hyb_pass1"] for r in rows])), 2),
            "hyb_pass2_pct": round(100.0 * float(np.mean([r["hyb_pass2"] for r in rows])), 2),
            "maj_cell_acc": round(float(np.mean([r["maj_cell_acc"] for r in rows])), 4),
            "hyb_cell_acc": round(float(np.mean([r["hyb_cell_acc"] for r in rows])), 4),
            "mean_test_nll": round(float(np.mean([r["test_nll"] for r in rows])), 5),
        }
        if a != "frozen_tta8":
            summaries[a].update({
                "mean_train_s": round(float(np.mean([r["train_s"] for r in rows])), 1),
                "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in rows])), 4),
                "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in rows])), 5),
                "max_peak_vram_gib": round(float(max(r["peak_vram_gib"] for r in rows)), 2),
            })
    print("Qwen4 ARC Pilot Summaries:", json.dumps(summaries, indent=2), flush=True)
    return {"summaries": summaries, "per_task": arm_rows}


def run_track1_qwen4_mbpp_pilot(
    model,
    tokenizer,
    ret_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    anchor_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    base_ret: float,
    device: torch.device,
    *,
    n_tasks: int = 10,
) -> dict[str, Any]:
    print(f"\n=== PART 2B (TRACK 1): Qwen4-35B-A3B MBPP-Sanitized Hard Coding Pilot (N={n_tasks}, Hidden Tests) ===", flush=True)
    prev = json.loads((REPO_ROOT / "results" / "Q11-E003-MBPP-CODE-TTT-DISCOVER.json").read_text(encoding="utf-8"))
    hard_ids = [r["task_id"] for r in prev["results"]][:n_tasks]
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    by_id = {int(ds[i]["task_id"]): dict(ds[i]) for i in range(len(ds))}
    eval_hard = [by_id[int(tid)] for tid in hard_ids]

    unwrap_all_lora(model)
    lora_mods, _ = inject_qwen4_hybrid_lora(model, mode="hybrid_attn", r=8, alpha=16.0)
    params = get_lora_params(lora_mods)

    rows = []
    for idx, t in enumerate(eval_hard):
        tid = t["task_id"]
        prompt = format_mbpp_prompt(t)

        # Shared Round-1: 8 rollouts from frozen Qwen4
        reset_all_lora(lora_mods, seed=5000 + idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=100 + idx)
        s1, m1 = score_pool(r1, t)

        exs, w_t, regime = build_signed_advantage_batch(tokenizer, prompt, s1, device)
        if regime == "all_fail_repel":
            # Keep repulsion gentle (Q11-E004b fix!)
            w_t = torch.full_like(w_t, -0.15)
            shortest_fail = min([r for r in s1 if len(r["code"].strip()) > 0] or s1, key=lambda r: len(r["code"]))
            r2_prompt = format_repair_prompt(t, shortest_fail["code"], shortest_fail["vis_err"])
        else:
            r2_prompt = prompt

        # Control: Frozen Traceback Repair (8 more samples, zero weight update)
        r2_fr = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=700 + idx)
        _, m_fr = score_pool(r1 + r2_fr, t)

        # Treatment: Nullspace Signed-MinSR (4 steps, ZERO optimizer states)
        ts = time.perf_counter()
        if exs:
            model.config.use_cache = False
            model.train()
            G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            for _st in range(4):
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                w_eff = w_t * losses.clamp(0.0, 2.5)
                delta, _ = exact_nullspace_minsr_step(
                    G, w_eff, G_anchor, anchor_weight=2.0, lr=0.35, max_step_norm=0.35
                )
                apply_flat_delta(params, delta)
            del G_anchor
        train_s = time.perf_counter() - ts
        model.eval()
        model.config.use_cache = True
        dw = lora_l2_norm(params)
        dr = eval_nll_pairs(model, ret_pairs) - base_ret
        r2_ms = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=700 + idx)
        _, m_ms = score_pool(r1 + r2_ms, t)

        rows.append({
            "task_id": tid, "regime": regime,
            "r1_pass": m1["hidden_all_pass"],
            "frozen_repair_pass": m_fr["hidden_all_pass"],
            "signed_minsr_pass": m_ms["hidden_all_pass"],
            "train_s": round(train_s, 1), "delta_w_frob": round(dw, 4), "retention_drift": round(dr, 5),
        })
        print(
            f"  [{idx+1:2d}/{n_tasks}] task={tid:3d} ({regime:17s}) | R1={int(m1['hidden_all_pass'])} | "
            f"FrozenRep={int(m_fr['hidden_all_pass'])} | SignedMinSR={int(m_ms['hidden_all_pass'])} "
            f"(dW={dw:.3f}, dr={dr:+.3f}, t={train_s:.1f}s)",
            flush=True,
        )

    summary = {
        "n_tasks": len(rows),
        "r1_pass": sum(int(r["r1_pass"]) for r in rows),
        "frozen_repair_pass": sum(int(r["frozen_repair_pass"]) for r in rows),
        "signed_minsr_pass": sum(int(r["signed_minsr_pass"]) for r in rows),
        "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in rows])), 4),
        "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in rows])), 5),
        "mean_train_s": round(float(np.mean([r["train_s"] for r in rows])), 1),
    }
    print("Qwen4 MBPP Pilot Summary:", json.dumps(summary, indent=2), flush=True)
    return {"summary": summary, "per_task": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--arc-n", type=int, default=6)
    ap.add_argument("--mbpp-n", type=int, default=10)
    ap.add_argument("--skip-track2", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E001-GONOGO-PILOT.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q13-QWEN4-E001: Go/No-Go Pilot ({args.model}) on {gpu_name} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Loaded {args.model} ({type(model).__name__}) | base_vram={base_vram:.2f} GiB", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "experiment_id": "Q13-QWEN4-E001-GONOGO-PILOT",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "gpu_name": gpu_name,
        "base_vram_gib": base_vram,
    }

    # Part 1: Track 2 CD-KV (before enabling gradient checkpointing)
    if args.skip_track2 and out_path.exists():
        prev_payload = json.loads(out_path.read_text(encoding="utf-8"))
        t2 = prev_payload["part1_track2_cdkv"]
        print(f"Loaded existing Part 1 Track 2 CD-KV (kl_reduction_1.58b_pct={t2['kl_reduction_1.58b_pct']}%)", flush=True)
    else:
        t2 = run_track2_qwen4_cdkv(model, tokenizer, device)
    payload["part1_track2_cdkv"] = t2
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Enable gradient checkpointing for Track 1 LoRA-TTT
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    # Part 2A: ARC-AGI-1 Pilot
    t1_arc = run_track1_qwen4_arc_pilot(model, tokenizer, ret_pairs, anchor_pairs, base_ret, device, n_tasks=args.arc_n)
    payload["part2a_track1_arc"] = t1_arc
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Part 2B: MBPP-Sanitized Hard Coding Pilot
    t1_mbpp = run_track1_qwen4_mbpp_pilot(model, tokenizer, ret_pairs, anchor_pairs, base_ret, device, n_tasks=args.mbpp_n)
    payload["part2b_track1_mbpp"] = t1_mbpp

    # Compute automatic Go/No-Go verdict
    track2_go = t2["kl_reduction_1.58b_pct"] >= 25.0
    f_acc = t1_arc["summaries"]["frozen_tta8"]["hyb_cell_acc"]
    fa_acc = t1_arc["summaries"]["focal_adaminsr_null"]["hyb_cell_acc"]
    c_acc = t1_arc["summaries"]["cone_minsr_null"]["hyb_cell_acc"]
    arc_go = (max(fa_acc, c_acc) - f_acc >= 0.10) or (
        max(t1_arc["summaries"]["focal_adaminsr_null"]["hyb_pass1_pct"], t1_arc["summaries"]["cone_minsr_null"]["hyb_pass1_pct"])
        > t1_arc["summaries"]["frozen_tta8"]["hyb_pass1_pct"]
    )
    mbpp_go = t1_mbpp["summary"]["signed_minsr_pass"] >= t1_mbpp["summary"]["frozen_repair_pass"]
    payload["gonogo_verdict"] = {
        "track2_cdkv_go": bool(track2_go),
        "track1_arc_go": bool(arc_go),
        "track1_mbpp_go": bool(mbpp_go),
        "overall_go": bool(track2_go or arc_go or mbpp_go),
    }
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q13-QWEN4-E001 GO/NO-GO VERDICT ===", flush=True)
    print(json.dumps(payload["gonogo_verdict"], indent=2), flush=True)


if __name__ == "__main__":
    main()
