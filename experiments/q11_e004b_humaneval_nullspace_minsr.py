"""Q11-E004b (Iteration 2 on Coding): Fixed Signed-Advantage + Nullspace-Anchored Cone-LoRA MinSR
on the EXACT SAME 35 Hard Official HumanEval Tasks from Q11-E004.

Fixes the exact mathematical root cause diagnosed in Q11-E004 (where `mean(|w|) = 1.0` accidentally
re-normalized `all_fail_repel` `-0.30` all the way back up to `-1.00`, causing aggressive negative
gradient ascent and `dr = +1.033` retention drift on `HumanEval/32`!):
  1. Honest Signed-Advantage Scaling:
       - Mixed pass/fail: `+1.0` on passing rollouts, `-0.20` gentle contrastive repulsion on failing.
       - All fail (`0/8` pass): genuinely gentle `-0.15` repulsion (NEVER re-normalized up to `-1.0`!)
         plus strict loss ceiling `<= 2.5` so broken trajectories cannot explode logits!
       - All pass: `+0.50` gentle reinforcement (no over-perturbation!).
  2. Exact Isometry `Cone-LoRA` (`r=16`, frozen orthonormal `A = V_16(X_task)^T`, `B`-only trainable)
     + `Nullspace-Anchored MinSR` (`G_anchor delta = 0` on 4 disjoint general-knowledge anchors!)
     mathematically suppressing general-knowledge forgetting (`retention_drift -> ~0.0`)!

Reuses the exact 35 hard HumanEval task IDs from `results/Q11-E004-SPARK-4B-HUMANEVAL-SIGNED-MINSR.json`
for 100% zero-confound apples-to-apples comparison!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.q11_e004_humaneval_signed_minsr import (
    RETENTION_PROBES,
    eval_nll_pairs,
    extract_visible_check_code,
    format_he_prompt,
    format_he_repair_prompt,
    sample_code,
    score_pool,
    tokenize_pair,
)
from src.ttt_minsr.lora_v2 import (
    collect_per_example_trainable_grads,
    exact_nullspace_minsr_step,
    init_cone_lora_frozen_a,
    inject_lora_filtered,
)
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)

# Strictly DISJOINT from RETENTION_PROBES (zero eval leakage!)
NULLSPACE_ANCHORS = [
    ("Question: What is the chemical symbol for gold?\nAnswer:", " Au\n"),
    ("Question: Solve 3x + 7 = 22 for x.\nAnswer:", " 5\n"),
    ("Question: Who wrote the play Hamlet?\nAnswer:", " William Shakespeare\n"),
    ("Question: What is the boiling point of water at sea level in Celsius?\nAnswer:", " 100\n"),
]


def build_calibrated_signed_batch(
    tokenizer,
    prompt: str,
    scored: list[dict[str, Any]],
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, str]:
    """Fixed signed-advantage weights that NEVER scale all-negative vectors up to -1.0!"""
    valid = [r for r in scored if len(r["code"].strip()) > 0]
    if not valid:
        return [], torch.empty(0, device=device), "empty"
    n_pass = sum(int(r["vis_pass"]) for r in valid)
    if 0 < n_pass < len(valid):
        # Positive +1.0 on passing rollouts, gentle -0.20 contrastive push on failing rollouts
        raw_w = [1.0 if r["vis_pass"] else -0.20 for r in valid]
        regime = "mixed_contrastive"
    elif n_pass == 0:
        # Genuinely gentle -0.15 repulsion (kept at -0.15, NOT amplified to -1.0!)
        raw_w = [-0.15 for _ in valid]
        regime = "all_fail_gentle"
    else:
        raw_w = [0.50 for _ in valid]
        regime = "all_pass"
    exs = [tokenize_pair(tokenizer, prompt, r["code"] + "\n```\n", device) for r in valid]
    return exs, torch.tensor(raw_w, device=device, dtype=torch.float32), regime


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument(
        "--prev-json",
        default=str(REPO_ROOT / "results" / "Q11-E004-SPARK-4B-HUMANEVAL-SIGNED-MINSR.json"),
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "Q11-E004B-HUMANEVAL-NULLSPACE-CONE-MINSR.json"),
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E004b: Fixed Signed-Advantage + Nullspace Cone-LoRA MinSR ({args.model}) on {gpu_name} ===", flush=True)

    prev = json.loads(Path(args.prev_json).read_text(encoding="utf-8"))
    hard_ids = [r["task_id"] for r in prev["results"]]
    prev_by_id = {r["task_id"]: r for r in prev["results"]}
    ds = load_dataset("openai/openai_humaneval", split="test")
    by_id = {ds[i]["task_id"]: dict(ds[i]) for i in range(len(ds))}
    eval_hard = [by_id[tid] for tid in hard_ids]
    print(f"Loaded exact {len(eval_hard)} hard HumanEval tasks from Q11-E004.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map={"": device}
        )
    model.config.use_cache = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Exact-Isometry Cone-LoRA r=16 (fewer trainable params 5.0M vs 5.9M!)
    lora_mods, _ = inject_lora_filtered(model, ("q_proj", "k_proj", "v_proj", "o_proj"), r=16, alpha=16.0)
    lora_params = get_lora_params(lora_mods)
    trainable_b = [m.lora_B for m in lora_mods]

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for h_idx, t in enumerate(eval_hard):
        tid = t["task_id"]
        vis_check, _ = extract_visible_check_code(t["test"], n_vis_asserts=1)
        prompt = format_he_prompt(t)

        # Shared Round-1: exact same seed 200+h_idx as Q11-E004
        reset_all_lora(lora_mods, seed=6000 + h_idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=200 + h_idx)
        sc_r1, _ = score_pool(r1, t, vis_check)
        has_pass = any(r["vis_pass"] for r in sc_r1)

        if not has_pass:
            best_fail = min(sc_r1, key=lambda r: (len(r["code"]) == 0, len(r["code"])))
            r2_prompt = format_he_repair_prompt(t, best_fail["code"], best_fail["vis_err"])
        else:
            r2_prompt = prompt

        # Frozen Traceback Repair control (same exact seed 400+h_idx)
        r2_frep = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_frep = score_pool(r1 + r2_frep, t, vis_check)

        exs, w_cal, regime = build_calibrated_signed_batch(tokenizer, prompt, sc_r1, device)

        # Arm A: Fixed Signed-Advantage Cone-LoRA MinSR (NO nullspace anchors, ablation)
        if exs:
            init_cone_lora_frozen_a(model, lora_mods, [exs[0][0]])
            model.config.use_cache = False
            model.train()
            for _ in range(4):
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                w_step = w_cal.clone()
                for ex_i in range(len(exs)):
                    if float(w_step[ex_i].item()) < 0.0 and float(losses[ex_i].item()) > 2.5:
                        w_step[ex_i] = 0.0
                if float(w_step.abs().sum().item()) < 1e-8:
                    break
                delta, _ = exact_nullspace_minsr_step(
                    G, w_step, G_anchor=None, diag_shift=0.10, lr=0.22, max_step_norm=0.20
                )
                apply_flat_delta(trainable_b, delta)
            torch.cuda.empty_cache()
        else:
            reset_all_lora(lora_mods, seed=6000 + h_idx)
        model.eval()
        dw_plain = lora_l2_norm(lora_params)
        dr_plain = eval_nll_pairs(model, ret_pairs) - base_ret
        model.config.use_cache = True
        r2_plain = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_plain = score_pool(r1 + r2_plain, t, vis_check)

        # Arm B: Fixed Signed-Advantage + NULLSPACE-ANCHORED Cone-LoRA MinSR (`G_anchor delta = 0`!)
        if exs:
            init_cone_lora_frozen_a(model, lora_mods, [exs[0][0]])
            model.config.use_cache = False
            model.train()
            G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            for _ in range(4):
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                w_step = w_cal.clone()
                for ex_i in range(len(exs)):
                    if float(w_step[ex_i].item()) < 0.0 and float(losses[ex_i].item()) > 2.5:
                        w_step[ex_i] = 0.0
                if float(w_step.abs().sum().item()) < 1e-8:
                    break
                delta, _ = exact_nullspace_minsr_step(
                    G, w_step, G_anchor=G_anchor, anchor_weight=3.0,
                    diag_shift=0.10, lr=0.25, max_step_norm=0.20,
                )
                apply_flat_delta(trainable_b, delta)
            del G_anchor
            torch.cuda.empty_cache()
        else:
            reset_all_lora(lora_mods, seed=6000 + h_idx)
        model.eval()
        dw_null = lora_l2_norm(lora_params)
        dr_null = eval_nll_pairs(model, ret_pairs) - base_ret
        model.config.use_cache = True
        r2_null = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_null = score_pool(r1 + r2_null, t, vis_check)

        p_old = prev_by_id[tid]
        row = {
            "task_id": tid,
            "regime": regime,
            "prev_bon16_pass": bool(p_old["frozen_bon16_pass"]),
            "prev_adamw_pass": bool(p_old["signed_adamw_pass"]),
            "prev_minsr_v1_pass": bool(p_old["signed_minsr_pass"]),
            "frozen_repair_pass": bool(ev_frep["hidden_all_pass"]),
            "cone_minsr_v2_pass": bool(ev_plain["hidden_all_pass"]),
            "null_cone_minsr_pass": bool(ev_null["hidden_all_pass"]),
            "cone_dw": round(dw_plain, 4),
            "null_dw": round(dw_null, 4),
            "cone_drift": round(dr_plain, 5),
            "null_drift": round(dr_null, 5),
            "prev_minsr_v1_drift": p_old["minsr_ret_drift"],
            "prev_adamw_drift": p_old["adamw_ret_drift"],
        }
        rows.append(row)
        print(
            f"[{h_idx+1:2d}/{len(eval_hard)}] {tid:14s} ({regime:17s}) | "
            f"Adam(v1)={int(row['prev_adamw_pass'])} | MinSR(v1)={int(row['prev_minsr_v1_pass'])}(dr={row['prev_minsr_v1_drift']:+.3f}) | "
            f"Cone-v2={int(row['cone_minsr_v2_pass'])}(dW={dw_plain:.2f},dr={dr_plain:+.3f}) | "
            f"Null-Cone={int(row['null_cone_minsr_pass'])}(dW={dw_null:.2f},dr={dr_null:+.3f})",
            flush=True,
        )
        out_path.write_text(json.dumps({"model": args.model, "n_done": len(rows), "results": rows}, indent=2), encoding="utf-8")

    summary = {
        "n_hard": len(rows),
        "prev_bon16_n": sum(int(r["prev_bon16_pass"]) for r in rows),
        "frozen_repair_n": sum(int(r["frozen_repair_pass"]) for r in rows),
        "prev_adamw_n": sum(int(r["prev_adamw_pass"]) for r in rows),
        "prev_minsr_v1_n": sum(int(r["prev_minsr_v1_pass"]) for r in rows),
        "cone_minsr_v2_n": sum(int(r["cone_minsr_v2_pass"]) for r in rows),
        "null_cone_minsr_n": sum(int(r["null_cone_minsr_pass"]) for r in rows),
        "prev_adamw_mean_abs_drift": round(float(np.mean([abs(r["prev_adamw_drift"]) for r in rows])), 5),
        "prev_minsr_v1_mean_abs_drift": round(float(np.mean([abs(r["prev_minsr_v1_drift"]) for r in rows])), 5),
        "cone_minsr_v2_mean_abs_drift": round(float(np.mean([abs(r["cone_drift"]) for r in rows])), 5),
        "null_cone_minsr_mean_abs_drift": round(float(np.mean([abs(r["null_drift"]) for r in rows])), 5),
        "cone_mean_dw": round(float(np.mean([r["cone_dw"] for r in rows])), 4),
        "null_mean_dw": round(float(np.mean([r["null_dw"] for r in rows])), 4),
    }
    payload = {
        "experiment_id": "Q11-E004B-HUMANEVAL-NULLSPACE-CONE-MINSR",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "summary": summary,
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E004B FIXED NULLSPACE CONE-MINSR HUMANEVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
