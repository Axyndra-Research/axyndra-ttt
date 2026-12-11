"""Q13-QWEN4-E004: Official Verifiable Coding Suite (`MBPP-Sanitized` 30 Hard Tasks + OpenAI `HumanEval` 35 Hard Tasks)
on `Qwen/Qwen4-35B-A3B-FP8` with Strictly Hidden Test Suites.

Compares matched-budget arms (16 total rollouts per task, zero hidden tests ever seen during TTT):
  - `Frozen R1 (BoN-8)`         : 8 Round-1 rollouts from Frozen Qwen4-35B-A3B-FP8
  - `Frozen Traceback Repair`   : Control — 8 Round-1 + 8 Round-2 rollouts (traceback prompt on 0/8 fails, zero weight update)
  - `Nullspace Signed-MinSR`    : Treatment — Zero-optimizer-state 4-step `Nullspace Signed-MinSR` on Qwen4's
                                  BF16 `hybrid_attn` LoRA (`r=8`, bypassing all 256 FP8 experts!) + 8 Round-2 rollouts

Supports `--suite mbpp|humaneval|both` and `--resume`, saving incrementally after every task.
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
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from experiments.q11_e003b_code_traceback_minsr import (
    build_signed_advantage_batch,
    format_mbpp_prompt,
    format_repair_prompt,
    sample_code,
    score_pool,
)
from experiments.q11_e004_humaneval_signed_minsr import (
    build_signed_advantage_batch as build_humaneval_signed_batch,
    extract_visible_check_code,
    format_he_prompt as format_humaneval_prompt,
    format_he_repair_prompt as format_humaneval_repair_prompt,
    score_pool as score_humaneval_pool,
)
from experiments.q11_e007_lora_v3_iter2 import (
    NULLSPACE_ANCHORS,
    RETENTION_PROBES,
    eval_nll_pairs,
    tokenize_pair,
)
from src.ttt_minsr.lora_v2 import (
    collect_per_example_trainable_grads,
    exact_nullspace_minsr_step,
)
from src.ttt_minsr.minsr_lora import (
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)
from src.ttt_minsr.qwen4_adapter import inject_qwen4_hybrid_lora


def summarize_coding_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_tasks": 0}
    return {
        "n_tasks": n,
        "r1_pass": sum(int(r["r1_pass"]) for r in rows),
        "r1_pct": round(100.0 * sum(int(r["r1_pass"]) for r in rows) / n, 2),
        "frozen_repair_pass": sum(int(r["frozen_repair_pass"]) for r in rows),
        "frozen_repair_pct": round(100.0 * sum(int(r["frozen_repair_pass"]) for r in rows) / n, 2),
        "signed_minsr_pass": sum(int(r["signed_minsr_pass"]) for r in rows),
        "signed_minsr_pct": round(100.0 * sum(int(r["signed_minsr_pass"]) for r in rows) / n, 2),
        "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in rows])), 4),
        "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in rows])), 5),
        "mean_train_s": round(float(np.mean([r["train_s"] for r in rows])), 1),
    }


def run_mbpp(model, tokenizer, lora_mods, params, ret_pairs, anchor_pairs, base_ret, device, n_tasks: int, existing: list[dict[str, Any]], save_cb) -> list[dict[str, Any]]:
    prev = json.loads((REPO_ROOT / "results" / "Q11-E003-MBPP-CODE-TTT-DISCOVER.json").read_text(encoding="utf-8"))
    hard_ids = [r["task_id"] for r in prev["results"]][:n_tasks]
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    by_id = {int(ds[i]["task_id"]): dict(ds[i]) for i in range(len(ds))}
    eval_hard = [by_id[int(tid)] for tid in hard_ids]

    rows = list(existing)
    done = {int(r["task_id"]) for r in rows}
    print(f"\n=== MBPP-Sanitized Hard Coding (N={len(eval_hard)}, resume={len(done)}) ===", flush=True)
    for idx, t in enumerate(eval_hard):
        tid = int(t["task_id"])
        if tid in done:
            continue
        prompt = format_mbpp_prompt(t)
        reset_all_lora(lora_mods, seed=5000 + idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=100 + idx)
        s1, m1 = score_pool(r1, t)
        exs, w_t, regime = build_signed_advantage_batch(tokenizer, prompt, s1, device)
        if regime == "all_fail_repel":
            w_t = torch.full_like(w_t, -0.15)
            shortest_fail = min([r for r in s1 if len(r["code"].strip()) > 0] or s1, key=lambda r: len(r["code"]))
            r2_prompt = format_repair_prompt(t, shortest_fail["code"], shortest_fail["vis_err"])
        else:
            r2_prompt = prompt

        r2_fr = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=700 + idx)
        _, m_fr = score_pool(r1 + r2_fr, t)

        ts = time.perf_counter()
        if exs:
            model.config.use_cache = False
            model.train()
            G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            for _st in range(4):
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                w_eff = w_t * losses.clamp(0.0, 2.5)
                delta, _ = exact_nullspace_minsr_step(G, w_eff, G_anchor, anchor_weight=2.0, lr=0.35, max_step_norm=0.35)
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
        save_cb("mbpp", rows)
        summ = summarize_coding_rows(rows)
        print(
            f"  [MBPP {len(rows):2d}/{len(eval_hard)}] task={tid:3d} ({regime:15s}) | "
            f"R1={summ['r1_pass']} FrozenRep={summ['frozen_repair_pass']} SignedMinSR={summ['signed_minsr_pass']} "
            f"| dW={dw:.3f} dr={dr:+.3f}",
            flush=True,
        )
        torch.cuda.empty_cache()
    return rows


def run_humaneval(model, tokenizer, lora_mods, params, ret_pairs, anchor_pairs, base_ret, device, n_tasks: int, existing: list[dict[str, Any]], save_cb) -> list[dict[str, Any]]:
    prev_path = REPO_ROOT / "results" / "Q11-E004B-HUMANEVAL-NULLSPACE-MINSR.json"
    ds = load_dataset("openai/openai_humaneval", split="test")
    by_id = {str(ds[i]["task_id"]): dict(ds[i]) for i in range(len(ds))}
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        hard_ids = [str(r["task_id"]) for r in prev.get("per_task", prev.get("results", []))][:n_tasks]
        eval_hard = [by_id[tid] for tid in hard_ids if tid in by_id]
    else:
        eval_hard = [dict(ds[i]) for i in range(min(n_tasks, len(ds)))]

    rows = list(existing)
    done = {str(r["task_id"]) for r in rows}
    print(f"\n=== OpenAI HumanEval Hard Coding (N={len(eval_hard)}, resume={len(done)}) ===", flush=True)
    for idx, t in enumerate(eval_hard):
        tid = str(t["task_id"])
        if tid in done:
            continue
        prompt = format_humaneval_prompt(t)
        vis_check, _ = extract_visible_check_code(t["test"], n_vis_asserts=1)
        reset_all_lora(lora_mods, seed=6000 + idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=200 + idx)
        s1, m1 = score_humaneval_pool(r1, t, vis_check)
        exs, w_t, regime = build_humaneval_signed_batch(tokenizer, prompt, s1, device)
        if regime == "all_fail_repel":
            w_t = torch.full_like(w_t, -0.15)
            shortest_fail = min([r for r in s1 if len(r["code"].strip()) > 0] or s1, key=lambda r: len(r["code"]))
            r2_prompt = format_humaneval_repair_prompt(t, shortest_fail["code"], shortest_fail["vis_err"])
        else:
            r2_prompt = prompt

        r2_fr = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=800 + idx)
        _, m_fr = score_humaneval_pool(r1 + r2_fr, t, vis_check)

        ts = time.perf_counter()
        if exs:
            model.config.use_cache = False
            model.train()
            G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            for _st in range(4):
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                w_eff = w_t * losses.clamp(0.0, 2.5)
                delta, _ = exact_nullspace_minsr_step(G, w_eff, G_anchor, anchor_weight=2.0, lr=0.35, max_step_norm=0.35)
                apply_flat_delta(params, delta)
            del G_anchor
        train_s = time.perf_counter() - ts
        model.eval()
        model.config.use_cache = True
        dw = lora_l2_norm(params)
        dr = eval_nll_pairs(model, ret_pairs) - base_ret
        r2_ms = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=800 + idx)
        _, m_ms = score_humaneval_pool(r1 + r2_ms, t, vis_check)

        rows.append({
            "task_id": tid, "regime": regime,
            "r1_pass": m1["hidden_all_pass"],
            "frozen_repair_pass": m_fr["hidden_all_pass"],
            "signed_minsr_pass": m_ms["hidden_all_pass"],
            "train_s": round(train_s, 1), "delta_w_frob": round(dw, 4), "retention_drift": round(dr, 5),
        })
        save_cb("humaneval", rows)
        summ = summarize_coding_rows(rows)
        print(
            f"  [HE {len(rows):2d}/{len(eval_hard)}] task={tid:12s} ({regime:15s}) | "
            f"R1={summ['r1_pass']} FrozenRep={summ['frozen_repair_pass']} SignedMinSR={summ['signed_minsr_pass']} "
            f"| dW={dw:.3f} dr={dr:+.3f}",
            flush=True,
        )
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--suite", default="both", choices=("mbpp", "humaneval", "both"))
    ap.add_argument("--mbpp-n", type=int, default=30)
    ap.add_argument("--humaneval-n", type=int, default=35)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E004-CODING-SUITE.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "experiment_id": "Q13-QWEN4-E004-CODING-SUITE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "gpu_name": gpu_name,
        "mbpp": {"summary": {}, "per_task": []},
        "humaneval": {"summary": {}, "per_task": []},
    }
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    payload["base_vram_gib"] = round(torch.cuda.memory_allocated() / (1024**3), 2)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    base_ret = eval_nll_pairs(model, ret_pairs)

    lora_mods, _ = inject_qwen4_hybrid_lora(model, mode="hybrid_attn", r=8, alpha=16.0)
    params = get_lora_params(lora_mods)

    def _save(name: str, rows: list[dict[str, Any]]) -> None:
        payload[name] = {"summary": summarize_coding_rows(rows), "per_task": rows}
        payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.suite in ("mbpp", "both"):
        run_mbpp(model, tokenizer, lora_mods, params, ret_pairs, anchor_pairs, base_ret, device, args.mbpp_n, payload["mbpp"]["per_task"], _save)
    if args.suite in ("humaneval", "both"):
        run_humaneval(model, tokenizer, lora_mods, params, ret_pairs, anchor_pairs, base_ret, device, args.humaneval_n, payload["humaneval"]["per_task"], _save)

    print("\n=== Q13-QWEN4-E004 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
