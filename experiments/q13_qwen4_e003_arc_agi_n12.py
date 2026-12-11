"""Q13-QWEN4-E003: Full Official ARC-AGI-1 Evaluation (`compact[44:56]`, N=12 Strictly Untouched)
on `Qwen/Qwen4-35B-A3B-FP8` (Hybrid Gated-DeltaNet + QSA + 256-Expert Sparse MoE).

Direct apples-to-apples comparison to `Qwen3-30B-A3B` (`Q11-E015`: 33.3% Pass@1 / 91.1% HYB cell acc):
  - `frozen_tta8`        : Frozen Qwen4-35B-A3B-FP8 with 8-view D4 x S9 symmetry TTA + HYB/LL reranking
  - `focal_adaminsr_null`: Zero-optimizer-state `Focal-AdaMinSR + Nullspace` on BF16 hybrid attention LoRA
  - `cone_minsr_null`    : Zero-optimizer-state `Nullspace-Cone-MinSR` (P0-A streaming X-SVD frozen-A + exact B)

Supports `--resume` and `--arms` so we can run all arms or only the Go/No-Go winner(s), saving incrementally.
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
from transformers import AutoModelForMultimodalLM, AutoTokenizer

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
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)
from src.ttt_minsr.qwen4_adapter import inject_qwen4_hybrid_lora


def summarize_arms(arm_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for a, rows in arm_rows.items():
        if not rows:
            continue
        s: dict[str, Any] = {
            "n_tasks": len(rows),
            "maj_pass1_pct": round(100.0 * float(np.mean([r["maj_pass1"] for r in rows])), 2),
            "hyb_pass1_pct": round(100.0 * float(np.mean([r["hyb_pass1"] for r in rows])), 2),
            "hyb_pass2_pct": round(100.0 * float(np.mean([r["hyb_pass2"] for r in rows])), 2),
            "maj_cell_acc": round(float(np.mean([r["maj_cell_acc"] for r in rows])), 4),
            "hyb_cell_acc": round(float(np.mean([r["hyb_cell_acc"] for r in rows])), 4),
            "mean_test_nll": round(float(np.mean([r["test_nll"] for r in rows])), 5),
        }
        if a != "frozen_tta8":
            s.update({
                "mean_train_s": round(float(np.mean([r["train_s"] for r in rows])), 1),
                "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in rows])), 4),
                "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in rows])), 5),
                "max_peak_vram_gib": round(float(max(r["peak_vram_gib"] for r in rows)), 2),
            })
        out[a] = s
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--start-idx", type=int, default=44)
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--lora-mode", default="hybrid_attn", choices=("hybrid_attn", "full_attn_only"))
    ap.add_argument("--arms", nargs="+", default=["frozen_tta8", "focal_adaminsr_null", "cone_minsr_null"])
    ap.add_argument("--focal-lr", type=float, default=0.65)
    ap.add_argument("--focal-steps", type=int, default=8)
    ap.add_argument("--cone-lr", type=float, default=0.45)
    ap.add_argument("--cone-steps", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E003-ARC-AGI-N12.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in args.arms}
    done_tids: set[str] = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for a in args.arms:
            if a in prev.get("per_task", {}):
                arm_rows[a] = prev["per_task"][a]
        # Task is done if present in every requested arm
        if args.arms:
            done_tids = set.intersection(*[{r["task_id"] for r in arm_rows[a]} for a in args.arms])
        print(f"Resuming ARC-AGI-1 from {len(done_tids)} completed tasks...", flush=True)

    print(
        f"=== Q13-QWEN4-E003: Official ARC-AGI-1 compact[{args.start_idx}:{args.start_idx+args.n_tasks}] "
        f"(N={args.n_tasks}, mode={args.lora_mode}, arms={args.arms}) on {gpu_name} ===",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Loaded {args.model} | base_vram={base_vram:.2f} GiB", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    base_ret = eval_nll_pairs(model, ret_pairs)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[args.start_idx : args.start_idx + args.n_tasks]

    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        if tid in done_tids:
            continue
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        if "frozen_tta8" in args.arms and tid not in {r["task_id"] for r in arm_rows["frozen_tta8"]}:
            unwrap_all_lora(model)
            model.eval()
            model.config.use_cache = True
            ev_f = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
            ev_f["task_id"] = tid
            arm_rows["frozen_tta8"].append(ev_f)

        if "focal_adaminsr_null" in args.arms and tid not in {r["task_id"] for r in arm_rows["focal_adaminsr_null"]}:
            unwrap_all_lora(model)
            lora_mods, _ = inject_qwen4_hybrid_lora(model, mode=args.lora_mode, r=8, alpha=16.0)
            params = get_lora_params(lora_mods)
            reset_all_lora(lora_mods, seed=4000 + idx)
            torch.cuda.reset_peak_memory_stats()
            ts = time.perf_counter()
            model.config.use_cache = False
            model.train()
            G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            for st in range(args.focal_steps):
                exs = exs_b if st >= (args.focal_steps // 2) else exs_a
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                if float(losses.mean().item()) < 0.005:
                    break
                delta, _ = exact_adaminsr_step(
                    G, losses.clamp_min(0.0).sqrt(), G_anchor=G_anchor, anchor_weight=2.0,
                    diag_shift=0.015, lr=args.focal_lr, max_step_norm=1.60, rms_power=1.0,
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

        if "cone_minsr_null" in args.arms and tid not in {r["task_id"] for r in arm_rows["cone_minsr_null"]}:
            unwrap_all_lora(model)
            lora_mods, _ = inject_qwen4_hybrid_lora(model, mode=args.lora_mode, r=16, alpha=32.0)
            torch.cuda.reset_peak_memory_stats()
            ts = time.perf_counter()
            cone_info = init_cone_lora_frozen_a(model, lora_mods, [exs_a[i][0] for i in range(4)])
            trainable_b = [p for p in get_lora_params(lora_mods) if p.requires_grad]
            model.config.use_cache = False
            model.train()
            G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            for st in range(args.cone_steps):
                exs = exs_b if st >= (args.cone_steps // 2) else exs_a
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                if float(losses.mean().item()) < 0.005:
                    break
                delta, _ = exact_nullspace_minsr_step(
                    G, losses, G_anchor, anchor_weight=2.0, lr=args.cone_lr, max_step_norm=1.20,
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

        summ = summarize_arms(arm_rows)
        payload = {
            "experiment_id": "Q13-QWEN4-E003-ARC-AGI-N12",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "gpu_name": gpu_name,
            "base_vram_gib": base_vram,
            "slice": f"compact[{args.start_idx}:{args.start_idx+args.n_tasks}]",
            "lora_mode": args.lora_mode,
            "summaries": summ,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "per_task": arm_rows,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  [{idx+1:2d}/{args.n_tasks}] {tid} done | summaries={json.dumps({k: {'p1': v['hyb_pass1_pct'], 'p2': v['hyb_pass2_pct'], 'acc': v['hyb_cell_acc']} for k, v in summ.items()})}", flush=True)

    print("\n=== Q13-QWEN4-E003 FINAL SUMMARIES ===", flush=True)
    print(json.dumps(summarize_arms(arm_rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
