"""Q11-E009 (Iteration 3 — Strictly Untouched Held-Out Validation):
Head-to-Head Out-of-Sample Proof of Our Iterative LoRA-V3 Champion (`Cone-LoRA-MinSR + DynAug32 + HYB`)
vs. `Polyak-MinSR v1` vs. `AdamW-TTT-LoRA` vs. `Frozen TTA-8` on Official ARC-AGI-1 `compact[44:68]`.

Zero-Leakage Discipline:
  - Iteration 1 (`Q11-E005`) and Iteration 2 (`Q11-E007/E007b`) tuned ONLY on `compact[0:8]`.
  - Earlier scaling runs (`Q11-E001/E002`) used `compact[4:44]`.
  - This benchmark evaluates strictly on `compact[44:44+N]` (ZERO overlap with any prior dev/eval split!).

Portable across:
  - Local RTX 4090 (`Qwen/Qwen3-4B`, both MoE-compatible Attn-only `v3_cone_attn` AND `v3_cone_mlp`!)
  - Spark Blackwell GB10 (`Qwen/Qwen3-30B-A3B` 128-expert Sparse MoE, shared-attention `v3_cone_attn`!)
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
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    exact_nullspace_minsr_step,
    init_cone_lora_frozen_a,
    inject_lora_filtered,
    unwrap_all_lora,
)
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
    apply_flat_delta,
    collect_per_example_lora_grads,
    exact_minsr_dual_step,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
ATTN_MLP = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--start-idx", type=int, default=44)
    ap.add_argument("--n-tasks", type=int, default=24)
    ap.add_argument("--champion-targets", choices=["attn", "attn_mlp"], default="attn_mlp")
    ap.add_argument("--champion-min-layer", type=int, default=0)
    ap.add_argument("--champion-rank", type=int, default=16)
    ap.add_argument("--use-nullspace", action="store_true")
    ap.add_argument("--max-wall-s", type=float, default=14400.0)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E009-HELDOUT-CHAMPION-4B.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    champ_targets = ATTN_MLP if args.champion_targets == "attn_mlp" else ATTN
    print(
        f"=== Q11-E009: Strictly Untouched Held-Out Validation ({args.model}) on {gpu_name} ===",
        flush=True,
    )
    print(
        f"Slice: compact[{args.start_idx}:{args.start_idx+args.n_tasks}] | "
        f"Champion: targets={args.champion_targets}, r={args.champion_rank}, min_layer={args.champion_min_layer}, nullspace={args.use_nullspace}",
        flush=True,
    )

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[args.start_idx : args.start_idx + args.n_tasks]
    print(f"Loaded {len(eval_tasks)} strictly untouched held-out ARC-AGI-1 tasks.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map={"": device}
        )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_task = []

    for idx, t in enumerate(eval_tasks):
        if time.perf_counter() - t0 > args.max_wall_s:
            print(f"Hit wall-clock cap after {idx} tasks.", flush=True)
            break
        tid = t["task_id"]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        # Arm 1: Frozen TTA-8
        unwrap_all_lora(model)
        torch.cuda.empty_cache()
        r_f8 = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)

        # Arm 2: Strong Baseline AdamW-TTT-LoRA (q/k/v/o r=8, 8 steps over SAME 32 dynamic views for 100% fairness!)
        unwrap_all_lora(model)
        mods_a, _ = inject_lora_filtered(model, ATTN, r=8, alpha=16.0)
        params_a = get_lora_params(mods_a)
        reset_all_lora(mods_a, seed=4000 + idx)
        model.config.use_cache = False
        model.train()
        ta0 = time.perf_counter()
        opt = torch.optim.AdamW(params_a, lr=4e-4, weight_decay=0.01)
        for st in range(8):
            exs = exs_b if st >= 4 else exs_a
            opt.zero_grad(set_to_none=True)
            for inp, lbl in exs:
                (answer_only_causal_loss(model, inp, lbl) / float(len(exs))).backward()
            torch.nn.utils.clip_grad_norm_(params_a, 1.0)
            opt.step()
        model.eval()
        ta = time.perf_counter() - ta0
        dw_a = lora_l2_norm(params_a)
        dr_a = eval_nll_pairs(model, ret_pairs) - base_ret
        del opt
        torch.cuda.empty_cache()
        r_adam = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        r_adam.update({"train_s": round(ta, 2), "delta_w_frob": round(dw_a, 4), "retention_drift": round(dr_a, 5)})

        # Arm 3: Polyak-MinSR v1 (q/k/v/o r=8, Kaiming, static 16 views, 8 steps)
        reset_all_lora(mods_a, seed=4000 + idx)
        model.config.use_cache = False
        model.train()
        tv1 = time.perf_counter()
        for _ in range(8):
            G, losses = collect_per_example_lora_grads(model, params_a, exs_a)
            if float(losses.mean().item()) < 1e-4:
                break
            delta, _ = exact_minsr_dual_step(G, losses, diag_shift=0.08, lr=0.35, max_step_norm=0.40)
            apply_flat_delta(params_a, delta)
        model.eval()
        t_v1 = time.perf_counter() - tv1
        dw_v1 = lora_l2_norm(params_a)
        dr_v1 = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()
        r_v1 = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        r_v1.update({"train_s": round(t_v1, 2), "delta_w_frob": round(dw_v1, 4), "retention_drift": round(dr_v1, 5)})

        # Arm 4: Champion LoRA-V3 (`Cone-LoRA-MinSR` Exact Isometry + 32-View Dynamic Resampling + Optional Nullspace!)
        unwrap_all_lora(model)
        mods_c, _ = inject_lora_filtered(
            model,
            champ_targets,
            r=args.champion_rank,
            alpha=float(args.champion_rank),
            min_layer_idx=args.champion_min_layer,
        )
        params_c = get_lora_params(mods_c)
        trainable_b = [m.lora_B for m in mods_c]
        tc0 = time.perf_counter()
        xinfo = init_cone_lora_frozen_a(model, mods_c, [exs_a[i][0] for i in range(4)])
        model.config.use_cache = False
        model.train()
        G_anchor = None
        if args.use_nullspace:
            G_anchor, _ = collect_per_example_trainable_grads(model, mods_c, anchor_pairs)
        for st in range(8):
            exs = exs_b if st >= 4 else exs_a
            G, losses = collect_per_example_trainable_grads(model, mods_c, exs)
            if float(losses.mean().item()) < 1e-4:
                break
            if args.use_nullspace:
                delta, _ = exact_nullspace_minsr_step(
                    G, losses, G_anchor=G_anchor, anchor_weight=2.0,
                    diag_shift=0.08, lr=0.35, max_step_norm=0.45,
                )
            else:
                delta, _ = exact_minsr_dual_step(G, losses, diag_shift=0.08, lr=0.35, max_step_norm=0.45)
            apply_flat_delta(trainable_b, delta)
        del G_anchor
        model.eval()
        tc = time.perf_counter() - tc0
        dw_c = lora_l2_norm(params_c)
        dr_c = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()
        r_champ = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        r_champ.update({
            "train_s": round(tc, 2),
            "delta_w_frob": round(dw_c, 4),
            "retention_drift": round(dr_c, 5),
            "cone_energy": xinfo["mean_energy_captured"],
        })

        per_task.append({
            "task_id": tid,
            "frozen_tta8": r_f8,
            "ttt_adamw_dyn": r_adam,
            "minsr_v1": r_v1,
            "cone_minsr_v3": r_champ,
        })
        print(
            f"[{idx+1:2d}/{len(eval_tasks)}] {tid} ({time.perf_counter()-t0:5.0f}s) | "
            f"F8(p1={int(r_f8['maj_pass1'])},acc={r_f8['maj_cell_acc']:.2f}) | "
            f"Adam(p1={int(r_adam['maj_pass1'])},hyb={r_adam['hyb_cell_acc']:.2f},nll={r_adam['test_nll']:.3f},dW={dw_a:.2f}) | "
            f"V1(p1={int(r_v1['maj_pass1'])},acc={r_v1['maj_cell_acc']:.2f},nll={r_v1['test_nll']:.3f},dW={dw_v1:.2f}) | "
            f"V3-Cone(p1={int(r_champ['hyb_pass1'])},hyb={r_champ['hyb_cell_acc']:.2f},nll={r_champ['test_nll']:.3f},dW={dw_c:.2f},dr={dr_c:+.3f})",
            flush=True,
        )
        out_path.write_text(json.dumps({"model": args.model, "n_done": len(per_task), "per_task": per_task}, indent=2), encoding="utf-8")

    summary = {}
    for arm in ("frozen_tta8", "ttt_adamw_dyn", "minsr_v1", "cone_minsr_v3"):
        summary[arm] = {
            "maj_pass1_pct": round(100.0 * float(np.mean([r[arm]["maj_pass1"] for r in per_task])), 2),
            "maj_pass2_pct": round(100.0 * float(np.mean([r[arm]["maj_pass2"] for r in per_task])), 2),
            "hyb_pass1_pct": round(100.0 * float(np.mean([r[arm]["hyb_pass1"] for r in per_task])), 2),
            "hyb_pass2_pct": round(100.0 * float(np.mean([r[arm]["hyb_pass2"] for r in per_task])), 2),
            "maj_cell_acc": round(float(np.mean([r[arm]["maj_cell_acc"] for r in per_task])), 4),
            "hyb_cell_acc": round(float(np.mean([r[arm]["hyb_cell_acc"] for r in per_task])), 4),
            "mean_test_nll": round(float(np.mean([r[arm]["test_nll"] for r in per_task])), 5),
            "median_test_nll": round(float(np.median([r[arm]["test_nll"] for r in per_task])), 5),
            "valid_grid_rate": round(float(np.mean([r[arm]["valid_grid_rate"] for r in per_task])), 3),
        }
        if arm != "frozen_tta8":
            summary[arm].update({
                "mean_train_s": round(float(np.mean([r[arm]["train_s"] for r in per_task])), 2),
                "mean_dw": round(float(np.mean([r[arm]["delta_w_frob"] for r in per_task])), 4),
                "mean_abs_drift": round(float(np.mean([abs(r[arm]["retention_drift"]) for r in per_task])), 5),
            })

    payload = {
        "experiment_id": "Q11-E009-HELDOUT-CHAMPION",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "slice": f"compact[{args.start_idx}:{args.start_idx+len(per_task)}]",
        "champion_cfg": {
            "targets": args.champion_targets,
            "rank": args.champion_rank,
            "min_layer": args.champion_min_layer,
            "use_nullspace": args.use_nullspace,
        },
        "summary": summary,
        "per_task": per_task,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E009 HELD-OUT CHAMPION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
