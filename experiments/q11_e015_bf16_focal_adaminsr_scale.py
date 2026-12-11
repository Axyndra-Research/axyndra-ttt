"""Q11-E015: BF16 Large-Scale `Focal-AdaMinSR + Nullspace` (`v5a`) Scaling Validation (`Qwen3-30B-A3B` 128-Expert Sparse MoE).

Validates our Iteration-5 zero-optimizer-state breakthrough (`v5a_focal_adaminsr_null`: Focal-Polyak `w_i = sqrt(loss_i)`
+ RMS-whitened FP64 Dual-Space MinSR + Exact Nullspace Anchoring) at **30.5B 128-Expert Sparse MoE** scale on the
exact same strictly untouched `compact[44:56]` (`N=12`) slice as `Q11-E009-GB10-30B-MOE-CHAMPION.json`!
  - Injects LoRA strictly on shared attention (`q/k/v/o_proj`), bypassing all 128 routed MoE experts.
  - ZERO persistent Adam optimizer states (critical for 30B-36B MoE / Qwen4 36B / Qwen 3.8 Flash!).
  - Saves incrementally after every single task.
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
    exact_adaminsr_step,
    inject_lora_filtered,
)
from src.ttt_minsr.minsr_lora import (
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


def summarize(per_task: list[dict[str, Any]]) -> dict[str, Any]:
    if not per_task:
        return {}
    return {
        "n_tasks": len(per_task),
        "maj_pass1_pct": round(100.0 * float(np.mean([r["maj_pass1"] for r in per_task])), 2),
        "maj_pass2_pct": round(100.0 * float(np.mean([r["maj_pass2"] for r in per_task])), 2),
        "hyb_pass1_pct": round(100.0 * float(np.mean([r["hyb_pass1"] for r in per_task])), 2),
        "hyb_pass2_pct": round(100.0 * float(np.mean([r["hyb_pass2"] for r in per_task])), 2),
        "maj_cell_acc": round(float(np.mean([r["maj_cell_acc"] for r in per_task])), 4),
        "hyb_cell_acc": round(float(np.mean([r["hyb_cell_acc"] for r in per_task])), 4),
        "mean_test_nll": round(float(np.mean([r["test_nll"] for r in per_task])), 5),
        "median_test_nll": round(float(np.median([r["test_nll"] for r in per_task])), 5),
        "mean_train_s": round(float(np.mean([r["train_s"] for r in per_task])), 2),
        "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in per_task])), 4),
        "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in per_task])), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--slice-start", type=int, default=44)
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.65)
    ap.add_argument("--diag-shift", type=float, default=0.015)
    ap.add_argument("--cap", type=float, default=1.60)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E015-GB10-30B-MOE-FOCAL-ADAMINSR.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E015: BF16 Focal-AdaMinSR + Nullspace ({args.model}, N={args.n_tasks}) on {gpu_name} ===", flush=True)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[args.slice_start : args.slice_start + args.n_tasks]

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

    lora_mods, _ = inject_lora_filtered(model, ATTN, r=args.r, alpha=float(2 * args.r))
    params = get_lora_params(lora_mods)
    n_params = sum(p.numel() for p in params)
    print(f"Loaded BF16 {args.model} | trainable={n_params:,} (ZERO optimizer states!)", flush=True)

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_task: list[dict[str, Any]] = []

    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        ts = time.perf_counter()
        reset_all_lora(lora_mods, seed=4000 + idx)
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
                diag_shift=args.diag_shift, lr=args.lr, max_step_norm=args.cap, rms_power=1.0,
            )
            apply_flat_delta(params, delta)

        del G_anchor
        model.eval()
        train_s = time.perf_counter() - ts
        dw = lora_l2_norm(params)
        dr = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()

        ev = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        ev.update({
            "task_id": tid,
            "train_s": round(train_s, 2),
            "delta_w_frob": round(dw, 4),
            "retention_drift": round(dr, 5),
        })
        per_task.append(ev)
        print(
            f"  [{idx+1:2d}/{len(eval_tasks)}] {tid} | "
            f"MAJ(p1={int(ev['maj_pass1'])},p2={int(ev['maj_pass2'])},acc={ev['maj_cell_acc']:.2f}) | "
            f"HYB(p1={int(ev['hyb_pass1'])},p2={int(ev['hyb_pass2'])},acc={ev['hyb_cell_acc']:.2f}) | "
            f"nll={ev['test_nll']:.3f} dW={dw:.2f} dr={dr:+.3f} t={train_s:.1f}s",
            flush=True,
        )

        payload = {
            "experiment_id": "Q11-E015-GB10-30B-MOE-FOCAL-ADAMINSR",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "model": args.model,
            "gpu_name": gpu_name,
            "n_params": n_params,
            "slice": f"compact[{args.slice_start}:{args.slice_start + args.n_tasks}]",
            "summary": summarize(per_task),
            "per_task": per_task,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Q11-E015 30B-MOE FOCAL-ADAMINSR SUMMARY ===", flush=True)
    print(json.dumps(summarize(per_task), indent=2), flush=True)


if __name__ == "__main__":
    main()
