"""Q11-E012 (Iteration 4 on Single-24GB Consumer GPU):
4-Bit NF4 `Q-AdaMinSR` (Diagonal-RMS-Whitened + Nullspace-Anchored Dual-Space MinSR, ZERO Optimizer States)
on `Qwen/Qwen3-14B` (Official ARC-AGI-1 `compact[20:32]`, exact apples-to-apples vs Q11-E008!).

Tests whether adding `AdaMinSR` diagonal RMS whitening (`D^{-1}`) + Nullspace Anchoring (`G_anchor delta = 0`)
closes the convergence gap between 4-bit `Q-Cone` and 4-bit `QLoRA-AdamW` on a single 24 GiB RTX 4090,
while preserving `Zero Optimizer States`, drastically lower `||Delta W||_F`, and lower retention drift!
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
    init_lora_xsvd,
    inject_lora_filtered,
    unwrap_all_lora,
)
from src.ttt_minsr.minsr_lora import (
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--start-idx", type=int, default=20)
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E012-4BIT-QADAMINSR-14B.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E012: 4-Bit NF4 Q-AdaMinSR ({args.model}) on {gpu_name} ===", flush=True)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[args.start_idx : args.start_idx + args.n_tasks]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=bnb_cfg, device_map={"": 0}, use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=bnb_cfg, device_map={"": 0}
        )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    base_vram_gib = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_task = []

    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        # Arm 1: 4-bit NF4 `Q-AdaMinSR` (Kaiming r=8, diagonal RMS-whitened + Nullspace!)
        unwrap_all_lora(model)
        mods, _ = inject_lora_filtered(model, ("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
        params = get_lora_params(mods)
        reset_all_lora(mods, seed=4000 + idx)
        torch.cuda.reset_peak_memory_stats(0)
        tm0 = time.perf_counter()
        model.config.use_cache = False
        model.train()
        G_anchor, _ = collect_per_example_trainable_grads(model, mods, anchor_pairs)
        for st in range(8):
            exs = exs_b if st >= 4 else exs_a
            G, losses = collect_per_example_trainable_grads(model, mods, exs)
            if float(losses.mean().item()) < 0.01:
                break
            delta, _ = exact_adaminsr_step(
                G, losses, G_anchor=G_anchor, anchor_weight=2.0,
                diag_shift=0.02, lr=0.60, max_step_norm=1.20, rms_power=1.0,
            )
            apply_flat_delta(params, delta)
        del G_anchor
        model.eval()
        t_ada = time.perf_counter() - tm0
        peak_ada = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        dw_ada = lora_l2_norm(params)
        dr_ada = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()
        r_ada = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        r_ada.update({"train_s": round(t_ada, 2), "delta_w_frob": round(dw_ada, 4), "retention_drift": round(dr_ada, 5), "peak_vram_gib": peak_ada})

        # Arm 2: 4-bit NF4 `Q-AdaMinSR + X-SVD` (X-SVD r=8 + diagonal RMS-whitened + Nullspace!)
        torch.cuda.reset_peak_memory_stats(0)
        tx0 = time.perf_counter()
        init_lora_xsvd(model, mods, [exs_a[i][0] for i in range(4)])
        model.config.use_cache = False
        model.train()
        G_anchor, _ = collect_per_example_trainable_grads(model, mods, anchor_pairs)
        for st in range(8):
            exs = exs_b if st >= 4 else exs_a
            G, losses = collect_per_example_trainable_grads(model, mods, exs)
            if float(losses.mean().item()) < 0.01:
                break
            delta, _ = exact_adaminsr_step(
                G, losses, G_anchor=G_anchor, anchor_weight=2.0,
                diag_shift=0.02, lr=0.60, max_step_norm=1.20, rms_power=1.0,
            )
            apply_flat_delta(params, delta)
        del G_anchor
        model.eval()
        t_x = time.perf_counter() - tx0
        peak_x = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        dw_x = lora_l2_norm(params)
        dr_x = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()
        r_x = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        r_x.update({"train_s": round(t_x, 2), "delta_w_frob": round(dw_x, 4), "retention_drift": round(dr_x, 5), "peak_vram_gib": peak_x})

        per_task.append({"task_id": tid, "q_adaminsr_null": r_ada, "q_adaminsr_xsvd_null": r_x})
        print(
            f"[{idx+1:2d}/{len(eval_tasks)}] {tid} | "
            f"Q-AdaMinSR(p1={int(r_ada['hyb_pass1'])},hyb={r_ada['hyb_cell_acc']:.2f},nll={r_ada['test_nll']:.3f},dW={dw_ada:.2f},dr={dr_ada:+.3f},vram={peak_ada}G) | "
            f"Q-Ada+XSVD(p1={int(r_x['hyb_pass1'])},hyb={r_x['hyb_cell_acc']:.2f},nll={r_x['test_nll']:.3f},dW={dw_x:.2f},dr={dr_x:+.3f},vram={peak_x}G)",
            flush=True,
        )
        out_path.write_text(json.dumps({"model": args.model, "base_vram_gib": base_vram_gib, "n_done": len(per_task), "per_task": per_task}, indent=2), encoding="utf-8")

    summary = {}
    for arm in ("q_adaminsr_null", "q_adaminsr_xsvd_null"):
        summary[arm] = {
            "maj_pass1_pct": round(100.0 * float(np.mean([r[arm]["maj_pass1"] for r in per_task])), 2),
            "hyb_pass1_pct": round(100.0 * float(np.mean([r[arm]["hyb_pass1"] for r in per_task])), 2),
            "hyb_pass2_pct": round(100.0 * float(np.mean([r[arm]["hyb_pass2"] for r in per_task])), 2),
            "maj_cell_acc": round(float(np.mean([r[arm]["maj_cell_acc"] for r in per_task])), 4),
            "hyb_cell_acc": round(float(np.mean([r[arm]["hyb_cell_acc"] for r in per_task])), 4),
            "mean_test_nll": round(float(np.mean([r[arm]["test_nll"] for r in per_task])), 5),
            "median_test_nll": round(float(np.median([r[arm]["test_nll"] for r in per_task])), 5),
            "mean_train_s": round(float(np.mean([r[arm]["train_s"] for r in per_task])), 2),
            "mean_dw": round(float(np.mean([r[arm]["delta_w_frob"] for r in per_task])), 4),
            "mean_abs_drift": round(float(np.mean([abs(r[arm]["retention_drift"]) for r in per_task])), 5),
            "max_peak_vram_gib": round(float(max(r[arm]["peak_vram_gib"] for r in per_task)), 2),
        }
    payload = {
        "experiment_id": "Q11-E012-4BIT-QADAMINSR-14B",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "base_vram_gib": base_vram_gib,
        "summary": summary,
        "per_task": per_task,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E012 4-BIT Q-ADAMINSR 14B SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
