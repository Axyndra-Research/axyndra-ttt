"""Q11-E008: Single-24GB-Consumer-GPU 4-Bit NF4 `Q-Cone-MinSR` on `Qwen/Qwen3-14B` (Official ARC-AGI-1).

Demonstrates sovereign local-AI test-time training at scale:
  - Loads `Qwen/Qwen3-14B` in `bitsandbytes` 4-bit NF4 (double quant, BF16 compute -> ~8.5 GiB weights!).
  - Compares on a single 24 GiB consumer GPU (RTX 4090):
      1. `frozen_nf4_tta8`   : 4-bit NF4 Frozen 8-view TTA
      2. `qlora_adamw_r8`    : 4-bit NF4 QLoRA-AdamW (q/k/v/o r=8, 8 steps over 16 LOO views)
      3. `q_cone_minsr_r16`  : 4-bit NF4 `Cone-LoRA-MinSR` (frozen orthonormal `A = V_16(X_task)^T`,
                               `B`-only exact Frobenius isometry, ZERO persistent optimizer states,
                               Dynamic Symmetry Resampling over 32-48 views + Hybrid LL-TTA8 scoring!)
  - Records exact peak GPU VRAM (`max_memory_allocated`), Pass@1, Pass@2, Cell Accuracy, Test NLL,
    `||Delta W||_F`, and held-out retention drift!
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
    RETENTION_PROBES,
    eval_nll_pairs,
    eval_task_tta8_and_hyb,
    tokenize_pair,
)
from src.ttt_minsr.arc_agi import build_loo_ttt_examples, ensure_arc_agi_tasks
from src.ttt_minsr.lora_v2 import (
    collect_per_example_trainable_grads,
    init_cone_lora_frozen_a,
    inject_lora_filtered,
    unwrap_all_lora,
)
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
    apply_flat_delta,
    exact_minsr_dual_step,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--start-idx", type=int, default=20)
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--lr-minsr", type=float, default=0.50)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E008-4BIT-QCONE-MINSR-14B.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E008: 4-Bit NF4 Q-Cone-MinSR ({args.model}) on {gpu_name} ===", flush=True)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[args.start_idx : args.start_idx + args.n_tasks]
    print(f"Selected {len(eval_tasks)} untouched ARC-AGI-1 tasks (compact[{args.start_idx}:{args.start_idx+args.n_tasks}]).", flush=True)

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
    print(f"Loaded 4-bit NF4 {args.model} | base VRAM allocated = {base_vram_gib:.2f} GiB!", flush=True)

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_task = []

    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        ep_batches = [
            [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + ep * 4000 + idx)]
            for ep in range(3)
        ]

        # Arm 1: Frozen 4-bit NF4 TTA-8
        unwrap_all_lora(model)
        torch.cuda.empty_cache()
        r_f8 = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)

        # Arm 2: Standard 4-bit NF4 QLoRA-AdamW (q/k/v/o r=8, matched n_steps over same 3 symmetry epochs!)
        unwrap_all_lora(model)
        mods_a, _ = inject_lora_filtered(model, ("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
        params_a = get_lora_params(mods_a)
        reset_all_lora(mods_a, seed=4000 + idx)
        torch.cuda.reset_peak_memory_stats(0)
        model.config.use_cache = False
        model.train()
        ta0 = time.perf_counter()
        opt = torch.optim.AdamW(params_a, lr=4e-4, weight_decay=0.01)
        spe = max(1, args.n_steps // 3)
        for st in range(args.n_steps):
            exs = ep_batches[min(2, st // spe)]
            opt.zero_grad(set_to_none=True)
            for inp, lbl in exs:
                (answer_only_causal_loss(model, inp, lbl) / float(len(exs))).backward()
            torch.nn.utils.clip_grad_norm_(params_a, 1.0)
            opt.step()
        model.eval()
        ta = time.perf_counter() - ta0
        peak_adam_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        dw_a = lora_l2_norm(params_a)
        dr_a = eval_nll_pairs(model, ret_pairs) - base_ret
        del opt
        torch.cuda.empty_cache()
        r_adam = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        r_adam.update({"train_s": round(ta, 2), "delta_w_frob": round(dw_a, 4), "retention_drift": round(dr_a, 5), "peak_vram_gib": peak_adam_gib})

        # Arm 3: 4-bit NF4 `Q-Cone-MinSR` (Exact Isometry r=16 frozen orthonormal A, ZERO optimizer states!)
        unwrap_all_lora(model)
        mods_m, _ = inject_lora_filtered(model, ("q_proj", "k_proj", "v_proj", "o_proj"), r=16, alpha=16.0)
        params_m = get_lora_params(mods_m)
        trainable_b = [m.lora_B for m in mods_m]
        torch.cuda.reset_peak_memory_stats(0)
        tm0 = time.perf_counter()
        xinfo = init_cone_lora_frozen_a(model, mods_m, [ep_batches[0][i][0] for i in range(4)])
        model.config.use_cache = False
        model.train()
        for st in range(args.n_steps):
            exs = ep_batches[min(2, st // spe)]
            G, losses = collect_per_example_trainable_grads(model, mods_m, exs)
            if float(losses.mean().item()) < 0.015:
                break
            delta, _ = exact_minsr_dual_step(G, losses, diag_shift=0.08, lr=args.lr_minsr, max_step_norm=0.50)
            apply_flat_delta(trainable_b, delta)
        model.eval()
        tm = time.perf_counter() - tm0
        peak_msr_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        dw_m = lora_l2_norm(params_m)
        dr_m = eval_nll_pairs(model, ret_pairs) - base_ret
        torch.cuda.empty_cache()
        r_msr = eval_task_tta8_and_hyb(model, tokenizer, t, device, n_views=8)
        r_msr.update({
            "train_s": round(tm, 2),
            "delta_w_frob": round(dw_m, 4),
            "retention_drift": round(dr_m, 5),
            "peak_vram_gib": peak_msr_gib,
            "cone_energy": xinfo["mean_energy_captured"],
        })

        per_task.append({"task_id": tid, "frozen_nf4": r_f8, "qlora_adamw": r_adam, "q_cone_minsr": r_msr})
        print(
            f"[{idx+1:2d}/{len(eval_tasks)}] {tid} | "
            f"F8(p1={int(r_f8['maj_pass1'])},acc={r_f8['maj_cell_acc']:.2f}) | "
            f"Q-Adam(p1={int(r_adam['maj_pass1'])},hyb={r_adam['hyb_cell_acc']:.2f},nll={r_adam['test_nll']:.3f},dW={dw_a:.2f},vram={peak_adam_gib}G) | "
            f"Q-Cone(p1={int(r_msr['maj_pass1'])},hyb={r_msr['hyb_cell_acc']:.2f},nll={r_msr['test_nll']:.3f},dW={dw_m:.2f},vram={peak_msr_gib}G)",
            flush=True,
        )
        out_path.write_text(json.dumps({"model": args.model, "base_vram_gib": base_vram_gib, "n_done": len(per_task), "per_task": per_task}, indent=2), encoding="utf-8")

    summary = {}
    for arm in ("frozen_nf4", "qlora_adamw", "q_cone_minsr"):
        summary[arm] = {
            "maj_pass1_pct": round(100.0 * float(np.mean([r[arm]["maj_pass1"] for r in per_task])), 2),
            "hyb_pass1_pct": round(100.0 * float(np.mean([r[arm]["hyb_pass1"] for r in per_task])), 2),
            "hyb_pass2_pct": round(100.0 * float(np.mean([r[arm]["hyb_pass2"] for r in per_task])), 2),
            "maj_cell_acc": round(float(np.mean([r[arm]["maj_cell_acc"] for r in per_task])), 4),
            "hyb_cell_acc": round(float(np.mean([r[arm]["hyb_cell_acc"] for r in per_task])), 4),
            "mean_test_nll": round(float(np.mean([r[arm]["test_nll"] for r in per_task])), 5),
            "median_test_nll": round(float(np.median([r[arm]["test_nll"] for r in per_task])), 5),
        }
        if arm != "frozen_nf4":
            summary[arm].update({
                "mean_train_s": round(float(np.mean([r[arm]["train_s"] for r in per_task])), 2),
                "mean_dw": round(float(np.mean([r[arm]["delta_w_frob"] for r in per_task])), 4),
                "mean_abs_drift": round(float(np.mean([abs(r[arm]["retention_drift"]) for r in per_task])), 5),
                "max_peak_vram_gib": round(float(max(r[arm]["peak_vram_gib"] for r in per_task)), 2),
            })

    payload = {
        "experiment_id": "Q11-E008-4BIT-QCONE-MINSR-14B",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "base_vram_gib": base_vram_gib,
        "summary": summary,
        "per_task": per_task,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E008 4-BIT Q-CONE-MINSR 14B SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
