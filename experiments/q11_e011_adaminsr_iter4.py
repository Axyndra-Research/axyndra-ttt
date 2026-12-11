"""Q11-E011 (Iteration 4 — The `AdaMinSR` Breakthrough):
Diagonal-RMS-Whitened + Nullspace-Anchored Exact FP64 Dual-Space MinSR (`AdaMinSR`).

Diagnosed in Q11-E009 (`compact[44:68]`):
  - On 32-view Dynamic Symmetry Resampling, isotropic `Cone-MinSR v3` beat `MinSR v1` by +5.6 pp
    with 3.2x less forgetting (`|drift|=0.0199`) and 17.4x lower `||Delta W||_F` (`0.0905`),
    BUT severely under-fitted compared to 32-view `AdamW` (`med_nll 0.197` vs `0.085`, `8.3%` vs `29.2%` Pass@1)
    because isotropic MinSR lacks per-coordinate RMS whitening (high-gradient formatting weights drown out
    subtle algorithmic-rule weights!).
  - `AdaMinSR` unifies BOTH in one exact zero-optimizer-state formula:
        delta* = -D^{-1} G^T (G D^{-1} G^T + Lambda)^{-1} w,   D = diag(rms(G) + eps)
    giving exact coordinate-wise whitening + exact cross-example Polyak natural gradient + exact
    nullspace anchoring (`G_anchor delta = 0`) + ZERO persistent optimizer states!

Two-Stage Protocol:
  - Stage A (`--stage dev`): Compare 5 Iteration-4 configs on locked dev split `compact[0:8]`
    against 32-view `AdamW` (`v4_adamw_32v_ref`) at exact matched 8-step x 32-view compute.
  - Stage B (`--stage heldout`): Automatically evaluate the #1 `AdaMinSR` winner on the strictly
    untouched `N=24` held-out split `compact[44:68]` for exact apples-to-apples proof vs Q11-E009!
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
    init_cone_lora_frozen_a,
    init_lora_xsvd,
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

DEV_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "v4_adamw_32v_ref",
        "kind": "adamw",
        "r": 8,
        "alpha": 16.0,
        "init": "kaiming",
        "lr": 4e-4,
        "use_nullspace": False,
    },
    {
        "name": "v4a_adaminsr_r8",
        "kind": "adaminsr",
        "r": 8,
        "alpha": 16.0,
        "init": "kaiming",
        "lr": 0.60,
        "diag_shift": 0.02,
        "cap": 1.20,
        "rms_power": 1.0,
        "use_nullspace": False,
    },
    {
        "name": "v4b_adaminsr_xsvd_r8",
        "kind": "adaminsr",
        "r": 8,
        "alpha": 16.0,
        "init": "xsvd",
        "lr": 0.60,
        "diag_shift": 0.02,
        "cap": 1.20,
        "rms_power": 1.0,
        "use_nullspace": False,
    },
    {
        "name": "v4c_adaminsr_null_xsvd_r8",
        "kind": "adaminsr",
        "r": 8,
        "alpha": 16.0,
        "init": "xsvd",
        "lr": 0.65,
        "diag_shift": 0.02,
        "cap": 1.20,
        "rms_power": 1.0,
        "use_nullspace": True,
    },
    {
        "name": "v4d_adaminsr_null_cone_r16",
        "kind": "adaminsr",
        "r": 16,
        "alpha": 16.0,
        "init": "cone_frozen_a",
        "lr": 0.65,
        "diag_shift": 0.02,
        "cap": 1.20,
        "rms_power": 1.0,
        "use_nullspace": True,
    },
]


def run_config_on_tasks(
    model,
    tokenizer,
    eval_tasks: list[dict[str, Any]],
    cfg: dict[str, Any],
    ret_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    anchor_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    base_ret: float,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    unwrap_all_lora(model)
    torch.cuda.empty_cache()
    lora_mods, _ = inject_lora_filtered(model, ATTN, r=int(cfg["r"]), alpha=float(cfg["alpha"]))
    lora_params = get_lora_params(lora_mods)
    trainable = [m.lora_B for m in lora_mods] if cfg["init"] == "cone_frozen_a" else lora_params
    n_params = sum(p.numel() for p in trainable)
    print(f"\n--- Config `{cfg['name']}` | trainable={n_params:,} ({n_params*2/1e6:.1f} MB BF16) ---", flush=True)

    per_task = []
    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        ts = time.perf_counter()
        if cfg["init"] == "cone_frozen_a":
            init_cone_lora_frozen_a(model, lora_mods, [exs_a[i][0] for i in range(4)])
        elif cfg["init"] == "xsvd":
            for m in lora_mods:
                m.lora_A.requires_grad_(True)
                m.lora_B.requires_grad_(True)
            init_lora_xsvd(model, lora_mods, [exs_a[i][0] for i in range(4)])
        else:
            for m in lora_mods:
                m.lora_A.requires_grad_(True)
                m.lora_B.requires_grad_(True)
            reset_all_lora(lora_mods, seed=4000 + idx)

        model.config.use_cache = False
        model.train()
        if cfg["kind"] == "adamw":
            opt = torch.optim.AdamW(trainable, lr=float(cfg["lr"]), weight_decay=0.01)
            for st in range(8):
                exs = exs_b if st >= 4 else exs_a
                opt.zero_grad(set_to_none=True)
                for inp, lbl in exs:
                    (answer_only_causal_loss(model, inp, lbl) / float(len(exs))).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
            del opt
        else:
            G_anchor = None
            if cfg["use_nullspace"]:
                G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            for st in range(8):
                exs = exs_b if st >= 4 else exs_a
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                if float(losses.mean().item()) < 0.01:
                    break
                delta, _ = exact_adaminsr_step(
                    G,
                    losses,
                    G_anchor=G_anchor,
                    anchor_weight=2.0,
                    diag_shift=float(cfg["diag_shift"]),
                    lr=float(cfg["lr"]),
                    max_step_norm=float(cfg["cap"]),
                    rms_power=float(cfg["rms_power"]),
                )
                apply_flat_delta(trainable, delta)
            del G_anchor

        model.eval()
        train_s = time.perf_counter() - ts
        dw = lora_l2_norm(lora_params)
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

    summary = {
        "n_params": n_params,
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
    print(f"  >>> SUMMARY `{cfg['name']}`: {json.dumps(summary)}", flush=True)
    return summary, per_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out-dev", default=str(REPO_ROOT / "results" / "Q11-E011-ADAMINSR-ITER4-DEV8.json"))
    ap.add_argument("--out-heldout", default=str(REPO_ROOT / "results" / "Q11-E011B-ADAMINSR-HELDOUT-N24.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E011 (Iter 4): AdaMinSR Breakthrough ({args.model}) on {gpu_name} ===", flush=True)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    dev_tasks = compact[0:8]
    heldout_tasks = compact[44:68]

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

    # Stage A: Dev8 Sweep
    dev_results: dict[str, Any] = {}
    out_dev = Path(args.out_dev)
    out_dev.parent.mkdir(parents=True, exist_ok=True)
    for cfg in DEV_CONFIGS:
        summ, pt = run_config_on_tasks(model, tokenizer, dev_tasks, cfg, ret_pairs, anchor_pairs, base_ret, device)
        dev_results[cfg["name"]] = {"config": cfg, "summary": summ, "per_task": pt}
        out_dev.write_text(
            json.dumps({"experiment_id": "Q11-E011-ADAMINSR-ITER4-DEV8", "model": args.model, "gpu_name": gpu_name, "configs": dev_results}, indent=2),
            encoding="utf-8",
        )

    # Pick #1 AdaMinSR winner strictly on dev_tasks (highest hyb_pass1, then hyb_cell_acc, then lowest mean_test_nll)
    adaminsr_cfgs = [c for c in DEV_CONFIGS if c["kind"] == "adaminsr"]
    best_cfg = max(
        adaminsr_cfgs,
        key=lambda c: (
            dev_results[c["name"]]["summary"]["hyb_pass1_pct"],
            dev_results[c["name"]]["summary"]["hyb_cell_acc"],
            -dev_results[c["name"]]["summary"]["mean_test_nll"],
        ),
    )
    print(f"\n=== STAGE B: RUNNING #1 ADAMINSR WINNER `{best_cfg['name']}` ON STRICTLY UNTOUCHED N=24 compact[44:68] ===", flush=True)
    ho_summ, ho_pt = run_config_on_tasks(model, tokenizer, heldout_tasks, best_cfg, ret_pairs, anchor_pairs, base_ret, device)

    out_ho = Path(args.out_heldout)
    out_ho.parent.mkdir(parents=True, exist_ok=True)
    out_ho.write_text(
        json.dumps(
            {
                "experiment_id": "Q11-E011B-ADAMINSR-HELDOUT-N24",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "model": args.model,
                "gpu_name": gpu_name,
                "slice": "compact[44:68]",
                "selected_from_dev8": best_cfg,
                "summary": ho_summ,
                "per_task": ho_pt,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Q11-E011B HELD-OUT N=24 ADAMINSR SUMMARY ===", flush=True)
    print(json.dumps(ho_summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
