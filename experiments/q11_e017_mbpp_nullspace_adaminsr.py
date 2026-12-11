"""Q11-E017: Nullspace-Anchored Signed `Focal-AdaMinSR` (ZERO Optimizer States) on Official `MBPP-Sanitized`.

Direct apples-to-apples upgrade on the EXACT SAME 30 hard MBPP-Sanitized tasks & Round-1 rollouts (`seed=100+h_idx`)
as `Q11-E003b` (`BoN-16 8/30 = 26.7%`, `Frozen Repair 10/30 = 33.3%`, `Signed-AdamW 10/30 = 33.3%`,
`Signed-MinSR v1 12/30 = 40.0%`). Applies BOTH Iteration-4/5 discoveries:
  1. Gentle `-0.15` all-fail repulsion (fixing the `mean(|w|)` over-scaling bug diagnosed in `Q11-E004b`)
     + Focal-Polyak positive weighting `w_pos = sqrt(loss)`.
  2. Diagonal RMS-whitened FP64 Dual-Space `AdaMinSR` + Exact `4x4` Nullspace Anchoring (`G_anchor delta = 0`).
"""

from __future__ import annotations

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

from experiments.q11_e003b_code_traceback_minsr import (
    MODEL_ID,
    RETENTION_PROBES,
    eval_nll_pairs,
    format_mbpp_prompt,
    format_repair_prompt,
    sample_code,
    score_pool,
    tokenize_pair,
)
from experiments.q11_e007_lora_v3_iter2 import NULLSPACE_ANCHORS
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
OUT_PATH = REPO_ROOT / "results" / "Q11-E017-MBPP-NULLSPACE-FOCAL-ADAMINSR.json"


def build_gentle_signed_batch(
    tokenizer,
    prompt: str,
    scored: list[dict[str, Any]],
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[float], str]:
    valid = [r for r in scored if len(r["code"].strip()) > 0]
    if not valid:
        return [], [], "empty"
    n_pass = sum(int(r["vis_pass"]) for r in valid)
    if 0 < n_pass < len(valid):
        signs = [1.0 if r["vis_pass"] else -0.20 for r in valid]
        regime = "mixed_contrastive"
    elif n_pass == 0:
        signs = [-0.15 for _ in valid]  # Gentle bounded repulsion (fixed from Q11-E004b!)
        regime = "all_fail_repel"
    else:
        signs = [1.0 for _ in valid]
        regime = "all_pass"
    exs = [tokenize_pair(tokenizer, prompt, r["code"] + "\n```\n", device) for r in valid]
    return exs, signs, regime


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    print("=== Q11-E017: Nullspace Signed Focal-AdaMinSR on Official MBPP-Sanitized (30 Hard Tasks) ===", flush=True)

    prev = json.loads((REPO_ROOT / "results" / "Q11-E003-MBPP-CODE-TTT-DISCOVER.json").read_text(encoding="utf-8"))
    hard_ids = [r["task_id"] for r in prev["results"]]
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    by_id = {int(ds[i]["task_id"]): dict(ds[i]) for i in range(len(ds))}
    eval_hard = [by_id[int(tid)] for tid in hard_ids]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
    )
    model.config.use_cache = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_mods, _ = inject_lora_filtered(model, ATTN, r=8, alpha=16.0)
    params = get_lora_params(lora_mods)
    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    rows = []
    for h_idx, t in enumerate(eval_hard):
        tid = t["task_id"]
        prompt = format_mbpp_prompt(t)

        # Identical Round-1 rollouts as Q11-E003b
        reset_all_lora(lora_mods, seed=5000 + h_idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=100 + h_idx)
        s1, m1 = score_pool(r1, t)

        exs, signs, regime = build_gentle_signed_batch(tokenizer, prompt, s1, device)
        if regime == "all_fail_repel":
            shortest_fail = min([r for r in s1 if len(r["code"].strip()) > 0] or s1, key=lambda r: len(r["code"]))
            r2_prompt = format_repair_prompt(t, shortest_fail["code"], shortest_fail["vis_err"])
        else:
            r2_prompt = prompt

        ts = time.perf_counter()
        if exs:
            model.config.use_cache = False
            model.train()
            G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
            sign_t = torch.tensor(signs, device=device, dtype=torch.float32)
            for _st in range(4):
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                # Signed Focal-Polyak target: positive passing rollouts pull with +sqrt(loss),
                # failing rollouts gently repel bounded at 2.5 loss!
                w_mag = losses.clamp(0.0, 2.5).sqrt()
                w = sign_t * w_mag
                delta, _ = exact_adaminsr_step(
                    G, w, G_anchor=G_anchor, anchor_weight=2.0,
                    diag_shift=0.02, lr=0.40, max_step_norm=0.45, rms_power=1.0,
                )
                apply_flat_delta(params, delta)
            del G_anchor
        train_s = time.perf_counter() - ts

        model.eval()
        model.config.use_cache = True
        dw = lora_l2_norm(params)
        dr = eval_nll_pairs(model, ret_pairs) - base_ret
        r2 = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=700 + h_idx)
        _, m2 = score_pool(r1 + r2, t)

        rows.append({
            "task_id": tid,
            "regime": regime,
            "r1_hidden_pass": m1["hidden_all_pass"],
            "r2_hidden_pass": m2["hidden_all_pass"],
            "train_s": round(train_s, 2),
            "delta_w_frob": round(dw, 4),
            "retention_drift": round(dr, 5),
        })
        print(
            f"  [{h_idx+1:2d}/30] task={tid:3d} ({regime:17s}) | R1={int(m1['hidden_all_pass'])} -> "
            f"FocalAdaMinSR={int(m2['hidden_all_pass'])} (dW={dw:.3f}, dr={dr:+.3f}, t={train_s:.1f}s)",
            flush=True,
        )

    n_r1 = sum(int(r["r1_hidden_pass"]) for r in rows)
    n_r2 = sum(int(r["r2_hidden_pass"]) for r in rows)
    summary = {
        "n_tasks": len(rows),
        "r1_hidden_pass": n_r1,
        "r1_hidden_pass_pct": round(100.0 * n_r1 / len(rows), 2),
        "focal_adaminsr_hidden_pass": n_r2,
        "focal_adaminsr_hidden_pass_pct": round(100.0 * n_r2 / len(rows), 2),
        "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in rows])), 4),
        "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in rows])), 5),
        "mean_train_s": round(float(np.mean([r["train_s"] for r in rows])), 2),
    }
    OUT_PATH.write_text(
        json.dumps(
            {
                "experiment_id": "Q11-E017-MBPP-NULLSPACE-FOCAL-ADAMINSR",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "model": MODEL_ID,
                "summary": summary,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Q11-E017 MBPP NULLSPACE FOCAL-ADAMINSR SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
