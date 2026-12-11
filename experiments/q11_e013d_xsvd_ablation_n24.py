"""Q11-E013d: Causal Ablation on Strictly Untouched N=24 (`compact[44:68]`, `Qwen/Qwen3-4B`).

Isolates the exact causal source of `v5b_xsvd_null_adamw`'s +8.33 pp Pass@1 breakthrough (`29.17% -> 37.50%`,
`82.67% -> 86.10%` HYB cell acc) over plain `32-view AdamW`:
  - `Q11-E009`  : Plain Kaiming `AdamW` (32-view + HYB)             -> 29.17% Pass@1, 82.67% HYB acc
  - `Q11-E013d` : `X-SVD` Task-Cone Init + `AdamW` (NO Nullspace!)  -> isolates X-SVD effect
  - `Q11-E013c` : `X-SVD` + Exact `4x4` Nullspace-Projected `AdamW` -> 37.50% Pass@1, 86.10% HYB acc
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
    RETENTION_PROBES,
    eval_nll_pairs,
    eval_task_tta8_and_hyb,
    tokenize_pair,
)
from src.ttt_minsr.arc_agi import build_loo_ttt_examples, ensure_arc_agi_tasks
from src.ttt_minsr.lora_v2 import init_lora_xsvd, inject_lora_filtered
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
    get_lora_params,
    lora_l2_norm,
)

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E013D-XSVD-ONLY-ADAMW-ABLATION-N24.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E013d: Causal Ablation `xsvd_only_adamw` N=24 ({args.model}) on {gpu_name} ===", flush=True)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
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

    lora_mods, _ = inject_lora_filtered(model, ATTN, r=8, alpha=16.0)
    params = get_lora_params(lora_mods)
    n_params = sum(p.numel() for p in params)

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    per_task = []
    for idx, t in enumerate(heldout_tasks):
        tid = t["task_id"]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        ts = time.perf_counter()
        init_lora_xsvd(model, lora_mods, [exs_a[i][0] for i in range(4)])
        model.config.use_cache = False
        model.train()
        opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=0.01)
        for st in range(8):
            exs = exs_b if st >= 4 else exs_a
            opt.zero_grad(set_to_none=True)
            for inp, lbl in exs:
                (answer_only_causal_loss(model, inp, lbl) / float(len(exs))).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        del opt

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
            f"  [{idx+1:2d}/{len(heldout_tasks)}] {tid} | "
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
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": "Q11-E013D-XSVD-ONLY-ADAMW-ABLATION-N24",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "model": args.model,
                "gpu_name": gpu_name,
                "slice": "compact[44:68]",
                "summary": summary,
                "per_task": per_task,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Q11-E013D X-SVD-ONLY ABLATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
