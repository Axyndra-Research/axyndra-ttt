"""Q11-E013c: Strictly Untouched N=24 (`compact[44:68]`) Validation of `v5b_xsvd_null_adamw`
(`X-SVD` Task-Cone Initialization + Exact `4x4` Nullspace-Projected AdamW + 32-View DynAug + HYB).

Direct apples-to-apples test on `Qwen/Qwen3-4B` (`compact[44:68]`, N=24) against:
  - `32-view AdamW + HYB` (`Q11-E009`: 29.17% Pass@1, 82.67% HYB acc, dW=1.60, |drift|=0.061)
  - `Focal-AdaMinSR + Nullspace` (`Q11-E013b`: 20.83% Pass@1 / 25.0% Pass@2, ZERO optimizer states)
Tests whether our geometric primitives (`X-SVD` + Exact `4x4` FP64 Nullspace Projection) also improve
2x-state `AdamW` out-of-sample!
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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.q11_e007_lora_v3_iter2 import (
    NULLSPACE_ANCHORS,
    RETENTION_PROBES,
    eval_nll_pairs,
    tokenize_pair,
)
from experiments.q11_e013_grand_unification_iter5 import CONFIGS, run_cfg
from src.ttt_minsr.arc_agi import ensure_arc_agi_tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E013C-V5B-XSVD-NULL-ADAMW-HELDOUT-N24.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E013c: v5b_xsvd_null_adamw Held-Out N=24 ({args.model}) on {gpu_name} ===", flush=True)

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

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    cfg = [c for c in CONFIGS if c["name"] == "v5b_xsvd_null_adamw"][0]
    ho_s, ho_pt = run_cfg(model, tokenizer, heldout_tasks, cfg, ret_pairs, anchor_pairs, base_ret, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": "Q11-E013C-V5B-XSVD-NULL-ADAMW-HELDOUT-N24",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "model": args.model,
                "gpu_name": gpu_name,
                "slice": "compact[44:68]",
                "config": cfg,
                "summary": ho_s,
                "per_task": ho_pt,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Q11-E013C SUMMARY ===", flush=True)
    print(json.dumps(ho_s, indent=2), flush=True)


if __name__ == "__main__":
    main()
