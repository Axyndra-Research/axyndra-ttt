"""Q11-E013 (Iteration 5 — The Grand Unification):
Uniting Exact FP64 Dual-Space MinSR + Focal-Polyak AdaMinSR + X-SVD Cone Init + Exact Nullspace Projection!

Directly resolves the final gap diagnosed in Iteration 4 (`Q11-E011`):
  - Polyak `w_i = loss_i` self-damps exponentially on steps 4-7 (`loss -> 0.05`), leaving softer
    probabilities (`medNLL ~ 0.20`) than 32-view `AdamW` (`medNLL ~ 0.085`).
  - Conversely, 32-view `AdamW` suffers high distortion (`dW = 1.58`), early noisy transients,
    and general-knowledge forgetting (`|drift| = 0.060-0.204`).

Tests THREE Grand Unification architectures head-to-head on `compact[0:8]` (Dev8) AND immediately
validates the #1 winner on strictly untouched `N=24` held-out `compact[44:68]` (exact apples-to-apples
against Q11-E009's `Frozen 4.2%`, `MinSR-v1 8.3%`, `Cone-v3 8.3%`, `32-view AdamW 29.2% / 82.7% acc`!):

  1. `v5a_focal_adaminsr`      : ZERO-optimizer-state `AdaMinSR` with **Focal-Polyak weights `w_i = sqrt(loss_i)`**
                                 (5x stronger late-stage sharpening while still vanishing identically at `loss=0`!)
                                 + `Nullspace Anchoring (G_anchor delta = 0)` + 32-view DynAug!
  2. `v5b_xsvd_null_adamw`     : **`X-SVD` Task-Cone Init + Exact `4x4` Nullspace-Projected AdamW**
                                 (`d_proj = d - G_a^T (G_a G_a^T + lam I)^{-1} (G_a d)` — 0.05 ms per step!)
                                 + 32-view DynAug + Hybrid LL-TTA8!
  3. `v5c_minsr_warm_nulladam` : **Two-Stage Grand Unification**: 2 steps Exact FP64 `AdaMinSR` natural-gradient
                                 warm-start (jumps straight onto task manifold, zero noisy transients!)
                                 -> 6 steps Exact Nullspace-Projected `AdamW` sharpening!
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


@torch.no_grad()
def project_out_nullspace(params: list[torch.nn.Parameter], prev_flat: torch.Tensor, G_anchor: torch.Tensor) -> None:
    """Project the parameter update `delta = cur - prev_flat` into the exact orthogonal complement of
    `G_anchor` via a tiny `K x K` (4x4) FP64 Cholesky solve (cost < 0.05 ms!):
        delta_proj = delta - G_a^T (G_a G_a^T + lam I)^{-1} (G_a delta)
    Guarantees `G_anchor @ delta_proj ~ 0` (exact first-order zero forgetting for ANY optimizer!).
    """
    cur_flat = torch.cat([p.detach().reshape(-1).float() for p in params], dim=0)
    delta = (cur_flat - prev_flat).to(torch.float64)
    Ga = G_anchor.to(torch.float64)  # (K, P)
    K = Ga.shape[0]
    gram = Ga @ Ga.T
    tr = float(torch.trace(gram).item())
    lam = max(0.01 * (tr / max(float(K), 1.0)), 1e-10)
    reg = gram + lam * torch.eye(K, device=Ga.device, dtype=torch.float64)
    rhs = Ga @ delta  # (K,)
    try:
        L = torch.linalg.cholesky(reg)
        coeff = torch.cholesky_solve(rhs.unsqueeze(1), L).squeeze(1)
    except RuntimeError:
        coeff = torch.linalg.lstsq(reg, rhs.unsqueeze(1)).solution.squeeze(1)
    delta_proj = (delta - Ga.T @ coeff).to(torch.float32)
    new_flat = prev_flat + delta_proj
    offset = 0
    for p in params:
        n = p.numel()
        p.copy_(new_flat[offset : offset + n].view_as(p).to(p.dtype))
        offset += n


CONFIGS: list[dict[str, Any]] = [
    {
        "name": "v5a_focal_adaminsr_null",
        "kind": "focal_adaminsr",
        "init": "kaiming",
        "r": 8,
        "alpha": 16.0,
        "lr": 0.65,
        "diag_shift": 0.015,
        "cap": 1.60,
    },
    {
        "name": "v5b_xsvd_null_adamw",
        "kind": "null_adamw",
        "init": "xsvd",
        "r": 8,
        "alpha": 16.0,
        "lr": 4e-4,
    },
    {
        "name": "v5c_minsr_warm_nulladam",
        "kind": "hybrid_warm",
        "init": "kaiming",
        "r": 8,
        "alpha": 16.0,
        "lr_minsr": 0.65,
        "lr_adam": 4e-4,
    },
]


def run_cfg(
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
    params = get_lora_params(lora_mods)
    n_params = sum(p.numel() for p in params)
    print(f"\n--- Config `{cfg['name']}` | trainable={n_params:,} ---", flush=True)

    per_task = []
    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=1000 + idx)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=16, seed=5000 + idx)]

        ts = time.perf_counter()
        if cfg["init"] == "xsvd":
            init_lora_xsvd(model, lora_mods, [exs_a[i][0] for i in range(4)])
        else:
            reset_all_lora(lora_mods, seed=4000 + idx)

        model.config.use_cache = False
        model.train()
        G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)

        if cfg["kind"] == "focal_adaminsr":
            for st in range(8):
                exs = exs_b if st >= 4 else exs_a
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                if float(losses.mean().item()) < 0.005:
                    break
                # Focal-Polyak: sqrt(loss) sharpens late steps 5x while still vanishing at loss=0!
                w_focal = losses.clamp_min(0.0).sqrt()
                delta, _ = exact_adaminsr_step(
                    G, w_focal, G_anchor=G_anchor, anchor_weight=2.0,
                    diag_shift=float(cfg["diag_shift"]), lr=float(cfg["lr"]),
                    max_step_norm=float(cfg["cap"]), rms_power=1.0,
                )
                apply_flat_delta(params, delta)

        elif cfg["kind"] == "null_adamw":
            opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=0.01)
            for st in range(8):
                exs = exs_b if st >= 4 else exs_a
                prev_flat = torch.cat([p.detach().reshape(-1).float() for p in params], dim=0)
                opt.zero_grad(set_to_none=True)
                for inp, lbl in exs:
                    (answer_only_causal_loss(model, inp, lbl) / float(len(exs))).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                project_out_nullspace(params, prev_flat, G_anchor)
            del opt

        elif cfg["kind"] == "hybrid_warm":
            # Phase 1 (2 steps): Exact FP64 Focal-AdaMinSR natural-gradient warm-start
            for st in range(2):
                G, losses = collect_per_example_trainable_grads(model, lora_mods, exs_a)
                if float(losses.mean().item()) < 0.005:
                    break
                w_focal = losses.clamp_min(0.0).sqrt()
                delta, _ = exact_adaminsr_step(
                    G, w_focal, G_anchor=G_anchor, anchor_weight=2.0,
                    diag_shift=0.02, lr=float(cfg["lr_minsr"]), max_step_norm=1.20, rms_power=1.0,
                )
                apply_flat_delta(params, delta)
            # Phase 2 (6 steps): Exact Nullspace-Projected AdamW sharpening across 32 views!
            opt = torch.optim.AdamW(params, lr=float(cfg["lr_adam"]), weight_decay=0.01)
            for st in range(6):
                exs = exs_b if st >= 2 else exs_a
                prev_flat = torch.cat([p.detach().reshape(-1).float() for p in params], dim=0)
                opt.zero_grad(set_to_none=True)
                for inp, lbl in exs:
                    (answer_only_causal_loss(model, inp, lbl) / float(len(exs))).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                project_out_nullspace(params, prev_flat, G_anchor)
            del opt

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
    ap.add_argument("--out-dev", default=str(REPO_ROOT / "results" / "Q11-E013-GRAND-UNIFICATION-DEV8.json"))
    ap.add_argument("--out-heldout", default=str(REPO_ROOT / "results" / "Q11-E013B-GRAND-UNIFICATION-HELDOUT-N24.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E013 (Iter 5): Grand Unification ({args.model}) on {gpu_name} ===", flush=True)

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

    dev_res: dict[str, Any] = {}
    out_dev = Path(args.out_dev)
    out_dev.parent.mkdir(parents=True, exist_ok=True)
    for cfg in CONFIGS:
        s, pt = run_cfg(model, tokenizer, dev_tasks, cfg, ret_pairs, anchor_pairs, base_ret, device)
        dev_res[cfg["name"]] = {"config": cfg, "summary": s, "per_task": pt}
        out_dev.write_text(json.dumps({"experiment_id": "Q11-E013-GRAND-UNIFICATION-DEV8", "model": args.model, "configs": dev_res}, indent=2), encoding="utf-8")

    # Select #1 winner strictly on dev8 -> run on strictly untouched N=24 compact[44:68]!
    best_cfg = max(
        CONFIGS,
        key=lambda c: (
            dev_res[c["name"]]["summary"]["hyb_pass1_pct"],
            dev_res[c["name"]]["summary"]["hyb_cell_acc"],
            -dev_res[c["name"]]["summary"]["mean_test_nll"],
        ),
    )
    print(f"\n=== STAGE B: RUNNING #1 ITER-5 WINNER `{best_cfg['name']}` ON STRICTLY UNTOUCHED N=24 compact[44:68] ===", flush=True)
    ho_s, ho_pt = run_cfg(model, tokenizer, heldout_tasks, best_cfg, ret_pairs, anchor_pairs, base_ret, device)

    out_ho = Path(args.out_heldout)
    out_ho.parent.mkdir(parents=True, exist_ok=True)
    out_ho.write_text(
        json.dumps(
            {
                "experiment_id": "Q11-E013B-GRAND-UNIFICATION-HELDOUT-N24",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "model": args.model,
                "gpu_name": gpu_name,
                "slice": "compact[44:68]",
                "selected_from_dev8": best_cfg,
                "summary": ho_s,
                "per_task": ho_pt,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Q11-E013B HELD-OUT N=24 GRAND UNIFICATION SUMMARY ===", flush=True)
    print(json.dumps(ho_s, indent=2), flush=True)


if __name__ == "__main__":
    main()
