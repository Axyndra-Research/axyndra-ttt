"""Q11-E005 (Iteration 1): Systematic Next-Gen LoRA-TTT Architecture & Geometry Lab on ARC-AGI-1.

Evaluates 7 theoretically distinct LoRA-TTT innovations on the locked development diagnostic split
(`compact[0:10]`, 10 tasks — strictly disjoint from `heldout_A = compact[20:44]` and
`heldout_B = compact[44:68]`) at EXACT matched 8-step x 16-example compute budget on `Qwen/Qwen3-4B`:

  1. `v1_attn_r8_std`      : Reference v1 (q/k/v/o r=8, Kaiming init, Euclidean Polyak-MinSR)
  2. `v2a_xsvd_init`       : Task-Input-Subspace SVD Init (`A = top-r V(X_task)`, B=0) + Euclidean MinSR
  3. `v2b_riemannian`      : Exact Weight-Space Riemannian (ScaledGD) MinSR (`(A A^T)^{-1/2}, (B^T B)^{-1/2}`)
  4. `v2c_xsvd_riemannian` : Synergy of X-SVD Init + Exact Riemannian ScaledGD MinSR
  5. `v2d_layer_balanced`  : Layer-RMS-Balanced Global Dual MinSR (prevents late-layer Gram dominance)
  6. `v2e_dyn_aug_r16`     : Higher-rank r=16 (zero extra dual-solve cost!) + Dynamic Symmetry Resampling (32 views)
  7. `v2f_attn_mlp_r8`     : Attention + MLP LoRA (q/k/v/o + gate/up/down, r=8) under Polyak-MinSR

Additionally evaluates **Exact Symmetry-Marginalized Log-Likelihood Reranking (`LL-TTA8`)** vs
standard majority voting on EVERY arm at zero extra training cost!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ttt_minsr.arc_agi import (
    build_loo_ttt_examples,
    ensure_arc_agi_tasks,
    format_arc_prompt,
    grid_cell_accuracy,
    grid_to_str,
    inverse_transform_grid,
    make_color_perm,
    parse_grid_from_text,
    transform_grid,
)


def grids_equal(a: list[list[int]] | None, b: list[list[int]]) -> bool:
    return a is not None and a == b
from src.ttt_minsr.lora_v2 import (
    collect_per_example_module_grads,
    collect_per_example_trainable_grads,
    exact_structured_minsr_update,
    init_cone_lora_frozen_a,
    init_lora_xsvd,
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

RETENTION_PROBES = [
    ("Question: What is the derivative of f(x) = x^3 + 2x?\nAnswer:", " 3x^2 + 2\n"),
    ("Question: What is the capital of Japan?\nAnswer:", " Tokyo\n"),
    ("Question: If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?\nAnswer:", " Yes\n"),
    ("Question: What is 17 * 23?\nAnswer:", " 391\n"),
]


def _grid_str(g: list[list[int]]) -> str:
    return grid_to_str(g)


def tokenize_pair(tokenizer, prompt: str, target: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    inp = torch.tensor([p_ids + t_ids], device=device, dtype=torch.long)
    lbl = torch.tensor([[-100] * len(p_ids) + t_ids], device=device, dtype=torch.long)
    return inp, lbl


@torch.no_grad()
def eval_nll_pairs(model, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    return float(np.mean([float(answer_only_causal_loss(model, inp, lbl).item()) for inp, lbl in pairs]))


@torch.no_grad()
def eval_task_tta8_and_ll(
    model,
    tokenizer,
    task: dict[str, Any],
    device: torch.device,
    *,
    n_views: int = 8,
) -> dict[str, Any]:
    """Batched TTA-8 generation + BOTH Majority-Vote AND Exact Symmetry-Marginalized Log-Likelihood (`LL-TTA8`) scoring!"""
    model.eval()
    model.config.use_cache = True
    test_in = task["test"][0]["input"]
    test_out = task["test"][0]["output"]
    max_new = max(len(test_out) * (len(test_out[0]) * 2 + 2) + 24, 48)

    # Canonical view test NLL
    p0 = format_arc_prompt(task["train"], test_in)
    inp0, lbl0 = tokenize_pair(tokenizer, p0, _grid_str(test_out) + "\n\n", device)
    model.config.use_cache = False
    test_nll = float(answer_only_causal_loss(model, inp0, lbl0).item())
    model.config.use_cache = True

    rng = np.random.default_rng(777)
    views: list[tuple[int, list[int], list[dict[str, Any]], list[list[int]], str]] = []
    prompts = []
    for v in range(n_views):
        d4 = 0 if v == 0 else (v % 8)
        cp = make_color_perm(rng, identity=(v == 0))
        tr_t = [
            {"input": transform_grid(p["input"], d4, cp), "output": transform_grid(p["output"], d4, cp)}
            for p in task["train"]
        ]
        ti_t = transform_grid(test_in, d4, cp)
        pr = format_arc_prompt(tr_t, ti_t)
        views.append((d4, cp, tr_t, ti_t, pr))
        prompts.append(pr)

    # Batched left-padded generation
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
    in_len = int(enc["input_ids"].shape[1])
    out = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        stop_strings=["\n\n", "Example", "Test"],
        tokenizer=tokenizer,
    )
    tokenizer.padding_side = orig_side

    votes: Counter[str] = Counter()
    grid_by_key: dict[str, list[list[int]]] = {}
    valid = 0
    for v, (d4, cp, _tr_t, _ti_t, _pr) in enumerate(views):
        txt = tokenizer.decode(out[v, in_len:], skip_special_tokens=True)
        g = parse_grid_from_text(txt)
        if g is not None:
            valid += 1
            g_inv = inverse_transform_grid(g, d4, cp)
            key = _grid_str(g_inv)
            votes[key] += 1
            grid_by_key[key] = g_inv

    # Standard Majority-Vote ranking
    maj_ranked = [grid_by_key[k] for k, _ in votes.most_common(4)]
    maj_p1 = bool(maj_ranked and grids_equal(maj_ranked[0], test_out))
    maj_p2 = bool(any(grids_equal(g, test_out) for g in maj_ranked[:2]))
    maj_acc = grid_cell_accuracy(maj_ranked[0], test_out) if maj_ranked else 0.0

    # Exact Symmetry-Marginalized Log-Likelihood (`LL-TTA8`) + Hybrid (`log(votes) - mean_nll`) Reranking!
    ll_ranked = maj_ranked
    hyb_ranked = maj_ranked
    if len(maj_ranked) >= 2:
        model.config.use_cache = False
        ll_scores: list[tuple[float, list[list[int]]]] = []
        hyb_scores: list[tuple[float, list[list[int]]]] = []
        for cand_g in maj_ranked[:4]:
            v_nlls = []
            for d4, cp, _tr_t, _ti_t, pr in views:
                c_t = transform_grid(cand_g, d4, cp)
                inp_c, lbl_c = tokenize_pair(tokenizer, pr, _grid_str(c_t) + "\n\n", device)
                v_nlls.append(float(answer_only_causal_loss(model, inp_c, lbl_c).item()))
            mean_nll = float(np.mean(v_nlls))
            v_cnt = votes[_grid_str(cand_g)]
            ll_scores.append((mean_nll, cand_g))
            # Hybrid Bayes score: higher is better = log(votes) - mean_nll
            hyb_scores.append((float(np.log(max(v_cnt, 1))) - mean_nll, cand_g))
        ll_scores.sort(key=lambda x: x[0])
        hyb_scores.sort(key=lambda x: x[0], reverse=True)
        ll_ranked = [g for _, g in ll_scores]
        hyb_ranked = [g for _, g in hyb_scores]
        model.config.use_cache = True

    ll_p1 = bool(ll_ranked and grids_equal(ll_ranked[0], test_out))
    ll_p2 = bool(any(grids_equal(g, test_out) for g in ll_ranked[:2]))
    ll_acc = grid_cell_accuracy(ll_ranked[0], test_out) if ll_ranked else 0.0
    hyb_p1 = bool(hyb_ranked and grids_equal(hyb_ranked[0], test_out))
    hyb_p2 = bool(any(grids_equal(g, test_out) for g in hyb_ranked[:2]))
    hyb_acc = grid_cell_accuracy(hyb_ranked[0], test_out) if hyb_ranked else 0.0

    return {
        "maj_pass1": maj_p1,
        "maj_pass2": maj_p2,
        "maj_cell_acc": round(maj_acc, 4),
        "ll_pass1": ll_p1,
        "ll_pass2": ll_p2,
        "ll_cell_acc": round(ll_acc, 4),
        "hyb_pass1": hyb_p1,
        "hyb_pass2": hyb_p2,
        "hyb_cell_acc": round(hyb_acc, 4),
        "n_unique_cands": len(grid_by_key),
        "valid_grid_rate": round(valid / float(n_views), 3),
        "test_nll": round(test_nll, 5),
    }


CONFIGS: list[dict[str, Any]] = [
    {
        "name": "v1_attn_r8_std",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "r": 8,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "kaiming",
        "mode": "standard",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.40,
        "dyn_aug": False,
    },
    {
        "name": "v2a_xsvd_init",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "r": 8,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "xsvd",
        "mode": "standard",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.40,
        "dyn_aug": False,
    },
    {
        "name": "v2b_riemannian",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "r": 8,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "xsvd",
        "mode": "riemannian",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.40,
        "dyn_aug": False,
    },
    {
        "name": "v2c_layer_balanced",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "r": 8,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "xsvd",
        "mode": "layer_balanced",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.40,
        "dyn_aug": False,
    },
    {
        "name": "v2d_cone_lora_r16",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "r": 16,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.40,
        "dyn_aug": False,
    },
    {
        "name": "v2e_cone_lora_r16_dyn",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "r": 16,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.40,
        "dyn_aug": True,
    },
    {
        "name": "v2f_attn_mlp_r8_dyn",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "r": 8,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "xsvd",
        "mode": "standard",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.45,
        "dyn_aug": True,
    },
    {
        "name": "v2g_cone_mlp_r16_dyn",
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "r": 16,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.45,
        "dyn_aug": True,
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=8)
    ap.add_argument("--n-ex", type=int, default=16)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E005-LORA-V2-ITER1-DEV10.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E005 (Iter 1): LoRA-V2 Architecture Lab ({args.model}) on {gpu_name} ===", flush=True)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[args.start_idx : args.start_idx + args.n_tasks]
    print(f"Selected {len(eval_tasks)} ARC-AGI-1 tasks (compact[{args.start_idx}:{args.start_idx+args.n_tasks}]).", flush=True)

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
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    # Pre-build both static batch A and fresh batch B (for dyn_aug) per task so seeds are 100% controlled
    task_batches_a = []
    task_batches_b = []
    for idx, t in enumerate(eval_tasks):
        pa = build_loo_ttt_examples(t, n_examples=args.n_ex, seed=1000 + idx)
        pb = build_loo_ttt_examples(t, n_examples=args.n_ex, seed=5000 + idx)
        task_batches_a.append([tokenize_pair(tokenizer, p, y, device) for p, y in pa])
        task_batches_b.append([tokenize_pair(tokenizer, p, y, device) for p, y in pb])

    all_results: dict[str, Any] = {}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for cfg in CONFIGS:
        cname = cfg["name"]
        unwrap_all_lora(model)
        torch.cuda.empty_cache()
        lora_mods, mod_names = inject_lora_filtered(
            model,
            target_suffixes=cfg["targets"],
            r=cfg["r"],
            alpha=cfg["alpha"],
            min_layer_idx=cfg["min_layer"],
        )
        lora_params = get_lora_params(lora_mods)
        n_params = sum(p.numel() for p in lora_params)
        if cfg["init"] == "cone_frozen_a":
            n_params = sum(m.lora_B.numel() for m in lora_mods)
        print(
            f"\n--- Config `{cname}` | mods={len(lora_mods)} | trainable_params={n_params:,} ({n_params*2/1e6:.1f} MB BF16) ---",
            flush=True,
        )

        per_task = []
        for idx, t in enumerate(eval_tasks):
            tid = t["task_id"]
            exs_a = task_batches_a[idx]
            exs_b = task_batches_b[idx]

            t_start = time.perf_counter()
            xsvd_info = {"mean_energy_captured": 0.0}
            if cfg["init"] == "cone_frozen_a":
                xsvd_info = init_cone_lora_frozen_a(model, lora_mods, [exs_a[i][0] for i in range(min(4, len(exs_a)))])
            elif cfg["init"] == "xsvd":
                for m in lora_mods:
                    m.lora_A.requires_grad_(True)
                    m.lora_B.requires_grad_(True)
                xsvd_info = init_lora_xsvd(model, lora_mods, [exs_a[i][0] for i in range(min(4, len(exs_a)))])
            else:
                for m in lora_mods:
                    m.lora_A.requires_grad_(True)
                    m.lora_B.requires_grad_(True)
                reset_all_lora(lora_mods, seed=4000 + idx)

            model.config.use_cache = False
            model.train()
            loss_traj = []
            trainable_b = [m.lora_B for m in lora_mods]
            for step in range(args.n_steps):
                exs = exs_b if (cfg["dyn_aug"] and step >= args.n_steps // 2) else exs_a
                if cfg["mode"] == "cone_exact":
                    G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                    mean_l = float(losses.mean().item())
                    loss_traj.append(round(mean_l, 4))
                    if mean_l < 1e-4:
                        break
                    delta, _ = exact_minsr_dual_step(
                        G, losses, diag_shift=cfg["diag_shift"], lr=cfg["lr"], max_step_norm=cfg["cap"]
                    )
                    apply_flat_delta(trainable_b, delta)
                else:
                    mg, losses = collect_per_example_module_grads(model, lora_mods, exs)
                    mean_l = float(losses.mean().item())
                    loss_traj.append(round(mean_l, 4))
                    if mean_l < 1e-4:
                        break
                    exact_structured_minsr_update(
                        lora_mods,
                        mg,
                        losses,
                        mode=cfg["mode"],
                        diag_shift=cfg["diag_shift"],
                        lr=cfg["lr"],
                        max_step_norm=cfg["cap"],
                    )
            model.eval()
            train_s = time.perf_counter() - t_start
            dw = lora_l2_norm(lora_params)
            dr = eval_nll_pairs(model, ret_pairs) - base_ret
            torch.cuda.empty_cache()

            ev = eval_task_tta8_and_ll(model, tokenizer, t, device, n_views=8)
            ev.update({
                "task_id": tid,
                "train_s": round(train_s, 2),
                "delta_w_frob": round(dw, 4),
                "retention_drift": round(dr, 5),
                "xsvd_energy": xsvd_info["mean_energy_captured"],
                "loss_start": loss_traj[0] if loss_traj else 0.0,
                "loss_end": loss_traj[-1] if loss_traj else 0.0,
            })
            per_task.append(ev)
            print(
                f"  [{idx+1:2d}/{len(eval_tasks)}] {tid} | "
                f"MAJ(p1={int(ev['maj_pass1'])},p2={int(ev['maj_pass2'])},acc={ev['maj_cell_acc']:.2f}) | "
                f"HYB(p1={int(ev['hyb_pass1'])},p2={int(ev['hyb_pass2'])},acc={ev['hyb_cell_acc']:.2f}) | "
                f"nll={ev['test_nll']:.3f} dW={dw:.2f} dr={dr:+.3f} t={train_s:.1f}s"
                + (f" cone={ev['xsvd_energy']:.2f}" if cfg["init"] != "kaiming" else ""),
                flush=True,
            )

        summary = {
            "n_params": n_params,
            "maj_pass1_pct": round(100.0 * float(np.mean([r["maj_pass1"] for r in per_task])), 2),
            "maj_pass2_pct": round(100.0 * float(np.mean([r["maj_pass2"] for r in per_task])), 2),
            "maj_cell_acc": round(float(np.mean([r["maj_cell_acc"] for r in per_task])), 4),
            "hyb_pass1_pct": round(100.0 * float(np.mean([r["hyb_pass1"] for r in per_task])), 2),
            "hyb_pass2_pct": round(100.0 * float(np.mean([r["hyb_pass2"] for r in per_task])), 2),
            "hyb_cell_acc": round(float(np.mean([r["hyb_cell_acc"] for r in per_task])), 4),
            "ll_pass1_pct": round(100.0 * float(np.mean([r["ll_pass1"] for r in per_task])), 2),
            "ll_pass2_pct": round(100.0 * float(np.mean([r["ll_pass2"] for r in per_task])), 2),
            "ll_cell_acc": round(float(np.mean([r["ll_cell_acc"] for r in per_task])), 4),
            "mean_test_nll": round(float(np.mean([r["test_nll"] for r in per_task])), 5),
            "median_test_nll": round(float(np.median([r["test_nll"] for r in per_task])), 5),
            "mean_train_s": round(float(np.mean([r["train_s"] for r in per_task])), 2),
            "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in per_task])), 4),
            "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in per_task])), 5),
            "mean_xsvd_energy": round(float(np.mean([r["xsvd_energy"] for r in per_task])), 4),
        }
        all_results[cname] = {"config": cfg, "summary": summary, "per_task": per_task}
        print(f"  >>> SUMMARY `{cname}`: {json.dumps(summary)}", flush=True)

        # Incremental save after every config!
        out_path.write_text(
            json.dumps(
                {
                    "experiment_id": "Q11-E005-LORA-V2-ITER1-DEV10",
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                    "model": args.model,
                    "gpu_name": gpu_name,
                    "slice": f"compact[{args.start_idx}:{args.start_idx+args.n_tasks}]",
                    "configs": all_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\n=== Q11-E005 ITERATION 1 LEADERBOARD ===", flush=True)
    for cname, data in all_results.items():
        s = data["summary"]
        print(
            f"  {cname:22s} | MAJ p1={s['maj_pass1_pct']:5.1f}% p2={s['maj_pass2_pct']:5.1f}% acc={s['maj_cell_acc']:.4f} | "
            f"LL p1={s['ll_pass1_pct']:5.1f}% p2={s['ll_pass2_pct']:5.1f}% acc={s['ll_cell_acc']:.4f} | "
            f"medNLL={s['median_test_nll']:.3f} dW={s['mean_dw']:.2f} t={s['mean_train_s']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
