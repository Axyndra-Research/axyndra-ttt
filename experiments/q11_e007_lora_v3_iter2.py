"""Q11-E007 (Iteration 2): Next-Gen LoRA-V3 Lab — Combining Iteration-1 Winners + Nullspace-Anchored MinSR.

Builds directly on the 3 mechanistic laws discovered in Iteration 1 (`Q11-E005`):
  Law 1: Task-Input-Subspace `X-SVD` captures 74-82% of hidden-state energy, cutting `||Delta W||_F`
         by 6x-9x and forgetting by 46-61% while raising accuracy +3.2 pp.
  Law 2: Dynamic Symmetry Resampling (fresh D4 x S9 views mid-run) transforms log-likelihood
         calibration (`HYB/LL` jumps +10.3 pp -> 79.33% on `v2g_cone_mlp_r16_dyn`).
  Law 3: At `lr=0.35` and 8 steps, `X-SVD`/`Cone-LoRA` (`dW=0.04-0.07`) is under-converged on
         hard tasks; deeper adaptation (12 steps across 3 fresh symmetry epochs = 48 views, higher lr)
         protected by `Nullspace-Anchored MinSR` (`G_anchor delta = 0`) and early-layer freezing
         should push BOTH Pass@1 and Cell Accuracy sharply higher with near-zero forgetting!

Evaluates 6 surgical LoRA-V3 candidates on `compact[0:8]` (apples-to-apples vs Iteration 1):
  1. `v3a_xsvd_attn_dyn`         : MoE-ready (5.9M) q/k/v/o r=8 + X-SVD + 32-view DynAug (lr=0.45, 8s)
  2. `v3b_riem_attn_dyn`         : MoE-ready (5.9M) q/k/v/o r=8 + X-SVD + Riemannian ScaledGD + 32-view (lr=0.45, 8s)
  3. `v3c_cone_attn_r16_12s`     : MoE-ready (5.0M) q/k/v/o r=16 Exact-Isometry Cone-LoRA + 48-view (lr=0.50, 12s)
  4. `v3d_cone_mlp_r16_12s`      : Attn+MLP r=16 Exact-Isometry Cone-LoRA + 48-view (lr=0.50, 12s)
  5. `v3e_cone_mlp_late_r24_12s` : Attn+MLP r=24 Layers 10..35 ONLY (freezes early layers 0..9!) + 48-view (lr=0.50, 12s)
  6. `v3f_null_cone_mlp_r16_12s` : Nullspace-Anchored Cone-LoRA-MinSR (`G_anchor delta = 0` on 4 disjoint
                                   general-knowledge anchors!) + 48-view (lr=0.60, 12s)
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
from src.ttt_minsr.lora_v2 import (
    collect_per_example_module_grads,
    collect_per_example_trainable_grads,
    exact_nullspace_minsr_step,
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

# Strictly DISJOINT anchor prompts used ONLY for Nullspace-MinSR (ZERO overlap with RETENTION_PROBES!)
NULLSPACE_ANCHORS = [
    ("Question: What is the chemical symbol for gold?\nAnswer:", " Au\n"),
    ("Question: Solve 3x + 7 = 22 for x.\nAnswer:", " 5\n"),
    ("Question: Who wrote the play Hamlet?\nAnswer:", " William Shakespeare\n"),
    ("Question: What is the boiling point of water at sea level in Celsius?\nAnswer:", " 100\n"),
]

# Held-out evaluation retention probes (identical across all Q11 experiments, NEVER used in training/anchors!)
RETENTION_PROBES = [
    ("Question: What is the derivative of f(x) = x^3 + 2x?\nAnswer:", " 3x^2 + 2\n"),
    ("Question: What is the capital of Japan?\nAnswer:", " Tokyo\n"),
    ("Question: If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?\nAnswer:", " Yes\n"),
    ("Question: What is 17 * 23?\nAnswer:", " 391\n"),
]


def grids_equal(a: list[list[int]] | None, b: list[list[int]]) -> bool:
    return a is not None and a == b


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
def eval_task_tta8_and_hyb(
    model,
    tokenizer,
    task: dict[str, Any],
    device: torch.device,
    *,
    n_views: int = 8,
) -> dict[str, Any]:
    model.eval()
    model.config.use_cache = True
    test_in = task["test"][0]["input"]
    test_out = task["test"][0]["output"]
    max_new = max(len(test_out) * (len(test_out[0]) * 2 + 2) + 24, 48)

    p0 = format_arc_prompt(task["train"], test_in)
    inp0, lbl0 = tokenize_pair(tokenizer, p0, grid_to_str(test_out) + "\n\n", device)
    model.config.use_cache = False
    test_nll = float(answer_only_causal_loss(model, inp0, lbl0).item())
    model.config.use_cache = True

    rng = np.random.default_rng(777)
    views = []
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
        views.append((d4, cp, pr))
        prompts.append(pr)

    # Chunked left-padded generation (chunk=4 saves ~2.5 GiB peak KV VRAM on 8B+ models in 24 GiB!)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    decoded_texts: list[str] = []
    chunk_sz = 4
    for cs in range(0, len(prompts), chunk_sz):
        sub_p = prompts[cs : cs + chunk_sz]
        enc = tokenizer(sub_p, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            stop_strings=["\n\n", "Example", "Test"],
            tokenizer=tokenizer,
        )
        for j in range(len(sub_p)):
            decoded_texts.append(tokenizer.decode(out[j, in_len:], skip_special_tokens=True))
        del enc, out
    tokenizer.padding_side = orig_side

    votes: Counter[str] = Counter()
    grid_by_key: dict[str, list[list[int]]] = {}
    valid = 0
    for v, (d4, cp, _pr) in enumerate(views):
        txt = decoded_texts[v]
        g = parse_grid_from_text(txt)
        if g is not None:
            valid += 1
            g_inv = inverse_transform_grid(g, d4, cp)
            key = grid_to_str(g_inv)
            votes[key] += 1
            grid_by_key[key] = g_inv

    maj_ranked = [grid_by_key[k] for k, _ in votes.most_common(4)]
    maj_p1 = bool(maj_ranked and grids_equal(maj_ranked[0], test_out))
    maj_p2 = bool(any(grids_equal(g, test_out) for g in maj_ranked[:2]))
    maj_acc = grid_cell_accuracy(maj_ranked[0], test_out) if maj_ranked else 0.0

    # Hybrid symmetry log-likelihood reranking over top-4 unique candidates
    hyb_ranked = maj_ranked
    if len(maj_ranked) >= 2:
        model.config.use_cache = False
        scores = []
        for cand_g in maj_ranked[:4]:
            v_nlls = []
            for d4, cp, pr in views:
                c_t = transform_grid(cand_g, d4, cp)
                inp_c, lbl_c = tokenize_pair(tokenizer, pr, grid_to_str(c_t) + "\n\n", device)
                v_nlls.append(float(answer_only_causal_loss(model, inp_c, lbl_c).item()))
            mean_nll = float(np.mean(v_nlls))
            v_cnt = votes[grid_to_str(cand_g)]
            scores.append((float(np.log(max(v_cnt, 1))) - mean_nll, cand_g))
        scores.sort(key=lambda x: x[0], reverse=True)
        hyb_ranked = [g for _, g in scores]
        model.config.use_cache = True

    hyb_p1 = bool(hyb_ranked and grids_equal(hyb_ranked[0], test_out))
    hyb_p2 = bool(any(grids_equal(g, test_out) for g in hyb_ranked[:2]))
    hyb_acc = grid_cell_accuracy(hyb_ranked[0], test_out) if hyb_ranked else 0.0

    return {
        "maj_pass1": maj_p1,
        "maj_pass2": maj_p2,
        "maj_cell_acc": round(maj_acc, 4),
        "hyb_pass1": hyb_p1,
        "hyb_pass2": hyb_p2,
        "hyb_cell_acc": round(hyb_acc, 4),
        "valid_grid_rate": round(valid / float(n_views), 3),
        "test_nll": round(test_nll, 5),
    }


ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
ATTN_MLP = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

CONFIGS: list[dict[str, Any]] = [
    {
        "name": "v3a_xsvd_attn_dyn",
        "targets": ATTN,
        "r": 8,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "xsvd",
        "mode": "standard",
        "n_steps": 8,
        "n_epochs": 2,
        "lr": 0.45,
        "diag_shift": 0.08,
        "cap": 0.45,
        "use_nullspace": False,
    },
    {
        "name": "v3b_riem_attn_dyn",
        "targets": ATTN,
        "r": 8,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "xsvd",
        "mode": "riemannian",
        "n_steps": 8,
        "n_epochs": 2,
        "lr": 0.45,
        "diag_shift": 0.08,
        "cap": 0.45,
        "use_nullspace": False,
    },
    {
        "name": "v3c_cone_attn_r16_12s",
        "targets": ATTN,
        "r": 16,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "n_steps": 12,
        "n_epochs": 3,
        "lr": 0.50,
        "diag_shift": 0.08,
        "cap": 0.50,
        "use_nullspace": False,
    },
    {
        "name": "v3d_cone_mlp_r16_12s",
        "targets": ATTN_MLP,
        "r": 16,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "n_steps": 12,
        "n_epochs": 3,
        "lr": 0.50,
        "diag_shift": 0.08,
        "cap": 0.55,
        "use_nullspace": False,
    },
    {
        "name": "v3e_late_cone_mlp_r24_8s",
        "targets": ATTN_MLP,
        "r": 24,
        "alpha": 24.0,
        "min_layer": 10,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "n_steps": 8,
        "n_epochs": 2,
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.45,
        "use_nullspace": False,
    },
    {
        "name": "v3f_null_cone_mlp_r16_8s",
        "targets": ATTN_MLP,
        "r": 16,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "n_steps": 8,
        "n_epochs": 2,
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.45,
        "use_nullspace": True,
    },
    {
        "name": "v3g_null_cone_attn_r16_8s",
        "targets": ATTN,
        "r": 16,
        "alpha": 16.0,
        "min_layer": 0,
        "init": "cone_frozen_a",
        "mode": "cone_exact",
        "n_steps": 8,
        "n_epochs": 2,
        "lr": 0.35,
        "diag_shift": 0.08,
        "cap": 0.40,
        "use_nullspace": True,
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=8)
    ap.add_argument("--n-ex", type=int, default=16)
    ap.add_argument("--only", default="", help="Comma-separated config names to run (empty=all)")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E007-LORA-V3-ITER2-DEV8.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E007 (Iter 2): LoRA-V3 Lab ({args.model}) on {gpu_name} ===", flush=True)

    all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
    def _mx(t: dict[str, Any]) -> int:
        return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
    eval_tasks = compact[args.start_idx : args.start_idx + args.n_tasks]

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

    # Pre-build 3 independent symmetry epochs (48 distinct views per task!)
    task_epochs: list[list[list[tuple[torch.Tensor, torch.Tensor]]]] = []
    for idx, t in enumerate(eval_tasks):
        ep_list = []
        for ep in range(3):
            pairs = build_loo_ttt_examples(t, n_examples=args.n_ex, seed=1000 + ep * 4000 + idx)
            ep_list.append([tokenize_pair(tokenizer, p, y, device) for p, y in pairs])
        task_epochs.append(ep_list)

    all_results: dict[str, Any] = {}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    for cfg in CONFIGS:
        cname = cfg["name"]
        if only_set and cname not in only_set:
            continue
        unwrap_all_lora(model)
        torch.cuda.empty_cache()
        lora_mods, _ = inject_lora_filtered(
            model,
            target_suffixes=cfg["targets"],
            r=cfg["r"],
            alpha=cfg["alpha"],
            min_layer_idx=cfg["min_layer"],
        )
        lora_params = get_lora_params(lora_mods)
        n_params = sum(m.lora_B.numel() for m in lora_mods) if cfg["init"] == "cone_frozen_a" else sum(p.numel() for p in lora_params)
        print(f"\n--- Config `{cname}` | mods={len(lora_mods)} | trainable={n_params:,} ({n_params*2/1e6:.1f} MB BF16) ---", flush=True)

        per_task = []
        for idx, t in enumerate(eval_tasks):
            tid = t["task_id"]
            ep_batches = task_epochs[idx]

            ts = time.perf_counter()
            if cfg["init"] == "cone_frozen_a":
                xinfo = init_cone_lora_frozen_a(model, lora_mods, [ep_batches[0][i][0] for i in range(4)])
            else:
                for m in lora_mods:
                    m.lora_A.requires_grad_(True)
                    m.lora_B.requires_grad_(True)
                xinfo = init_lora_xsvd(model, lora_mods, [ep_batches[0][i][0] for i in range(4)])

            model.config.use_cache = False
            model.train()
            trainable_b = [m.lora_B for m in lora_mods]

            # Compute task-basis anchor gradients ONCE at B=0 for Nullspace-MinSR (0 extra backward cost inside loop!)
            G_anchor = None
            if cfg["use_nullspace"]:
                G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)

            n_steps = int(cfg["n_steps"])
            n_epochs = int(cfg["n_epochs"])
            steps_per_ep = max(1, n_steps // n_epochs)
            loss_traj = []
            for step in range(n_steps):
                ep_i = min(n_epochs - 1, step // steps_per_ep)
                exs = ep_batches[ep_i]
                if cfg["mode"] == "cone_exact":
                    G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                    mean_l = float(losses.mean().item())
                    loss_traj.append(round(mean_l, 4))
                    if mean_l < 0.015:
                        break
                    if cfg["use_nullspace"]:
                        delta, _ = exact_nullspace_minsr_step(
                            G, losses, G_anchor=G_anchor, anchor_weight=2.0,
                            diag_shift=cfg["diag_shift"], lr=cfg["lr"], max_step_norm=cfg["cap"],
                        )
                    else:
                        delta, _ = exact_minsr_dual_step(
                            G, losses, diag_shift=cfg["diag_shift"], lr=cfg["lr"], max_step_norm=cfg["cap"],
                        )
                    apply_flat_delta(trainable_b, delta)
                else:
                    mg, losses = collect_per_example_module_grads(model, lora_mods, exs)
                    mean_l = float(losses.mean().item())
                    loss_traj.append(round(mean_l, 4))
                    if mean_l < 0.015:
                        break
                    exact_structured_minsr_update(
                        lora_mods, mg, losses, mode=cfg["mode"],
                        diag_shift=cfg["diag_shift"], lr=cfg["lr"], max_step_norm=cfg["cap"],
                    )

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
                "cone_energy": xinfo["mean_energy_captured"],
                "steps_run": len(loss_traj),
                "loss_start": loss_traj[0] if loss_traj else 0.0,
                "loss_end": loss_traj[-1] if loss_traj else 0.0,
            })
            per_task.append(ev)
            print(
                f"  [{idx+1:2d}/{len(eval_tasks)}] {tid} ({len(loss_traj):2d}s) | "
                f"MAJ(p1={int(ev['maj_pass1'])},p2={int(ev['maj_pass2'])},acc={ev['maj_cell_acc']:.2f}) | "
                f"HYB(p1={int(ev['hyb_pass1'])},p2={int(ev['hyb_pass2'])},acc={ev['hyb_cell_acc']:.2f}) | "
                f"nll={ev['test_nll']:.3f} dW={dw:.2f} dr={dr:+.3f} t={train_s:.1f}s cone={ev['cone_energy']:.2f}",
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
            "mean_test_nll": round(float(np.mean([r["test_nll"] for r in per_task])), 5),
            "median_test_nll": round(float(np.median([r["test_nll"] for r in per_task])), 5),
            "mean_train_s": round(float(np.mean([r["train_s"] for r in per_task])), 2),
            "mean_dw": round(float(np.mean([r["delta_w_frob"] for r in per_task])), 4),
            "mean_abs_drift": round(float(np.mean([abs(r["retention_drift"]) for r in per_task])), 5),
            "mean_cone_energy": round(float(np.mean([r["cone_energy"] for r in per_task])), 4),
        }
        all_results[cname] = {"config": cfg, "summary": summary, "per_task": per_task}
        print(f"  >>> SUMMARY `{cname}`: {json.dumps(summary)}", flush=True)

        out_path.write_text(
            json.dumps(
                {
                    "experiment_id": "Q11-E007-LORA-V3-ITER2-DEV8",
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

    print("\n=== Q11-E007 ITERATION 2 LEADERBOARD ===", flush=True)
    for cname, data in all_results.items():
        s = data["summary"]
        print(
            f"  {cname:26s} | MAJ p1={s['maj_pass1_pct']:5.1f}% p2={s['maj_pass2_pct']:5.1f}% acc={s['maj_cell_acc']:.4f} | "
            f"HYB p1={s['hyb_pass1_pct']:5.1f}% p2={s['hyb_pass2_pct']:5.1f}% acc={s['hyb_cell_acc']:.4f} | "
            f"nll={s['mean_test_nll']:.4f} (med={s['median_test_nll']:.4f}) dW={s['mean_dw']:.3f} dr={s['mean_abs_drift']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
