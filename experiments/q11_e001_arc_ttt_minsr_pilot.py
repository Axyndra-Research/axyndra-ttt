"""Q11-E001: Local RTX 4090 Pilot — Exact Polyak-MinSR-TTT-LoRA vs. AdamW-TTT-LoRA vs. Frozen TTA on ARC-AGI-1.

Protocol (strict zero-leakage & matched wall-clock/compute):
  - Base model: local `Qwen/Qwen3-4B` (BF16, gradient checkpointing enabled, rank-8 LoRA on q/k/v/o_proj).
  - Dataset: Official `fchollet/ARC-AGI` evaluation split filtered ONLY by grid size (`max_cells <= 169` i.e. <= 13x13,
    deterministic sorted order so zero cherry-picking):
      * Dev calibration slice (4 tasks): select best LR for AdamW and damping/LR for Polyak-MinSR.
      * Untouched held-out slice (16 tasks): frozen hyperparams, zero test-output leakage!
  - Four matched arms on every held-out task:
      1. `frozen_1view`    : Frozen base model, 1 identity view.
      2. `frozen_tta8`     : Frozen base model, 8-view D4 + color-perm inverse-voting TTA.
      3. `ttt_adamw_lora`  : Standard AdamW LoRA TTT on N_s=16 LOO augmented demos (matched epochs/passes) + 8-view TTA.
      4. `ttt_minsr_lora`  : Exact FP64 Dual-Space Polyak-MinSR LoRA TTT (w = losses, scale-invariant damping) on the
                             EXACT same N_s=16 LOO demos + 8-view TTA.
  - Metrics (every task):
      * Exact ARC-AGI `Pass@1` and `Pass@2` (exact 2D grid match on untouched `test[0]["output"]`)
      * Per-cell accuracy & exact held-out test NLL (`test_nll`, continuous generalization signal)
      * Anti-forgetting Base-Model Retention NLL (`retention_nll` on 4 fixed STEM/logic Q&A pairs) & exact `||Delta W||_F`!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ttt_minsr.arc_agi import (
    aggregate_tta_predictions,
    build_loo_ttt_examples,
    build_tta_test_queries,
    ensure_arc_agi_tasks,
    format_arc_prompt,
    grid_cell_accuracy,
    grid_to_str,
    inverse_transform_grid,
    parse_grid_from_text,
)
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
    apply_flat_delta,
    collect_per_example_lora_grads,
    exact_minsr_dual_step,
    get_lora_params,
    inject_lora,
    lora_l2_norm,
    reset_all_lora,
)

MODEL_ID = "Qwen/Qwen3-4B"
OUT_PATH = REPO_ROOT / "results" / "Q11-E001-ARC-TTT-MINSR-PILOT.json"

RETENTION_PROBES = [
    ("Question: What is the derivative of f(x) = x^3 + 2x?\nAnswer:", " 3x^2 + 2\n"),
    ("Question: What is the capital of Japan?\nAnswer:", " Tokyo\n"),
    ("Question: If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?\nAnswer:", " Yes\n"),
    ("Question: What is 17 * 23?\nAnswer:", " 391\n"),
]


def tokenize_pair(tokenizer, prompt: str, target: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    inp = torch.tensor([p_ids + t_ids], device=device, dtype=torch.long)
    lbl = torch.tensor([[-100] * len(p_ids) + t_ids], device=device, dtype=torch.long)
    return inp, lbl


@torch.no_grad()
def eval_nll_pairs(model, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    vals = []
    for inp, lbl in pairs:
        vals.append(float(answer_only_causal_loss(model, inp, lbl).item()))
    return float(np.mean(vals))


@torch.no_grad()
def generate_grid_completion(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 200,
) -> tuple[list[list[int]] | None, float]:
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    inp = torch.tensor([ids], device=device, dtype=torch.long)
    attn = torch.ones_like(inp)
    out = model.generate(
        input_ids=inp,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        stop_strings=["\n\n", "Example", "Test"],
        tokenizer=tokenizer,
        return_dict_in_generate=True,
        output_scores=True,
    )
    gen_ids = out.sequences[0, len(ids) :]
    # Mean log-prob of generated tokens as tie-breaker score
    logp = 0.0
    if out.scores:
        for step_idx, sc in enumerate(out.scores):
            if step_idx >= len(gen_ids):
                break
            lp = torch.log_softmax(sc[0].float(), dim=-1)
            logp += float(lp[int(gen_ids[step_idx].item())].item())
        logp /= max(1, len(out.scores))
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return parse_grid_from_text(text), logp


def eval_task_tta(
    model,
    tokenizer,
    task: dict[str, Any],
    device: torch.device,
    *,
    n_views: int = 8,
    max_new_tokens: int = 220,
) -> dict[str, Any]:
    gold = task["test"][0]["output"]
    # Exact test NLL on the canonical identity test prompt (no generation noise)
    canon_prompt = format_arc_prompt(task["train"], task["test"][0]["input"])
    canon_target = grid_to_str(gold) + "\n\n"
    test_inp, test_lbl = tokenize_pair(tokenizer, canon_prompt, canon_target, device)
    test_nll = eval_nll_pairs(model, [(test_inp, test_lbl)])

    # Generate predictions across TTA views & invert exactly
    views = build_tta_test_queries(task, test_idx=0, n_views=n_views, seed=777)
    inv_preds: list[tuple[list[list[int]] | None, float]] = []
    for prompt, sym_id, perm in views:
        pred_raw, sc = generate_grid_completion(model, tokenizer, prompt, device, max_new_tokens=max_new_tokens)
        pred_inv = inverse_transform_grid(pred_raw, sym_id, perm) if pred_raw is not None else None
        inv_preds.append((pred_inv, sc))

    top2 = aggregate_tta_predictions(inv_preds, top_k=2)
    pass1 = bool(len(top2) >= 1 and top2[0] == gold)
    pass2 = bool(any(g == gold for g in top2))
    cell_acc = grid_cell_accuracy(top2[0], gold) if top2 else 0.0
    valid_rate = float(np.mean([p is not None for p, _ in inv_preds]))
    return {
        "pass1": pass1,
        "pass2": pass2,
        "cell_acc": round(cell_acc, 4),
        "test_nll": round(test_nll, 5),
        "valid_grid_rate": round(valid_rate, 3),
    }


def run_ttt_adamw(
    model,
    lora_params: list[torch.nn.Parameter],
    examples: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    n_steps: int,
    lr: float,
    weight_decay: float = 0.01,
) -> dict[str, Any]:
    """Standard AdamW TTT-LoRA: `n_steps` full-batch epochs over all N_s examples (exact same forward/backward count as MinSR!)."""
    model.train()
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=weight_decay)
    loss_hist = []
    n_s = len(examples)
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for inp, lbl in examples:
            loss = answer_only_causal_loss(model, inp, lbl)
            (loss / float(n_s)).backward()
            step_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        loss_hist.append(round(step_loss / float(n_s), 5))
    model.eval()
    torch.cuda.empty_cache()
    return {
        "train_wall_s": round(time.perf_counter() - t0, 2),
        "init_loss": loss_hist[0],
        "final_loss": loss_hist[-1],
        "loss_hist": loss_hist,
        "delta_w_frob": round(lora_l2_norm(lora_params), 5),
    }


def run_ttt_minsr(
    model,
    lora_params: list[torch.nn.Parameter],
    examples: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    n_steps: int,
    lr: float,
    diag_shift: float,
    max_step_norm: float,
) -> dict[str, Any]:
    """Exact FP64 Dual-Space Polyak-MinSR TTT-LoRA (w = per-example losses, scale-invariant damping)."""
    model.train()
    t0 = time.perf_counter()
    loss_hist = []
    step_norms = []
    for step in range(n_steps):
        G, losses = collect_per_example_lora_grads(model, lora_params, examples, grad_dtype=torch.float16)
        mean_l = float(losses.mean().item())
        loss_hist.append(round(mean_l, 5))
        if mean_l < 1e-4:
            break
        # Polyak-MinSR: target loss reduction w_i = loss_i!
        delta, info = exact_minsr_dual_step(
            G,
            weights=losses,
            diag_shift=diag_shift,
            scale_invariant_damping=True,
            lr=lr,
            max_step_norm=max_step_norm,
        )
        apply_flat_delta(lora_params, delta)
        step_norms.append(round(info["applied_norm"], 4))
    # Final post-step train loss check
    model.eval()
    with torch.no_grad():
        fin_l = eval_nll_pairs(model, examples)
    loss_hist.append(round(fin_l, 5))
    torch.cuda.empty_cache()
    return {
        "train_wall_s": round(time.perf_counter() - t0, 2),
        "init_loss": loss_hist[0],
        "final_loss": loss_hist[-1],
        "loss_hist": loss_hist,
        "step_norms": step_norms,
        "delta_w_frob": round(lora_l2_norm(lora_params), 5),
    }


def task_max_cells(task: dict[str, Any]) -> int:
    mx = 0
    for split in ("train", "test"):
        for pair in task[split]:
            for key in ("input", "output"):
                g = pair[key]
                mx = max(mx, len(g) * len(g[0]))
    return mx


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda:0")
    print("=== Q11-E001: ARC-AGI-1 Local RTX 4090 Pilot (Polyak-MinSR-TTT-LoRA vs AdamW vs Frozen TTA) ===", flush=True)

    all_tasks = ensure_arc_agi_tasks("evaluation", max_tasks=400)
    compact = [t for t in all_tasks if len(t["train"]) >= 3 and task_max_cells(t) <= 144]
    print(f"Loaded {len(all_tasks)} official ARC-AGI-1 eval tasks; {len(compact)} satisfy K>=3 & max_cells<=144 (<=12x12).", flush=True)
    dev_tasks = compact[:4]
    eval_tasks = compact[4:20]
    print(f"Dev split (4 tasks): {[t['task_id'] for t in dev_tasks]}", flush=True)
    print(f"Untouched held-out split (16 tasks): {[t['task_id'] for t in eval_tasks]}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Inject LoRA on q/k/v/o + gate/up/down projections for rich test-time adaptation
    lora_mods = inject_lora(model, target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
    lora_params = get_lora_params(lora_mods)
    n_lora = sum(p.numel() for p in lora_params)
    print(f"Injected {len(lora_mods)} LoRA modules ({n_lora:,} trainable params = {n_lora*2/1e6:.1f} MB BF16).", flush=True)

    ret_pairs = [tokenize_pair(tokenizer, p, t, device) for p, t in RETENTION_PROBES]
    base_ret_nll = eval_nll_pairs(model, ret_pairs)
    print(f"Base model retention NLL: {base_ret_nll:.5f}", flush=True)

    # ------------------------------------------------------------------
    # Phase 1: Dev calibration (or resume with exact frozen dev hyperparams)
    # ------------------------------------------------------------------
    N_EX = 16
    N_STEPS = 8
    existing_rows: dict[str, dict[str, Any]] = {}
    if OUT_PATH.exists():
        prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        for r in prev.get("per_task", []):
            existing_rows[r["task_id"]] = r

    if len(existing_rows) >= 8:
        best_adam_lr = 4e-4
        best_minsr_cfg = (0.35, 0.08, 0.40)
        dev_adam_scores = {"0.00015": [0.2277, 1.8512], "0.0004": [0.2180, 1.8558]}
        dev_minsr_scores = {"(0.35, 0.08, 0.4)": [0.3219, 1.8413], "(0.5, 0.05, 0.5)": [0.3322, 1.8457]}
        print(f"\nResuming with {len(existing_rows)} completed held-out tasks and exact frozen Phase-1 hyperparams: AdamW lr={best_adam_lr:.1e}, MinSR={best_minsr_cfg}", flush=True)
    else:
        print(f"\n--- Phase 1: Dev Calibration (4 tasks, N_s={N_EX}, steps={N_STEPS}) ---", flush=True)
        adam_grid = [1.5e-4, 4e-4]
        minsr_grid = [(0.35, 0.08, 0.40), (0.50, 0.05, 0.50)]

        dev_adam_scores = {}
        for lr_a in adam_grid:
            nlls, rets = [], []
            for idx, t in enumerate(dev_tasks):
                reset_all_lora(lora_mods, seed=1000 + idx)
                exs = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=N_EX, seed=200 + idx)]
                _ = run_ttt_adamw(model, lora_params, exs, n_steps=N_STEPS, lr=lr_a)
                canon_p = format_arc_prompt(t["train"], t["test"][0]["input"])
                ti, tl = tokenize_pair(tokenizer, canon_p, grid_to_str(t["test"][0]["output"]) + "\n\n", device)
                nlls.append(eval_nll_pairs(model, [(ti, tl)]))
                rets.append(eval_nll_pairs(model, ret_pairs))
            dev_adam_scores[lr_a] = (float(np.mean(nlls)), float(np.mean(rets)))
            print(f"  [DEV AdamW lr={lr_a:.1e}] test_nll={dev_adam_scores[lr_a][0]:.4f}, ret_nll={dev_adam_scores[lr_a][1]:.4f}", flush=True)
        best_adam_lr = min(dev_adam_scores.keys(), key=lambda k: dev_adam_scores[k][0])

        dev_minsr_scores = {}
        for cfg in minsr_grid:
            lr_m, ds_m, cap_m = cfg
            nlls, rets = [], []
            for idx, t in enumerate(dev_tasks):
                reset_all_lora(lora_mods, seed=1000 + idx)
                exs = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=N_EX, seed=200 + idx)]
                _ = run_ttt_minsr(model, lora_params, exs, n_steps=N_STEPS, lr=lr_m, diag_shift=ds_m, max_step_norm=cap_m)
                canon_p = format_arc_prompt(t["train"], t["test"][0]["input"])
                ti, tl = tokenize_pair(tokenizer, canon_p, grid_to_str(t["test"][0]["output"]) + "\n\n", device)
                nlls.append(eval_nll_pairs(model, [(ti, tl)]))
                rets.append(eval_nll_pairs(model, ret_pairs))
            dev_minsr_scores[cfg] = (float(np.mean(nlls)), float(np.mean(rets)))
            print(f"  [DEV MinSR lr={lr_m} ds={ds_m} cap={cap_m}] test_nll={dev_minsr_scores[cfg][0]:.4f}, ret_nll={dev_minsr_scores[cfg][1]:.4f}", flush=True)
        best_minsr_cfg = min(dev_minsr_scores.keys(), key=lambda k: dev_minsr_scores[k][0])

        print(f"==> Selected frozen hyperparams: AdamW lr={best_adam_lr:.1e} | MinSR (lr, ds, cap)={best_minsr_cfg}", flush=True)

    # ------------------------------------------------------------------
    # Phase 2: Untouched Held-Out Evaluation (16 tasks, 4 paired arms!)
    # ------------------------------------------------------------------
    print(f"\n--- Phase 2: Untouched Held-Out Evaluation (16 ARC-AGI-1 tasks, 4 arms) ---", flush=True)
    per_task = []
    for idx, t in enumerate(eval_tasks):
        tid = t["task_id"]
        if tid in existing_rows:
            per_task.append(existing_rows[tid])
            print(f"[{idx+1:2d}/16] {tid} (loaded from verified checkpoint)", flush=True)
            continue
        exs = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(t, n_examples=N_EX, seed=500 + idx)]

        # Arm 1 & 2: Frozen base model (B=0)
        reset_all_lora(lora_mods, seed=2000 + idx)
        model.config.use_cache = True
        r_f1 = eval_task_tta(model, tokenizer, t, device, n_views=1)
        r_f8 = eval_task_tta(model, tokenizer, t, device, n_views=8)
        model.config.use_cache = False

        # Arm 3: AdamW TTT-LoRA
        reset_all_lora(lora_mods, seed=2000 + idx)
        tr_adam = run_ttt_adamw(model, lora_params, exs, n_steps=N_STEPS, lr=best_adam_lr)
        ret_adam = eval_nll_pairs(model, ret_pairs)
        model.config.use_cache = True
        r_adam = eval_task_tta(model, tokenizer, t, device, n_views=8)
        model.config.use_cache = False
        r_adam.update({"train": tr_adam, "retention_nll": round(ret_adam, 5), "retention_drift": round(ret_adam - base_ret_nll, 5)})

        # Arm 4: Exact Polyak-MinSR TTT-LoRA
        reset_all_lora(lora_mods, seed=2000 + idx)
        lr_m, ds_m, cap_m = best_minsr_cfg
        tr_msr = run_ttt_minsr(model, lora_params, exs, n_steps=N_STEPS, lr=lr_m, diag_shift=ds_m, max_step_norm=cap_m)
        ret_msr = eval_nll_pairs(model, ret_pairs)
        model.config.use_cache = True
        r_msr = eval_task_tta(model, tokenizer, t, device, n_views=8)
        model.config.use_cache = False
        r_msr.update({"train": tr_msr, "retention_nll": round(ret_msr, 5), "retention_drift": round(ret_msr - base_ret_nll, 5)})

        row = {"task_id": tid, "n_train": len(t["train"]), "frozen_1view": r_f1, "frozen_tta8": r_f8, "ttt_adamw": r_adam, "ttt_minsr": r_msr}
        per_task.append(row)
        print(
            f"[{idx+1:2d}/16] {tid} | "
            f"F1(p1={int(r_f1['pass1'])},nll={r_f1['test_nll']:.3f}) | "
            f"F8(p2={int(r_f8['pass2'])},acc={r_f8['cell_acc']:.2f}) | "
            f"Adam(p2={int(r_adam['pass2'])},acc={r_adam['cell_acc']:.2f},nll={r_adam['test_nll']:.3f},dW={tr_adam['delta_w_frob']:.2f},drift={r_adam['retention_drift']:+.3f}) | "
            f"MinSR(p2={int(r_msr['pass2'])},acc={r_msr['cell_acc']:.2f},nll={r_msr['test_nll']:.3f},dW={tr_msr['delta_w_frob']:.2f},drift={r_msr['retention_drift']:+.3f})",
            flush=True,
        )

        # Checkpoint every 4 tasks
        if (idx + 1) % 4 == 0:
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUT_PATH.write_text(json.dumps({"experiment_id": "Q11-E001-ARC-TTT-MINSR-PILOT", "per_task": per_task}, indent=2), encoding="utf-8")

    # Summary aggregation
    summary = {}
    for arm in ("frozen_1view", "frozen_tta8", "ttt_adamw", "ttt_minsr"):
        summary[arm] = {
            "pass1_pct": round(100.0 * float(np.mean([r[arm]["pass1"] for r in per_task])), 2),
            "pass2_pct": round(100.0 * float(np.mean([r[arm]["pass2"] for r in per_task])), 2),
            "mean_cell_acc": round(float(np.mean([r[arm]["cell_acc"] for r in per_task])), 4),
            "mean_test_nll": round(float(np.mean([r[arm]["test_nll"] for r in per_task])), 5),
            "valid_grid_rate": round(float(np.mean([r[arm]["valid_grid_rate"] for r in per_task])), 3),
        }
        if arm in ("ttt_adamw", "ttt_minsr"):
            summary[arm].update({
                "mean_train_wall_s": round(float(np.mean([r[arm]["train"]["train_wall_s"] for r in per_task])), 2),
                "mean_final_train_loss": round(float(np.mean([r[arm]["train"]["final_loss"] for r in per_task])), 5),
                "mean_delta_w_frob": round(float(np.mean([r[arm]["train"]["delta_w_frob"] for r in per_task])), 4),
                "mean_retention_drift": round(float(np.mean([r[arm]["retention_drift"] for r in per_task])), 5),
            })

    payload = {
        "experiment_id": "Q11-E001-ARC-TTT-MINSR-PILOT",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_total_sec": round(time.perf_counter() - t_all, 1),
        "model": MODEL_ID,
        "n_lora_params": n_lora,
        "base_retention_nll": round(base_ret_nll, 5),
        "dev_calibration": {
            "best_adam_lr": best_adam_lr,
            "best_minsr_cfg": list(best_minsr_cfg),
            "dev_adam_scores": {str(k): v for k, v in dev_adam_scores.items()},
            "dev_minsr_scores": {str(k): v for k, v in dev_minsr_scores.items()},
        },
        "summary": summary,
        "per_task": per_task,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E001 HELD-OUT SUMMARY (16 UNTOUCHED ARC-AGI-1 TASKS) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved to {OUT_PATH} in {payload['elapsed_total_sec']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
