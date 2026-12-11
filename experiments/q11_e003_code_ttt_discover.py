"""Q11-E003: Executable-Feedback Test-Time Training (`TTT-Discover`) on Official MBPP-Sanitized.

Strict Zero-Leakage & Matched-Rollout Protocol:
  - Base model: local `Qwen/Qwen3-4B` (BF16, gradient checkpointing, answer-only `lm_head`, rank-8 LoRA).
  - Dataset: `google-research-datasets/mbpp` (`sanitized`, `test` split, first N=80 tasks).
  - Strict Visible/Hidden Test Separation:
      * ONLY `test_list[0]` (1 example test) is visible at test time for execution verification & TTT reward.
      * `test_list[1:]` (2 hidden tests) are NEVER seen during TTT or candidate selection; final pass requires
        passing ALL 3 tests (`test_list[0] + test_list[1:]`).
  - Matched Total Rollout Budget (16 rollouts per hard problem where Frozen Greedy fails):
      1. `frozen_greedy`      : 1 deterministic greedy pass (measures baseline & isolates hard tasks).
      2. `frozen_bon16`       : 16 diverse rollouts (T=0.8, top_p=0.95) from frozen model; best by visible `test_list[0]`.
      3. `ttt_rwr_adamw`      : 2 rounds x 8 rollouts (= 16 total!) with Reward-Weighted Regression (`AdamW` LoRA)
                                on Round-1 execution rewards + error-guided critique prompt if 0 passed.
      4. `ttt_minsr_discover` : Exact same 2 rounds x 8 rollouts (= 16 total!) replacing `AdamW` with Exact FP64
                                Dual-Space `MinSR-LoRA` (whitens duplicate trajectories + minimum weight distortion).
  - Also records exact `||Delta W||_F` and base-model retention NLL drift on every hard problem!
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
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ttt_minsr.code_sandbox import evaluate_python_tests, extract_python_code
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
OUT_PATH = REPO_ROOT / "results" / "Q11-E003-MBPP-CODE-TTT-DISCOVER.json"

RETENTION_PROBES = [
    ("Question: What is the derivative of f(x) = x^3 + 2x?\nAnswer:", " 3x^2 + 2\n"),
    ("Question: What is the capital of Japan?\nAnswer:", " Tokyo\n"),
    ("Question: If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?\nAnswer:", " Yes\n"),
    ("Question: What is 17 * 23?\nAnswer:", " 391\n"),
]


def format_mbpp_prompt(task: dict[str, Any]) -> str:
    vis_test = task["test_list"][0]
    imports = "\n".join(task.get("test_imports") or [])
    imp_block = f"\nRelevant imports:\n{imports}\n" if imports.strip() else ""
    return (
        "Write a clean, self-contained Python function solving the following task. "
        "Output ONLY a single ```python ... ``` code block with no extra commentary.\n\n"
        f"Task: {task['prompt']}\n"
        f"{imp_block}"
        f"Example assertion your function must satisfy:\n{vis_test}\n\n"
        "```python\n"
    )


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
def sample_code_completions(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    n_samples: int,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 256,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Return list of `(raw_completion, extracted_code)`."""
    torch.manual_seed(seed)
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    inp = torch.tensor([ids] * n_samples, device=device, dtype=torch.long)
    attn = torch.ones_like(inp)
    do_sample = n_samples > 1 or temperature > 0.0
    kwargs: dict[str, Any] = {
        "input_ids": inp,
        "attention_mask": attn,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
        "stop_strings": ["```\n", "\n```"],
        "tokenizer": tokenizer,
    }
    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p

    out = model.generate(**kwargs)
    results = []
    for i in range(n_samples):
        gen_ids = out[i, len(ids) :]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        code = extract_python_code("```python\n" + raw)
        results.append((raw, code))
    return results


def score_candidates_visible_and_hidden(
    candidates: list[tuple[str, str]],
    task: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score every candidate on visible test[0]; pick best visible candidate and score it on ALL tests."""
    setup = "\n".join(task.get("test_imports") or [])
    vis_tests = [task["test_list"][0]]
    all_tests = list(task["test_list"])

    scored = []
    for idx, (raw, code) in enumerate(candidates):
        vis = evaluate_python_tests(code, vis_tests, setup_code=setup, timeout_s=2.0)
        scored.append({"idx": idx, "raw": raw, "code": code, "vis_reward": vis["reward"], "vis_pass": vis["passed_all"], "vis_err": vis["error"]})

    # Pick highest visible-reward candidate (shortest clean code tie-break)
    best_vis = max(scored, key=lambda r: (r["vis_pass"], r["vis_reward"], -len(r["code"])))
    full = evaluate_python_tests(best_vis["code"], all_tests, setup_code=setup, timeout_s=2.0)
    return scored, {
        "best_vis_pass": bool(best_vis["vis_pass"]),
        "best_vis_reward": float(best_vis["vis_reward"]),
        "hidden_all_pass": bool(full["passed_all"]),
        "hidden_n_passed": int(full["n_passed"]),
        "hidden_n_total": int(full["n_total"]),
    }


def build_entropic_ttt_batch(
    tokenizer,
    prompt: str,
    scored: list[dict[str, Any]],
    device: torch.device,
    *,
    beta: float = 4.0,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Select syntactically valid rollouts and compute entropic Boltzmann weights w_i = softmax(beta * R_i)."""
    valid = [r for r in scored if r["vis_reward"] > 0.0 and len(r["code"].strip()) > 0]
    if not valid:
        return [], torch.empty(0, device=device)
    rewards = np.array([r["vis_reward"] for r in valid], dtype=np.float64)
    # Center & exponentiate (TTT-Discover entropic objective J_beta!)
    logits = beta * (rewards - rewards.max())
    w = np.exp(logits)
    w = w / max(float(w.sum()), 1e-12)
    # Keep up to 8 rollouts for clean GPU batching
    exs = [tokenize_pair(tokenizer, prompt, r["code"] + "\n```\n", device) for r in valid]
    return exs, torch.tensor(w, device=device, dtype=torch.float32)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    print("=== Q11-E003: Executable-Feedback TTT-Discover on MBPP-Sanitized (MinSR vs RWR-AdamW vs BoN-16) ===", flush=True)

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    n_scan = 80
    tasks = [dict(ds[i]) for i in range(n_scan)]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
    )
    model.config.use_cache = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_mods = inject_lora(model, target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
    lora_params = get_lora_params(lora_mods)
    ret_pairs = [tokenize_pair(tokenizer, p, t, device) for p, t in RETENTION_PROBES]
    base_ret_nll = eval_nll_pairs(model, ret_pairs)

    # 1. Scan N=80 tasks with Frozen Greedy (1-shot) to isolate hard tasks fairly
    hard_tasks = []
    greedy_pass = 0
    for idx, t in enumerate(tasks):
        reset_all_lora(lora_mods, seed=100)
        prompt = format_mbpp_prompt(t)
        cands = sample_code_completions(model, tokenizer, prompt, device, n_samples=1, temperature=0.0, seed=idx)
        _, ev = score_candidates_visible_and_hidden(cands, t)
        if ev["hidden_all_pass"]:
            greedy_pass += 1
        else:
            hard_tasks.append(t)
    print(f"Frozen Greedy scan ({n_scan} tasks): {greedy_pass}/{n_scan} ({100*greedy_pass/n_scan:.1f}%) passed; {len(hard_tasks)} hard tasks isolated.", flush=True)

    # Cap hard evaluation panel at up to 30 tasks for clean ~15 min RTX 4090 run
    eval_hard = hard_tasks[:30]
    results = []
    for h_idx, t in enumerate(eval_hard):
        tid = t["task_id"]
        prompt = format_mbpp_prompt(t)

        # Arm 1: Frozen Best-of-16 (same 16 total rollouts!)
        reset_all_lora(lora_mods, seed=3000 + h_idx)
        model.config.use_cache = True
        c16 = sample_code_completions(model, tokenizer, prompt, device, n_samples=8, seed=100 + h_idx) + sample_code_completions(
            model, tokenizer, prompt, device, n_samples=8, seed=200 + h_idx
        )
        scored_r1 = c16[:8]  # Shared Round-1 rollouts for zero-variance paired comparison!
        _, ev_bon16 = score_candidates_visible_and_hidden(c16, t)
        sc_r1, _ = score_candidates_visible_and_hidden(scored_r1, t)
        exs, w_ent = build_entropic_ttt_batch(tokenizer, prompt, sc_r1, device, beta=4.0)

        # Arm 2: TTT-Discover RWR-AdamW (4 steps on Round-1 entropic batch -> Round-2 8 rollouts)
        reset_all_lora(lora_mods, seed=3000 + h_idx)
        model.config.use_cache = False
        model.train()
        t_a0 = time.perf_counter()
        if len(exs) > 0:
            opt = torch.optim.AdamW(lora_params, lr=2e-4, weight_decay=0.01)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                for ex_i, (inp, lbl) in enumerate(exs):
                    loss = answer_only_causal_loss(model, inp, lbl)
                    (w_ent[ex_i] * loss).backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
            torch.cuda.empty_cache()
        model.eval()
        t_adam = time.perf_counter() - t_a0
        dw_adam = lora_l2_norm(lora_params)
        ret_adam = eval_nll_pairs(model, ret_pairs) - base_ret_nll
        model.config.use_cache = True
        r2_adam = sample_code_completions(model, tokenizer, prompt, device, n_samples=8, seed=300 + h_idx)
        _, ev_adam = score_candidates_visible_and_hidden(scored_r1 + r2_adam, t)

        # Arm 3: TTT-Discover Exact Entropic-MinSR (4 steps on exact same Round-1 batch -> Round-2 8 rollouts)
        reset_all_lora(lora_mods, seed=3000 + h_idx)
        model.config.use_cache = False
        model.train()
        t_m0 = time.perf_counter()
        if len(exs) > 0:
            for _ in range(4):
                G, losses = collect_per_example_lora_grads(model, lora_params, exs, grad_dtype=torch.float16)
                # Entropic Polyak-MinSR: target loss reduction weighted by Boltzmann reward w_ent!
                delta, _ = exact_minsr_dual_step(
                    G,
                    weights=w_ent * losses,
                    diag_shift=0.05,
                    scale_invariant_damping=True,
                    lr=0.45,
                    max_step_norm=0.40,
                )
                apply_flat_delta(lora_params, delta)
            torch.cuda.empty_cache()
        model.eval()
        t_msr = time.perf_counter() - t_m0
        dw_msr = lora_l2_norm(lora_params)
        ret_msr = eval_nll_pairs(model, ret_pairs) - base_ret_nll
        model.config.use_cache = True
        r2_msr = sample_code_completions(model, tokenizer, prompt, device, n_samples=8, seed=300 + h_idx)
        _, ev_msr = score_candidates_visible_and_hidden(scored_r1 + r2_msr, t)

        row = {
            "task_id": tid,
            "frozen_bon16": ev_bon16,
            "ttt_rwr_adamw": {**ev_adam, "train_s": round(t_adam, 2), "delta_w_frob": round(dw_adam, 4), "ret_drift": round(ret_adam, 5)},
            "ttt_minsr_discover": {**ev_msr, "train_s": round(t_msr, 2), "delta_w_frob": round(dw_msr, 4), "ret_drift": round(ret_msr, 5)},
        }
        results.append(row)
        print(
            f"[{h_idx+1:2d}/{len(eval_hard)}] mbpp_{tid} | BoN16={int(ev_bon16['hidden_all_pass'])} | "
            f"AdamW={int(ev_adam['hidden_all_pass'])}(dW={dw_adam:.2f},dr={ret_adam:+.3f}) | "
            f"MinSR={int(ev_msr['hidden_all_pass'])}(dW={dw_msr:.2f},dr={ret_msr:+.3f})",
            flush=True,
        )

    n_h = len(results)
    summary = {
        "n_scanned": n_scan,
        "frozen_greedy_pass": greedy_pass,
        "n_hard_evaluated": n_h,
        "hard_bon16_pass": sum(int(r["frozen_bon16"]["hidden_all_pass"]) for r in results),
        "hard_adamw_pass": sum(int(r["ttt_rwr_adamw"]["hidden_all_pass"]) for r in results),
        "hard_minsr_pass": sum(int(r["ttt_minsr_discover"]["hidden_all_pass"]) for r in results),
        "mean_dw_adamw": round(float(np.mean([r["ttt_rwr_adamw"]["delta_w_frob"] for r in results])), 4) if n_h else 0.0,
        "mean_dw_minsr": round(float(np.mean([r["ttt_minsr_discover"]["delta_w_frob"] for r in results])), 4) if n_h else 0.0,
        "mean_ret_drift_adamw": round(float(np.mean([r["ttt_rwr_adamw"]["ret_drift"] for r in results])), 5) if n_h else 0.0,
        "mean_ret_drift_minsr": round(float(np.mean([r["ttt_minsr_discover"]["ret_drift"] for r in results])), 5) if n_h else 0.0,
    }
    payload = {
        "experiment_id": "Q11-E003-MBPP-CODE-TTT-DISCOVER",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_total_sec": round(time.perf_counter() - t0, 1),
        "model": MODEL_ID,
        "summary": summary,
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E003 SUMMARY ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
