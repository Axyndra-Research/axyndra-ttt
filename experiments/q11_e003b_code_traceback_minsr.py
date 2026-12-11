"""Q11-E003b: Execution-Traceback Self-Repair + Normalized Signed-Advantage MinSR on Official MBPP-Sanitized.

Fixes the two exact bottlenecks diagnosed in Q11-E003:
  1. Weight normalization (`mean(|w|) = 1.0` instead of `sum(w) = 1.0`) so MinSR takes full-scale
     natural-gradient steps rather than 1/N_s under-scaled steps.
  2. Execution-Traceback Critique + Signed-Advantage Contrastive TTT:
       - Round 1: sample 8 rollouts from base model; execute each against ONLY visible `test_list[0]`.
       - If any rollout passes `test_list[0]`: positive examples (+advantage) vs failed rollouts (-0.3*advantage)
         guide MinSR/AdamW to reinforce passing logic while pushing away from specific failing bugs!
       - If 0/8 pass `test_list[0]`: construct a Traceback Self-Repair prompt showing the shortest failed attempt
         and its exact Python exception/AssertionError, AND test both `frozen_repair8` (strong prompt-only control)
         and negative-gradient unlearning (`MinSR` / `AdamW` pushing away from the broken trajectory with tight
         trust-region cap) before sampling Round-2 repair rollouts!
  - Strictly hidden evaluation on ALL tests (`test_list[0] + test_list[1:]`) across the same 30 hard MBPP tasks!
"""

from __future__ import annotations

import json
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
OUT_PATH = REPO_ROOT / "results" / "Q11-E003B-MBPP-TRACEBACK-SIGNED-MINSR.json"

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


def format_repair_prompt(task: dict[str, Any], failed_code: str, error_msg: str) -> str:
    vis_test = task["test_list"][0]
    imports = "\n".join(task.get("test_imports") or [])
    imp_block = f"\nRelevant imports:\n{imports}\n" if imports.strip() else ""
    return (
        "Fix the buggy Python function below so it passes the task and example assertion. "
        "Output ONLY the corrected ```python ... ``` code block with no extra commentary.\n\n"
        f"Task: {task['prompt']}\n"
        f"{imp_block}"
        f"Example assertion:\n{vis_test}\n\n"
        f"Previous buggy attempt:\n```python\n{failed_code}\n```\n"
        f"Execution failure on the example assertion: {error_msg or 'AssertionError'}\n\n"
        "Corrected code:\n```python\n"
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
def sample_code(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    n_samples: int,
    temperature: float = 0.8,
    max_new_tokens: int = 256,
    seed: int = 42,
) -> list[tuple[str, str]]:
    torch.manual_seed(seed)
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    inp = torch.tensor([ids] * n_samples, device=device, dtype=torch.long)
    attn = torch.ones_like(inp)
    do_sample = n_samples > 1 or temperature > 0.0
    kw: dict[str, Any] = {
        "input_ids": inp,
        "attention_mask": attn,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
        "stop_strings": ["```\n", "\n```"],
        "tokenizer": tokenizer,
    }
    if do_sample:
        kw["temperature"] = temperature
        kw["top_p"] = 0.95
    out = model.generate(**kw)
    res = []
    for i in range(n_samples):
        raw = tokenizer.decode(out[i, len(ids) :], skip_special_tokens=True)
        res.append((raw, extract_python_code("```python\n" + raw)))
    return res


def score_pool(candidates: list[tuple[str, str]], task: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    setup = "\n".join(task.get("test_imports") or [])
    vis_t = [task["test_list"][0]]
    all_t = list(task["test_list"])
    scored = []
    for idx, (raw, code) in enumerate(candidates):
        v = evaluate_python_tests(code, vis_t, setup_code=setup, timeout_s=2.0)
        scored.append({"idx": idx, "code": code, "vis_pass": v["passed_all"], "vis_reward": v["reward"], "vis_err": v["error"]})
    best_v = max(scored, key=lambda r: (r["vis_pass"], r["vis_reward"], -len(r["code"])))
    full = evaluate_python_tests(best_v["code"], all_t, setup_code=setup, timeout_s=2.0)
    return scored, {
        "best_vis_pass": bool(best_v["vis_pass"]),
        "hidden_all_pass": bool(full["passed_all"]),
        "hidden_n_passed": int(full["n_passed"]),
    }


def build_signed_advantage_batch(
    tokenizer,
    prompt: str,
    scored: list[dict[str, Any]],
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, str]:
    """Build normalized signed-advantage weights (mean(|w|) = 1.0):
      - Mixed pass/fail: passing rollouts get +1.0, failing rollouts get -0.25 (gentle contrastive unlearning).
      - All fail: gentle negative push (-0.30) away from the broken Round-1 failure mode (bounded by trust region!).
      - All pass: positive reinforcement (+1.0) on shortest clean solutions.
    """
    valid = [r for r in scored if len(r["code"].strip()) > 0]
    if not valid:
        return [], torch.empty(0, device=device), "empty"
    n_pass = sum(int(r["vis_pass"]) for r in valid)
    if 0 < n_pass < len(valid):
        raw_w = [1.0 if r["vis_pass"] else -0.25 for r in valid]
        regime = "mixed_contrastive"
    elif n_pass == 0:
        raw_w = [-0.30 for _ in valid]
        regime = "all_fail_repel"
    else:
        raw_w = [1.0 for _ in valid]
        regime = "all_pass"
    arr = np.array(raw_w, dtype=np.float64)
    # Normalize mean(|w|) = 1.0 (fixes the 1/N_s under-scaling bug from Q11-E003!)
    arr = arr / max(float(np.mean(np.abs(arr))), 1e-8)
    exs = [tokenize_pair(tokenizer, prompt, r["code"] + "\n```\n", device) for r in valid]
    return exs, torch.tensor(arr, device=device, dtype=torch.float32), regime


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    print("=== Q11-E003b: Traceback Self-Repair + Normalized Signed-Advantage MinSR (MBPP-Sanitized) ===", flush=True)

    # Reuse the exact 30 hard task IDs from Q11-E003 for zero-confound apples-to-apples comparison
    prev = json.loads((REPO_ROOT / "results" / "Q11-E003-MBPP-CODE-TTT-DISCOVER.json").read_text(encoding="utf-8"))
    hard_ids = [r["task_id"] for r in prev["results"]]
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    by_id = {int(ds[i]["task_id"]): dict(ds[i]) for i in range(len(ds))}
    eval_hard = [by_id[int(tid)] for tid in hard_ids]
    print(f"Loaded exact {len(eval_hard)} hard MBPP tasks from Q11-E003.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
    )
    model.config.use_cache = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_mods = inject_lora(model, target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
    lora_params = get_lora_params(lora_mods)
    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    rows = []
    for h_idx, t in enumerate(eval_hard):
        tid = t["task_id"]
        prompt = format_mbpp_prompt(t)

        # Shared Round-1: 8 rollouts from frozen base model
        reset_all_lora(lora_mods, seed=5000 + h_idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=100 + h_idx)
        sc_r1, _ = score_pool(r1, t)
        has_pass = any(r["vis_pass"] for r in sc_r1)

        # If 0/8 passed visible test, build exact Python traceback self-repair prompt for Round 2!
        if not has_pass:
            best_fail = max(sc_r1, key=lambda r: (r["vis_reward"], -len(r["code"])))
            r2_prompt = format_repair_prompt(t, best_fail["code"], best_fail["vis_err"])
        else:
            r2_prompt = prompt

        # Arm 1: Frozen Traceback Self-Repair (8 R1 + 8 R2 repair rollouts = 16 total, NO weight update)
        r2_frep = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_frep = score_pool(r1 + r2_frep, t)

        exs, w_signed, regime = build_signed_advantage_batch(tokenizer, prompt, sc_r1, device)

        # Arm 2: Signed-Advantage AdamW + Traceback Self-Repair
        reset_all_lora(lora_mods, seed=5000 + h_idx)
        model.config.use_cache = False
        model.train()
        if len(exs) > 0:
            opt = torch.optim.AdamW(lora_params, lr=1.5e-4, weight_decay=0.01)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                for ex_i, (inp, lbl) in enumerate(exs):
                    loss = answer_only_causal_loss(model, inp, lbl)
                    # Clamp negative-advantage loss so unlearning cannot explode to -inf
                    if float(w_signed[ex_i].item()) < 0.0 and float(loss.detach().item()) > 3.5:
                        continue
                    ((w_signed[ex_i] / float(len(exs))) * loss).backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
            torch.cuda.empty_cache()
        model.eval()
        dw_a = lora_l2_norm(lora_params)
        dr_a = eval_nll_pairs(model, ret_pairs) - base_ret
        model.config.use_cache = True
        r2_adam = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_adam = score_pool(r1 + r2_adam, t)

        # Arm 3: Normalized Signed-Advantage Exact FP64 MinSR + Traceback Self-Repair
        reset_all_lora(lora_mods, seed=5000 + h_idx)
        model.config.use_cache = False
        model.train()
        if len(exs) > 0:
            for _ in range(4):
                G, losses = collect_per_example_lora_grads(model, lora_params, exs)
                # Bounded target change: positive examples push toward 0; negative examples repel gently (+0.35 nats)
                target = torch.where(
                    w_signed >= 0.0,
                    w_signed * losses,
                    torch.where(losses < 3.5, w_signed * 0.35, torch.zeros_like(losses)),
                )
                delta, _ = exact_minsr_dual_step(
                    G,
                    weights=target,
                    diag_shift=0.08,
                    scale_invariant_damping=True,
                    lr=0.35,
                    max_step_norm=0.35,
                )
                apply_flat_delta(lora_params, delta)
            torch.cuda.empty_cache()
        model.eval()
        dw_m = lora_l2_norm(lora_params)
        dr_m = eval_nll_pairs(model, ret_pairs) - base_ret
        model.config.use_cache = True
        r2_msr = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_msr = score_pool(r1 + r2_msr, t)

        rows.append({
            "task_id": tid,
            "regime": regime,
            "frozen_bon16_prev": prev["results"][h_idx]["frozen_bon16"]["hidden_all_pass"],
            "frozen_repair8": ev_frep,
            "ttt_signed_adamw": {**ev_adam, "delta_w_frob": round(dw_a, 4), "ret_drift": round(dr_a, 5)},
            "ttt_signed_minsr": {**ev_msr, "delta_w_frob": round(dw_m, 4), "ret_drift": round(dr_m, 5)},
        })
        print(
            f"[{h_idx+1:2d}/30] mbpp_{tid} ({regime:17s}) | BoN16={int(rows[-1]['frozen_bon16_prev'])} | "
            f"FRep={int(ev_frep['hidden_all_pass'])} | "
            f"S-Adam={int(ev_adam['hidden_all_pass'])}(dW={dw_a:.2f},dr={dr_a:+.3f}) | "
            f"S-MinSR={int(ev_msr['hidden_all_pass'])}(dW={dw_m:.2f},dr={dr_m:+.3f})",
            flush=True,
        )

    summary = {
        "n_hard": len(rows),
        "frozen_bon16_prev_pass": sum(int(r["frozen_bon16_prev"]) for r in rows),
        "frozen_repair8_pass": sum(int(r["frozen_repair8"]["hidden_all_pass"]) for r in rows),
        "ttt_signed_adamw_pass": sum(int(r["ttt_signed_adamw"]["hidden_all_pass"]) for r in rows),
        "ttt_signed_minsr_pass": sum(int(r["ttt_signed_minsr"]["hidden_all_pass"]) for r in rows),
        "mean_dw_adamw": round(float(np.mean([r["ttt_signed_adamw"]["delta_w_frob"] for r in rows])), 4),
        "mean_dw_minsr": round(float(np.mean([r["ttt_signed_minsr"]["delta_w_frob"] for r in rows])), 4),
        "mean_abs_drift_adamw": round(float(np.mean([abs(r["ttt_signed_adamw"]["ret_drift"]) for r in rows])), 5),
        "mean_abs_drift_minsr": round(float(np.mean([abs(r["ttt_signed_minsr"]["ret_drift"]) for r in rows])), 5),
    }
    payload = {
        "experiment_id": "Q11-E003B-MBPP-TRACEBACK-SIGNED-MINSR",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_total_sec": round(time.perf_counter() - t0, 1),
        "model": MODEL_ID,
        "summary": summary,
        "results": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E003B SUMMARY ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
