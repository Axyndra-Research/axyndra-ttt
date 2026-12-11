"""Q11-E004: Cross-Benchmark Generalization of Execution-Traceback Self-Repair + Normalized
Signed-Advantage MinSR-TTT-LoRA on Official OpenAI HumanEval (`openai/openai_humaneval`).

Protocol (Zero-Leakage Public/Hidden Split):
  1. Scan all 164 official HumanEval tasks with Frozen Greedy (`temp=0`).
  2. Filter to the hard tasks where Frozen Greedy FAILS the official `check(entry_point)` suite.
  3. On each hard task (up to `--max-hard`, default 35), expose ONLY the first AST `assert`
     statement from `check(candidate)` as the public visible verification oracle during TTT
     discovery; evaluate final pass/fail strictly on the FULL official `check(entry_point)` suite!
  4. Compare 4 matched-compute arms (16 rollouts total per task):
       - Arm 1 (`frozen_bon16`): 16 base-model rollouts, pick best on visible check.
       - Arm 2 (`frozen_repair`): 8 Round-1 rollouts + 8 Round-2 Traceback Self-Repair rollouts (no weight update).
       - Arm 3 (`signed_adamw`): 8 Round-1 + 4 steps Signed-Advantage AdamW-TTT-LoRA + 8 Round-2.
       - Arm 4 (`signed_minsr`): 8 Round-1 + 4 steps Exact FP64 Dual-Space Signed-Advantage MinSR + 8 Round-2.

Portable across Windows RTX 4090 (`Qwen3-4B`), Spark RTX 3090, and Spark Blackwell GB10 (`Qwen3-30B-A3B`).
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import textwrap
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

from src.ttt_minsr.code_sandbox import extract_python_code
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

RETENTION_PROBES = [
    ("Question: What is the derivative of f(x) = x^3 + 2x?\nAnswer:", " 3x^2 + 2\n"),
    ("Question: What is the capital of Japan?\nAnswer:", " Tokyo\n"),
    ("Question: If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?\nAnswer:", " Yes\n"),
    ("Question: What is 17 * 23?\nAnswer:", " 391\n"),
]


def extract_visible_check_code(test_code: str, n_vis_asserts: int = 1) -> tuple[str, int]:
    """Extract a prefix of `def check(candidate):` containing only the first `n_vis_asserts`
    assertions (leaving the remaining assertions strictly hidden for final evaluation)."""
    try:
        tree = ast.parse(test_code)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "check":
                total_asserts = sum(1 for st in node.body if isinstance(st, ast.Assert))
                new_body = []
                seen = 0
                for st in node.body:
                    new_body.append(st)
                    if isinstance(st, ast.Assert):
                        seen += 1
                        if seen >= n_vis_asserts:
                            break
                if seen > 0:
                    fn_copy = ast.FunctionDef(
                        name="check",
                        args=node.args,
                        body=new_body,
                        decorator_list=[],
                        returns=None,
                    )
                    ast.fix_missing_locations(fn_copy)
                    return ast.unparse(fn_copy), max(1, total_asserts)
    except Exception:
        pass
    # Fallback: first assert line inside check()
    lines = test_code.splitlines()
    out = []
    in_check = False
    for ln in lines:
        if ln.strip().startswith("def check("):
            in_check = True
            out.append(ln)
        elif in_check:
            out.append(ln)
            if "assert " in ln:
                break
    return ("\n".join(out) if len(out) >= 2 else test_code), 1


def run_humaneval_check(
    code: str,
    prompt: str,
    entry_point: str,
    check_code: str,
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Execute candidate Python code against a HumanEval `check(candidate)` block in an isolated subprocess."""
    # If the model output only the function body or skipped imports from prompt, prepend prompt safely if def missing
    full_code = code
    if f"def {entry_point}" not in full_code:
        # Try concatenating prompt + body
        full_code = prompt + "\n" + textwrap.indent(code, "    ") if not code.startswith((" ", "\t")) else prompt + "\n" + code
    else:
        # Prepend import lines from prompt in case model omitted `from typing import List` etc.
        imp_lines = [ln for ln in prompt.splitlines() if ln.strip().startswith(("import ", "from "))]
        if imp_lines:
            full_code = "\n".join(imp_lines) + "\n\n" + full_code

    script = (
        f"{full_code}\n\n"
        f"{check_code}\n\n"
        f"check({entry_point})\n"
        "print('__HE_PASS__')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tf_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        passed = (proc.returncode == 0) and ("__HE_PASS__" in proc.stdout)
        err = ""
        if not passed:
            lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
            err = " | ".join(lines[-2:])[:240] if lines else f"ExitCode={proc.returncode}"
        return {"passed": passed, "error": err}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "TimeoutError: execution exceeded timeout"}
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"[:240]}
    finally:
        try:
            tf_path.unlink(missing_ok=True)
        except Exception:
            pass


def format_he_prompt(task: dict[str, Any]) -> str:
    return (
        "Complete the following Python function cleanly and accurately. "
        "Output ONLY a single ```python ... ``` code block containing the complete function definition "
        "(including any needed imports) with no extra commentary.\n\n"
        f"```python\n{task['prompt'].rstrip()}\n```\n\n"
        "Complete implementation:\n```python\n"
    )


def format_he_repair_prompt(task: dict[str, Any], failed_code: str, error_msg: str) -> str:
    return (
        "Fix the buggy Python function below so it satisfies the specification and passes all edge cases. "
        "Output ONLY the corrected complete ```python ... ``` code block with no extra commentary.\n\n"
        f"Specification:\n```python\n{task['prompt'].rstrip()}\n```\n\n"
        f"Previous buggy attempt:\n```python\n{failed_code}\n```\n"
        f"Execution failure on unit test: {error_msg or 'AssertionError'}\n\n"
        "Corrected implementation:\n```python\n"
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
    max_new_tokens: int = 320,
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


def score_pool(
    candidates: list[tuple[str, str]],
    task: dict[str, Any],
    vis_check: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scored = []
    for idx, (_raw, code) in enumerate(candidates):
        v = run_humaneval_check(code, task["prompt"], task["entry_point"], vis_check, timeout_s=2.5)
        scored.append({"idx": idx, "code": code, "vis_pass": v["passed"], "vis_err": v["error"]})
    # Pick candidate passing visible check (shortest clean code tie-breaker)
    best_v = max(scored, key=lambda r: (r["vis_pass"], -len(r["code"])))
    full = run_humaneval_check(best_v["code"], task["prompt"], task["entry_point"], task["test"], timeout_s=3.0)
    return scored, {
        "best_vis_pass": bool(best_v["vis_pass"]),
        "hidden_all_pass": bool(full["passed"]),
        "hidden_err": full["error"],
    }


def build_signed_advantage_batch(
    tokenizer,
    prompt: str,
    scored: list[dict[str, Any]],
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, str]:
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
    arr = arr / max(float(np.mean(np.abs(arr))), 1e-8)
    exs = [tokenize_pair(tokenizer, prompt, r["code"] + "\n```\n", device) for r in valid]
    return exs, torch.tensor(arr, device=device, dtype=torch.float32), regime


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--max-hard", type=int, default=35)
    ap.add_argument("--max-wall-s", type=float, default=7200.0)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E004-HUMANEVAL-SIGNED-MINSR.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E004: Official HumanEval Traceback + Signed-Advantage MinSR ({args.model}) ===", flush=True)
    print(f"GPU: {gpu_name} | max_hard={args.max_hard} | cap={args.max_wall_s:.0f}s", flush=True)

    ds = load_dataset("openai/openai_humaneval", split="test")
    all_tasks = [dict(ds[i]) for i in range(len(ds))]
    print(f"Loaded {len(all_tasks)} official HumanEval tasks.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map={"": device}
        )
    model.config.use_cache = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_mods = inject_lora(model, target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
    lora_params = get_lora_params(lora_mods)
    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    # Stage 1: Scan all 164 tasks with Frozen Greedy to find hard tasks
    print("Stage 1: Scanning HumanEval with Frozen Greedy (temp=0) to isolate hard failures...", flush=True)
    reset_all_lora(lora_mods, seed=777)
    model.eval()
    model.config.use_cache = True
    greedy_pass = 0
    hard_tasks: list[dict[str, Any]] = []
    for idx, t in enumerate(all_tasks):
        prompt = format_he_prompt(t)
        cand = sample_code(model, tokenizer, prompt, device, n_samples=1, temperature=0.0, seed=1000 + idx)
        ev = run_humaneval_check(cand[0][1], t["prompt"], t["entry_point"], t["test"], timeout_s=3.0)
        if ev["passed"]:
            greedy_pass += 1
        else:
            vis_check, n_asserts = extract_visible_check_code(t["test"], n_vis_asserts=1)
            hard_tasks.append({**t, "_vis_check": vis_check, "_n_total_asserts": n_asserts})
        if (idx + 1) % 25 == 0 or idx + 1 == len(all_tasks):
            print(f"  Scanned {idx+1:3d}/{len(all_tasks)} | greedy_pass={greedy_pass} | hard_found={len(hard_tasks)}", flush=True)

    eval_hard = hard_tasks[: args.max_hard]
    print(
        f"Stage 2: Evaluating {len(eval_hard)}/{len(hard_tasks)} hard HumanEval tasks across 4 matched 16-rollout arms...",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for h_idx, t in enumerate(eval_hard):
        if time.perf_counter() - t0 > args.max_wall_s:
            print(f"Hit wall-clock cap after {h_idx} hard tasks.", flush=True)
            break
        tid = t["task_id"]
        vis_check = t["_vis_check"]
        prompt = format_he_prompt(t)

        # Shared Round-1: 8 rollouts from frozen base model
        reset_all_lora(lora_mods, seed=6000 + h_idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=200 + h_idx)
        sc_r1, _ = score_pool(r1, t, vis_check)
        has_pass = any(r["vis_pass"] for r in sc_r1)

        # Arm 1: Frozen BoN-16 (8 R1 + 8 R2 base prompt)
        r2_bon = sample_code(model, tokenizer, prompt, device, n_samples=8, seed=300 + h_idx)
        _, ev_bon16 = score_pool(r1 + r2_bon, t, vis_check)

        # Build Traceback Self-Repair prompt when 0/8 passed visible check
        if not has_pass:
            best_fail = min(sc_r1, key=lambda r: (len(r["code"]) == 0, len(r["code"])))
            r2_prompt = format_he_repair_prompt(t, best_fail["code"], best_fail["vis_err"])
        else:
            r2_prompt = prompt

        # Arm 2: Frozen Traceback Self-Repair (8 R1 + 8 R2 repair, frozen weights)
        r2_frep = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_frep = score_pool(r1 + r2_frep, t, vis_check)

        exs, w_signed, regime = build_signed_advantage_batch(tokenizer, prompt, sc_r1, device)

        # Arm 3: Signed-Advantage AdamW + Traceback Self-Repair
        reset_all_lora(lora_mods, seed=6000 + h_idx)
        model.config.use_cache = False
        model.train()
        if len(exs) > 0:
            opt = torch.optim.AdamW(lora_params, lr=1.5e-4, weight_decay=0.01)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                for ex_i, (inp, lbl) in enumerate(exs):
                    loss = answer_only_causal_loss(model, inp, lbl)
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
        _, ev_adam = score_pool(r1 + r2_adam, t, vis_check)

        # Arm 4: Normalized Signed-Advantage Exact FP64 Dual-Space MinSR + Traceback Self-Repair
        reset_all_lora(lora_mods, seed=6000 + h_idx)
        model.config.use_cache = False
        model.train()
        if len(exs) > 0:
            for _ in range(4):
                G, losses = collect_per_example_lora_grads(model, lora_params, exs)
                w_step = w_signed.clone()
                for ex_i in range(len(exs)):
                    if float(w_step[ex_i].item()) < 0.0 and float(losses[ex_i].item()) > 3.5:
                        w_step[ex_i] = 0.0
                if float(w_step.abs().sum().item()) < 1e-8:
                    break
                delta, _ = exact_minsr_dual_step(
                    G, w_step, diag_shift=0.10, lr=0.22, max_step_norm=0.20
                )
                apply_flat_delta(lora_params, delta)
            torch.cuda.empty_cache()
        model.eval()
        dw_m = lora_l2_norm(lora_params)
        dr_m = eval_nll_pairs(model, ret_pairs) - base_ret
        model.config.use_cache = True
        r2_msr = sample_code(model, tokenizer, r2_prompt, device, n_samples=8, seed=400 + h_idx)
        _, ev_msr = score_pool(r1 + r2_msr, t, vis_check)

        row = {
            "task_id": tid,
            "entry_point": t["entry_point"],
            "n_total_asserts": t["_n_total_asserts"],
            "regime": regime,
            "r1_vis_passes": sum(int(r["vis_pass"]) for r in sc_r1),
            "frozen_bon16_pass": bool(ev_bon16["hidden_all_pass"]),
            "frozen_repair_pass": bool(ev_frep["hidden_all_pass"]),
            "signed_adamw_pass": bool(ev_adam["hidden_all_pass"]),
            "signed_minsr_pass": bool(ev_msr["hidden_all_pass"]),
            "adamw_dw": round(dw_a, 4),
            "minsr_dw": round(dw_m, 4),
            "adamw_ret_drift": round(dr_a, 5),
            "minsr_ret_drift": round(dr_m, 5),
        }
        rows.append(row)
        print(
            f"[{h_idx+1:2d}/{len(eval_hard)}] {tid:14s} ({regime:17s}) | "
            f"BoN16={int(row['frozen_bon16_pass'])} | FRep={int(row['frozen_repair_pass'])} | "
            f"S-Adam={int(row['signed_adamw_pass'])}(dW={dw_a:.2f},dr={dr_a:+.3f}) | "
            f"S-MinSR={int(row['signed_minsr_pass'])}(dW={dw_m:.2f},dr={dr_m:+.3f})",
            flush=True,
        )

        # Incremental save after every task
        out_path.write_text(
            json.dumps(
                {
                    "experiment_id": "Q11-E004-HUMANEVAL-SIGNED-MINSR",
                    "model": args.model,
                    "gpu_name": gpu_name,
                    "n_scanned": len(all_tasks),
                    "greedy_pass_count": greedy_pass,
                    "n_hard_total": len(hard_tasks),
                    "n_hard_evaluated": len(rows),
                    "results": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    n = max(len(rows), 1)
    summary = {
        "n_scanned": len(all_tasks),
        "frozen_greedy_pass_pct": round(100.0 * greedy_pass / len(all_tasks), 2),
        "n_hard_total": len(hard_tasks),
        "n_hard_evaluated": len(rows),
        "frozen_bon16_hard_pass_pct": round(100.0 * sum(r["frozen_bon16_pass"] for r in rows) / n, 2),
        "frozen_repair_hard_pass_pct": round(100.0 * sum(r["frozen_repair_pass"] for r in rows) / n, 2),
        "signed_adamw_hard_pass_pct": round(100.0 * sum(r["signed_adamw_pass"] for r in rows) / n, 2),
        "signed_minsr_hard_pass_pct": round(100.0 * sum(r["signed_minsr_pass"] for r in rows) / n, 2),
        "frozen_bon16_n": sum(int(r["frozen_bon16_pass"]) for r in rows),
        "frozen_repair_n": sum(int(r["frozen_repair_pass"]) for r in rows),
        "signed_adamw_n": sum(int(r["signed_adamw_pass"]) for r in rows),
        "signed_minsr_n": sum(int(r["signed_minsr_pass"]) for r in rows),
        "adamw_mean_dw": round(float(np.mean([r["adamw_dw"] for r in rows])), 4) if rows else 0.0,
        "minsr_mean_dw": round(float(np.mean([r["minsr_dw"] for r in rows])), 4) if rows else 0.0,
        "adamw_mean_abs_drift": round(float(np.mean([abs(r["adamw_ret_drift"]) for r in rows])), 5) if rows else 0.0,
        "minsr_mean_abs_drift": round(float(np.mean([abs(r["minsr_ret_drift"]) for r in rows])), 5) if rows else 0.0,
    }
    payload = {
        "experiment_id": "Q11-E004-HUMANEVAL-SIGNED-MINSR",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "summary": summary,
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E004 HUMANEVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
