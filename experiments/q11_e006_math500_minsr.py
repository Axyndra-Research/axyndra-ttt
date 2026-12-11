"""Q11-E006: Unsupervised Test-Time Self-Consistency MinSR (`TTRL-MinSR`) on Official `HuggingFaceH4/MATH-500` (Levels 3-5).

Zero-leakage test-time adaptation protocol (NO ground-truth answers ever seen during TTT!):
  1. Select hard competition math problems from `HuggingFaceH4/MATH-500` (Levels 3-5) where Frozen Greedy FAILS.
  2. On each hard problem (matched 16-rollout budget):
       - Shared Round-1: sample 8 diverse CoT rollouts (`temp=0.75`), extract normalized `\\boxed{...}` answers.
       - Compute internal majority-vote cluster `a*` (purely unsupervised self-consistency!).
       - Arm 1 (`frozen_sc16`): 8 Round-1 + 8 Round-2 frozen rollouts -> Maj@16 (gold-standard test-time compute baseline).
       - Arm 2 (`ttrl_adamw`): 8 Round-1 + 4 steps Signed-Advantage AdamW-TTT-LoRA on internal consensus -> 8 Round-2 -> Maj@8_R2 & Maj@16.
       - Arm 3 (`ttrl_minsr`): 8 Round-1 + 4 steps Exact FP64 Dual-Space Signed-Advantage MinSR-TTT-LoRA -> 8 Round-2 -> Maj@8_R2 & Maj@16.
  3. Grade strictly against official `MATH-500` ground-truth `answer` (exact normalized symbolic/numeric equivalence).
"""

from __future__ import annotations

import argparse
import json
import re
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
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ttt_minsr.lora_v2 import (
    collect_per_example_module_grads,
    exact_structured_minsr_update,
    init_lora_xsvd,
    inject_lora_filtered,
)
from src.ttt_minsr.minsr_lora import (
    answer_only_causal_loss,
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


def extract_boxed(text: str) -> str | None:
    """Extract the last balanced `\\boxed{...}` expression from a math solution."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        # Fallback: look for "Final Answer:" or "answer is"
        m = re.findall(r"(?:final answer|answer is)\s*[:$]?\s*([^\n.,$]+)", text, flags=re.IGNORECASE)
        return m[-1].strip() if m else None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def normalize_math_answer(ans: str | None) -> str:
    if not ans:
        return ""
    s = ans.strip()
    s = s.replace("$", "").replace(",", "").replace("\\!", "").replace("\\ ", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.rstrip(".")
    # Canonicalize simple numeric floats/ints/fractions
    try:
        if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
            v = float(s)
            if abs(v - round(v)) < 1e-9:
                return str(int(round(v)))
            return f"{v:.6g}"
    except Exception:
        pass
    return s


def math_equiv(pred: str | None, gold: str) -> bool:
    np_ = normalize_math_answer(pred)
    ng_ = normalize_math_answer(gold)
    if not np_ or not ng_:
        return False
    if np_ == ng_:
        return True
    # Try simple fraction/float comparison
    def _to_float(x: str) -> float | None:
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", x)
        if m:
            sign = -1.0 if m.group(1) == "-" else 1.0
            den = float(m.group(3))
            return sign * float(m.group(2)) / den if abs(den) > 1e-12 else None
        m2 = re.fullmatch(r"(-?\d+)/(-?\d+)", x)
        if m2:
            den = float(m2.group(2))
            return float(m2.group(1)) / den if abs(den) > 1e-12 else None
        try:
            return float(x)
        except Exception:
            return None

    fp, fg = _to_float(np_), _to_float(ng_)
    if fp is not None and fg is not None:
        return abs(fp - fg) < 1e-5 * max(1.0, abs(fg))
    return False


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following mathematics competition problem step by step concisely. "
        "Put your final exact answer inside \\boxed{...}.\n\n"
        f"Problem:\n{problem.strip()}\n\n"
        "Solution:\n"
    )


def tokenize_pair(tokenizer, prompt: str, target: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    # Truncate very long CoT targets safely to <= 512 tokens for fast, bounded TTT memory
    if len(t_ids) > 512:
        t_ids = t_ids[:512]
    inp = torch.tensor([p_ids + t_ids], device=device, dtype=torch.long)
    lbl = torch.tensor([[-100] * len(p_ids) + t_ids], device=device, dtype=torch.long)
    return inp, lbl


@torch.no_grad()
def eval_nll_pairs(model, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    return float(np.mean([float(answer_only_causal_loss(model, inp, lbl).item()) for inp, lbl in pairs]))


@torch.no_grad()
def sample_math(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    n_samples: int,
    temperature: float = 0.75,
    max_new_tokens: int = 512,
    seed: int = 42,
) -> list[dict[str, Any]]:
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
    }
    if do_sample:
        kw["temperature"] = temperature
        kw["top_p"] = 0.95
    out = model.generate(**kw)
    res = []
    for i in range(n_samples):
        txt = tokenizer.decode(out[i, len(ids) :], skip_special_tokens=True)
        raw_ans = extract_boxed(txt)
        res.append({"text": txt, "raw_ans": raw_ans, "norm_ans": normalize_math_answer(raw_ans)})
    return res


def majority_vote(samples: list[dict[str, Any]]) -> tuple[str, int]:
    valid = [s["norm_ans"] for s in samples if s["norm_ans"]]
    if not valid:
        return "", 0
    top, cnt = Counter(valid).most_common(1)[0]
    return top, cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--max-hard", type=int, default=30)
    ap.add_argument("--min-level", type=int, default=3)
    ap.add_argument("--use-xsvd", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q11-E006-MATH500-TTRL-MINSR.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q11-E006: Unsupervised TTRL-MinSR on MATH-500 (Level>={args.min_level}, {args.model}) ===", flush=True)

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    candidates = [dict(ds[i]) for i in range(len(ds)) if int(ds[i].get("level", 1)) >= args.min_level]
    print(f"Filtered {len(candidates)} MATH-500 tasks with level >= {args.min_level}.", flush=True)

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

    lora_mods, _ = inject_lora_filtered(model, ("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16.0)
    lora_params = get_lora_params(lora_mods)
    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    model.eval()
    base_ret = eval_nll_pairs(model, ret_pairs)

    # Stage 1: Scan with Frozen Greedy until we collect `args.max_hard` hard failures
    reset_all_lora(lora_mods, seed=777)
    model.eval()
    model.config.use_cache = True
    hard_tasks = []
    scanned = 0
    greedy_pass = 0
    for idx, t in enumerate(candidates):
        if len(hard_tasks) >= args.max_hard:
            break
        scanned += 1
        pr = format_math_prompt(t["problem"])
        g = sample_math(model, tokenizer, pr, device, n_samples=1, temperature=0.0, seed=100 + idx)[0]
        if math_equiv(g["raw_ans"], t["answer"]):
            greedy_pass += 1
        else:
            hard_tasks.append(t)
        if scanned % 10 == 0 or len(hard_tasks) == args.max_hard:
            print(f"  Scanned {scanned:3d} | greedy_pass={greedy_pass} | hard_collected={len(hard_tasks)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for h_idx, t in enumerate(hard_tasks):
        pr = format_math_prompt(t["problem"])
        gold = t["answer"]

        # Shared Round-1: 8 rollouts
        reset_all_lora(lora_mods, seed=8000 + h_idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_math(model, tokenizer, pr, device, n_samples=8, temperature=0.75, seed=200 + h_idx)
        r1_maj, r1_cnt = majority_vote(r1)
        r1_acc_rate = float(np.mean([math_equiv(s["raw_ans"], gold) for s in r1]))

        # Arm 1: Frozen SC-16 (8 R1 + 8 R2)
        r2_f = sample_math(model, tokenizer, pr, device, n_samples=8, temperature=0.75, seed=300 + h_idx)
        sc16_ans, _ = majority_vote(r1 + r2_f)
        f_r2_ans, _ = majority_vote(r2_f)
        f_r2_rate = float(np.mean([math_equiv(s["raw_ans"], gold) for s in r2_f]))

        # Build UNSUPERVISED consensus signed-advantage batch (NO gold answer!)
        valid_r1 = [s for s in r1 if len(s["text"].strip()) > 20]
        if r1_cnt >= 2 and r1_maj:
            raw_w = [1.0 if s["norm_ans"] == r1_maj else -0.25 for s in valid_r1]
            regime = f"consensus_{r1_cnt}/8"
        else:
            # No consensus: reward clean formatted concise reasoning mildly, repel unboxed rambles
            raw_w = [0.5 if s["norm_ans"] else -0.3 for s in valid_r1]
            regime = "no_consensus"
        arr = np.array(raw_w, dtype=np.float64)
        arr = arr / max(float(np.mean(np.abs(arr))), 1e-8)
        exs = [tokenize_pair(tokenizer, pr, s["text"], device) for s in valid_r1]
        w_t = torch.tensor(arr, device=device, dtype=torch.float32)

        # Arm 2: TTRL Signed-AdamW
        reset_all_lora(lora_mods, seed=8000 + h_idx)
        model.config.use_cache = False
        model.train()
        if exs:
            opt = torch.optim.AdamW(lora_params, lr=1.0e-4, weight_decay=0.01)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                for ex_i, (inp, lbl) in enumerate(exs):
                    loss = answer_only_causal_loss(model, inp, lbl)
                    if float(w_t[ex_i].item()) < 0.0 and float(loss.detach().item()) > 3.5:
                        continue
                    ((w_t[ex_i] / float(len(exs))) * loss).backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
            torch.cuda.empty_cache()
        model.eval()
        dw_a = lora_l2_norm(lora_params)
        dr_a = eval_nll_pairs(model, ret_pairs) - base_ret
        model.config.use_cache = True
        r2_a = sample_math(model, tokenizer, pr, device, n_samples=8, temperature=0.75, seed=300 + h_idx)
        a_sc16, _ = majority_vote(r1 + r2_a)
        a_r2_ans, _ = majority_vote(r2_a)
        a_r2_rate = float(np.mean([math_equiv(s["raw_ans"], gold) for s in r2_a]))

        # Arm 3: TTRL Signed-MinSR
        if args.use_xsvd and exs:
            init_lora_xsvd(model, lora_mods, [exs[0][0]])
        else:
            reset_all_lora(lora_mods, seed=8000 + h_idx)
        model.config.use_cache = False
        model.train()
        if exs:
            for _ in range(4):
                mg, losses = collect_per_example_module_grads(model, lora_mods, exs)
                w_step = w_t.clone()
                for ex_i in range(len(exs)):
                    if float(w_step[ex_i].item()) < 0.0 and float(losses[ex_i].item()) > 3.5:
                        w_step[ex_i] = 0.0
                if float(w_step.abs().sum().item()) < 1e-8:
                    break
                exact_structured_minsr_update(
                    lora_mods, mg, w_step, mode="standard", diag_shift=0.10, lr=0.22, max_step_norm=0.20
                )
            torch.cuda.empty_cache()
        model.eval()
        dw_m = lora_l2_norm(lora_params)
        dr_m = eval_nll_pairs(model, ret_pairs) - base_ret
        model.config.use_cache = True
        r2_m = sample_math(model, tokenizer, pr, device, n_samples=8, temperature=0.75, seed=300 + h_idx)
        m_sc16, _ = majority_vote(r1 + r2_m)
        m_r2_ans, _ = majority_vote(r2_m)
        m_r2_rate = float(np.mean([math_equiv(s["raw_ans"], gold) for s in r2_m]))

        row = {
            "unique_id": t.get("unique_id", f"math_{h_idx}"),
            "level": int(t.get("level", 0)),
            "subject": t.get("subject", ""),
            "regime": regime,
            "r1_pass_rate": round(r1_acc_rate, 3),
            "frozen_sc16_pass": math_equiv(sc16_ans, gold),
            "frozen_r2_maj8_pass": math_equiv(f_r2_ans, gold),
            "frozen_r2_pass_rate": round(f_r2_rate, 3),
            "adamw_sc16_pass": math_equiv(a_sc16, gold),
            "adamw_r2_maj8_pass": math_equiv(a_r2_ans, gold),
            "adamw_r2_pass_rate": round(a_r2_rate, 3),
            "minsr_sc16_pass": math_equiv(m_sc16, gold),
            "minsr_r2_maj8_pass": math_equiv(m_r2_ans, gold),
            "minsr_r2_pass_rate": round(m_r2_rate, 3),
            "adamw_dw": round(dw_a, 4),
            "minsr_dw": round(dw_m, 4),
            "adamw_drift": round(dr_a, 5),
            "minsr_drift": round(dr_m, 5),
        }
        rows.append(row)
        print(
            f"[{h_idx+1:2d}/{len(hard_tasks)}] L{row['level']} ({regime:13s}) | "
            f"F-SC16={int(row['frozen_sc16_pass'])} (r2={f_r2_rate:.2f}) | "
            f"Adam={int(row['adamw_sc16_pass'])} (r2={a_r2_rate:.2f},dW={dw_a:.2f}) | "
            f"MinSR={int(row['minsr_sc16_pass'])} (r2={m_r2_rate:.2f},dW={dw_m:.2f})",
            flush=True,
        )
        out_path.write_text(json.dumps({"model": args.model, "n_done": len(rows), "results": rows}, indent=2), encoding="utf-8")

    n = max(len(rows), 1)
    summary = {
        "n_scanned": scanned,
        "greedy_pass_pct": round(100.0 * greedy_pass / max(scanned, 1), 2),
        "n_hard": len(rows),
        "frozen_sc16_n": sum(int(r["frozen_sc16_pass"]) for r in rows),
        "adamw_sc16_n": sum(int(r["adamw_sc16_pass"]) for r in rows),
        "minsr_sc16_n": sum(int(r["minsr_sc16_pass"]) for r in rows),
        "frozen_r2_maj8_n": sum(int(r["frozen_r2_maj8_pass"]) for r in rows),
        "adamw_r2_maj8_n": sum(int(r["adamw_r2_maj8_pass"]) for r in rows),
        "minsr_r2_maj8_n": sum(int(r["minsr_r2_maj8_pass"]) for r in rows),
        "frozen_r2_mean_pass_rate": round(float(np.mean([r["frozen_r2_pass_rate"] for r in rows])), 4),
        "adamw_r2_mean_pass_rate": round(float(np.mean([r["adamw_r2_pass_rate"] for r in rows])), 4),
        "minsr_r2_mean_pass_rate": round(float(np.mean([r["minsr_r2_pass_rate"] for r in rows])), 4),
        "adamw_mean_dw": round(float(np.mean([r["adamw_dw"] for r in rows])), 4),
        "minsr_mean_dw": round(float(np.mean([r["minsr_dw"] for r in rows])), 4),
    }
    payload = {
        "experiment_id": "Q11-E006-MATH500-TTRL-MINSR",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "summary": summary,
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q11-E006 MATH-500 TTRL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
