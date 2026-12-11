"""Q13-QWEN4-E005: Official MATH-500 (Levels 3-5, N=30 Hard Competition Math) Unsupervised TTRL-MinSR
on `Qwen/Qwen4-35B-A3B-FP8` (ZERO Gold Answers Ever Seen!).

Evaluates:
  - `Frozen Pass@1`       : First Round-1 Qwen4 Thinking Mode rollout
  - `Frozen SC-4`         : Majority vote over 4 batched Round-1 rollouts
  - `Frozen SC-8`         : Matched-compute control (4 Round-1 + 4 Round-2 rollouts on uncertain problems)
  - `Q-Genesis TTRL-MinSR`: Zero-optimizer-state Unsupervised `Focal-AdaMinSR + Nullspace` on Qwen4's
                            BF16 hybrid attention LoRA (`r=8`, bypassing all 256 FP8 experts!) applied
                            ONLY to uncertain/split problems (`agreement < 100%`), zero gold labels seen!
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
from datasets import load_dataset
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from experiments.q11_e006_math500_minsr import extract_boxed, normalize_math_answer
from experiments.q11_e007_lora_v3_iter2 import (
    NULLSPACE_ANCHORS,
    RETENTION_PROBES,
    eval_nll_pairs,
    tokenize_pair,
)
from experiments.q13_qwen4_e002_gpqa_diamond import encode_qwen4_chat
from src.ttt_minsr.lora_v2 import collect_per_example_trainable_grads, exact_adaminsr_step
from src.ttt_minsr.minsr_lora import (
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)
from src.ttt_minsr.qwen4_adapter import inject_qwen4_hybrid_lora


def parse_math_ans(text: str) -> str:
    chunk = text.split("</think>")[-1] if "</think>" in text else text
    raw = extract_boxed(chunk)
    if not raw:
        raw = extract_boxed(text)
    return normalize_math_answer(raw)


def maj_vote_math(ans_list: list[str]) -> tuple[str, float]:
    valid = [a for a in ans_list if a]
    if not valid:
        return "", 0.0
    c = Counter(valid)
    top, cnt = c.most_common(1)[0]
    return top, cnt / max(len(ans_list), 1)


@torch.no_grad()
def sample_math_rollouts(
    model,
    tokenizer,
    prompt_ids: list[int],
    device: torch.device,
    *,
    n_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
) -> list[dict[str, Any]]:
    torch.manual_seed(seed)
    inp = torch.tensor([prompt_ids] * n_samples, dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if isinstance(pad_id, list):
        pad_id = pad_id[0]
    out = model.generate(
        input_ids=inp,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        pad_token_id=pad_id,
    )
    in_len = len(prompt_ids)
    eos_set = set(tokenizer.eos_token_id) if isinstance(tokenizer.eos_token_id, list) else {tokenizer.eos_token_id}
    if pad_id is not None:
        eos_set.add(pad_id)
    res = []
    for i in range(n_samples):
        g = out[i, in_len:].tolist()
        trim = len(g)
        while trim > 1 and g[trim - 1] in eos_set:
            trim -= 1
        g = g[:trim]
        txt = tokenizer.decode(g, skip_special_tokens=False)
        res.append({"gen_ids": g, "n_tokens": len(g), "ans": parse_math_ans(txt)})
    del inp, attn, out
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--n-tasks", type=int, default=30)
    ap.add_argument("--min-level", type=int, default=5)
    ap.add_argument("--effort", default="low", choices=("off", "low", "high", "xhigh"))
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--k-r1", type=int, default=4)
    ap.add_argument("--k-r2", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E005-MATH500-TTRL.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        rows = prev.get("per_task", [])
        done_ids = {str(r["unique_id"]) for r in rows}

    print(f"=== Q13-QWEN4-E005: Official MATH-500 (Level>={args.min_level}, N={args.n_tasks}, effort={args.effort}) on {gpu_name} ===", flush=True)
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    hard = [dict(ds[i]) for i in range(len(ds)) if int(ds[i]["level"]) >= args.min_level][: args.n_tasks]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    base_ret = eval_nll_pairs(model, ret_pairs)

    lora_mods, _ = inject_qwen4_hybrid_lora(model, mode="hybrid_attn", r=8, alpha=16.0)
    params = get_lora_params(lora_mods)

    for idx, prob in enumerate(hard):
        uid = str(prob.get("unique_id", idx))
        if uid in done_ids:
            continue
        gold = normalize_math_answer(str(prob["answer"]))
        user_msg = (
            "Solve the following competition math problem step by step. "
            "Put your final simplified answer inside \\boxed{...}.\n\n"
            f"Problem:\n{prob['problem']}"
        )
        prompt_ids = encode_qwen4_chat(tokenizer, user_msg, reasoning_effort=args.effort)

        reset_all_lora(lora_mods, seed=9000 + idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_math_rollouts(
            model, tokenizer, prompt_ids, device,
            n_samples=args.k_r1, max_new_tokens=args.max_new_tokens,
            temperature=1.0, top_p=0.95, top_k=20, seed=2000 + idx,
        )
        r1_ans = [r["ans"] for r in r1]
        p1 = r1_ans[0]
        sc4, agree = maj_vote_math(r1_ans)
        is_uncertain = (agree < 1.0) or (not sc4)

        sc8, ttrl_r2, ttrl_comb = sc4, sc4, sc4
        dw, dr = 0.0, None
        if is_uncertain:
            r2_fr = sample_math_rollouts(
                model, tokenizer, prompt_ids, device,
                n_samples=args.k_r2, max_new_tokens=args.max_new_tokens,
                temperature=1.0, top_p=0.95, top_k=20, seed=6000 + idx,
            )
            sc8, _ = maj_vote_math(r1_ans + [r["ans"] for r in r2_fr])

            # Unsupervised TTRL batch (ZERO gold labels seen)
            exs, weights = [], []
            max_gen = max(128, 1536 - len(prompt_ids))
            if sc4:
                pos = sorted([r for r in r1 if r["ans"] == sc4 and r["n_tokens"] >= 8], key=lambda x: x["n_tokens"])
                neg = sorted([r for r in r1 if r["ans"] and r["ans"] != sc4 and r["n_tokens"] >= 8], key=lambda x: x["n_tokens"])
                for r in pos[:3]:
                    g = r["gen_ids"][:max_gen]
                    exs.append((torch.tensor([prompt_ids + g], device=device), torch.tensor([[-100] * len(prompt_ids) + g], device=device)))
                    weights.append(1.0)
                for r in neg[:2]:
                    g = r["gen_ids"][:max_gen]
                    exs.append((torch.tensor([prompt_ids + g], device=device), torch.tensor([[-100] * len(prompt_ids) + g], device=device)))
                    weights.append(-0.25)

            if exs:
                w_t = torch.tensor(weights, dtype=torch.float64, device=device)
                model.config.use_cache = False
                model.train()
                G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
                for _st in range(4):
                    G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                    w_eff = w_t * losses.clamp(0.0, 2.5).sqrt()
                    delta, _ = exact_adaminsr_step(
                        G, w_eff, G_anchor=G_anchor, anchor_weight=2.0,
                        diag_shift=0.02, lr=0.35, max_step_norm=0.45, rms_power=1.0,
                    )
                    apply_flat_delta(params, delta)
                del G_anchor
            model.eval()
            model.config.use_cache = True
            dw = lora_l2_norm(params)
            dr = eval_nll_pairs(model, ret_pairs) - base_ret
            torch.cuda.empty_cache()

            r2_tt = sample_math_rollouts(
                model, tokenizer, prompt_ids, device,
                n_samples=args.k_r2, max_new_tokens=args.max_new_tokens,
                temperature=1.0, top_p=0.95, top_k=20, seed=6000 + idx,
            )
            ttrl_r2, _ = maj_vote_math([r["ans"] for r in r2_tt])
            ttrl_comb, _ = maj_vote_math(r1_ans + [r["ans"] for r in r2_tt])
            if not ttrl_r2:
                ttrl_r2 = sc4

        rows.append({
            "unique_id": uid,
            "level": int(prob["level"]),
            "subject": str(prob.get("subject", "")),
            "gold": gold,
            "is_uncertain": bool(is_uncertain),
            "frozen_pass1_ok": bool(p1 == gold),
            "frozen_sc4_ok": bool(sc4 == gold),
            "frozen_sc8_ok": bool(sc8 == gold),
            "ttrl_r2_ok": bool(ttrl_r2 == gold),
            "ttrl_combined8_ok": bool(ttrl_comb == gold),
            "delta_w_frob": round(dw, 4),
            "retention_drift": round(dr, 5) if dr is not None else None,
        })
        n = len(rows)
        summ = {
            "n_done": n,
            "n_uncertain": sum(int(r["is_uncertain"]) for r in rows),
            "frozen_pass1_pct": round(100.0 * sum(int(r["frozen_pass1_ok"]) for r in rows) / n, 2),
            "frozen_sc4_pct": round(100.0 * sum(int(r["frozen_sc4_ok"]) for r in rows) / n, 2),
            "frozen_sc8_pct": round(100.0 * sum(int(r["frozen_sc8_ok"]) for r in rows) / n, 2),
            "ttrl_combined8_pct": round(100.0 * sum(int(r["ttrl_combined8_ok"]) for r in rows) / n, 2),
            "ttrl_r2_pct": round(100.0 * sum(int(r["ttrl_r2_ok"]) for r in rows) / n, 2),
        }
        out_path.write_text(
            json.dumps({
                "experiment_id": "Q13-QWEN4-E005-MATH500-TTRL",
                "model": args.model,
                "gpu_name": gpu_name,
                "base_vram_gib": base_vram,
                "min_level": args.min_level,
                "effort": args.effort,
                "summary": summ,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "per_task": rows,
            }, indent=2),
            encoding="utf-8",
        )
        print(
            f"  [{n:2d}/{len(hard)}] L{prob['level']} {'SPLIT' if is_uncertain else 'UNAN '} | "
            f"P1={summ['frozen_pass1_pct']:5.1f}% SC4={summ['frozen_sc4_pct']:5.1f}% "
            f"SC8={summ['frozen_sc8_pct']:5.1f}% TTRL={summ['ttrl_combined8_pct']:5.1f}%",
            flush=True,
        )
        torch.cuda.empty_cache()

    print("\n=== Q13-QWEN4-E005 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
