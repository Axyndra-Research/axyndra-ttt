"""Q13-QWEN4-E002: Official GPQA Diamond (198 Graduate-Level Science Questions) on Qwen4-35B-A3B-FP8.

Direct apples-to-apples benchmark from Qwen4's release chart (published score: 86.9), comparing:
  - `Frozen Pass@1`      : Official Qwen4 Thinking Mode (`apply_chat_template` + `reasoning_effort`)
  - `Frozen SC-4`        : Majority vote over 4 independent batched Round-1 rollouts
  - `Frozen SC-8`        : Matched-compute control (4 Round-1 + 4 Round-2 rollouts on uncertain items)
  - `Q-Genesis TTRL-MinSR`: Zero-optimizer-state Unsupervised `Focal-AdaMinSR + Nullspace` on Qwen4's
                            BF16 hybrid attention LoRA (`r=8`, bypassing all 256 FP8 experts!) applied
                            ONLY to Round-1 uncertain/split questions (`agreement < 100%`, ZERO gold
                            labels ever seen!), followed by 4 Round-2 rollouts!

Protocol & Safeguards:
  - Deterministic per-question option shuffling (`seed = 2026 + idx`) over `[A, B, C, D]`.
  - Batched generation (`batch_size = K`) streams Qwen4's 3B active weights once per decode step (~4x faster!).
  - Supports `--resume` and saves incrementally after every question to JSON so zero work is ever lost.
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
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from experiments.q11_e007_lora_v3_iter2 import (
    NULLSPACE_ANCHORS,
    RETENTION_PROBES,
    eval_nll_pairs,
    tokenize_pair,
)
from src.ttt_minsr.lora_v2 import (
    collect_per_example_trainable_grads,
    exact_adaminsr_step,
    unwrap_all_lora,
)
from src.ttt_minsr.minsr_lora import (
    apply_flat_delta,
    get_lora_params,
    lora_l2_norm,
    reset_all_lora,
)
from src.ttt_minsr.qwen4_adapter import inject_qwen4_hybrid_lora

LETTERS = ("A", "B", "C", "D")


def build_gpqa_items(seed_base: int = 2026) -> list[dict[str, Any]]:
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    items = []
    for idx in range(len(ds)):
        row = ds[idx]
        opts = [
            (str(row["Correct Answer"]).strip(), True),
            (str(row["Incorrect Answer 1"]).strip(), False),
            (str(row["Incorrect Answer 2"]).strip(), False),
            (str(row["Incorrect Answer 3"]).strip(), False),
        ]
        rng = np.random.default_rng(seed_base + idx)
        perm = rng.permutation(4).tolist()
        shuffled = [opts[p] for p in perm]
        gold_letter = LETTERS[[is_ok for _, is_ok in shuffled].index(True)]
        q_text = str(row["Question"]).strip()
        user_msg = (
            "Answer the following multiple-choice graduate-level science question. "
            "Reason carefully, then conclude with your final choice inside \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}.\n\n"
            f"Question:\n{q_text}\n\n"
            "Choices:\n"
            f"(A) {shuffled[0][0]}\n"
            f"(B) {shuffled[1][0]}\n"
            f"(C) {shuffled[2][0]}\n"
            f"(D) {shuffled[3][0]}\n\n"
            "End your response with: Final Answer: \\boxed{X}"
        )
        items.append({
            "idx": idx,
            "record_id": str(row.get("Record ID", idx)),
            "domain": str(row.get("High-level domain", "Unknown")),
            "subdomain": str(row.get("Subdomain", "Unknown")),
            "gold": gold_letter,
            "user_msg": user_msg,
        })
    return items


def encode_qwen4_chat(tokenizer, user_msg: str, reasoning_effort: str = "low") -> list[int]:
    messages = [{"role": "user", "content": user_msg}]
    try:
        out = tokenizer.apply_chat_template(
            messages,
            tools=[],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=True,
        )
        return out["input_ids"][0].tolist()
    except TypeError:
        out = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )
        return out["input_ids"][0].tolist()


def parse_gpqa_letter(raw_text: str) -> str | None:
    """Parse final choice letter (A/B/C/D) preferring post-</think> content."""
    text = raw_text
    if "</think>" in text:
        after = text.split("</think>")[-1].strip()
        ans = _extract_letter_from_chunk(after)
        if ans is not None:
            return ans
    return _extract_letter_from_chunk(text)


def _extract_letter_from_chunk(chunk: str) -> str | None:
    if not chunk:
        return None
    # 1. Last \boxed{A} or \boxed{(A)} or \boxed{\text{A}}
    boxed = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-D])\)?\s*\}?\s*\}", chunk)
    if boxed:
        return boxed[-1]
    # 2. Explicit "Final Answer: (A)" / "Answer: B" / "correct answer is (C)"
    explicit = re.findall(
        r"(?:final answer|correct answer|answer|choice)\s*(?:is|:)\s*(?:\*\*)?\(?([A-D])\)?(?:\*\*)?\b",
        chunk,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()
    # 3. Standalone "(A)" or "**A**" near the very end (last 120 chars)
    tail = chunk[-120:]
    tail_m = re.findall(r"(?:\(([A-D])\)|\*\*([A-D])\*\*|\b([A-D])\b(?:\s*\.?\s*$))", tail)
    if tail_m:
        for grp in reversed(tail_m):
            for c in grp:
                if c:
                    return c.upper()
    return None


def majority_vote(letters: list[str | None]) -> tuple[str | None, float, dict[str, int]]:
    valid = [x for x in letters if x in LETTERS]
    if not valid:
        return None, 0.0, {}
    counts = Counter(valid)
    top_letter, top_cnt = counts.most_common(1)[0]
    agreement = top_cnt / max(len(letters), 1)
    return top_letter, agreement, dict(counts)


@torch.no_grad()
def sample_gpqa_rollouts(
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
    do_sample = temperature > 0.0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if isinstance(pad_id, list):
        pad_id = pad_id[0]
    kw: dict[str, Any] = {
        "input_ids": inp,
        "attention_mask": attn,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
    }
    if do_sample:
        kw["temperature"] = temperature
        kw["top_p"] = top_p
        kw["top_k"] = top_k
    out = model.generate(**kw)
    in_len = len(prompt_ids)
    rollouts = []
    for i in range(n_samples):
        gen_ids = out[i, in_len:].tolist()
        # Trim trailing pad/eos tokens for clean TTT training targets
        eos_set = set(tokenizer.eos_token_id) if isinstance(tokenizer.eos_token_id, list) else {tokenizer.eos_token_id}
        if pad_id is not None:
            eos_set.add(pad_id)
        trim = len(gen_ids)
        while trim > 1 and gen_ids[trim - 1] in eos_set:
            trim -= 1
        gen_ids = gen_ids[:trim]
        text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        letter = parse_gpqa_letter(text)
        rollouts.append({
            "gen_ids": gen_ids,
            "n_tokens": len(gen_ids),
            "letter": letter,
            "tail": text[-240:],
        })
    del inp, attn, out
    return rollouts


def build_ttrl_batch(
    prompt_ids: list[int],
    r1_rollouts: list[dict[str, Any]],
    consensus_letter: str,
    device: torch.device,
    *,
    max_seq_tokens: int = 1536,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Build strictly UNSUPERVISED self-consistency TTT batch from Round-1 rollouts.

    Reinforces rollouts agreeing with the internal plurality answer `consensus_letter` (+1.0),
    and gently repels rollouts with a competing parsed answer (-0.25). Zero gold labels ever seen!
    """
    exs: list[tuple[torch.Tensor, torch.Tensor]] = []
    weights: list[float] = []
    max_gen = max(128, max_seq_tokens - len(prompt_ids))

    # Prefer shortest consensus rollouts first (tighter reasoning, lower VRAM!)
    pos = sorted(
        [r for r in r1_rollouts if r["letter"] == consensus_letter and r["n_tokens"] >= 8],
        key=lambda r: r["n_tokens"],
    )
    neg = sorted(
        [r for r in r1_rollouts if r["letter"] is not None and r["letter"] != consensus_letter and r["n_tokens"] >= 8],
        key=lambda r: r["n_tokens"],
    )

    for r in pos[:3]:
        g = r["gen_ids"][:max_gen]
        inp = torch.tensor([prompt_ids + g], dtype=torch.long, device=device)
        lbl = torch.tensor([[-100] * len(prompt_ids) + g], dtype=torch.long, device=device)
        exs.append((inp, lbl))
        weights.append(1.0)
    for r in neg[:2]:
        g = r["gen_ids"][:max_gen]
        inp = torch.tensor([prompt_ids + g], dtype=torch.long, device=device)
        lbl = torch.tensor([[-100] * len(prompt_ids) + g], dtype=torch.long, device=device)
        exs.append((inp, lbl))
        weights.append(-0.25)

    w_t = torch.tensor(weights, dtype=torch.float64, device=device) if weights else torch.empty(0, dtype=torch.float64, device=device)
    return exs, w_t


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_done": 0}
    p1 = sum(int(r["frozen_pass1_ok"]) for r in rows)
    sc4 = sum(int(r["frozen_sc4_ok"]) for r in rows)
    sc8 = sum(int(r["frozen_sc8_ok"]) for r in rows)
    ttrl_comb = sum(int(r["ttrl_combined8_ok"]) for r in rows)
    ttrl_r2 = sum(int(r["ttrl_r2_ok"]) for r in rows)
    uncertain = [r for r in rows if r["is_uncertain"]]
    n_unc = len(uncertain)

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({r["domain"] for r in rows}):
        sub = [r for r in rows if r["domain"] == dom]
        by_domain[dom] = {
            "n": len(sub),
            "frozen_pass1_pct": round(100.0 * sum(int(r["frozen_pass1_ok"]) for r in sub) / len(sub), 2),
            "frozen_sc4_pct": round(100.0 * sum(int(r["frozen_sc4_ok"]) for r in sub) / len(sub), 2),
            "frozen_sc8_pct": round(100.0 * sum(int(r["frozen_sc8_ok"]) for r in sub) / len(sub), 2),
            "ttrl_combined8_pct": round(100.0 * sum(int(r["ttrl_combined8_ok"]) for r in sub) / len(sub), 2),
        }

    drifts = [abs(r["retention_drift"]) for r in uncertain if r.get("retention_drift") is not None]
    dws = [r["delta_w_frob"] for r in uncertain if r.get("delta_w_frob") is not None]
    return {
        "n_done": n,
        "n_uncertain": n_unc,
        "frozen_pass1_pct": round(100.0 * p1 / n, 2),
        "frozen_sc4_pct": round(100.0 * sc4 / n, 2),
        "frozen_sc8_pct": round(100.0 * sc8 / n, 2),
        "ttrl_combined8_pct": round(100.0 * ttrl_comb / n, 2),
        "ttrl_r2_pct": round(100.0 * ttrl_r2 / n, 2),
        "uncertain_frozen_sc4_pct": round(100.0 * sum(int(r["frozen_sc4_ok"]) for r in uncertain) / max(n_unc, 1), 2),
        "uncertain_frozen_sc8_pct": round(100.0 * sum(int(r["frozen_sc8_ok"]) for r in uncertain) / max(n_unc, 1), 2),
        "uncertain_ttrl_combined8_pct": round(100.0 * sum(int(r["ttrl_combined8_ok"]) for r in uncertain) / max(n_unc, 1), 2),
        "uncertain_ttrl_r2_pct": round(100.0 * sum(int(r["ttrl_r2_ok"]) for r in uncertain) / max(n_unc, 1), 2),
        "mean_r1_tokens": round(float(np.mean([r["mean_r1_tokens"] for r in rows])), 1),
        "mean_abs_drift_uncertain": round(float(np.mean(drifts)), 5) if drifts else 0.0,
        "mean_dw_uncertain": round(float(np.mean(dws)), 4) if dws else 0.0,
        "by_domain": by_domain,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--limit", type=int, default=198)
    ap.add_argument("--effort", default="low", choices=("off", "low", "high", "xhigh"))
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--k-r1", type=int, default=4)
    ap.add_argument("--k-r2", type=int, default=4)
    ap.add_argument("--ttt-steps", type=int, default=4)
    ap.add_argument("--ttt-lr", type=float, default=0.35)
    ap.add_argument("--ttt-max-norm", type=float, default=0.45)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E002-GPQA-DIAMOND.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    done_idxs: set[int] = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        rows = prev.get("per_question", [])
        done_idxs = {int(r["idx"]) for r in rows}
        print(f"Resuming GPQA Diamond from {len(rows)} completed questions...", flush=True)

    print(
        f"=== Q13-QWEN4-E002: Official GPQA Diamond (N={args.limit}, effort={args.effort}, "
        f"max_tok={args.max_new_tokens}, K={args.k_r1}+{args.k_r2}) on {gpu_name} ===",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Loaded {args.model} | base_vram={base_vram:.2f} GiB", flush=True)

    # Enable gradient checkpointing & inject zero-init hybrid attention LoRA (r=8, bypassing all 256 FP8 experts)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    ret_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in RETENTION_PROBES]
    anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
    base_ret = eval_nll_pairs(model, ret_pairs)

    lora_mods, lora_info = inject_qwen4_hybrid_lora(model, mode="hybrid_attn", r=8, alpha=16.0)
    params = get_lora_params(lora_mods)
    print(f"Injected Qwen4 hybrid_attn LoRA: {lora_info}", flush=True)

    items = build_gpqa_items()[: args.limit]

    for item in items:
        idx = item["idx"]
        if idx in done_idxs:
            continue
        q_t0 = time.perf_counter()
        prompt_ids = encode_qwen4_chat(tokenizer, item["user_msg"], reasoning_effort=args.effort)

        # Round-1: Frozen K=4 batched rollouts (zero LoRA delta)
        reset_all_lora(lora_mods, seed=8000 + idx)
        model.eval()
        model.config.use_cache = True
        r1 = sample_gpqa_rollouts(
            model, tokenizer, prompt_ids, device,
            n_samples=args.k_r1, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            seed=1000 + idx,
        )
        r1_letters = [r["letter"] for r in r1]
        p1_pred = r1_letters[0]
        sc4_pred, r1_agree, r1_counts = majority_vote(r1_letters)
        is_uncertain = (r1_agree < 1.0) or (sc4_pred is None)

        sc8_pred = sc4_pred
        ttrl_r2_pred = sc4_pred
        ttrl_comb_pred = sc4_pred
        r2_fr_letters: list[str | None] = []
        r2_tt_letters: list[str | None] = []
        train_s = 0.0
        dw = 0.0
        dr: float | None = None

        if is_uncertain:
            # Control: Frozen SC-8 (K_r2 more frozen rollouts, zero weight update)
            r2_fr = sample_gpqa_rollouts(
                model, tokenizer, prompt_ids, device,
                n_samples=args.k_r2, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                seed=5000 + idx,
            )
            r2_fr_letters = [r["letter"] for r in r2_fr]
            sc8_pred, _, _ = majority_vote(r1_letters + r2_fr_letters)

            # Treatment: Unsupervised TTRL Focal-AdaMinSR + Nullspace (ZERO gold labels!)
            ts = time.perf_counter()
            if sc4_pred is not None:
                exs, w_t = build_ttrl_batch(prompt_ids, r1, sc4_pred, device)
            else:
                exs, w_t = [], torch.empty(0, dtype=torch.float64, device=device)

            if exs:
                model.config.use_cache = False
                model.train()
                G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
                for _st in range(args.ttt_steps):
                    G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
                    w_eff = w_t * losses.clamp(0.0, 2.5).sqrt()
                    delta, _ = exact_adaminsr_step(
                        G, w_eff, G_anchor=G_anchor, anchor_weight=2.0,
                        diag_shift=0.02, lr=args.ttt_lr, max_step_norm=args.ttt_max_norm, rms_power=1.0,
                    )
                    apply_flat_delta(params, delta)
                del G_anchor, exs
            train_s = time.perf_counter() - ts
            model.eval()
            model.config.use_cache = True
            dw = lora_l2_norm(params)
            dr = eval_nll_pairs(model, ret_pairs) - base_ret
            torch.cuda.empty_cache()

            r2_tt = sample_gpqa_rollouts(
                model, tokenizer, prompt_ids, device,
                n_samples=args.k_r2, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                seed=5000 + idx,
            )
            r2_tt_letters = [r["letter"] for r in r2_tt]
            ttrl_r2_pred, _, _ = majority_vote(r2_tt_letters)
            ttrl_comb_pred, _, _ = majority_vote(r1_letters + r2_tt_letters)
            if ttrl_r2_pred is None:
                ttrl_r2_pred = sc4_pred

        gold = item["gold"]
        row_out = {
            "idx": idx,
            "record_id": item["record_id"],
            "domain": item["domain"],
            "gold": gold,
            "r1_letters": r1_letters,
            "r1_agreement": round(r1_agree, 3),
            "is_uncertain": bool(is_uncertain),
            "frozen_pass1_pred": p1_pred,
            "frozen_pass1_ok": bool(p1_pred == gold),
            "frozen_sc4_pred": sc4_pred,
            "frozen_sc4_ok": bool(sc4_pred == gold),
            "frozen_sc8_pred": sc8_pred,
            "frozen_sc8_ok": bool(sc8_pred == gold),
            "ttrl_r2_pred": ttrl_r2_pred,
            "ttrl_r2_ok": bool(ttrl_r2_pred == gold),
            "ttrl_combined8_pred": ttrl_comb_pred,
            "ttrl_combined8_ok": bool(ttrl_comb_pred == gold),
            "r2_frozen_letters": r2_fr_letters,
            "r2_ttrl_letters": r2_tt_letters,
            "mean_r1_tokens": round(float(np.mean([r["n_tokens"] for r in r1])), 1),
            "train_s": round(train_s, 1),
            "delta_w_frob": round(dw, 4),
            "retention_drift": round(dr, 5) if dr is not None else None,
            "q_sec": round(time.perf_counter() - q_t0, 1),
        }
        rows.append(row_out)
        done_idxs.add(idx)

        summ = summarize_results(rows)
        payload = {
            "experiment_id": "Q13-QWEN4-E002-GPQA-DIAMOND",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "gpu_name": gpu_name,
            "base_vram_gib": base_vram,
            "config": {
                "limit": args.limit,
                "reasoning_effort": args.effort,
                "max_new_tokens": args.max_new_tokens,
                "k_r1": args.k_r1,
                "k_r2": args.k_r2,
                "ttt_steps": args.ttt_steps,
                "ttt_lr": args.ttt_lr,
                "ttt_max_norm": args.ttt_max_norm,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
            },
            "summary": summ,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "per_question": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        tag = "SPLIT" if is_uncertain else "UNAN "
        print(
            f"  [{len(rows):3d}/{len(items)}] {tag} ({item['domain'][:4]}) gold={gold} "
            f"r1={r1_letters} | P1={summ['frozen_pass1_pct']:5.1f}% SC4={summ['frozen_sc4_pct']:5.1f}% "
            f"SC8={summ['frozen_sc8_pct']:5.1f}% TTRL={summ['ttrl_combined8_pct']:5.1f}% "
            f"| tok={row_out['mean_r1_tokens']:.0f} t={row_out['q_sec']:.1f}s"
            + (f" dW={dw:.3f} dr={dr:+.3f}" if dr is not None else ""),
            flush=True,
        )
        torch.cuda.empty_cache()

    print("\n=== Q13-QWEN4-E002 FINAL SUMMARY ===", flush=True)
    print(json.dumps(summarize_results(rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
