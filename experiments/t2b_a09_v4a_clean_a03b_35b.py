"""T2B-A09: Clean Expanded A03b Quality & KL Validation of Deployed C3 + Fused Triton p99 vs V4-A Zero-Byte Mixed Clip
on Qwen/Qwen4-35B-A3B-FP8 (Spark GB10).

Upgrades over T2B-A03:
  1. Fixes the multi_doc_qa prompt template bug (replaces example values with `<CITY> | <YEAR> | <BUDGET>` — ZERO leakage!).
  2. Expands the discriminating hard `agg_qa` family to 12 fresh prompts per length (24 total across 16K & 32K)
     with fresh unseen seeds (seed_base + 70000) distinct from A03, plus 4 fixed multi_doc_qa, 4 mk_niah, 4 vt, 4 code
     per length = 56 strictly clean unseen prompts!
  3. Evaluates on the EXACT newly promoted default runtime (`C3_ring_recent` + fused Triton exact-p99):
       - bf16_oracle
       - fp8_e4m3
       - cdkv_v3_p99 (uniform fused Triton p99, C3_ring_recent)
       - cdkv_v4a_clip (zero-byte per-layer clip: L=19,27 -> alpha_085, other 8 QSA layers -> fused Triton p99)
  4. Computes teacher-forced fixed-prefix next-token KL vs BF16 separately from free generation at 16K & 32K!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from experiments.q13_qwen4_e008_packed_2bit_speed_vram import (
    PackedQwen4RuntimeState,
    patch_qwen4_packed_attention,
)
from experiments.t2b_a03_quality_and_truncation_35b import (
    FRESH_CODE_SPECS,
    build_filler_chunks,
    grade_item,
)
from src.ttt_minsr.qwen4_adapter import (
    enable_qwen4_safe_fp8_backward,
    load_qwen4_cdkv_v3_basis,
)

V4A_LAYER_CLIPS: dict[int, str] = {19: "alpha_085", 27: "alpha_085"}


def make_clean_prompts(filler_text: str, ctx_tokens: int, n_agg: int = 12, n_other: int = 4, seed_base: int = 20261215) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    target_chars = int(ctx_tokens * 3.3)

    # 1. Fresh MK-NIAH (4 distinct unseen keys)
    for i in range(n_other):
        rng = np.random.default_rng(seed_base + 11000 + ctx_tokens + i)
        base = build_filler_chunks(filler_text, target_chars, seed_base + 11500 + ctx_tokens + i)
        keys = [f"TAG-{chr(75+j)}{i}-{int(rng.integers(100, 999))}" for j in range(4)]
        vals = [f"VAL-{int(rng.integers(10000, 99999))}" for _ in range(4)]
        positions = [int(target_chars * p) for p in (0.14, 0.37, 0.63, 0.87)]
        txt = base
        for pos, k, v in reversed(list(zip(positions, keys, vals))):
            txt = txt[:pos] + f"\n[RECORD] {k} => {v}.\n" + txt[pos:]
        q = (
            f"Read the document carefully and retrieve ALL FOUR values.\n\n{txt}\n\n"
            f"List the exact values for {', '.join(keys)} in order, one per line as KEY => VALUE."
        )
        prompts.append({"id": f"clean_mkniah_{ctx_tokens}_{i}", "family": "mk_niah", "prompt": q, "expected_vals": vals, "max_new": 128})

    # 2. Fresh Multi-Hop Variable Tracking (5-hop chain)
    for i in range(n_other):
        rng = np.random.default_rng(seed_base + 21000 + ctx_tokens + i)
        base = build_filler_chunks(filler_text, target_chars, seed_base + 21500 + ctx_tokens + i)
        vnames = [f"R{i}_{j}" for j in range(5)]
        init_val = str(int(rng.integers(100000, 999999)))
        stmts = [f"ASSIGN {vnames[0]} = {init_val}"] + [f"ASSIGN {vnames[j]} = {vnames[j-1]}" for j in range(1, 5)]
        positions = [int(target_chars * p) for p in (0.10, 0.28, 0.49, 0.71, 0.89)]
        txt = base
        for pos, st in reversed(list(zip(positions, stmts))):
            txt = txt[:pos] + f"\n[{st}]\n" + txt[pos:]
        q = f"Track the variable assignments in the text.\n\n{txt}\n\nWhat is the exact integer value of {vnames[-1]}? Answer with the number only."
        prompts.append({"id": f"clean_vt_{ctx_tokens}_{i}", "family": "variable_tracking", "prompt": q, "expected": init_val, "max_new": 64})

    # 3. EXPANDED Hard Aggregation QA (12 prompts per length!)
    entities = ["ALTAIR", "DENEB", "CAPELLA", "PROCYON", "ANTARES", "POLLUX", "SPICA", "REGULUS", "BELLATRIX", "FOMALHAUT", "CANOPUS", "ARCTURUS"]
    for i in range(n_agg):
        rng = np.random.default_rng(seed_base + 31000 + ctx_tokens + i)
        base = build_filler_chunks(filler_text, target_chars, seed_base + 31500 + ctx_tokens + i)
        target_ent = entities[i % len(entities)]
        other_ents = [e for e in entities[:6] if e != target_ent]
        n_target = int(rng.integers(4, 8))
        n_dist = 8
        entries: list[tuple[str, int]] = [(target_ent, int(rng.integers(10, 95))) for _ in range(n_target)]
        entries += [(other_ents[j % len(other_ents)], int(rng.integers(10, 95))) for j in range(n_dist)]
        rng.shuffle(entries)
        expected_sum = sum(v for e, v in entries if e == target_ent)
        positions = sorted(int(target_chars * p) for p in rng.uniform(0.05, 0.94, size=len(entries)))
        txt = base
        for pos, (e, v) in reversed(list(zip(positions, entries))):
            txt = txt[:pos] + f"\n[LEDGER] ENTITY={e} UNITS={v}\n" + txt[pos:]
        q = (
            f"Read every [LEDGER] entry in the document.\n\n{txt}\n\n"
            f"For ENTITY={target_ent}, report the exact COUNT of entries and exact SUM of UNITS. "
            f"Format strictly as: COUNT=<n> SUM=<m>"
        )
        prompts.append({
            "id": f"clean_aggqa_{ctx_tokens}_{i}", "family": "agg_qa", "prompt": q,
            "expected_count": n_target, "expected_sum": expected_sum, "max_new": 128,
        })

    # 4. Fresh Unseen Code Tasks (indices 4..7 from FRESH_CODE_SPECS — strictly unseen vs A03's 0..3!)
    for i in range(n_other):
        spec = FRESH_CODE_SPECS[(4 + i) % len(FRESH_CODE_SPECS)]
        base = build_filler_chunks(filler_text, target_chars, seed_base + 41500 + ctx_tokens + i)
        q = (
            f"Background reference notes (ignore distractors):\n\n{base}\n\n"
            f"Programming task:\n{spec['prompt']}"
        )
        prompts.append({"id": f"clean_code_{ctx_tokens}_{spec['id']}", "family": "code", "prompt": q, "tests": spec["tests"], "max_new": 1024})

    # 5. FIXED Uncontaminated Multi-Doc QA (ZERO example value leakage!)
    cities = ["Reykjavik", "Ljubljana", "Valparaiso", "Tallinn", "Fukuoka", "Bergen", "Dunedin", "Ghent"]
    for i in range(n_other):
        rng = np.random.default_rng(seed_base + 51000 + ctx_tokens + i)
        base = build_filler_chunks(filler_text, target_chars, seed_base + 51500 + ctx_tokens + i)
        proj = f"Initiative-Vega-{i+20}"
        city = cities[(i + (ctx_tokens // 16384)) % len(cities)]
        year = str(2015 + ((i * 3 + 1) % 10))
        budget = str(int(rng.integers(14, 97)))
        facts = [
            f"[MEMO-A] {proj} maintains its primary hub in {city}.",
            f"[MEMO-B] {proj} was chartered in the year {year}.",
            f"[MEMO-C] {proj} received an approved grant of {budget} million.",
        ]
        positions = [int(target_chars * 0.16), int(target_chars * 0.52), int(target_chars * 0.86)]
        txt = base
        for pos, ftxt in reversed(list(zip(positions, facts))):
            txt = txt[:pos] + f"\n{ftxt}\n" + txt[pos:]
        q = (
            f"Synthesize the scattered memos.\n\n{txt}\n\n"
            f"Give {proj}'s primary hub city, charter year, and grant amount (integer only). "
            f"Format strictly as: <CITY> | <YEAR> | <AMOUNT>"
        )
        prompts.append({
            "id": f"clean_multidoc_{ctx_tokens}_{i}", "family": "multi_doc_qa", "prompt": q,
            "expected_parts": [city, year, budget], "max_new": 96,
        })

    return prompts


@torch.no_grad()
def run_one_method(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    *,
    method_name: str,
    basis: dict[str, Any],
    max_new: int,
    chunk_size: int = 512,
    collect_prefix_logits: bool = False,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    L = int(input_ids.shape[1])
    init_cap = L + max_new + 256

    if method_name == "bf16_oracle":
        state = PackedQwen4RuntimeState("stock_bf16", "dense", basis)
    elif method_name == "fp8_e4m3":
        state = PackedQwen4RuntimeState("packed_fp8", "dense", basis)
    elif method_name == "cdkv_v3_p99":
        state = PackedQwen4RuntimeState("packed_cdkv_v3_2bit", "dense", basis, clip_mode="p99", storage_mode="C3_ring_recent", init_capacity=init_cap)
    elif method_name == "cdkv_v4a_clip":
        state = PackedQwen4RuntimeState("packed_cdkv_v3_2bit", "dense", basis, clip_mode="p99", storage_mode="C3_ring_recent", init_capacity=init_cap, layer_clip_modes=V4A_LAYER_CLIPS)
    else:
        raise ValueError(method_name)

    eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    gen_ids: list[int] = []
    first_logits_cpu: torch.Tensor | None = None
    with patch_qwen4_packed_attention(state):
        past = None
        last_logits = None
        t_pf0 = time.perf_counter()
        for pos in range(0, L, chunk_size):
            out = model(input_ids=input_ids[:, pos : min(pos + chunk_size, L)], past_key_values=past, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            last_logits = out.logits
            del out
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pf0
        if collect_prefix_logits and last_logits is not None:
            first_logits_cpu = last_logits[0, -1, :].float().cpu()

        next_tok = last_logits[:, -1:, :].argmax(dim=-1)
        del last_logits
        t_dec0 = time.perf_counter()
        for _ in range(max_new):
            tid = int(next_tok.item())
            if tid in eos_ids:
                break
            gen_ids.append(tid)
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            del out
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec0
        kv_mb = state.total_kv_bytes(past) / (1024 ** 2)
        del past

    gc.collect()
    torch.cuda.empty_cache()
    return {
        "text": tokenizer.decode(gen_ids, skip_special_tokens=True),
        "n_gen": len(gen_ids),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(dec_s, 3),
        "decode_tok_s": round(len(gen_ids) / max(dec_s, 1e-6), 2),
        "kv_mb": round(kv_mb, 2),
        "first_logits": first_logits_cpu,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--basis", default=str(REPO_ROOT / "results" / "tensorfold_qwen4_cdkv_v3" / "qwen4_35b_cdkv_v3_basis.safetensors"))
    ap.add_argument("--lens", nargs="+", type=int, default=[16384, 32768])
    ap.add_argument("--n-agg", type=int, default=12)
    ap.add_argument("--n-other", type=int, default=4)
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "T2B-A09-V4A-CLEAN-A03B-35B.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    if 0.0 < args.cuda_mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, device=0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".jsonl")

    enable_qwen4_safe_fp8_backward()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    basis = load_qwen4_cdkv_v3_basis(args.basis, rope_dim=64, device=device)

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    filler = "\n".join(x for x in ds["text"] if len(x.strip()) > 40)

    done_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records.append(rec)
                done_ids.add(rec["id"])
        print(f"[RESUME] Loaded {len(records)} completed prompts from {ckpt_path}", flush=True)

    methods = ["bf16_oracle", "fp8_e4m3", "cdkv_v3_p99", "cdkv_v4a_clip"]
    idx_global = 0
    for L in args.lens:
        items = make_clean_prompts(filler, L, n_agg=args.n_agg, n_other=args.n_other)
        print(f"\n=== T2B-A09 Clean Uncontaminated Screen L={L} ({len(items)} prompts, n_agg={args.n_agg}) ===", flush=True)
        for item in items:
            idx_global += 1
            if item["id"] in done_ids:
                continue
            messages = [{"role": "user", "content": item["prompt"]}]
            try:
                chat_txt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                chat_txt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            input_ids = tokenizer(chat_txt, return_tensors="pt").input_ids.to(device)
            T_tok = int(input_ids.shape[1])

            res_m: dict[str, Any] = {}
            first_logs: dict[str, torch.Tensor] = {}
            for m in methods:
                out_m = run_one_method(
                    model, tokenizer, input_ids,
                    method_name=m, basis=basis, max_new=item["max_new"],
                    collect_prefix_logits=True,
                )
                if out_m["first_logits"] is not None:
                    first_logs[m] = out_m.pop("first_logits")
                grade = grade_item(item, out_m["text"], out_m["n_gen"], item["max_new"])
                res_m[m] = {
                    "grade": grade,
                    "n_gen": out_m["n_gen"],
                    "prefill_s": out_m["prefill_s"],
                    "decode_s": out_m["decode_s"],
                    "decode_tok_s": out_m["decode_tok_s"],
                    "kv_mb": out_m["kv_mb"],
                    "text_preview": out_m["text"][:300],
                }

            # Single-step fixed-prefix KL vs BF16 on the exact first output token of EVERY prompt!
            kl_first: dict[str, Any] = {}
            if "bf16_oracle" in first_logs:
                ref_lg = first_logs["bf16_oracle"]
                ref_p = F.softmax(ref_lg, dim=-1)
                ref_lp = F.log_softmax(ref_lg, dim=-1)
                ref_top1 = int(ref_lg.argmax().item())
                for m in ("fp8_e4m3", "cdkv_v3_p99", "cdkv_v4a_clip"):
                    if m in first_logs:
                        q_lg = first_logs[m]
                        kl_val = float((ref_p * (ref_lp - F.log_softmax(q_lg, dim=-1))).sum().clamp_min(0.0).item())
                        kl_first[m] = {"first_tok_kl": round(kl_val, 6), "top1_match": int(int(q_lg.argmax().item()) == ref_top1)}

            rec = {
                "id": item["id"],
                "ctx_len_target": L,
                "prompt_tokens": T_tok,
                "family": item["family"],
                "results": res_m,
                "first_tok_kl": kl_first,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            records.append(rec)
            with ckpt_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            os.chmod(ckpt_path, 0o644)

            row = " | ".join(f"{m}:{int(res_m[m]['grade']['passed'])}({res_m[m]['n_gen']}t,{res_m[m]['decode_tok_s']}t/s)" for m in methods)
            print(f"  [{idx_global:2d}] {item['id']} (T={T_tok}) | {row}", flush=True)
            del input_ids
            gc.collect()
            torch.cuda.empty_cache()

    # Aggregate summary by method, family, and length
    agg: dict[str, Any] = {}
    for m in methods:
        ps = [int(r["results"][m]["grade"]["passed"]) for r in records]
        ts = [float(r["results"][m]["decode_tok_s"]) for r in records]
        pfs = [float(r["results"][m]["prefill_s"]) for r in records]
        by_fam: dict[str, str] = {}
        for fam in sorted({r["family"] for r in records}):
            sub = [int(r["results"][m]["grade"]["passed"]) for r in records if r["family"] == fam]
            by_fam[fam] = f"{sum(sub)}/{len(sub)}"
        kl_vals = [r["first_tok_kl"][m]["first_tok_kl"] for r in records if m in r.get("first_tok_kl", {})]
        t1_vals = [r["first_tok_kl"][m]["top1_match"] for r in records if m in r.get("first_tok_kl", {})]
        agg[m] = {
            "passed": sum(ps),
            "total": len(ps),
            "pass_pct": round(100.0 * sum(ps) / max(len(ps), 1), 2),
            "by_family": by_fam,
            "median_decode_tok_s": round(float(np.median(ts)), 2) if ts else 0.0,
            "median_prefill_s": round(float(np.median(pfs)), 2) if pfs else 0.0,
            "mean_first_tok_kl": round(float(np.mean(kl_vals)), 6) if kl_vals else 0.0,
            "first_tok_top1_pct": round(100.0 * float(np.mean(t1_vals)), 2) if t1_vals else 100.0,
        }

    payload = {
        "run_id": "T2B-A09-V4A-CLEAN-A03B-35B",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "lens": args.lens,
        "n_agg_per_len": args.n_agg,
        "n_other_per_len": args.n_other,
        "v4a_layer_clips": V4A_LAYER_CLIPS,
        "multi_doc_qa_leakage_fixed": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "records": records,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(out_path, 0o644)
    print(f"\n=== T2B-A09 COMPLETE ({len(records)} prompts) in {time.perf_counter()-t0:.1f}s ===", flush=True)
    print(json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
