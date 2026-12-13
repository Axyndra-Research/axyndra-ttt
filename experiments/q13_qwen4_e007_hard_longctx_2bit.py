"""Q13-QWEN4-E007: Gate 1 — Hard Long-Context Task Quality (16K-64K) on `Qwen/Qwen4-35B-A3B-FP8`.

Evaluates Ash Hart's (TensorFold) Gate 1 beyond single-needle passkey NIAH using our pre-calibrated
frozen `results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors` (ZERO recalibration!),
comparing 5 matched KV cache methods on identical greedy prompts & identical prefilled caches:
  1. `bf16_oracle`      : Stock BF16 KV (16.0 bpp)
  2. `fp8_e4m3`         : Stock FP8 E4M3 KV (8.0625 bpp, per-token/per-head dynamic absmax scaling)
  3. `2b_kivi`          : 2-bit per-channel KIVI (n_levels=4, sink=4, recent_window=128, group=128)
  4. `2b_cdkv_v3_a085`  : 2-bit CD-KV v3 (rope_split=True, r=16, clip=alpha_085, sink=4, recent=128)
  5. `2b_cdkv_v3_p99`   : 2-bit CD-KV v3 (rope_split=True, r=16, clip=p99, sink=4, recent=128)

Task families at 16K, 32K, and 64K tokens (WikiText-2 TEST unseen prose distractors):
  1. Multi-Needle Retrieval (`MK-NIAH`): 4 distinct key-value needles distributed at 15/40/65/88%, all 4 queried together.
  2. RULER-Style Multi-Hop Variable Tracking (`VT`): 5-variable assignment chain + 2 distractor chains across 16K-64K.
  3. Long-Document Multi-Fact QA & Aggregation (`AGG-QA`): 6 scattered structured audit records; count + sum + argmax.
  4. Open-Ended 256-512 Token Generation Diff (`Code + Reasoning`): Context-grounded Python coding (executed against hidden
     unit tests) + multi-step STEM reasoning (`reasoning_effort="low"`), reporting exact token match rate, first-divergence
     token index, SequenceMatcher similarity, and final-answer / unit-test equivalence vs BF16 & FP8 KV.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from experiments.q13_qwen4_e001_gonogo_pilot import chunked_prefill_qwen4
from src.ttt_minsr.qwen4_adapter import (
    clone_and_compress_qwen4_cache_fp8,
    clone_and_compress_qwen4_cache_v3,
    enable_qwen4_safe_fp8_backward,
    load_qwen4_cdkv_v3_basis,
)

METHODS_E007: list[tuple[str, dict[str, Any]]] = [
    ("bf16_oracle", {"kind": "bf16"}),
    ("fp8_e4m3", {"kind": "fp8"}),
    ("2b_kivi", {"kind": "v3", "n_levels": 4, "rope_split": False, "rank_k": 0, "rank_v": 0, "clip_mode": "minmax", "recent_window": 128}),
    ("2b_cdkv_v3_a085", {"kind": "v3", "n_levels": 4, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "alpha_085", "recent_window": 128}),
    ("2b_cdkv_v3_p99", {"kind": "v3", "n_levels": 4, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "p99", "recent_window": 128}),
]


@torch.no_grad()
def _compress_cache(base_pkv: Any, basis: dict[str, Any], cfg: dict[str, Any]) -> tuple[Any, float]:
    kind = cfg["kind"]
    if kind == "bf16":
        import copy
        return copy.deepcopy(base_pkv), 16.0
    if kind == "fp8":
        return clone_and_compress_qwen4_cache_fp8(base_pkv)
    return clone_and_compress_qwen4_cache_v3(
        base_pkv,
        basis,
        n_levels=cfg["n_levels"],
        rope_split=cfg["rope_split"],
        rank_k=cfg["rank_k"],
        rank_v=cfg["rank_v"],
        clip_mode=cfg["clip_mode"],
        sink_tokens=4,
        recent_window=cfg["recent_window"],
        group_size=128,
    )


def get_chat_wrapper_ids(tokenizer: Any, reasoning_effort: str = "off") -> tuple[list[int], list[int]]:
    marker = "___E007_SPLIT_MARKER___"
    wrapped = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}],
        tools=[],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
        reasoning_effort=reasoning_effort,
    )["input_ids"][0].tolist()
    marker_ids = tokenizer.encode(marker, add_special_tokens=False)
    m_pos = next(
        (i for i in range(len(wrapped) - len(marker_ids) + 1) if wrapped[i : i + len(marker_ids)] == marker_ids),
        0,
    )
    return wrapped[:m_pos], wrapped[m_pos + len(marker_ids) :]


def build_interleaved_context(
    tokenizer: Any,
    pool: list[int],
    inserts: list[tuple[float, str]],
    query_text: str,
    target_len: int,
    seed_offset: int,
    reasoning_effort: str = "off",
) -> tuple[list[int], list[int]]:
    """Build `[chat_prefix + distractors_with_inserts]` and `[query + chat_suffix]` totaling ~target_len."""
    prefix_ids, suffix_ids = get_chat_wrapper_ids(tokenizer, reasoning_effort=reasoning_effort)
    q_ids = tokenizer.encode(query_text, add_special_tokens=False) + suffix_ids
    ins_encoded = [(frac, tokenizer.encode(txt, add_special_tokens=False)) for frac, txt in sorted(inserts)]
    total_ins = sum(len(x) for _, x in ins_encoded)
    n_fill = max(512, target_len - len(prefix_ids) - len(q_ids) - total_ins - 4)

    while len(pool) < n_fill + seed_offset + 4096:
        pool = pool + pool
    f_chunk = pool[seed_offset : seed_offset + n_fill]

    ctx: list[int] = list(prefix_ids)
    prev_cut = 0
    for frac, tok_ids in ins_encoded:
        cut = min(len(f_chunk), max(prev_cut, int(round(frac * len(f_chunk)))))
        ctx.extend(f_chunk[prev_cut:cut])
        ctx.extend(tok_ids)
        prev_cut = cut
    ctx.extend(f_chunk[prev_cut:])
    return ctx, q_ids


@torch.no_grad()
def greedy_decode_with_cache(
    model: Any,
    tokenizer: Any,
    c_pkv: Any,
    q_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[list[int], str]:
    out_q = model(input_ids=q_ids, past_key_values=c_pkv, use_cache=True)
    next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
    gen_ids = [int(next_tok.item())]
    pkv_cur = out_q.past_key_values
    eos_ids = {tokenizer.eos_token_id}
    if hasattr(model.config, "eos_token_id"):
        e = model.config.eos_token_id
        if isinstance(e, list):
            eos_ids.update(e)
        elif isinstance(e, int):
            eos_ids.add(e)
    for _ in range(max_new_tokens - 1):
        if gen_ids[-1] in eos_ids:
            break
        out_s = model(input_ids=next_tok, past_key_values=pkv_cur, use_cache=True)
        next_tok = out_s.logits[:, -1:, :].argmax(dim=-1)
        gen_ids.append(int(next_tok.item()))
        pkv_cur = out_s.past_key_values
    del out_q, pkv_cur
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return gen_ids, text


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    m_open = re.search(r"```(?:python)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    return text.strip()


def run_code_unit_tests(code: str, test_harness: str) -> tuple[bool, str]:
    full_src = f"{code}\n\n{test_harness}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        tmp_path = tf.name
    try:
        res = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=8)
        ok = res.returncode == 0
        msg = (res.stdout + res.stderr).strip()[:240]
        return ok, msg
    except Exception as e:
        return False, f"exec_error: {e}"
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def compute_token_diff(ref_ids: list[int], cand_ids: list[int]) -> dict[str, Any]:
    n_min = min(len(ref_ids), len(cand_ids))
    n_max = max(len(ref_ids), len(cand_ids), 1)
    first_div = -1
    for i in range(n_min):
        if ref_ids[i] != cand_ids[i]:
            first_div = i
            break
    if first_div == -1 and len(ref_ids) != len(cand_ids):
        first_div = n_min
    pos_matches = sum(1 for i in range(n_min) if ref_ids[i] == cand_ids[i])
    exact_tok_match = pos_matches / float(n_max)
    seq_sim = difflib.SequenceMatcher(a=ref_ids, b=cand_ids, autojunk=False).ratio()
    return {
        "ref_len": len(ref_ids),
        "cand_len": len(cand_ids),
        "exact_token_match_rate": round(exact_tok_match, 4),
        "first_divergence_idx": first_div,
        "sequence_similarity": round(seq_sim, 4),
        "identical": first_div == -1,
    }


# ---------------------------------------------------------------------------
# Task Family Generators (deterministic, zero overlap with calibration data)
# ---------------------------------------------------------------------------

def build_mk_niah_prompts(target_len: int, n_prompts: int = 3) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20261212 + target_len + 101)
    vault_sets = [
        ["ORION", "VEGA", "LYRA", "CYGNUS"],
        ["DRACO", "HYDRA", "CETUS", "AQUILA"],
        ["PERSEUS", "PHOENIX", "TAURUS", "CORVUS"],
    ]
    fracs = [0.15, 0.40, 0.65, 0.88]
    prompts = []
    for p_idx in range(n_prompts):
        names = vault_sets[p_idx % len(vault_sets)]
        codes = [str(int(rng.integers(100000, 999999))) for _ in range(4)]
        inserts = [
            (fracs[i], f"\n\n[CATALOG ENTRY #{p_idx + 1}.{i + 1}] The catalog reference number for Exhibit {names[i]} is {codes[i]}. Remember this exact 6-digit number.\n\n")
            for i in range(4)
        ]
        query = (
            f"\n\nQuestion: List the exact 6-digit catalog reference numbers for all four exhibits "
            f"({', '.join(names)}) in that exact order, formatted as `NAME: NUMBER` one per line."
        )
        prompts.append({
            "prompt_id": f"mkniah_{target_len}_{p_idx}",
            "inserts": inserts,
            "query": query,
            "gold": dict(zip(names, codes)),
            "max_new_tokens": 64,
            "reasoning_effort": "off",
        })
    return prompts


def score_mk_niah(pred: str, gold: dict[str, str]) -> dict[str, Any]:
    hits = 0
    per_needle = {}
    for name, code in gold.items():
        ok = code in pred
        per_needle[name] = ok
        hits += int(ok)
    return {"exact_match": hits == len(gold), "recall": hits / float(len(gold)), "hits": hits, "total": len(gold), "per_needle": per_needle}


def build_vt_prompts(target_len: int, n_prompts: int = 3) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20261212 + target_len + 202)
    prompts = []
    for p_idx in range(n_prompts):
        target_val = str(int(rng.integers(10000, 99999)))
        d1_val = str(int(rng.integers(10000, 99999)))
        d2_val = str(int(rng.integers(10000, 99999)))
        while d1_val == target_val:
            d1_val = str(int(rng.integers(10000, 99999)))
        while d2_val in (target_val, d1_val):
            d2_val = str(int(rng.integers(10000, 99999)))

        tag = ["ALPHA", "BETA", "GAMMA"][p_idx % 3]
        chain = [f"{tag}_V0", f"{tag}_V1", f"{tag}_V2", f"{tag}_V3", f"{tag}_V4"]
        d1 = [f"AUX_P{p_idx}0", f"AUX_P{p_idx}1", f"AUX_P{p_idx}2"]
        d2 = [f"TMP_Q{p_idx}0", f"TMP_Q{p_idx}1", f"TMP_Q{p_idx}2"]

        inserts = [
            (0.09, f"\n\n[ASSIGNMENT] VAR {d1[0]} = {d1_val}.\n\n"),
            (0.16, f"\n\n[ASSIGNMENT] VAR {chain[0]} = {target_val}.\n\n"),
            (0.24, f"\n\n[ASSIGNMENT] VAR {d2[0]} = {d2_val}.\n\n"),
            (0.34, f"\n\n[ASSIGNMENT] VAR {chain[1]} = VAR {chain[0]}.\n\n"),
            (0.45, f"\n\n[ASSIGNMENT] VAR {d1[1]} = VAR {d1[0]}.\n\n"),
            (0.56, f"\n\n[ASSIGNMENT] VAR {chain[2]} = VAR {chain[1]}.\n\n"),
            (0.65, f"\n\n[ASSIGNMENT] VAR {d2[1]} = VAR {d2[0]}.\n\n"),
            (0.74, f"\n\n[ASSIGNMENT] VAR {chain[3]} = VAR {chain[2]}.\n\n"),
            (0.82, f"\n\n[ASSIGNMENT] VAR {d1[2]} = VAR {d1[1]}.\n\n"),
            (0.90, f"\n\n[ASSIGNMENT] VAR {chain[4]} = VAR {chain[3]}.\n\n"),
        ]
        query = (
            f"\n\nQuestion: Trace the variable assignment chain in the text above starting from `{chain[0]}`.\n"
            f"1) What is the exact final numeric value of `{chain[-1]}`?\n"
            f"2) List all 5 variable names in the assignment chain holding that same value.\n"
            f"Format your answer concisely as:\nVALUE: <number>\nVARS: <comma-separated variable names>"
        )
        prompts.append({
            "prompt_id": f"vt_{target_len}_{p_idx}",
            "inserts": inserts,
            "query": query,
            "gold": {"value": target_val, "chain": chain},
            "max_new_tokens": 96,
            "reasoning_effort": "off",
        })
    return prompts


def score_vt(pred: str, gold: dict[str, Any]) -> dict[str, Any]:
    val_ok = gold["value"] in pred
    vars_found = [v for v in gold["chain"] if v in pred]
    var_recall = len(vars_found) / float(len(gold["chain"]))
    return {
        "value_exact": val_ok,
        "var_recall": round(var_recall, 4),
        "exact_match": bool(val_ok and len(vars_found) == len(gold["chain"])),
    }


def build_agg_qa_prompts(target_len: int, n_prompts: int = 3) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20261212 + target_len + 303)
    fracs = [0.10, 0.25, 0.42, 0.58, 0.74, 0.89]
    regions = ["NORTH", "SOUTH"]
    prompts = []
    for p_idx in range(n_prompts):
        target_reg = regions[p_idx % 2]
        records = []
        # Guarantee 3 or 4 records in target_reg with PASS so aggregation is always non-trivial
        n_match = 3 + (p_idx % 2)
        flags = [True] * n_match + [False] * (6 - n_match)
        rng.shuffle(flags)
        vals = rng.choice(np.arange(17, 98), size=6, replace=False).tolist()
        inserts = []
        for i in range(6):
            st_id = f"ST-{p_idx + 1}{i + 1:02d}"
            if flags[i]:
                reg, status = target_reg, "PASS"
            else:
                if i % 2 == 0:
                    reg, status = target_reg, "FAIL"
                else:
                    reg, status = ("SOUTH" if target_reg == "NORTH" else "NORTH"), "PASS"
            score = int(vals[i])
            records.append({"station": st_id, "region": reg, "status": status, "metric": score})
            inserts.append((
                fracs[i],
                f"\n\n[TELEMETRY RECORD] Station={st_id} | Region={reg} | Status={status} | OutputUnits={score}.\n\n",
            ))
        matched = [r for r in records if r["region"] == target_reg and r["status"] == "PASS"]
        gold_count = len(matched)
        gold_sum = sum(r["metric"] for r in matched)
        gold_max_station = max(matched, key=lambda r: r["metric"])["station"]
        query = (
            f"\n\nQuestion: Across all 6 [TELEMETRY RECORD] entries scattered in the document above, "
            f"filter strictly for records with `Region={target_reg}` AND `Status=PASS`.\n"
            f"Compute:\n"
            f"1) COUNT: exact number of matching records\n"
            f"2) SUM: exact sum of `OutputUnits` across only those matching records\n"
            f"3) TOP_STATION: the Station ID among those matching records with the highest `OutputUnits`\n"
            f"Output ONLY these three lines (no markdown tables or extra prose):\nCOUNT: <int>\nSUM: <int>\nTOP_STATION: <id>"
        )
        prompts.append({
            "prompt_id": f"aggqa_{target_len}_{p_idx}",
            "inserts": inserts,
            "query": query,
            "gold": {"count": gold_count, "sum": gold_sum, "top_station": gold_max_station, "matched": matched},
            "max_new_tokens": 256,
            "reasoning_effort": "off",
        })
    return prompts


def score_agg_qa(pred: str, gold: dict[str, Any]) -> dict[str, Any]:
    clean = pred.replace("**", "").replace("`", "")
    m_cnt = re.search(r"COUNT\s*[:=]\s*(\d+)", clean, re.IGNORECASE)
    m_sum = re.search(r"SUM\s*[:=]\s*(\d+)", clean, re.IGNORECASE)
    m_top = re.search(r"TOP_STATION\s*[:=]\s*(ST-\d+)", clean, re.IGNORECASE)
    cnt_ok = (m_cnt is not None and int(m_cnt.group(1)) == gold["count"])
    sum_ok = (m_sum is not None and int(m_sum.group(1)) == gold["sum"])
    top_ok = (m_top is not None and m_top.group(1).upper() == gold["top_station"].upper())
    sub_acc = (int(cnt_ok) + int(sum_ok) + int(top_ok)) / 3.0
    return {
        "count_ok": cnt_ok,
        "sum_ok": sum_ok,
        "top_ok": top_ok,
        "sub_score": round(sub_acc, 4),
        "exact_match": bool(cnt_ok and sum_ok and top_ok),
    }


def build_open_gen_prompts(target_len: int) -> list[dict[str, Any]]:
    """Build 2 context-grounded 256-512 tok open-ended generation prompts (1 Code + 1 Reasoning) per length."""
    # Variant constants vary cleanly by target_len so each length is a fresh problem
    scale_idx = {16384: 0, 32768: 1, 65536: 2}.get(target_len, 0)

    # 1) Code generation prompt with 3 scattered specification clauses inside 16K-64K prose
    tax_pcts = [8, 12, 15]
    cap_vals = [500, 750, 600]
    disc_thresholds = [200, 300, 250]
    disc_pcts = [10, 15, 20]
    tax_p = tax_pcts[scale_idx]
    cap_v = cap_vals[scale_idx]
    d_thr = disc_thresholds[scale_idx]
    d_pct = disc_pcts[scale_idx]

    code_inserts = [
        (0.18, f"\n\n[SPEC CLAUSE A] In `compute_invoice_totals(items)`: each item is a dict `{{\"sku\": str, \"qty\": int, \"unit_price\": float, \"exempt\": bool}}`. Ignore any item with `qty <= 0` or `unit_price < 0`. Compute `subtotal = sum(qty * unit_price)`.\n\n"),
        (0.52, f"\n\n[SPEC CLAUSE B] Bulk discount rule: if `subtotal >= {d_thr}`, apply a `{d_pct}%` discount ONLY to non-exempt items' line totals before tax; otherwise discount is `0.0`.\n\n"),
        (0.84, f"\n\n[SPEC CLAUSE C] Tax rule: apply `{tax_p}%` tax strictly to the post-discount total of non-exempt items (exempt items have 0 tax). Finally, cap the grand total at `{cap_v}.0` and return a dict `{{\"subtotal\": round(subtotal, 2), \"discount\": round(discount, 2), \"tax\": round(tax, 2), \"total\": round(total, 2)}}`.\n\n"),
    ]
    code_query = (
        "\n\nTask: Write a clean, complete Python 3 implementation of `compute_invoice_totals(items)` "
        "strictly following ALL THREE specification clauses ([SPEC CLAUSE A], [SPEC CLAUSE B], [SPEC CLAUSE C]) "
        "embedded in the document above. Include type hints, a concise docstring, and helper validation, "
        "with NO `if __name__ == '__main__'` test block (aim for ~250-380 tokens). Return the code inside a single ```python ... ``` fence."
    )
    code_test = f"""
def _ref(items):
    valid = [it for it in items if it["qty"] > 0 and it["unit_price"] >= 0]
    sub = sum(it["qty"] * it["unit_price"] for it in valid)
    non_ex = sum(it["qty"] * it["unit_price"] for it in valid if not it["exempt"])
    ex = sum(it["qty"] * it["unit_price"] for it in valid if it["exempt"])
    disc = non_ex * ({d_pct} / 100.0) if sub >= {d_thr} else 0.0
    taxable = non_ex - disc
    tax = taxable * ({tax_p} / 100.0)
    tot = min(ex + taxable + tax, float({cap_v}))
    return {{"subtotal": round(sub, 2), "discount": round(disc, 2), "tax": round(tax, 2), "total": round(tot, 2)}}

cases = [
    [{{"sku": "A", "qty": 2, "unit_price": 50.0, "exempt": False}}, {{"sku": "B", "qty": 1, "unit_price": 40.0, "exempt": True}}],
    [{{"sku": "A", "qty": 4, "unit_price": 80.0, "exempt": False}}, {{"sku": "B", "qty": 2, "unit_price": 30.0, "exempt": True}}, {{"sku": "C", "qty": 0, "unit_price": 999.0, "exempt": False}}],
    [{{"sku": "X", "qty": 10, "unit_price": 90.0, "exempt": False}}, {{"sku": "Y", "qty": -2, "unit_price": 10.0, "exempt": False}}],
]
for idx, c in enumerate(cases):
    got = compute_invoice_totals(c)
    exp = _ref(c)
    assert got == exp, f"Case {{idx}} mismatch: got={{got}} vs exp={{exp}}"
print("ALL_CODE_TESTS_PASSED")
"""

    # 2) Multi-step STEM/math reasoning prompt with 3 scattered physical parameters inside 16K-64K prose
    masses = [4, 6, 8]
    v0s = [15, 20, 25]
    frictions = [2, 3, 5]
    dists = [10, 12, 15]
    m = masses[scale_idx]
    v0 = v0s[scale_idx]
    f_drag = frictions[scale_idx]
    d_len = dists[scale_idx]
    # Initial KE = 0.5 * m * v0^2; work done by constant opposing force F_drag over distance d_len = F_drag * d_len
    # Final KE = KE0 - F_drag * d_len (all integer exact!)
    ke0 = (m * v0 * v0) // 2
    work_loss = f_drag * d_len
    ke_final = ke0 - work_loss

    reason_inserts = [
        (0.20, f"\n\n[EXPERIMENT PARAMETER 1] The test sled has exact mass `m = {m} kg`.\n\n"),
        (0.55, f"\n\n[EXPERIMENT PARAMETER 2] The sled enters the track with initial horizontal speed `v_0 = {v0} m/s`.\n\n"),
        (0.85, f"\n\n[EXPERIMENT PARAMETER 3] Along a flat track of length `d = {d_len} m`, a constant opposing drag force `F_drag = {f_drag} N` acts on the sled.\n\n"),
    ]
    reason_query = (
        "\n\nQuestion: Using the three [EXPERIMENT PARAMETER] values scattered in the document above, "
        "derive step by step:\n"
        "1) Initial kinetic energy `KE_0` (in Joules)\n"
        "2) Energy dissipated by drag `W_drag` over distance `d` (in Joules)\n"
        "3) Final kinetic energy `KE_final` at the end of the track (in Joules)\n"
        "Keep the derivation clear and concise (skip any optional extra checks) and end immediately with `FINAL_KE: <integer>`."
    )

    return [
        {
            "prompt_id": f"opencode_{target_len}",
            "subtype": "code",
            "inserts": code_inserts,
            "query": code_query,
            "test_harness": code_test,
            "max_new_tokens": 512,
            "reasoning_effort": "off",
        },
        {
            "prompt_id": f"openreason_{target_len}",
            "subtype": "reasoning",
            "inserts": reason_inserts,
            "query": reason_query,
            "gold_ke_final": ke_final,
            "max_new_tokens": 512,
            "reasoning_effort": "low",
        },
    ]


def score_open_gen(prompt: dict[str, Any], pred_text: str) -> dict[str, Any]:
    if prompt["subtype"] == "code":
        code = extract_python_code(pred_text)
        ok, msg = run_code_unit_tests(code, prompt["test_harness"])
        return {"passed": ok, "detail": msg}
    clean = pred_text.replace("**", "").replace("`", "")
    m = re.search(r"FINAL_KE\s*[:=]\s*(\d+(?:\.0+)?)", clean, re.IGNORECASE)
    if not m:
        m = re.search(r"KE_\{?final\}?\s*=\s*[^=\n]*?(\d+)\s*(?:\\?\\s*\\text\{J\}|J)", pred_text, re.IGNORECASE)
    got = int(float(m.group(1))) if m else None
    return {"passed": got == prompt["gold_ke_final"], "got": got, "gold": prompt["gold_ke_final"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--basis", default=str(REPO_ROOT / "results" / "tensorfold_qwen4_cdkv_v3" / "qwen4_35b_cdkv_v3_basis.safetensors"))
    ap.add_argument("--lengths", nargs="+", type=int, default=[16384, 32768, 65536])
    ap.add_argument("--n-per-family", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E007-HARD-LONGCTX-2BIT.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== Q13-QWEN4-E007: Gate 1 Hard Long-Context 2-bit CD-KV v3 ({args.lengths}) on {gpu_name} ===", flush=True)

    enable_qwen4_safe_fp8_backward()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
    basis = load_qwen4_cdkv_v3_basis(args.basis, rope_dim=64, device=device)
    print(f"Loaded {args.model} ({base_vram:.2f} GiB) + frozen basis {args.basis} (ZERO recalibration, {len(basis['key'])} QSA layers)", flush=True)

    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    test_ids = tokenizer.encode("\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)

    payload: dict[str, Any] = {
        "experiment_id": "Q13-QWEN4-E007-HARD-LONGCTX-2BIT",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "basis_file": str(args.basis),
        "gpu_name": gpu_name,
        "base_vram_gib": base_vram,
        "methods": [m for m, _ in METHODS_E007],
        "lengths": args.lengths,
        "by_length": {},
    }
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        payload["by_length"] = prev.get("by_length", {})

    for L in args.lengths:
        key_L = f"ctx_{L}"
        if key_L in payload["by_length"] and payload["by_length"][key_L].get("complete"):
            print(f"Skipping completed {key_L}.", flush=True)
            continue

        len_rec: dict[str, Any] = {
            "mk_niah": [],
            "variable_tracking": [],
            "agg_qa": [],
            "open_gen_diff": [],
            "complete": False,
        }

        # --- Family 1: MK-NIAH ---
        print(f"\n--- [{key_L}] Family 1: Multi-Needle Retrieval (MK-NIAH, 4 needles) ---", flush=True)
        for p_idx, pr in enumerate(build_mk_niah_prompts(L, n_prompts=args.n_per_family)):
            ctx_list, q_list = build_interleaved_context(
                tokenizer, test_ids, pr["inserts"], pr["query"], L, seed_offset=1000 + p_idx * 7919, reasoning_effort=pr["reasoning_effort"]
            )
            ctx_t = torch.tensor([ctx_list], dtype=torch.long, device=device)
            q_t = torch.tensor([q_list], dtype=torch.long, device=device)
            base_pkv = chunked_prefill_qwen4(model, ctx_t, chunk_size=1024)
            row = {"prompt_id": pr["prompt_id"], "ctx_tokens": len(ctx_list), "gold": pr["gold"], "results": {}}
            for lbl, cfg in METHODS_E007:
                c_pkv, eff_b = _compress_cache(base_pkv, basis, cfg)
                _, pred = greedy_decode_with_cache(model, tokenizer, c_pkv, q_t, pr["max_new_tokens"])
                sc = score_mk_niah(pred, pr["gold"])
                row["results"][lbl] = {**sc, "eff_bits": round(eff_b, 3), "pred": pred[:220]}
                del c_pkv
            del base_pkv
            torch.cuda.empty_cache()
            len_rec["mk_niah"].append(row)
            print(f"  {pr['prompt_id']}: " + " | ".join(f"{m}={row['results'][m]['hits']}/4" for m, _ in METHODS_E007), flush=True)

        # --- Family 2: RULER-style Variable Tracking ---
        print(f"\n--- [{key_L}] Family 2: RULER-Style Multi-Hop Variable Tracking (VT, 5-var chain) ---", flush=True)
        for p_idx, pr in enumerate(build_vt_prompts(L, n_prompts=args.n_per_family)):
            ctx_list, q_list = build_interleaved_context(
                tokenizer, test_ids, pr["inserts"], pr["query"], L, seed_offset=5000 + p_idx * 7919, reasoning_effort=pr["reasoning_effort"]
            )
            ctx_t = torch.tensor([ctx_list], dtype=torch.long, device=device)
            q_t = torch.tensor([q_list], dtype=torch.long, device=device)
            base_pkv = chunked_prefill_qwen4(model, ctx_t, chunk_size=1024)
            row = {"prompt_id": pr["prompt_id"], "ctx_tokens": len(ctx_list), "gold": pr["gold"], "results": {}}
            for lbl, cfg in METHODS_E007:
                c_pkv, eff_b = _compress_cache(base_pkv, basis, cfg)
                _, pred = greedy_decode_with_cache(model, tokenizer, c_pkv, q_t, pr["max_new_tokens"])
                sc = score_vt(pred, pr["gold"])
                row["results"][lbl] = {**sc, "eff_bits": round(eff_b, 3), "pred": pred[:220]}
                del c_pkv
            del base_pkv
            torch.cuda.empty_cache()
            len_rec["variable_tracking"].append(row)
            print(f"  {pr['prompt_id']}: " + " | ".join(f"{m}=val:{int(row['results'][m]['value_exact'])},var:{row['results'][m]['var_recall']:.2f}" for m, _ in METHODS_E007), flush=True)

        # --- Family 3: Multi-Fact Aggregation QA ---
        print(f"\n--- [{key_L}] Family 3: Long-Document Multi-Fact QA & Aggregation (AGG-QA) ---", flush=True)
        for p_idx, pr in enumerate(build_agg_qa_prompts(L, n_prompts=args.n_per_family)):
            ctx_list, q_list = build_interleaved_context(
                tokenizer, test_ids, pr["inserts"], pr["query"], L, seed_offset=9000 + p_idx * 7919, reasoning_effort=pr["reasoning_effort"]
            )
            ctx_t = torch.tensor([ctx_list], dtype=torch.long, device=device)
            q_t = torch.tensor([q_list], dtype=torch.long, device=device)
            base_pkv = chunked_prefill_qwen4(model, ctx_t, chunk_size=1024)
            row = {"prompt_id": pr["prompt_id"], "ctx_tokens": len(ctx_list), "gold": {k: v for k, v in pr["gold"].items() if k != "matched"}, "results": {}}
            for lbl, cfg in METHODS_E007:
                c_pkv, eff_b = _compress_cache(base_pkv, basis, cfg)
                _, pred = greedy_decode_with_cache(model, tokenizer, c_pkv, q_t, pr["max_new_tokens"])
                sc = score_agg_qa(pred, pr["gold"])
                row["results"][lbl] = {**sc, "eff_bits": round(eff_b, 3), "pred": pred[:240]}
                del c_pkv
            del base_pkv
            torch.cuda.empty_cache()
            len_rec["agg_qa"].append(row)
            print(f"  {pr['prompt_id']}: " + " | ".join(f"{m}={row['results'][m]['sub_score']:.2f}(EM:{int(row['results'][m]['exact_match'])})" for m, _ in METHODS_E007), flush=True)

        # --- Family 4: Open-Ended 256-512 Token Generation Diff (Code + Reasoning) ---
        print(f"\n--- [{key_L}] Family 4: Open-Ended 384-Token Generation Diff (Code + Reasoning) ---", flush=True)
        for p_idx, pr in enumerate(build_open_gen_prompts(L)):
            ctx_list, q_list = build_interleaved_context(
                tokenizer, test_ids, pr["inserts"], pr["query"], L, seed_offset=14000 + p_idx * 7919, reasoning_effort=pr["reasoning_effort"]
            )
            ctx_t = torch.tensor([ctx_list], dtype=torch.long, device=device)
            q_t = torch.tensor([q_list], dtype=torch.long, device=device)
            base_pkv = chunked_prefill_qwen4(model, ctx_t, chunk_size=1024)
            row: dict[str, Any] = {
                "prompt_id": pr["prompt_id"],
                "subtype": pr["subtype"],
                "ctx_tokens": len(ctx_list),
                "results": {},
            }
            tok_map: dict[str, list[int]] = {}
            for lbl, cfg in METHODS_E007:
                c_pkv, eff_b = _compress_cache(base_pkv, basis, cfg)
                gen_ids, pred_txt = greedy_decode_with_cache(model, tokenizer, c_pkv, q_t, pr["max_new_tokens"])
                tok_map[lbl] = gen_ids
                sc = score_open_gen(pr, pred_txt)
                row["results"][lbl] = {
                    **sc,
                    "n_gen_tokens": len(gen_ids),
                    "eff_bits": round(eff_b, 3),
                    "output_text": pred_txt,
                }
                del c_pkv
            del base_pkv
            torch.cuda.empty_cache()

            # Compute exact token diffs vs BF16 Oracle and vs FP8 E4M3
            ref_bf16 = tok_map["bf16_oracle"]
            ref_fp8 = tok_map["fp8_e4m3"]
            for lbl, _ in METHODS_E007:
                row["results"][lbl]["diff_vs_bf16"] = compute_token_diff(ref_bf16, tok_map[lbl])
                row["results"][lbl]["diff_vs_fp8"] = compute_token_diff(ref_fp8, tok_map[lbl])

            len_rec["open_gen_diff"].append(row)
            print(
                f"  {pr['prompt_id']} ({pr['subtype']}): "
                + " | ".join(
                    f"{m}=pass:{int(row['results'][m]['passed'])},tokMatch:{row['results'][m]['diff_vs_bf16']['exact_token_match_rate']:.2f},firstDiv:{row['results'][m]['diff_vs_bf16']['first_divergence_idx']}"
                    for m, _ in METHODS_E007
                ),
                flush=True,
            )

        len_rec["complete"] = True
        payload["by_length"][key_L] = len_rec
        payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Compute aggregate summary table across all lengths
    summary: dict[str, Any] = {}
    for lbl, _ in METHODS_E007:
        mk_em, mk_rec = [], []
        vt_em, vt_val, vt_rec = [], [], []
        ag_em, ag_sub = [], []
        og_pass, og_code_pass, og_reas_pass, og_tok_bf16, og_sim_bf16, og_fdiv_bf16, og_tok_fp8 = [], [], [], [], [], [], []
        bits_all = []
        for key_L, rec in payload["by_length"].items():
            for r in rec["mk_niah"]:
                v = r["results"][lbl]
                mk_em.append(float(v["exact_match"]))
                mk_rec.append(float(v["recall"]))
                bits_all.append(v["eff_bits"])
            for r in rec["variable_tracking"]:
                v = r["results"][lbl]
                vt_em.append(float(v["exact_match"]))
                vt_val.append(float(v["value_exact"]))
                vt_rec.append(float(v["var_recall"]))
            for r in rec["agg_qa"]:
                v = r["results"][lbl]
                ag_em.append(float(v["exact_match"]))
                ag_sub.append(float(v["sub_score"]))
            for r in rec["open_gen_diff"]:
                v = r["results"][lbl]
                og_pass.append(float(v["passed"]))
                if r["subtype"] == "code":
                    og_code_pass.append(float(v["passed"]))
                else:
                    og_reas_pass.append(float(v["passed"]))
                og_tok_bf16.append(v["diff_vs_bf16"]["exact_token_match_rate"])
                og_sim_bf16.append(v["diff_vs_bf16"]["sequence_similarity"])
                fdiv = v["diff_vs_bf16"]["first_divergence_idx"]
                og_fdiv_bf16.append(v["n_gen_tokens"] if fdiv == -1 else fdiv)
                og_tok_fp8.append(v["diff_vs_fp8"]["exact_token_match_rate"])
        summary[lbl] = {
            "mean_eff_bits": round(float(np.mean(bits_all)), 3) if bits_all else 0.0,
            "mk_niah_em_pct": round(100.0 * float(np.mean(mk_em)), 1),
            "mk_niah_recall_pct": round(100.0 * float(np.mean(mk_rec)), 1),
            "vt_em_pct": round(100.0 * float(np.mean(vt_em)), 1),
            "vt_val_pct": round(100.0 * float(np.mean(vt_val)), 1),
            "vt_var_recall_pct": round(100.0 * float(np.mean(vt_rec)), 1),
            "agg_qa_em_pct": round(100.0 * float(np.mean(ag_em)), 1),
            "agg_qa_sub_pct": round(100.0 * float(np.mean(ag_sub)), 1),
            "open_gen_pass_pct": round(100.0 * float(np.mean(og_pass)), 1),
            "open_gen_code_pass_pct": round(100.0 * float(np.mean(og_code_pass)), 1),
            "open_gen_reason_pass_pct": round(100.0 * float(np.mean(og_reas_pass)), 1),
            "open_gen_mean_tok_match_vs_bf16": round(float(np.mean(og_tok_bf16)), 4),
            "open_gen_mean_seq_sim_vs_bf16": round(float(np.mean(og_sim_bf16)), 4),
            "open_gen_mean_first_div_tok_vs_bf16": round(float(np.mean(og_fdiv_bf16)), 1),
            "open_gen_mean_tok_match_vs_fp8": round(float(np.mean(og_tok_fp8)), 4),
        }
    payload["summary"] = summary
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q13-QWEN4-E007 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== Q13-QWEN4-E007 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
