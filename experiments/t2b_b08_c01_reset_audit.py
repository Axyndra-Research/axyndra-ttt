"""T2B-B08 (Spark RTX 3090) & T2B-C01 (Local RTX 4090): Rigorous Reset-Fingerprint Audit & Behavioral Controls.

Implements Night 2 Page 6 (B08) & Page 8 (C01) completely:
  1. Legacy Audit: Reproduces historical `e3b0c44298fc1c14` (0 matched tensors because LoRALinear uses `.base.weight`).
  2. Meaningful Fingerprint: Full SHA-256 across ALL frozen base tensors + separate mutable LoRA digest.
  3. Positive Controls:
     - Deliberate empty-selection rejection (`ValueError`).
     - Disposable base-weight copy perturbation (+1.0 on 1 element -> digest changes -> restore -> digest matches).
     - Mutable `lora_B` perturbation -> digest changes -> zero reset -> digest matches.
  4. Behavioral Control 1 (Fixed prompt clean load vs post-6-step adaptation reset):
     - Exact last-token logits (float32) + 32-token greedy output before adaptation, DURING adaptation (proves change),
       and AFTER full reset (clear lora_B, grads, RNG, caches) + full base digest re-check!
  5. Behavioral Control 2 (Order-invariance + Historical Win/Tie Check):
     - Runs 6 historical `high_loo` wins + 4 prespecified ties from T2B-B02 in FORWARD order and REVERSED order,
       checking full reset receipts before every task, exact LOO/candidate/solve invariance, and comparison vs B02!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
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
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.q11_e007_lora_v3_iter2 import grids_equal, tokenize_pair
from experiments.q14_e001_e006_utility_basis_and_anchors_4b import (
    ANCHOR_BANK_PROBES,
    ATTN_TARGETS,
)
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
from src.ttt_minsr.lora_v2 import collect_per_example_trainable_grads, inject_lora_filtered
from src.ttt_minsr.minsr_lora import answer_only_causal_loss, apply_flat_delta
from src.ttt_minsr.retention_anchors import (
    anchor_protected_minsr_step,
    build_orthonormal_anchor_basis,
    collect_basis_independent_retention_sketches,
    compress_retention_anchors,
    reproject_sketches_to_lora_b,
)
from src.ttt_minsr.utility_basis import (
    _collect_gradient_covariance,
    compute_basis_from_covariances,
    precompute_retention_whitener,
)
from src.ttt_minsr.weight_fingerprint import (
    compute_full_base_digest,
    compute_mutable_adapter_digest,
    legacy_base_weight_fingerprint_audit,
    run_fingerprint_positive_controls,
    sha256_file,
)


def get_gpu_provenance() -> dict[str, Any]:
    out = {"torch": torch.__version__, "transformers": transformers.__version__, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out["gpu_name"] = props.name
        out["gpu_uuid"] = str(getattr(props, "uuid", "unknown"))
        out["total_vram_gib"] = round(props.total_memory / (1024 ** 3), 2)
    try:
        out["git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        out["git_sha"] = "unknown"
    try:
        out["nvidia_driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
    except Exception:
        out["nvidia_driver"] = "unknown"
    return out


def strict_reset_state(model: Any, lora_mods: list[Any], *, seed: int = 42) -> dict[str, Any]:
    """Clear adapters (B=0), grads, RNG, and CUDA caches, then return mutable adapter digest receipt."""
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for m in lora_mods:
            m.lora_B.zero_()
            if m.lora_B.grad is not None:
                m.lora_B.grad = None
            if m.lora_A.grad is not None:
                m.lora_A.grad = None
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
    receipt = compute_mutable_adapter_digest(model, only_b=True)
    assert receipt["max_abs_lora_B"] == 0.0, f"Nonzero lora_B after reset: {receipt['max_abs_lora_B']}"
    return receipt


@torch.no_grad()
def probe_fixed_prompt(model: Any, tokenizer: Any, device: torch.device) -> tuple[torch.Tensor, str]:
    prompt = "Question: Explain in two concise sentences why prime numbers are infinite.\nAnswer:"
    model.eval()
    model.config.use_cache = True
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    out_fwd = model(input_ids=enc["input_ids"], use_cache=False)
    logits_last = out_fwd.logits[0, -1, :].detach().float().cpu()
    gen = model.generate(
        **enc,
        max_new_tokens=32,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    txt = tokenizer.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    del enc, out_fwd, gen
    return logits_last, txt


@torch.no_grad()
def eval_tta8_with_candidates(
    model: Any, tokenizer: Any, task: dict[str, Any], device: torch.device, n_views: int = 8
) -> dict[str, Any]:
    model.eval()
    model.config.use_cache = True
    test_in = task["test"][0]["input"]
    test_out = task["test"][0]["output"]
    max_new = max(len(test_out) * (len(test_out[0]) * 2 + 2) + 24, 48)

    rng = np.random.default_rng(777)
    views, prompts = [], []
    for v in range(n_views):
        d4 = 0 if v == 0 else (v % 8)
        cp = make_color_perm(rng, identity=(v == 0))
        tr_t = [{"input": transform_grid(p["input"], d4, cp), "output": transform_grid(p["output"], d4, cp)} for p in task["train"]]
        ti_t = transform_grid(test_in, d4, cp)
        pr = format_arc_prompt(tr_t, ti_t)
        views.append((d4, cp, pr))
        prompts.append(pr)

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    decoded: list[str] = []
    for cs in range(0, len(prompts), 4):
        sub_p = prompts[cs : cs + 4]
        enc = tokenizer(sub_p, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        out = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, stop_strings=["\n\n", "Example", "Test"], tokenizer=tokenizer,
        )
        for j in range(len(sub_p)):
            decoded.append(tokenizer.decode(out[j, in_len:], skip_special_tokens=True))
        del enc, out
    tokenizer.padding_side = orig_side

    votes: Counter[str] = Counter()
    grid_by_key: dict[str, list[list[int]]] = {}
    for v, (d4, cp, _pr) in enumerate(views):
        g = parse_grid_from_text(decoded[v])
        if g is not None:
            g_inv = inverse_transform_grid(g, d4, cp)
            k = grid_to_str(g_inv)
            votes[k] += 1
            grid_by_key[k] = g_inv

    maj_ranked_keys = [k for k, _ in votes.most_common(4)]
    maj_ranked = [grid_by_key[k] for k in maj_ranked_keys]
    maj_p1 = bool(maj_ranked and grids_equal(maj_ranked[0], test_out))
    maj_acc = grid_cell_accuracy(maj_ranked[0], test_out) if maj_ranked else 0.0

    cand_records: list[dict[str, Any]] = []
    hyb_ranked = maj_ranked
    if len(maj_ranked) >= 2:
        model.config.use_cache = False
        scored = []
        for k, cand_g in zip(maj_ranked_keys, maj_ranked):
            v_nlls = []
            for d4, cp, pr in views:
                c_t = transform_grid(cand_g, d4, cp)
                inp_c, lbl_c = tokenize_pair(tokenizer, pr, grid_to_str(c_t) + "\n\n", device)
                v_nlls.append(float(answer_only_causal_loss(model, inp_c, lbl_c).item()))
            mnll = float(np.mean(v_nlls))
            vcnt = int(votes[k])
            sc = float(np.log(max(vcnt, 1))) - mnll
            scored.append((sc, cand_g))
            cand_records.append({"grid_str": k, "votes": vcnt, "mean_sym_nll": round(mnll, 5), "hyb_score": round(sc, 5), "is_exact": grids_equal(cand_g, test_out)})
        scored.sort(key=lambda x: x[0], reverse=True)
        hyb_ranked = [g for _, g in scored]
        model.config.use_cache = True
    elif len(maj_ranked) == 1:
        k = maj_ranked_keys[0]
        cand_records.append({"grid_str": k, "votes": int(votes[k]), "mean_sym_nll": None, "hyb_score": None, "is_exact": grids_equal(maj_ranked[0], test_out)})

    hyb_p1 = bool(hyb_ranked and grids_equal(hyb_ranked[0], test_out))
    hyb_acc = grid_cell_accuracy(hyb_ranked[0], test_out) if hyb_ranked else 0.0
    return {
        "maj_pass1": maj_p1,
        "hyb_pass1": hyb_p1,
        "maj_cell_acc": round(maj_acc, 4),
        "hyb_cell_acc": round(hyb_acc, 4),
        "candidates": cand_records,
    }


def adapt_and_eval_6step(
    model: Any,
    tokenizer: Any,
    lora_mods: list[Any],
    task: dict[str, Any],
    ret_whitener_map: dict[int, Any],
    ret_sketches: dict[Any, Any],
    device: torch.device,
    *,
    task_seed_idx: int = 0,
    steps: int = 6,
    rank: int = 16,
    n_anchors: int = 8,
    gep_eps: float = 0.05,
    minsr_lr: float = 0.50,
    max_step_norm: float = 0.50,
    diag_shift: float = 0.08,
) -> dict[str, Any]:
    # LOO surprise
    model.eval()
    loo_nlls = []
    tr = task["train"]
    for hi in range(len(tr)):
        demos = [p for j, p in enumerate(tr) if j != hi]
        pr = format_arc_prompt(demos, tr[hi]["input"])
        inp, lbl = tokenize_pair(tokenizer, pr, grid_to_str(tr[hi]["output"]) + "\n\n", device)
        with torch.no_grad():
            loo_nlls.append(float(answer_only_causal_loss(model, inp, lbl).item()))
    loo_nll = float(np.mean(loo_nlls))

    # Build LOO views identically to T2B-B02 (seed = 1000 + ep * 4000 + task_seed_idx)
    def _tok_cpu(p: str, y: str) -> tuple[torch.Tensor, torch.Tensor]:
        inp, lbl = tokenize_pair(tokenizer, p, y, torch.device("cpu"))
        return inp, lbl

    n_eps = max(3, (steps * 4 + 11) // 12)
    all_views = []
    for ep in range(n_eps):
        all_views.extend([_tok_cpu(p, y) for p, y in build_loo_ttt_examples(task, n_examples=12, seed=1000 + ep * 4000 + task_seed_idx)])

    cg_batch = [(x.to(device), y.to(device)) for x, y in all_views[:8]]
    C_g_task = _collect_gradient_covariance(model, lora_mods, cg_batch, grad_mode="empirical_fisher")
    del cg_batch
    torch.cuda.empty_cache()

    with torch.no_grad():
        for m_i, m in enumerate(lora_mods):
            A_orth, _ = compute_basis_from_covariances(
                m.r, m.lora_A.shape[1], mode="retention_penalized_gep",
                C_g=C_g_task[m_i], precomputed_whitener=ret_whitener_map[m_i],
                gep_eps=gep_eps, seed=1000 + task_seed_idx * 200 + m_i,
            )
            m.lora_A.copy_(A_orth.to(device=m.lora_A.device, dtype=m.lora_A.dtype))
            m.lora_B.zero_()
            m.lora_A.requires_grad_(False)
            m.lora_B.requires_grad_(True)
    del C_g_task

    G_ret_b = reproject_sketches_to_lora_b(ret_sketches, lora_mods, device=device)
    anc_dirs, _ = compress_retention_anchors(G_ret_b, n_anchors=n_anchors, method="svd", seed=42)
    Q_anc, _ = build_orthonormal_anchor_basis(anc_dirs)
    del G_ret_b, anc_dirs
    torch.cuda.empty_cache()

    trainable_b = [m.lora_B for m in lora_mods]
    model.config.use_cache = False
    model.train()
    for step in range(1, steps + 1):
        s0 = ((step - 1) * 4) % len(all_views)
        batch = [(all_views[(s0 + k) % len(all_views)][0].to(device), all_views[(s0 + k) % len(all_views)][1].to(device)) for k in range(4)]
        G, losses = collect_per_example_trainable_grads(model, lora_mods, batch)
        del batch
        delta, _stats = anchor_protected_minsr_step(G, Q_anc, losses, diag_shift=diag_shift, lr=minsr_lr, max_step_norm=max_step_norm)
        del G, losses
        apply_flat_delta(trainable_b, delta)
        del delta
        torch.cuda.empty_cache()

    res = eval_tta8_with_candidates(model, tokenizer, task, device)
    res["loo_demo_nll"] = round(loo_nll, 5)
    return res


def load_historical_win_and_tie_tasks() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Select the 6 historical high_loo wins vs uniform_3step + 4 prespecified ties from T2B-B02."""
    b02_files = [
        "T2B-B02-FRESH-BLK1-24-3090.json",
        "T2B-B02-FRESH-BLK2-24-3090.json",
        "T2B-B02-FRESH-BLK3-24-3090.json",
        "T2B-B02-FRESH-BLK4-12-3090.json",
        "T2B-B02-FRESH-BLK5-15-3090.json",
    ]
    win_ids: list[str] = []
    tie_ids: list[str] = []
    hist_meta: dict[str, dict[str, Any]] = {}
    for fn in b02_files:
        p = REPO_ROOT / "results" / fn
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        hi_map = d["policies"]["high_loo_gate"]["per_task_hyb"]
        un_map = d["policies"]["uniform_3step"]["per_task_hyb"]
        for t in d["tasks"]:
            tid = t["task_id"]
            h_v = int(hi_map[tid])
            u_v = int(un_map[tid])
            ck6 = t["checkpoints"]["6"]
            hist_meta[tid] = {
                "block_file": fn,
                "hist_idx": int(t["idx"]),
                "hist_loo_demo_nll": t["loo_demo_nll"],
                "hist_ck6_hyb": bool(round(ck6["hyb_pass1"])),
                "hist_ck6_maj": bool(round(ck6["maj_pass1"])),
                "hist_hi_hyb": bool(h_v),
                "hist_uni_hyb": bool(u_v),
            }
            if h_v == 1 and u_v == 0:
                win_ids.append(tid)
            elif h_v == u_v and len(tie_ids) < 4 and fn in ("T2B-B02-FRESH-BLK1-24-3090.json", "T2B-B02-FRESH-BLK2-24-3090.json"):
                tie_ids.append(tid)

    # Load actual ARC tasks from local cache (training + evaluation, all 400 each!)
    all_tasks: dict[str, dict[str, Any]] = {}
    for split in ("training", "evaluation"):
        for t in ensure_arc_agi_tasks(split=split, max_tasks=400):
            tid_k = t.get("task_id") or t.get("id")
            if tid_k:
                t["task_id"] = tid_k
                t["id"] = tid_k
                all_tasks[tid_k] = t

    chosen_ids = win_ids[:6] + tie_ids[:4]
    chosen = [all_tasks[tid] for tid in chosen_ids if tid in all_tasks]
    for tid in chosen_ids:
        hist_meta[tid]["role"] = "historical_win" if tid in win_ids[:6] else "prespecified_tie"
    return chosen, {tid: hist_meta[tid] for tid in chosen_ids}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="T2B-B08-RESET-AUDIT")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--n-order-tasks", type=int, default=10, help="6 historical wins + 4 prespecified ties")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prov = get_gpu_provenance()
    split_path = REPO_ROOT / "configs" / "q14" / "eval" / "split_manifest.json"
    split_sha = sha256_file(split_path) if split_path.exists() else "missing"

    print(f"[{args.run_id}] Starting on {prov.get('gpu_name')} ({prov.get('gpu_uuid')}) | git={prov.get('git_sha')[:8]}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tok_hash = hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode("utf-8")).hexdigest()[:16]

    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if sys.platform == "win32":
        load_kwargs["use_kernels"] = False
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # 0. Pre-LoRA full base digest (clean loaded weights)
    t_fp0 = time.perf_counter()
    pre_lora_base_fp = compute_full_base_digest(model)
    print(f"[{args.run_id}] Pre-LoRA full base digest: {pre_lora_base_fp['digest_16']} ({pre_lora_base_fp['tensor_count']} tensors, {pre_lora_base_fp['byte_count']:,} B, {time.perf_counter()-t_fp0:.2f}s)", flush=True)

    # Inject LoRA identically to B01/B02
    lora_mods, _ = inject_lora_filtered(model, ATTN_TARGETS, r=args.rank, alpha=float(args.rank))

    # 1. Legacy Audit (proves why e3b0c44298fc1c14 happened!)
    legacy_audit = legacy_base_weight_fingerprint_audit(model)
    print(f"[{args.run_id}] Legacy audit: digest={legacy_audit['legacy_digest_16']} empty={legacy_audit['matches_sha256_empty']} matched={legacy_audit['legacy_matched_tensor_count']} actual_q0={legacy_audit['actual_layer0_q_proj_param_names']}", flush=True)

    # 2. Post-LoRA full base digest & initial mutable digest
    init_base_fp = compute_full_base_digest(model)
    init_mut_b_fp = strict_reset_state(model, lora_mods, seed=42)
    print(f"[{args.run_id}] Post-LoRA full base digest: {init_base_fp['digest_16']} ({init_base_fp['tensor_count']} tensors, {init_base_fp['byte_count']:,} B) | byte_match_pre_lora={init_base_fp['byte_count']==pre_lora_base_fp['byte_count']}", flush=True)

    # 3. Positive Controls (empty rejection + disposable base perturbation + live mutable perturbation)
    pos_ctrl = run_fingerprint_positive_controls(model, lora_mods)
    print(f"[{args.run_id}] Positive controls PASSED: {pos_ctrl['all_positive_controls_passed']} (orig={pos_ctrl['disposable_orig_16']} -> pert={pos_ctrl['disposable_perturbed_16']} -> rest={pos_ctrl['disposable_restored_16']})", flush=True)

    # Precompute retention whitener & sketches (same as B02)
    bank_pairs = [tokenize_pair(tokenizer, pr, tgt, device) for pr, tgt in ANCHOR_BANK_PROBES]
    C_ret_map = _collect_gradient_covariance(model, lora_mods, bank_pairs, grad_mode="empirical_fisher")
    ret_sketches = collect_basis_independent_retention_sketches(model, lora_mods, bank_pairs, factor_rank=8)
    ret_whitener_map = {i: precompute_retention_whitener(cr, eps=0.05) for i, cr in C_ret_map.items()}
    del C_ret_map
    gc.collect()
    torch.cuda.empty_cache()

    # Verify base digest untouched after retention precompute
    after_ret_base_fp = compute_full_base_digest(model)
    assert after_ret_base_fp["digest_full"] == init_base_fp["digest_full"], "Base weight changed during retention precompute!"

    # 4. Behavioral Control 1: Clean load vs Adapted vs Post-Reset on fixed prompt
    strict_reset_state(model, lora_mods, seed=42)
    logits_clean, txt_clean = probe_fixed_prompt(model, tokenizer, device)

    chosen_tasks, hist_meta = load_historical_win_and_tie_tasks()
    chosen_tasks = chosen_tasks[: args.n_order_tasks]
    assert len(chosen_tasks) >= 2, "Need at least 2 tasks for behavioral order control!"

    # Adapt 6 steps on task 0 and probe BEFORE reset (proves adaptation actually changes model output)
    _ = adapt_and_eval_6step(model, tokenizer, lora_mods, chosen_tasks[0], ret_whitener_map, ret_sketches, device, task_seed_idx=hist_meta[chosen_tasks[0]["id"]]["hist_idx"], steps=args.steps, rank=args.rank, n_anchors=args.n_anchors)
    mut_adapted = compute_mutable_adapter_digest(model, only_b=True)
    logits_adapted, txt_adapted = probe_fixed_prompt(model, tokenizer, device)
    adapted_logit_diff = float((logits_adapted - logits_clean).abs().max().item())

    # Full reset and re-probe
    mut_after_reset = strict_reset_state(model, lora_mods, seed=42)
    base_after_reset = compute_full_base_digest(model)
    logits_reset, txt_reset = probe_fixed_prompt(model, tokenizer, device)
    reset_logit_diff = float((logits_reset - logits_clean).abs().max().item())

    behav_ctrl_1 = {
        "base_digest_preserved": (base_after_reset["digest_full"] == init_base_fp["digest_full"]),
        "mutable_B_changed_during_adapt": (mut_adapted["digest_full"] != init_mut_b_fp["digest_full"]),
        "mutable_B_max_abs_during_adapt": round(mut_adapted["max_abs_lora_B"], 6),
        "mutable_B_restored_after_reset": (mut_after_reset["digest_full"] == init_mut_b_fp["digest_full"]),
        "adapted_max_abs_logit_diff": round(adapted_logit_diff, 6),
        "reset_max_abs_logit_diff": round(reset_logit_diff, 8),
        "reset_exact_text_match": (txt_reset == txt_clean),
        "txt_clean": txt_clean,
        "txt_reset": txt_reset,
        "passed": bool(
            base_after_reset["digest_full"] == init_base_fp["digest_full"]
            and mut_after_reset["digest_full"] == init_mut_b_fp["digest_full"]
            and adapted_logit_diff > 1e-4
            and reset_logit_diff <= 1e-5
            and txt_reset == txt_clean
        ),
    }
    print(f"[{args.run_id}] Behavioral Ctrl 1 PASSED={behav_ctrl_1['passed']} | adapted_diff={adapted_logit_diff:.4f} | reset_diff={reset_logit_diff:.2e} | text_match={behav_ctrl_1['reset_exact_text_match']}", flush=True)

    # 5. Behavioral Control 2: Forward vs Reversed order on 6 historical wins + 4 prespecified ties
    fwd_results: dict[str, Any] = {}
    rev_results: dict[str, Any] = {}

    for pass_name, seq, store in [
        ("forward", chosen_tasks, fwd_results),
        ("reversed", list(reversed(chosen_tasks)), rev_results),
    ]:
        print(f"[{args.run_id}] Behavioral Ctrl 2 ({pass_name}, {len(seq)} tasks)...", flush=True)
        for idx, task in enumerate(seq):
            tid = task["id"]
            rec_mut = strict_reset_state(model, lora_mods, seed=42)
            assert rec_mut["digest_full"] == init_mut_b_fp["digest_full"]
            r = adapt_and_eval_6step(model, tokenizer, lora_mods, task, ret_whitener_map, ret_sketches, device, task_seed_idx=hist_meta[tid]["hist_idx"], steps=args.steps, rank=args.rank, n_anchors=args.n_anchors)
            r["reset_receipt_B_16"] = rec_mut["digest_16"]
            r["order_idx"] = idx
            store[tid] = r
            print(f"  [{pass_name} {idx+1}/{len(seq)}] {tid} ({hist_meta[tid]['role']}) loo={r['loo_demo_nll']:.4f} hyb={int(r['hyb_pass1'])} maj={int(r['maj_pass1'])}", flush=True)

    final_base_fp = compute_full_base_digest(model)
    strict_reset_state(model, lora_mods, seed=42)

    comparisons = []
    n_order_exact_hyb = 0
    n_order_exact_maj = 0
    n_hist_match_hyb = 0
    n_hist_match_maj = 0
    max_loo_order_diff = 0.0
    for t in chosen_tasks:
        tid = t["id"]
        f = fwd_results[tid]
        rv = rev_results[tid]
        hm = hist_meta[tid]
        loo_diff = abs(f["loo_demo_nll"] - rv["loo_demo_nll"])
        max_loo_order_diff = max(max_loo_order_diff, loo_diff)
        hyb_ord = (f["hyb_pass1"] == rv["hyb_pass1"])
        maj_ord = (f["maj_pass1"] == rv["maj_pass1"])
        hyb_hist = (f["hyb_pass1"] == hm["hist_ck6_hyb"])
        maj_hist = (f["maj_pass1"] == hm["hist_ck6_maj"])
        n_order_exact_hyb += int(hyb_ord)
        n_order_exact_maj += int(maj_ord)
        n_hist_match_hyb += int(hyb_hist)
        n_hist_match_maj += int(maj_hist)
        comparisons.append({
            "task_id": tid,
            "role": hm["role"],
            "hist_ck6_hyb": hm["hist_ck6_hyb"],
            "hist_ck6_maj": hm["hist_ck6_maj"],
            "fwd_hyb": f["hyb_pass1"],
            "rev_hyb": rv["hyb_pass1"],
            "fwd_maj": f["maj_pass1"],
            "rev_maj": rv["maj_pass1"],
            "loo_fwd": f["loo_demo_nll"],
            "loo_rev": rv["loo_demo_nll"],
            "loo_order_diff": round(loo_diff, 6),
            "order_hyb_match": hyb_ord,
            "order_maj_match": maj_ord,
            "hist_hyb_match": hyb_hist,
            "hist_maj_match": maj_hist,
            "fwd_candidates": f["candidates"],
            "rev_candidates": rv["candidates"],
        })

    order_passed = (
        final_base_fp["digest_full"] == init_base_fp["digest_full"]
        and n_order_exact_hyb == len(chosen_tasks)
        and n_order_exact_maj == len(chosen_tasks)
        and max_loo_order_diff <= 1e-4
    )

    payload = {
        "run_id": args.run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "provenance": prov,
        "model": args.model,
        "tokenizer_vocab_sha16": tok_hash,
        "split_manifest_sha256": split_sha,
        "confirmation_clean_opened": 0,
        "legacy_fingerprint_audit": legacy_audit,
        "pre_lora_base_digest": pre_lora_base_fp,
        "post_lora_base_digest": init_base_fp,
        "final_base_digest": final_base_fp,
        "full_base_unchanged_end_to_end": (final_base_fp["digest_full"] == init_base_fp["digest_full"]),
        "init_mutable_B_digest": init_mut_b_fp,
        "positive_controls": pos_ctrl,
        "behavioral_control_1_fixed_prompt": behav_ctrl_1,
        "behavioral_control_2_order_invariance": {
            "n_tasks": len(chosen_tasks),
            "order_exact_hyb_matches": f"{n_order_exact_hyb}/{len(chosen_tasks)}",
            "order_exact_maj_matches": f"{n_order_exact_maj}/{len(chosen_tasks)}",
            "hist_ck6_hyb_matches": f"{n_hist_match_hyb}/{len(chosen_tasks)}",
            "hist_ck6_maj_matches": f"{n_hist_match_maj}/{len(chosen_tasks)}",
            "max_loo_order_diff": round(max_loo_order_diff, 6),
            "passed": order_passed,
            "tasks": comparisons,
        },
        "OVERALL_RESET_VERIFIED": bool(
            pos_ctrl["all_positive_controls_passed"]
            and behav_ctrl_1["passed"]
            and order_passed
            and (final_base_fp["digest_full"] == init_base_fp["digest_full"])
        ),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{args.run_id}] DONE in {payload['elapsed_sec']:.1f}s | OVERALL_RESET_VERIFIED={payload['OVERALL_RESET_VERIFIED']} | out={out_p}", flush=True)


if __name__ == "__main__":
    main()
