"""Q13-QWEN4-E006b: Zero-SVD Static `CD-KV v3` 32K/64K Rescue & 4-Upgrade Ablation Suite
on `Qwen/Qwen4-35B-A3B-FP8` (Hybrid Gated-DeltaNet + QSA + 256-Expert Sparse MoE).

Targets the exact 1.58-bit 32K NIAH dip observed in `Q13-QWEN4-E006` (`60%` at depths 70%/90%) via
four 100% streaming zero-SVD upgrades:
  1. RoPE-Split Static `CD-KV`: apply static cone debiasing strictly to Qwen4's 192 position-invariant
     NoPE key channels `[64:256]` (leaving RoPE `[0:64]` on pure per-channel KIVI), eliminating
     post-RoPE calibration phase drift at positions 23K-64K+.
  2. Proportional Cone Rank (`r=16` on `head_dim=256`, matching `r=8/128` fractional bit budget).
  3. MSE-Optimal Ternary Clipping (`clip_alpha=0.85` / `p99`, `+0.00` bits overhead).
  4. Sliding `128`-Token BF16 Recent Window (`+0.055` bits at 32K) alongside `sink_tokens=4`.

Evaluates across:
  - Spectral Cone Audit (`RoPE [0:64]` vs `NoPE [64:256]` vs Full `[0:256]` vs `V`)
  - WikiText-2 TEST PPL & KL divergence (4 passages, T_ctx=1536, T_eval=256)
  - Multi-depth NIAH (10%, 30%, 50%, 70%, 90%) at 4K, 8K, 16K, 32K, and 64K tokens
  - Joint Track 1 (`Focal-AdaMinSR + Nullspace`) x Frozen `CD-KV v3` Zero-Recalibration Invariance
  - Exports TensorFold-ready `safetensors` basis + spec JSON + deterministic unit-test vectors.
"""

from __future__ import annotations

import argparse
import json
import math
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

from experiments.q11_e007_lora_v3_iter2 import NULLSPACE_ANCHORS, tokenize_pair
from experiments.q13_qwen4_e001_gonogo_pilot import chunked_prefill_qwen4
from src.ttt_minsr.arc_agi import build_loo_ttt_examples, ensure_arc_agi_tasks
from src.ttt_minsr.lora_v2 import collect_per_example_trainable_grads, exact_adaminsr_step
from src.ttt_minsr.minsr_lora import apply_flat_delta, get_lora_params, lora_l2_norm, reset_all_lora
from src.ttt_minsr.qwen4_adapter import (
    calibrate_qwen4_static_cone_basis,
    clone_and_compress_qwen4_cache,
    clone_and_compress_qwen4_cache_v3,
    enable_qwen4_safe_fp8_backward,
    export_qwen4_cdkv_v3_bundle,
    inject_qwen4_hybrid_lora,
)


# Declarative ablation ladder: (label, cfg_dict)
METHODS_V3: list[tuple[str, dict[str, Any]]] = [
    ("bf16_oracle", {"kind": "v2", "method": "bf16_oracle", "n_levels": 0}),
    ("1.58b_kivi", {"kind": "v2", "method": "kivi_per_channel", "n_levels": 3}),
    ("1.58b_cdkv_v2_r8", {"kind": "v2", "method": "static_cd_kv8_kivi", "n_levels": 3}),
    # Upgrade 1: RoPE-split NoPE [64:256] only (r=8, minmax, recent=0)
    ("1.58b_v3_rope_r8", {"kind": "v3", "n_levels": 3, "rope_split": True, "rank_k": 8, "rank_v": 8, "clip_mode": "minmax", "recent_window": 0}),
    # Upgrade 1+2: RoPE-split + proportional rank r=16
    ("1.58b_v3_rope_r16", {"kind": "v3", "n_levels": 3, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "minmax", "recent_window": 0}),
    # Upgrade 1+2+3a: + MSE-optimal alpha=0.85 clipping (+0.00 bits)
    ("1.58b_v3_rope_r16_a085", {"kind": "v3", "n_levels": 3, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "alpha_085", "recent_window": 0}),
    # Upgrade 1+2+3b: + MSE-optimal p99 clipping (+0.00 bits)
    ("1.58b_v3_rope_r16_p99", {"kind": "v3", "n_levels": 3, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "p99", "recent_window": 0}),
    # All 4 upgrades (alpha_085 + 128-token BF16 recent window)
    ("1.58b_v3_full_a085_w128", {"kind": "v3", "n_levels": 3, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "alpha_085", "recent_window": 128}),
    # All 4 upgrades (p99 + 128-token BF16 recent window)
    ("1.58b_v3_full_p99_w128", {"kind": "v3", "n_levels": 3, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "p99", "recent_window": 128}),
    # 2-bit controls & v3
    ("2b_cdkv_v2_r8", {"kind": "v2", "method": "static_cd_kv8_kivi", "n_levels": 4}),
    ("2b_v3_full_a085_w128", {"kind": "v3", "n_levels": 4, "rope_split": True, "rank_k": 16, "rank_v": 16, "clip_mode": "alpha_085", "recent_window": 128}),
]


@torch.no_grad()
def _compress_with_cfg(base_pkv: Any, basis: dict[str, Any], cfg: dict[str, Any]) -> tuple[Any, float]:
    if cfg["kind"] == "v2":
        return clone_and_compress_qwen4_cache(
            base_pkv, basis, method=cfg["method"], n_levels=cfg["n_levels"]
        )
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


@torch.no_grad()
def eval_wikitext_v3(model, basis, test_ids: list[int], methods, device: torch.device, n_passages: int = 4) -> dict[str, Any]:
    wt_stats: dict[str, dict[str, list[float]]] = {lbl: {"nll": [], "kl": [], "bits": []} for lbl, _ in methods}
    for i in range(n_passages):
        s = i * 1792
        ctx_ids = torch.tensor([test_ids[s : s + 1536]], dtype=torch.long, device=device)
        eval_ids = torch.tensor([test_ids[s + 1536 : s + 1792]], dtype=torch.long, device=device)
        base_pkv = chunked_prefill_qwen4(model, ctx_ids, chunk_size=1024)

        ref_pkv, _ = clone_and_compress_qwen4_cache(base_pkv, basis, method="bf16_oracle", n_levels=0)
        out_ref = model(input_ids=eval_ids, past_key_values=ref_pkv, use_cache=False)
        ref_logits = out_ref.logits[:, :-1, :].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = ref_logp.exp()
        del ref_pkv, out_ref

        for lbl, cfg in methods:
            c_pkv, eff_b = _compress_with_cfg(base_pkv, basis, cfg)
            out_m = model(input_ids=eval_ids, past_key_values=c_pkv, use_cache=False)
            logits = out_m.logits[:, :-1, :].float()
            targets = eval_ids[:, 1:]
            nll = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item())
            logp = F.log_softmax(logits, dim=-1)
            kl = float((ref_p * (ref_logp - logp)).sum(dim=-1).mean().item())
            wt_stats[lbl]["nll"].append(nll)
            wt_stats[lbl]["kl"].append(kl)
            wt_stats[lbl]["bits"].append(eff_b)
            del c_pkv, out_m
        del base_pkv, ref_logits, ref_logp, ref_p
        torch.cuda.empty_cache()

    return {
        lbl: {
            "ppl": round(math.exp(float(np.mean(d["nll"]))), 4),
            "kl": round(float(np.mean(d["kl"])), 5),
            "eff_bits_full_attn": round(float(np.mean(d["bits"])), 3),
        }
        for lbl, d in wt_stats.items()
    }


@torch.no_grad()
def eval_niah_v3(
    model,
    tokenizer,
    basis,
    filler_ids: list[int],
    methods,
    target_len: int,
    device: torch.device,
    depths: list[float] = [0.10, 0.30, 0.50, 0.70, 0.90],
) -> dict[str, Any]:
    rng = np.random.default_rng(7000 + target_len)
    rec_map: dict[str, dict[str, Any]] = {lbl: {"hits": 0, "total": 0, "bits": [], "by_depth": {}} for lbl, _ in methods}

    pool = filler_ids
    while len(pool) < target_len + 4096:
        pool = pool + filler_ids

    marker = "___NIAH_SPLIT_MARKER___"
    wrapped = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}],
        tools=[],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
        reasoning_effort="off",
    )["input_ids"][0].tolist()
    marker_ids = tokenizer.encode(marker, add_special_tokens=False)
    m_pos = next(
        (i for i in range(len(wrapped) - len(marker_ids) + 1) if wrapped[i : i + len(marker_ids)] == marker_ids),
        0,
    )
    chat_prefix_ids = wrapped[:m_pos]
    chat_suffix_ids = wrapped[m_pos + len(marker_ids) :]

    for d_idx, depth in enumerate(depths):
        passkey = str(int(rng.integers(100000, 999999)))
        needle = f"\n\nThe secret verification passkey for archive vault #{d_idx + 1} is {passkey}. Remember this exact 6-digit number.\n\n"
        query = f"\n\nQuestion: What is the exact 6-digit secret verification passkey for archive vault #{d_idx + 1}? Answer with only the 6 digits."
        n_ids = tokenizer.encode(needle, add_special_tokens=False)
        q_ids_list = tokenizer.encode(query, add_special_tokens=False) + chat_suffix_ids
        n_fill = max(256, target_len - len(chat_prefix_ids) - len(n_ids) - len(q_ids_list) - 4)
        st_pos = (d_idx * 4999) % max(1, len(pool) - n_fill - 1)
        f_chunk = pool[st_pos : st_pos + n_fill]
        ins = int(round(depth * len(f_chunk)))
        ctx_ids = torch.tensor([chat_prefix_ids + f_chunk[:ins] + n_ids + f_chunk[ins:]], dtype=torch.long, device=device)
        q_ids = torch.tensor([q_ids_list], dtype=torch.long, device=device)

        base_pkv = chunked_prefill_qwen4(model, ctx_ids, chunk_size=1024)
        for lbl, cfg in methods:
            c_pkv, eff_b = _compress_with_cfg(base_pkv, basis, cfg)
            out_q = model(input_ids=q_ids, past_key_values=c_pkv, use_cache=True)
            next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
            gen_ids = [int(next_tok.item())]
            pkv_cur = out_q.past_key_values
            for _ in range(23):
                out_s = model(input_ids=next_tok, past_key_values=pkv_cur, use_cache=True)
                next_tok = out_s.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(int(next_tok.item()))
                pkv_cur = out_s.past_key_values
                if int(next_tok.item()) == tokenizer.eos_token_id:
                    break
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            hit = passkey in pred
            rec_map[lbl]["hits"] += int(hit)
            rec_map[lbl]["total"] += 1
            rec_map[lbl]["bits"].append(eff_b)
            rec_map[lbl]["by_depth"][f"{int(depth * 100)}%"] = {"hit": hit, "passkey": passkey, "pred": pred[:24]}
            del c_pkv, out_q, pkv_cur
        del base_pkv
        torch.cuda.empty_cache()

    out = {
        lbl: {
            "hits": r["hits"],
            "total": r["total"],
            "passkey_pct": round(100.0 * r["hits"] / max(r["total"], 1), 1),
            "eff_bits_full_attn": round(float(np.mean(r["bits"])), 3),
            "by_depth": r["by_depth"],
        }
        for lbl, r in rec_map.items()
    }
    for lbl, v in out.items():
        print(
            f"  Qwen4 CD-KV-v3[{target_len:5d}] {lbl:25s}: {v['hits']}/{v['total']} ({v['passkey_pct']:5.1f}%) | bits={v['eff_bits_full_attn']:.3f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--lengths", nargs="+", type=int, default=[4096, 8192, 16384, 32768, 65536])
    ap.add_argument("--export-dir", default=str(REPO_ROOT / "results" / "tensorfold_qwen4_cdkv_v3"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E006B-CDKV-V3-32K64K-RESCUE.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== Q13-QWEN4-E006b: CD-KV v3 32K/64K Rescue & Ablations ({args.lengths}) on {gpu_name} ===", flush=True)

    enable_qwen4_safe_fp8_backward()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Loaded {args.model} | base_vram={base_vram:.2f} GiB", flush=True)

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    train_ids = tokenizer.encode("\n".join(x for x in ds_train["text"] if len(x.strip()) > 40), add_special_tokens=False)
    test_ids = tokenizer.encode("\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)

    calib_passages = [
        torch.tensor([train_ids[i * 1536 : (i + 1) * 1536]], dtype=torch.long, device=device)
        for i in range(4)
    ]
    t_cal = time.perf_counter()
    basis, audit = calibrate_qwen4_static_cone_basis(model, calib_passages, max_rank=16, sink_tokens=4)
    cal_s = round(time.perf_counter() - t_cal, 2)
    print(f"Calibrated Qwen4 RoPE-split static basis (r=16) in {cal_s}s | audit={json.dumps(audit)}", flush=True)

    payload: dict[str, Any] = {
        "experiment_id": "Q13-QWEN4-E006B-CDKV-V3-32K64K-RESCUE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "gpu_name": gpu_name,
        "base_vram_gib": base_vram,
        "calib_sec": cal_s,
        "spectral_audit": audit,
        "wikitext_pre_ttt": {},
        "part_a_longctx_niah": {},
    }
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        payload["wikitext_pre_ttt"] = prev.get("wikitext_pre_ttt", {})
        payload["part_a_longctx_niah"] = prev.get("part_a_longctx_niah", {})
        if "part_b_joint_ttt_cdkv_v3" in prev:
            payload["part_b_joint_ttt_cdkv_v3"] = prev["part_b_joint_ttt_cdkv_v3"]

    # 1. Pre-TTT WikiText-2 TEST PPL & KL across all ablation arms
    if not payload["wikitext_pre_ttt"]:
        wt_pre = eval_wikitext_v3(model, basis, test_ids, METHODS_V3, device, n_passages=4)
        payload["wikitext_pre_ttt"] = wt_pre
        print("Pre-TTT WikiText-2 TEST (CD-KV v3 Ablations):", json.dumps(wt_pre, indent=2), flush=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        wt_pre = payload["wikitext_pre_ttt"]

    # 2. Multi-Depth NIAH across 4K, 8K, 16K, 32K, 64K
    for L in args.lengths:
        key_L = f"ctx_{L}"
        if key_L in payload["part_a_longctx_niah"]:
            print(f"Skipping already completed {key_L}.", flush=True)
            continue
        try:
            res_L = eval_niah_v3(model, tokenizer, basis, test_ids, METHODS_V3, L, device)
            payload["part_a_longctx_niah"][key_L] = res_L
        except torch.cuda.OutOfMemoryError as e:
            print(f"OOM at ctx_{L}: {e}", flush=True)
            payload["part_a_longctx_niah"][key_L] = {"error": f"OOM: {e}"}
            torch.cuda.empty_cache()
        payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3. Export TensorFold-ready calibrated basis + spec + unit test vectors
    # Pick best clipping mode based on 32K/64K NIAH & WikiText KL
    best_clip = "alpha_085"
    kl_a085 = wt_pre.get("1.58b_v3_full_a085_w128", {}).get("kl", 999.0)
    kl_p99 = wt_pre.get("1.58b_v3_full_p99_w128", {}).get("kl", 999.0)
    if kl_p99 < kl_a085:
        best_clip = "p99"
    export_info = export_qwen4_cdkv_v3_bundle(
        basis, audit, args.export_dir, model_id=args.model,
        rank_k=16, rank_v=16, clip_mode=best_clip,
        sink_tokens=4, recent_window=128, group_size=128,
    )
    payload["tensorfold_export"] = export_info
    print("Exported TensorFold CD-KV v3 bundle:", json.dumps(export_info, indent=2), flush=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 4. Joint Track 1 (Focal-AdaMinSR + Nullspace) x Frozen Static CD-KV v3 Zero-Recalibration Invariance
    if "part_b_joint_ttt_cdkv_v3" not in payload:
        print("\n=== PART B: Joint Track 1 (Focal-AdaMinSR + Nullspace) x Frozen CD-KV v3 Invariance ===", flush=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        all_tasks = ensure_arc_agi_tasks(split="evaluation", max_tasks=400)
        def _mx(t: dict[str, Any]) -> int:
            return max(len(p[k]) * len(p[k][0]) for sp in ("train", "test") for p in t[sp] for k in ("input", "output"))
        compact = [t for t in all_tasks if len(t["train"]) >= 3 and _mx(t) <= 144]
        task = compact[44]

        lora_mods, _ = inject_qwen4_hybrid_lora(model, mode="hybrid_attn", r=8, alpha=16.0)
        params = get_lora_params(lora_mods)
        reset_all_lora(lora_mods, seed=4044)
        anchor_pairs = [tokenize_pair(tokenizer, p, y, device) for p, y in NULLSPACE_ANCHORS]
        exs_a = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(task, n_examples=16, seed=1044)]
        exs_b = [tokenize_pair(tokenizer, p, y, device) for p, y in build_loo_ttt_examples(task, n_examples=16, seed=5044)]

        model.train()
        G_anchor, _ = collect_per_example_trainable_grads(model, lora_mods, anchor_pairs)
        for st in range(8):
            exs = exs_b if st >= 4 else exs_a
            G, losses = collect_per_example_trainable_grads(model, lora_mods, exs)
            if float(losses.mean().item()) < 0.005:
                break
            delta, _ = exact_adaminsr_step(
                G, losses.clamp_min(0.0).sqrt(), G_anchor=G_anchor, anchor_weight=2.0,
                diag_shift=0.015, lr=0.65, max_step_norm=1.60, rms_power=1.0,
            )
            apply_flat_delta(params, delta)
        del G_anchor
        dw = lora_l2_norm(params)

        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        torch.cuda.empty_cache()

        post_methods = [
            m for m in METHODS_V3
            if m[0] in ("bf16_oracle", "1.58b_kivi", "1.58b_cdkv_v2_r8", "1.58b_v3_full_a085_w128", "1.58b_v3_full_p99_w128", "2b_v3_full_a085_w128")
        ]
        wt_post = eval_wikitext_v3(model, basis, test_ids, post_methods, device, n_passages=4)
        niah_4k_post = eval_niah_v3(model, tokenizer, basis, test_ids, post_methods, 4096, device)
        payload["part_b_joint_ttt_cdkv_v3"] = {
            "ttt_task_id": task["task_id"],
            "delta_w_frob": round(dw, 4),
            "wikitext_post_ttt_frozen_basis": wt_post,
            "niah_4k_post_ttt_frozen_basis": niah_4k_post,
            "delta_kl_1.58b_v3_a085": round(
                wt_post["1.58b_v3_full_a085_w128"]["kl"] - wt_pre["1.58b_v3_full_a085_w128"]["kl"], 5
            ),
            "delta_kl_1.58b_v3_p99": round(
                wt_post["1.58b_v3_full_p99_w128"]["kl"] - wt_pre["1.58b_v3_full_p99_w128"]["kl"], 5
            ),
            "delta_kl_2b_v3_a085": round(
                wt_post["2b_v3_full_a085_w128"]["kl"] - wt_pre["2b_v3_full_a085_w128"]["kl"], 5
            ),
        }

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Q13-QWEN4-E006B COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
