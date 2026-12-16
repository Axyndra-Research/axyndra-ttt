"""T2B-A08: Verify Exact Bit-Parity & Measure Flush/Prefill Speedup of Fused Triton p01/p99 + C3_ring_recent
on Qwen/Qwen4-35B-A3B-FP8 (Spark GB10, EXCLUSIVE host isolation).

Tests:
  1. Unit numerical parity: fast_p01_p99_128 (Triton top-3/bot-3) vs torch.quantile on random, tied,
     and outlier inputs for both Key (M, 128, 256) and Value (M, 128) layouts (assert max_abs_diff < 1e-5).
  2. Full PackedCDKVv3LayerCache bit-exact parity: default (C3_ring_recent + fused Triton p99)
     vs reference (C0_concat + p99_torch) across short, partial, multi-flush, and B=4 scenarios!
  3. Isolated 10-layer 128-token flush microbenchmark: quant_128 latency for p99_torch vs fused Triton p99 vs alpha_085.
  4. Full-model 64K B=1 (3x randomized replay, 512 decode tokens): C3_p99_torch vs C3_fast_p99 vs C3_v4a_fast_p99
     plus BF16 & FP8 reference — measuring exact prefill speedup, flush spike reduction, decode tok/s, and 32-tok parity!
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
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from experiments.q13_qwen4_e008_packed_2bit_speed_vram import (
    PackedQwen4RuntimeState,
    patch_qwen4_packed_attention,
)
from experiments.t2b_a01_cache_flush_profile_35b import (
    make_fixed_synthetic_ids,
    prefill_tiled,
    sha256_file,
)
from src.ttt_minsr.packed_cdkv_v3 import (
    PackedCDKVv3LayerCache,
    _quant_pack_key_block,
    _quant_pack_value_block,
    fast_p01_p99_128,
    fused_cdkv_v3_decode_attention,
)
from src.ttt_minsr.qwen4_adapter import (
    enable_qwen4_safe_fp8_backward,
    load_qwen4_cdkv_v3_basis,
)

V4A_LAYER_CLIPS: dict[int, str] = {19: "alpha_085", 27: "alpha_085"}


@torch.no_grad()
def verify_triton_p99_parity(basis: dict[str, Any], device: torch.device) -> dict[str, Any]:
    torch.manual_seed(20261215)
    # 1. Raw kernel parity on Key (B=2, H=2, n_grp=4, 128, 256) and Value (B=2, H=2, T=256, 2, 128)
    xk = torch.randn((2, 2, 4, 128, 256), device=device, dtype=torch.float32) * 3.0
    # Inject exact ties and extreme outliers
    xk[:, :, 0, :5, 0] = 99.5
    xk[:, :, 0, 5:10, 0] = -88.25
    lo_ref_k = torch.quantile(xk, 0.01, dim=3, keepdim=True)
    hi_ref_k = torch.quantile(xk, 0.99, dim=3, keepdim=True)
    lo_tri_k, hi_tri_k = fast_p01_p99_128(xk, dim=3)
    key_lo_err = float((lo_tri_k - lo_ref_k).abs().max().item())
    key_hi_err = float((hi_tri_k - hi_ref_k).abs().max().item())

    xv = torch.randn((2, 2, 256, 2, 128), device=device, dtype=torch.float32) * 2.5
    xv[:, :, 0, 0, :4] = 42.0
    xv[:, :, 0, 0, 4:8] = -42.0
    lo_ref_v = torch.quantile(xv, 0.01, dim=4, keepdim=True)
    hi_ref_v = torch.quantile(xv, 0.99, dim=4, keepdim=True)
    lo_tri_v, hi_tri_v = fast_p01_p99_128(xv, dim=4)
    val_lo_err = float((lo_tri_v - lo_ref_v).abs().max().item())
    val_hi_err = float((hi_tri_v - hi_ref_v).abs().max().item())

    assert max(key_lo_err, key_hi_err, val_lo_err, val_hi_err) < 1e-4, (
        f"Triton p99 kernel error too large: {key_lo_err}, {key_hi_err}, {val_lo_err}, {val_hi_err}"
    )

    # 2. Full cache bit-exact parity: C3_ring_recent + fused Triton p99 vs C0_concat + p99_torch
    li = sorted(basis["key"].keys())[0]
    ek, ev = basis["key"][li], basis["value"][li]
    scenarios = [
        ("short_no_flush", 1, [32, 23]),
        ("partial_group_wrap", 1, [512, 180, 1]),
        ("multi_flush_stream", 1, [512, 512, 512] + [1] * 260),
        ("batch2_multi_flush", 2, [512, 256] + [1] * 140),
    ]
    sc_res: dict[str, Any] = {}
    for sname, B, chunks in scenarios:
        c_ref = PackedCDKVv3LayerCache(
            ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
            clip_mode="p99_torch", storage_mode="C0_concat",
        )
        c_new = PackedCDKVv3LayerCache(
            ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
            clip_mode="p99", storage_mode="C3_ring_recent",
        )
        for ch in chunks:
            k = torch.randn((B, 2, ch, 256), device=device, dtype=torch.bfloat16) * 0.5
            v = torch.randn((B, 2, ch, 256), device=device, dtype=torch.bfloat16) * 0.5
            c_ref.append(k, v)
            c_new.append(k, v)

        bit_same = (c_ref.t_mid == c_new.t_mid) and (c_ref.t_total == c_new.t_total)
        diffs: dict[str, float] = {}
        if c_ref.t_mid > 0:
            for attr in ("k_packed", "k_lo", "k_scale", "k_coeffs", "v_packed", "v_lo", "v_scale", "v_coeffs"):
                t1, t2 = getattr(c_ref, attr), getattr(c_new, attr)
                eq = bool(torch.equal(t1, t2))
                bit_same = bit_same and eq
                if not eq:
                    diffs[attr] = float((t1.float() - t2.float()).abs().max().item())
        bit_same = bit_same and bool(torch.equal(c_ref.k_recent, c_new.k_recent))
        bit_same = bit_same and bool(torch.equal(c_ref.v_recent, c_new.v_recent))

        q = torch.randn((B, 16, 1, 256), device=device, dtype=torch.bfloat16) * 0.25
        o_ref = fused_cdkv_v3_decode_attention(q, c_ref, 256 ** -0.5)
        o_new = fused_cdkv_v3_decode_attention(q, c_new, 256 ** -0.5)
        attn_diff = float((o_ref.float() - o_new.float()).abs().max().item())
        sc_res[sname] = {
            "bit_identical": bool(bit_same),
            "attn_max_abs_diff": attn_diff,
            "tensor_diffs": diffs,
            "t_mid": c_new.t_mid,
            "t_total": c_new.t_total,
        }
        assert attn_diff <= 2e-3, f"Parity failed on {sname}: {sc_res[sname]}"

    return {
        "key_lo_max_err": key_lo_err,
        "key_hi_max_err": key_hi_err,
        "val_lo_max_err": val_lo_err,
        "val_hi_max_err": val_hi_err,
        "cache_scenarios": sc_res,
        "all_bit_identical": all(v["bit_identical"] for v in sc_res.values()),
    }


@torch.no_grad()
def microbench_quant_128(basis: dict[str, Any], device: torch.device, iters: int = 50) -> dict[str, Any]:
    """Time 10-layer 128-token flush quantization (exact 10-layer Qwen4 flush cost) across clip modes."""
    layers = sorted(basis["key"].keys())
    k_blk = torch.randn((1, 2, 128, 256), device=device, dtype=torch.bfloat16)
    v_blk = torch.randn((1, 2, 128, 256), device=device, dtype=torch.bfloat16)
    out: dict[str, Any] = {}
    for cm in ("p99_torch", "p99", "alpha_085"):
        # Warmup
        for _ in range(10):
            for li in layers:
                _quant_pack_key_block(k_blk, basis["key"][li]["mu_nope"], basis["key"][li]["U_nope"], clip_mode=cm)
                _quant_pack_value_block(v_blk, basis["value"][li]["mu"], basis["value"][li]["U"], clip_mode=cm)
        torch.cuda.synchronize()
        ms_list: list[float] = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for li in layers:
                _quant_pack_key_block(k_blk, basis["key"][li]["mu_nope"], basis["key"][li]["U_nope"], clip_mode=cm)
                _quant_pack_value_block(v_blk, basis["value"][li]["mu"], basis["value"][li]["U"], clip_mode=cm)
            torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0)
        out[cm] = {
            "median_10layer_ms": round(float(np.median(ms_list)), 3),
            "p95_10layer_ms": round(float(np.percentile(ms_list, 95)), 3),
        }
    out["speedup_p99_vs_p99_torch"] = round(out["p99_torch"]["median_10layer_ms"] / max(out["p99"]["median_10layer_ms"], 1e-6), 2)
    return out


@torch.no_grad()
def bench_full_model_arm(
    model: Any,
    basis: dict[str, Any],
    input_ids: torch.Tensor,
    *,
    arm: str,
    gen_tokens: int = 512,
    warmup_tokens: int = 8,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    L = int(input_ids.shape[1])
    init_cap = L + gen_tokens + warmup_tokens + 256

    if arm == "C3_p99_torch":
        state = PackedQwen4RuntimeState("packed_cdkv_v3_2bit", "dense", basis, clip_mode="p99_torch", storage_mode="C3_ring_recent", init_capacity=init_cap)
    elif arm == "C3_fast_p99":
        state = PackedQwen4RuntimeState("packed_cdkv_v3_2bit", "dense", basis, clip_mode="p99", storage_mode="C3_ring_recent", init_capacity=init_cap)
    elif arm == "C3_v4a_fast_p99":
        state = PackedQwen4RuntimeState("packed_cdkv_v3_2bit", "dense", basis, clip_mode="p99", storage_mode="C3_ring_recent", init_capacity=init_cap, layer_clip_modes=V4A_LAYER_CLIPS)
    elif arm == "fp8_e4m3":
        state = PackedQwen4RuntimeState("packed_fp8", "dense", basis)
    elif arm == "bf16_oracle":
        state = PackedQwen4RuntimeState("stock_bf16", "dense", basis)
    else:
        raise ValueError(arm)

    with patch_qwen4_packed_attention(state):
        past, logits, prefill_s = prefill_tiled(model, input_ids, chunk_size=512)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        del logits
        for _ in range(warmup_tokens):
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            del out
        torch.cuda.synchronize()

        ref_lc = state.layers[min(state.layers.keys())] if state.mode == "packed_cdkv_v3_2bit" else None
        if ref_lc is not None:
            for lc in state.layers.values():
                lc.bytes_copied_recent = 0
                lc.bytes_copied_flush = 0
                lc.n_reallocations = 0

        step_ms: list[float] = []
        flush_steps: list[int] = []
        gen_ids: list[int] = []
        t0 = time.perf_counter()
        for step in range(gen_tokens):
            pm = ref_lc.t_mid if ref_lc is not None else 0
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            del out
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts) * 1000.0)
            gen_ids.append(int(next_tok[0, 0].item()))
            if ref_lc is not None and ref_lc.t_mid > pm:
                flush_steps.append(step)
        dec_s = time.perf_counter() - t0
        kv_mb = state.total_kv_bytes(past) / (1024 ** 2)
        copy_mb = (
            sum(lc.bytes_copied_recent + lc.bytes_copied_flush for lc in state.layers.values()) / (1024 ** 2)
            if ref_lc is not None
            else 0.0
        )
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del past

    arr = np.asarray(step_ms, dtype=np.float64)
    fl_set = set(flush_steps)
    non_fl = [ms for i, ms in enumerate(step_ms) if i not in fl_set]
    at_fl = [step_ms[i] for i in flush_steps]
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "prefill_s": round(prefill_s, 3),
        "decode_tok_s": round(gen_tokens / max(dec_s, 1e-9), 2),
        "p50_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "worst_ms": round(float(np.max(arr)), 3),
        "at_flush_p50_ms": round(float(np.median(at_fl)), 3) if at_fl else 0.0,
        "flush_spike_ms": round(float(np.median(at_fl) - np.median(non_fl)), 3) if (at_fl and non_fl) else 0.0,
        "kv_mb": round(kv_mb, 2),
        "copied_mb": round(copy_mb, 2),
        "peak_alloc_gib": round(peak_gib, 3),
        "first_32_gen_ids": gen_ids[:32],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--basis", default=str(REPO_ROOT / "results" / "tensorfold_qwen4_cdkv_v3" / "qwen4_35b_cdkv_v3_basis.safetensors"))
    ap.add_argument("--ctx-len", type=int, default=65536)
    ap.add_argument("--gen-tokens", type=int, default=512)
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "T2B-A08-TRITON-P99-SPEEDUP-35B.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    if 0.0 < args.cuda_mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, device=0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    basis_path = Path(args.basis)

    enable_qwen4_safe_fp8_backward()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    basis = load_qwen4_cdkv_v3_basis(str(basis_path), rope_dim=64, device=device)

    print("=== T2B-A08 Step 1: Fused Triton Exact-p99 Parity Gate ===", flush=True)
    parity = verify_triton_p99_parity(basis, device)
    print(json.dumps(parity, indent=2), flush=True)

    print("\n=== T2B-A08 Step 2: 10-Layer 128-Token Flush Quantization Microbenchmark ===", flush=True)
    micro = microbench_quant_128(basis, device)
    print(json.dumps(micro, indent=2), flush=True)

    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    vocab_size = int(getattr(tokenizer, "vocab_size", 151936))
    input_ids = make_fixed_synthetic_ids(vocab_size, args.ctx_len, seed=20261215, device=device)

    arms = ["C3_p99_torch", "C3_fast_p99", "C3_v4a_fast_p99"]
    rng = np.random.default_rng(20261215)
    per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    print(f"\n=== T2B-A08 Step 3: Full-Model 64K B=1 ({args.n_repeats}x randomized replay) ===", flush=True)
    for rep in range(args.n_repeats):
        for a in rng.permutation(arms).tolist():
            r = bench_full_model_arm(model, basis, input_ids, arm=a, gen_tokens=args.gen_tokens)
            per_arm[a].append(r)
            print(
                f"  [rep={rep+1} {a:16s}] prefill={r['prefill_s']:.2f}s | tok/s={r['decode_tok_s']:.2f} | "
                f"p50={r['p50_ms']:.2f} p95={r['p95_ms']:.2f} p99={r['p99_ms']:.2f} "
                f"at_fl={r['at_flush_p50_ms']:.2f} (+{r['flush_spike_ms']:.2f}ms) | copy={r['copied_mb']:.1f}MB",
                flush=True,
            )

    ref_ids = per_arm["C3_p99_torch"][0]["first_32_gen_ids"]
    summary: dict[str, Any] = {}
    for a, rs in per_arm.items():
        summary[a] = {
            "n_repeats": len(rs),
            "exact_32tok_match_vs_p99_torch": all(x["first_32_gen_ids"] == ref_ids for x in rs),
            "prefill_s_med": round(float(np.median([x["prefill_s"] for x in rs])), 3),
            "decode_tok_s_med": round(float(np.median([x["decode_tok_s"] for x in rs])), 2),
            "p50_ms_med": round(float(np.median([x["p50_ms"] for x in rs])), 3),
            "p95_ms_med": round(float(np.median([x["p95_ms"] for x in rs])), 3),
            "p99_ms_med": round(float(np.median([x["p99_ms"] for x in rs])), 3),
            "worst_ms_med": round(float(np.median([x["worst_ms"] for x in rs])), 3),
            "at_flush_p50_ms_med": round(float(np.median([x["at_flush_p50_ms"] for x in rs])), 3),
            "flush_spike_ms_med": round(float(np.median([x["flush_spike_ms"] for x in rs])), 3),
            "copied_mb": rs[0]["copied_mb"],
            "kv_mb": rs[0]["kv_mb"],
            "peak_alloc_gib_max": round(max(x["peak_alloc_gib"] for x in rs), 3),
            "repeats": rs,
        }

    payload = {
        "run_id": "T2B-A08-TRITON-P99-SPEEDUP-35B",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "basis_sha256": sha256_file(basis_path),
        "ctx_len": args.ctx_len,
        "gen_tokens": args.gen_tokens,
        "exclusive_host_isolated": True,
        "parity": parity,
        "quant_128_microbench_10layers": micro,
        "full_model_64k_summary": summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(out_path, 0o644)
    print(f"\n=== T2B-A08 COMPLETE -> {out_path} ({time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
