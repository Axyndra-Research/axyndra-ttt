"""T2B-A10: Deferred Extreme-Context Replay (128K B=1 3x + 256K B=1 2x) on Qwen/Qwen4-35B-A3B-FP8 (Spark GB10).

MUST run with exclusive host isolation (RTX 3090 completely idle).
Compares:
  - 128K B=1 (3x randomized replay, 512 decode tokens, 4 full flushes at 2x concat cost):
      C0_concat (p99_torch) vs C3_ring_fast_p99 (promoted C3 + fused Triton p99) vs fp8_e4m3 vs bf16_oracle
  - 256K B=1 (2x randomized replay, 256 decode tokens, 2 full flushes at 4x concat cost):
      C0_concat (p99_torch) vs C3_ring_fast_p99 + single safe OOM-guarded headroom probe of fp8_e4m3 & bf16_oracle!

Records exact prefill_s, ttft_ms, steady decode tok/s, p50/p95/p99/worst/at-flush latency (ms),
decode bytes copied, valid vs allocated KV MB, peak VRAM GiB, and exact 32-tok generation parity!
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
from src.ttt_minsr.qwen4_adapter import (
    enable_qwen4_safe_fp8_backward,
    load_qwen4_cdkv_v3_basis,
)


@torch.no_grad()
def bench_extreme_arm(
    model: Any,
    basis: dict[str, Any],
    input_ids: torch.Tensor,
    *,
    arm: str,
    gen_tokens: int,
    warmup_tokens: int = 8,
    prefill_chunk: int = 512,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    L = int(input_ids.shape[1])
    init_cap = L + gen_tokens + warmup_tokens + 256

    try:
        if arm == "C0_p99_torch":
            state = PackedQwen4RuntimeState("packed_cdkv_v3_2bit", "dense", basis, clip_mode="p99_torch", storage_mode="C0_concat")
        elif arm == "C3_fast_p99":
            state = PackedQwen4RuntimeState("packed_cdkv_v3_2bit", "dense", basis, clip_mode="p99", storage_mode="C3_ring_recent", init_capacity=init_cap)
        elif arm == "fp8_e4m3":
            state = PackedQwen4RuntimeState("packed_fp8", "dense", basis)
        elif arm == "bf16_oracle":
            state = PackedQwen4RuntimeState("stock_bf16", "dense", basis)
        else:
            raise ValueError(arm)

        with patch_qwen4_packed_attention(state):
            torch.cuda.synchronize()
            t_ttft0 = time.perf_counter()
            past, logits, prefill_s = prefill_tiled(model, input_ids, chunk_size=prefill_chunk)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            del logits
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t_ttft0) * 1000.0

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

            valid_kv_mb = state.total_kv_bytes(past) / (1024 ** 2)
            alloc_kv_mb = (
                sum(lc.allocated_bytes() for lc in state.layers.values()) / (1024 ** 2)
                if ref_lc is not None
                else valid_kv_mb
            )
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
        res = {
            "status": "ok",
            "arm": arm,
            "prompt_len": L,
            "gen_tokens": gen_tokens,
            "prefill_s": round(prefill_s, 3),
            "ttft_ms": round(ttft_ms, 2),
            "decode_tok_s": round(gen_tokens / max(dec_s, 1e-9), 2),
            "p50_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "worst_ms": round(float(np.max(arr)), 3),
            "at_flush_p50_ms": round(float(np.median(at_fl)), 3) if at_fl else 0.0,
            "flush_spike_ms": round(float(np.median(at_fl) - np.median(non_fl)), 3) if (at_fl and non_fl) else 0.0,
            "n_flushes": len(flush_steps),
            "valid_kv_mb": round(valid_kv_mb, 2),
            "allocated_kv_mb": round(alloc_kv_mb, 2),
            "copied_mb": round(copy_mb, 2),
            "peak_alloc_gib": round(peak_gib, 3),
            "first_32_gen_ids": gen_ids[:32],
        }
    except torch.cuda.OutOfMemoryError as e:
        res = {
            "status": "oom",
            "arm": arm,
            "prompt_len": L,
            "gen_tokens": gen_tokens,
            "error": str(e)[:300],
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        }
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return res


def summarize_sc(per_arm: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    ref_ids = None
    if "C0_p99_torch" in per_arm and per_arm["C0_p99_torch"] and per_arm["C0_p99_torch"][0].get("status") == "ok":
        ref_ids = per_arm["C0_p99_torch"][0]["first_32_gen_ids"]
    out: dict[str, Any] = {}
    for a, rs in per_arm.items():
        ok_rs = [x for x in rs if x.get("status") == "ok"]
        if not ok_rs:
            out[a] = {"status": "oom", "n_repeats": len(rs), "repeats": rs}
            continue
        out[a] = {
            "status": "ok",
            "n_repeats": len(ok_rs),
            "exact_32tok_match_vs_c0": (all(x["first_32_gen_ids"] == ref_ids for x in ok_rs) if ref_ids is not None else None),
            "prefill_s_med": round(float(np.median([x["prefill_s"] for x in ok_rs])), 3),
            "decode_tok_s_med": round(float(np.median([x["decode_tok_s"] for x in ok_rs])), 2),
            "decode_tok_s_std": round(float(np.std([x["decode_tok_s"] for x in ok_rs])), 3),
            "p50_ms_med": round(float(np.median([x["p50_ms"] for x in ok_rs])), 3),
            "p95_ms_med": round(float(np.median([x["p95_ms"] for x in ok_rs])), 3),
            "p99_ms_med": round(float(np.median([x["p99_ms"] for x in ok_rs])), 3),
            "worst_ms_med": round(float(np.median([x["worst_ms"] for x in ok_rs])), 3),
            "at_flush_p50_ms_med": round(float(np.median([x["at_flush_p50_ms"] for x in ok_rs])), 3),
            "flush_spike_ms_med": round(float(np.median([x["flush_spike_ms"] for x in ok_rs])), 3),
            "copied_mb": ok_rs[0]["copied_mb"],
            "valid_kv_mb": ok_rs[0]["valid_kv_mb"],
            "allocated_kv_mb": ok_rs[0]["allocated_kv_mb"],
            "peak_alloc_gib_max": round(max(x["peak_alloc_gib"] for x in ok_rs), 3),
            "repeats": rs,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--basis", default=str(REPO_ROOT / "results" / "tensorfold_qwen4_cdkv_v3" / "qwen4_35b_cdkv_v3_basis.safetensors"))
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "T2B-A10-EXTREME-128K-256K-35B.json"))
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
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    vocab_size = int(getattr(tokenizer, "vocab_size", 151936))

    scenarios = [
        {"name": "ctx_131072_b1_3x", "L": 131072, "gen": 512, "reps": 3, "arms": ["C0_p99_torch", "C3_fast_p99", "fp8_e4m3", "bf16_oracle"]},
        {"name": "ctx_262144_b1_2x", "L": 262144, "gen": 256, "reps": 2, "arms": ["C0_p99_torch", "C3_fast_p99"]},
        {"name": "ctx_262144_b1_headroom_probe", "L": 262144, "gen": 128, "reps": 1, "arms": ["fp8_e4m3", "bf16_oracle"]},
    ]
    rng = np.random.default_rng(20261215)
    results: dict[str, Any] = {}

    for sc in scenarios:
        sname, L, gen, reps, arms = sc["name"], sc["L"], sc["gen"], sc["reps"], sc["arms"]
        print(f"\n=== T2B-A10 Scenario {sname} (L={L}, B=1, gen={gen}, reps={reps}) ===", flush=True)
        input_ids = make_fixed_synthetic_ids(vocab_size, L, seed=20261215, device=device)
        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        for rep in range(reps):
            for a in rng.permutation(arms).tolist():
                r = bench_extreme_arm(model, basis, input_ids, arm=a, gen_tokens=gen)
                per_arm[a].append(r)
                if r["status"] == "ok":
                    print(
                        f"  [{sname} rep={rep+1} {a:13s}] tok/s={r['decode_tok_s']:.2f} | "
                        f"p50={r['p50_ms']:.2f} p95={r['p95_ms']:.2f} p99={r['p99_ms']:.2f} "
                        f"at_fl={r['at_flush_p50_ms']:.2f} (+{r['flush_spike_ms']:.2f}) | "
                        f"pf={r['prefill_s']:.1f}s kv={r['valid_kv_mb']:.1f}MB copy={r['copied_mb']:.1f}MB peak={r['peak_alloc_gib']:.2f}G",
                        flush=True,
                    )
                else:
                    print(f"  [{sname} rep={rep+1} {a:13s}] OOM peak={r['peak_alloc_gib']:.2f}G err={r['error']}", flush=True)
        results[sname] = summarize_sc(per_arm)
        del input_ids
        gc.collect()
        torch.cuda.empty_cache()

        payload = {
            "run_id": "T2B-A10-EXTREME-128K-256K-35B",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "basis_sha256": sha256_file(basis_path),
            "exclusive_host_isolated": True,
            "scenarios": results,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.chmod(out_path, 0o644)

    print(f"\n=== T2B-A10 COMPLETE -> {out_path} ({time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
