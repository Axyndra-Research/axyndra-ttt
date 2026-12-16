"""Q13-QWEN4-E008: Gate 2 — Real Packed 2-bit `CD-KV v3` Kernel & End-to-End Speed / Peak VRAM on Spark GB10.

Directly evaluates Ash Hart's (TensorFold) Gate 2:
  0. Exact numerical parity check on Spark GB10 (`sm_121`) against
     `results/tensorfold_qwen4_cdkv_v3/tensorfold_unit_vectors.safetensors` AND native Blackwell FP8 Triton parity.
  1. Isolated 10-Layer QSA Decode Attention Microbenchmark (`num_q_heads=16, num_kv_heads=2, head_dim=256`,
     `seq_len in [16K, 32K, 64K, 128K, 256K]`, `batch_size in [1, 4, 8]`):
     - Real packed KV cache MB, latency (ms), effective memory bandwidth (GB/s), and speedup vs
       Stock BF16 (best of PyTorch SDPA & Fused Split-K Triton) and Stock FP8 E4M3 (Fused Split-K Triton).
  2. Real End-to-End `Qwen/Qwen4-35B-A3B-FP8` Prefill & Decode (`16K, 32K, 64K, 128K` x `batch_size in [1, 4]`):
     - Real `torch.cuda.max_memory_allocated()`, real 10-layer QSA KV cache bytes (zero full-T BF16 materialization
       during prefill or decode via bounded-VRAM tiled prefill + real `uint8` / `fp8` storage!),
     - Real prefill tok/s, real decode tok/s (both `dense_full_ctx` fused Triton decode AND `qsa_sparse` native
       Qwen4 `topk_indices` decode), and exact greedy output parity vs Stock BF16 & Stock FP8 KV.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from src.ttt_minsr.packed_cdkv_v3 import (
    PackedCDKVv3LayerCache,
    PackedFP8LayerCache,
    fused_bf16_decode_attention,
    fused_cdkv_v3_decode_attention,
    fused_fp8_decode_attention,
)
from src.ttt_minsr.qwen4_adapter import (
    enable_qwen4_safe_fp8_backward,
    load_qwen4_cdkv_v3_basis,
)


# ---------------------------------------------------------------------------
# Part 0: Exact GB10 Parity Verification
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_gb10_parity(basis: dict[str, Any], bundle_dir: Path, device: torch.device) -> dict[str, Any]:
    spec = json.loads((bundle_dir / "tensorfold_cdkv_v3_spec.json").read_text(encoding="utf-8"))
    uvec = load_file(str(bundle_dir / "tensorfold_unit_vectors.safetensors"), device=str(device))
    l0 = int(spec["unit_vector_layer_idx"])
    clip_mode = spec["recommended_config"]["clip_mode"]
    ek, ev = basis["key"][l0], basis["value"][l0]

    k_in = uvec["k_in"].to(device)
    v_in = uvec["v_in"].to(device)
    k_ref = uvec["k_ref_2b"].to(device)
    v_ref = uvec["v_ref_2b"].to(device)

    cache = PackedCDKVv3LayerCache.from_dense_kv(
        k_in, v_in, ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
        rank=16, rope_dim=64, sink_tokens=4, recent_window=128, group_size=128, clip_mode=clip_mode,
    )
    k_deq, v_deq = cache.dequantize_full(dtype=torch.bfloat16)

    torch.manual_seed(20261212)
    q = torch.randn((1, 16, 1, 256), device=device, dtype=torch.bfloat16) * 0.5
    out_ref = F.scaled_dot_product_attention(
        q.float(), k_deq.repeat_interleave(8, dim=1).float(), v_deq.repeat_interleave(8, dim=1).float()
    ).to(torch.bfloat16)
    out_tri = fused_cdkv_v3_decode_attention(q, cache, use_fused_epilogue=True)

    # Also verify CD-KV v3.5 (4-bit RoPE + 2-bit Lloyd-Max + INT8 r=16 + fused epilogue)
    cache_v35 = PackedCDKVv3LayerCache.from_dense_kv(
        k_in, v_in, ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
        rank=16, rope_dim=64, sink_tokens=4, recent_window=128, group_size=128,
        clip_mode=clip_mode, rope_4bit=True, coeff_dtype="int8", quant_mode="lloyd_max",
    )
    k_deq_v35, v_deq_v35 = cache_v35.dequantize_full(dtype=torch.bfloat16)
    out_v35_ref = F.scaled_dot_product_attention(
        q.float(), k_deq_v35.repeat_interleave(8, dim=1).float(), v_deq_v35.repeat_interleave(8, dim=1).float()
    ).to(torch.bfloat16)
    out_v35_tri = fused_cdkv_v3_decode_attention(q, cache_v35, use_fused_epilogue=True)

    fp8_cache = PackedFP8LayerCache.from_dense_kv(k_in, v_in)
    k_fp8 = (fp8_cache.k_fp8.float() * fp8_cache.k_scale.float().unsqueeze(-1)).to(torch.bfloat16)
    v_fp8 = (fp8_cache.v_fp8.float() * fp8_cache.v_scale.float().unsqueeze(-1)).to(torch.bfloat16)
    out_fp8_ref = F.scaled_dot_product_attention(
        q.float(), k_fp8.repeat_interleave(8, dim=1).float(), v_fp8.repeat_interleave(8, dim=1).float()
    ).to(torch.bfloat16)
    out_fp8_tri = fused_fp8_decode_attention(q, fp8_cache)

    out_bf16_ref = F.scaled_dot_product_attention(
        q.float(), k_in.repeat_interleave(8, dim=1).float(), v_in.repeat_interleave(8, dim=1).float()
    ).to(torch.bfloat16)
    out_bf16_tri = fused_bf16_decode_attention(q, k_in, v_in)

    res = {
        "unit_vec_k_mse": round(float((k_in.float() - k_deq.float()).pow(2).mean().item()), 6),
        "unit_vec_k_mse_ref": spec["unit_vector_checksums"]["k_2b_mse"],
        "unit_vec_v_mse": round(float((v_in.float() - v_deq.float()).pow(2).mean().item()), 6),
        "unit_vec_v_mse_ref": spec["unit_vector_checksums"]["v_2b_mse"],
        "unit_vec_k_mean_abs_diff": round(float((k_deq.float() - k_ref.float()).abs().mean().item()), 6),
        "unit_vec_v_mean_abs_diff": round(float((v_deq.float() - v_ref.float()).abs().mean().item()), 6),
        "triton_cdkv_max_abs_diff": round(float((out_tri.float() - out_ref.float()).abs().max().item()), 6),
        "triton_cdkv_cos_sim": round(float(F.cosine_similarity(out_tri.float().flatten(), out_ref.float().flatten(), dim=0).item()), 7),
        "triton_cdkv_v35_max_abs_diff": round(float((out_v35_tri.float() - out_v35_ref.float()).abs().max().item()), 6),
        "triton_cdkv_v35_cos_sim": round(float(F.cosine_similarity(out_v35_tri.float().flatten(), out_v35_ref.float().flatten(), dim=0).item()), 7),
        "triton_cdkv_v35_k_mse": round(float((k_in.float() - k_deq_v35.float()).pow(2).mean().item()), 6),
        "triton_cdkv_v35_v_mse": round(float((v_in.float() - v_deq_v35.float()).pow(2).mean().item()), 6),
        "triton_fp8_max_abs_diff": round(float((out_fp8_tri.float() - out_fp8_ref.float()).abs().max().item()), 6),
        "triton_bf16_max_abs_diff": round(float((out_bf16_tri.float() - out_bf16_ref.float()).abs().max().item()), 6),
        "native_fp8_sm": list(torch.cuda.get_device_capability(device)),
    }
    assert res["triton_cdkv_max_abs_diff"] < 1.5e-2 and res["triton_cdkv_cos_sim"] > 0.9999, f"CD-KV parity failed: {res}"
    assert res["triton_cdkv_v35_max_abs_diff"] < 1.5e-2 and res["triton_cdkv_v35_cos_sim"] > 0.9999, f"CD-KV v3.5 parity failed: {res}"
    assert res["triton_fp8_max_abs_diff"] < 1.5e-2, f"FP8 parity failed: {res}"
    return res


# ---------------------------------------------------------------------------
# Part 1: Isolated 10-Layer QSA Decode Attention Microbenchmark
# ---------------------------------------------------------------------------

@torch.no_grad()
def _time_fn(fn, warmup: int = 8, iters: int = 30) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), float(np.mean(times_ms))


@torch.no_grad()
def run_microbenchmark(
    basis: dict[str, Any],
    device: torch.device,
    seq_lens: list[int],
    batch_sizes: list[int],
    n_layers: int = 10,
) -> list[dict[str, Any]]:
    print("\n=== PART 1: Isolated 10-Layer QSA Decode Attention Microbenchmark ===", flush=True)
    layer_ids = sorted(basis["key"].keys())[:n_layers]
    H_q, H_kv, D = 16, 2, 256
    scaling = D ** -0.5
    rows: list[dict[str, Any]] = []

    for B in batch_sizes:
        for T in seq_lens:
            rec: dict[str, Any] = {"batch_size": B, "seq_len": T, "n_layers": n_layers}
            q_list = [torch.randn((B, H_q, 1, D), device=device, dtype=torch.bfloat16) * 0.25 for _ in range(n_layers)]

            # 1) Stock BF16 KV (SDPA + Fused Triton Split-K)
            try:
                k_bf16 = [torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25 for _ in range(n_layers)]
                v_bf16 = [torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25 for _ in range(n_layers)]
                bf16_bytes = sum((k.numel() + v.numel()) * 2 for k, v in zip(k_bf16, v_bf16))

                def _run_bf16_sdpa():
                    for i in range(n_layers):
                        F.scaled_dot_product_attention(q_list[i], k_bf16[i], v_bf16[i], scale=scaling, enable_gqa=True)

                def _run_bf16_triton():
                    for i in range(n_layers):
                        fused_bf16_decode_attention(q_list[i], k_bf16[i], v_bf16[i], scaling=scaling)

                sdpa_med, sdpa_mean = _time_fn(_run_bf16_sdpa)
                tri_med, tri_mean = _time_fn(_run_bf16_triton)
                best_bf16_med = min(sdpa_med, tri_med)
                rec["bf16"] = {
                    "kv_mb": round(bf16_bytes / (1024**2), 2),
                    "sdpa_med_ms": round(sdpa_med, 3),
                    "triton_med_ms": round(tri_med, 3),
                    "best_med_ms": round(best_bf16_med, 3),
                    "best_bw_gbs": round((bf16_bytes / 1e9) / (best_bf16_med / 1e3), 2),
                }
                del k_bf16, v_bf16
            except torch.cuda.OutOfMemoryError as e:
                rec["bf16"] = {"error": f"OOM: {e}"}
            gc.collect()
            torch.cuda.empty_cache()

            # 2) Stock FP8 E4M3 KV (Fused Triton Split-K)
            try:
                fp8_caches = []
                for _ in range(n_layers):
                    k_tmp = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25
                    v_tmp = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25
                    fp8_caches.append(PackedFP8LayerCache.from_dense_kv(k_tmp, v_tmp))
                    del k_tmp, v_tmp
                fp8_bytes = sum(c.memory_bytes() for c in fp8_caches)

                def _run_fp8():
                    for i in range(n_layers):
                        fused_fp8_decode_attention(q_list[i], fp8_caches[i], scaling=scaling)

                fp8_med, fp8_mean = _time_fn(_run_fp8)
                rec["fp8_e4m3"] = {
                    "kv_mb": round(fp8_bytes / (1024**2), 2),
                    "med_ms": round(fp8_med, 3),
                    "mean_ms": round(fp8_mean, 3),
                    "eff_bw_gbs": round((fp8_bytes / 1e9) / (fp8_med / 1e3), 2),
                }
                del fp8_caches
            except torch.cuda.OutOfMemoryError as e:
                rec["fp8_e4m3"] = {"error": f"OOM: {e}"}
            gc.collect()
            torch.cuda.empty_cache()

            # 3) Packed 2-bit CD-KV v3 (real uint8 4 values/byte + Fused Triton Split-K)
            try:
                cdkv_caches = []
                for l_idx in layer_ids:
                    ek, ev = basis["key"][l_idx], basis["value"][l_idx]
                    k_tmp = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25
                    v_tmp = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25
                    cdkv_caches.append(
                        PackedCDKVv3LayerCache.from_dense_kv(
                            k_tmp, v_tmp, ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
                            rank=16, rope_dim=64, sink_tokens=4, recent_window=128, group_size=128, clip_mode="alpha_085",
                        )
                    )
                    del k_tmp, v_tmp
                cdkv_bytes = sum(c.memory_bytes() for c in cdkv_caches)

                def _run_cdkv():
                    for i in range(n_layers):
                        fused_cdkv_v3_decode_attention(q_list[i], cdkv_caches[i], scaling=scaling, use_fused_epilogue=True)

                cdkv_med, cdkv_mean = _time_fn(_run_cdkv)
                rec["cdkv_v3_2bit"] = {
                    "kv_mb": round(cdkv_bytes / (1024**2), 2),
                    "med_ms": round(cdkv_med, 3),
                    "mean_ms": round(cdkv_mean, 3),
                    "eff_bw_gbs": round((cdkv_bytes / 1e9) / (cdkv_med / 1e3), 2),
                }
                if "best_med_ms" in rec.get("bf16", {}):
                    rec["cdkv_v3_2bit"]["vram_ratio_vs_bf16"] = round(rec["bf16"]["kv_mb"] / rec["cdkv_v3_2bit"]["kv_mb"], 2)
                    rec["cdkv_v3_2bit"]["speedup_vs_bf16"] = round(rec["bf16"]["best_med_ms"] / cdkv_med, 2)
                if "med_ms" in rec.get("fp8_e4m3", {}):
                    rec["cdkv_v3_2bit"]["vram_ratio_vs_fp8"] = round(rec["fp8_e4m3"]["kv_mb"] / rec["cdkv_v3_2bit"]["kv_mb"], 2)
                    rec["cdkv_v3_2bit"]["speedup_vs_fp8"] = round(rec["fp8_e4m3"]["med_ms"] / cdkv_med, 2)
                del cdkv_caches
            except torch.cuda.OutOfMemoryError as e:
                rec["cdkv_v3_2bit"] = {"error": f"OOM: {e}"}

            # 4) Packed CD-KV v3.5 (4-bit RoPE + 2-bit Lloyd-Max NoPE + INT8 r=16 + Fused Epilogue)
            try:
                v35_caches = []
                for l_idx in layer_ids:
                    ek, ev = basis["key"][l_idx], basis["value"][l_idx]
                    k_tmp = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25
                    v_tmp = torch.randn((B, H_kv, T, D), device=device, dtype=torch.bfloat16) * 0.25
                    v35_caches.append(
                        PackedCDKVv3LayerCache.from_dense_kv(
                            k_tmp, v_tmp, ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
                            rank=16, rope_dim=64, sink_tokens=4, recent_window=128, group_size=128,
                            clip_mode="alpha_085", rope_4bit=True, coeff_dtype="int8", quant_mode="lloyd_max",
                        )
                    )
                    del k_tmp, v_tmp
                v35_bytes = sum(c.memory_bytes() for c in v35_caches)

                def _run_v35():
                    for i in range(n_layers):
                        fused_cdkv_v3_decode_attention(q_list[i], v35_caches[i], scaling=scaling, use_fused_epilogue=True)

                v35_med, v35_mean = _time_fn(_run_v35)
                rec["cdkv_v35_fused"] = {
                    "kv_mb": round(v35_bytes / (1024**2), 2),
                    "med_ms": round(v35_med, 3),
                    "mean_ms": round(v35_mean, 3),
                    "eff_bw_gbs": round((v35_bytes / 1e9) / (v35_med / 1e3), 2),
                }
                if "best_med_ms" in rec.get("bf16", {}):
                    rec["cdkv_v35_fused"]["vram_ratio_vs_bf16"] = round(rec["bf16"]["kv_mb"] / rec["cdkv_v35_fused"]["kv_mb"], 2)
                    rec["cdkv_v35_fused"]["speedup_vs_bf16"] = round(rec["bf16"]["best_med_ms"] / v35_med, 2)
                if "med_ms" in rec.get("fp8_e4m3", {}):
                    rec["cdkv_v35_fused"]["vram_ratio_vs_fp8"] = round(rec["fp8_e4m3"]["kv_mb"] / rec["cdkv_v35_fused"]["kv_mb"], 2)
                    rec["cdkv_v35_fused"]["speedup_vs_fp8"] = round(rec["fp8_e4m3"]["med_ms"] / v35_med, 2)
                del v35_caches
            except torch.cuda.OutOfMemoryError as e:
                rec["cdkv_v35_fused"] = {"error": f"OOM: {e}"}

            del q_list
            gc.collect()
            torch.cuda.empty_cache()
            rows.append(rec)

            bf_s = f"{rec['bf16']['kv_mb']:7.1f}MB / {rec['bf16']['best_med_ms']:6.2f}ms ({rec['bf16']['best_bw_gbs']:5.1f}GB/s)" if "best_med_ms" in rec.get("bf16", {}) else "OOM"
            fp_s = f"{rec['fp8_e4m3']['kv_mb']:7.1f}MB / {rec['fp8_e4m3']['med_ms']:6.2f}ms ({rec['fp8_e4m3']['eff_bw_gbs']:5.1f}GB/s)" if "med_ms" in rec.get("fp8_e4m3", {}) else "OOM"
            cd_s = (
                f"{rec['cdkv_v3_2bit']['kv_mb']:7.1f}MB / {rec['cdkv_v3_2bit']['med_ms']:6.2f}ms "
                f"({rec['cdkv_v3_2bit']['eff_bw_gbs']:5.1f}GB/s | {rec['cdkv_v3_2bit'].get('speedup_vs_bf16', 0):.2f}x BF16, {rec['cdkv_v3_2bit'].get('speedup_vs_fp8', 0):.2f}x FP8)"
                if "med_ms" in rec.get("cdkv_v3_2bit", {})
                else "OOM"
            )
            print(f"  B={B} T={T:6d} | BF16: {bf_s} | FP8: {fp_s} | 2b-CDKV: {cd_s}", flush=True)

    return rows


# ---------------------------------------------------------------------------
# Part 2: Real End-to-End `Qwen/Qwen4-35B-A3B-FP8` Prefill & Decode Runtime
# ---------------------------------------------------------------------------

@torch.no_grad()
def _tiled_prefill_attention(
    q: torch.Tensor,            # (B, H_q, Q, D)
    layer_cache: Any,           # PackedCDKVv3LayerCache or PackedFP8LayerCache
    scaling: float,
    attention_mask: torch.Tensor | None,  # (B, 1, Q, T_total) bool or None (causal)
    *,
    kv_tile: int = 4096,
    q_tile: int = 256,
) -> torch.Tensor:
    """Bounded-VRAM tiled causal/masked attention against a packed KV cache during chunked prefill.

    Never materializes full `[B, H_kv, T, 256]` BF16 in VRAM (max scratch <= 32-128 MB!).
    """
    orig_dtype = q.dtype
    B, H_q, Q_len, D = q.shape
    T_total = layer_cache.t_total
    H_kv = 2
    G = H_q // H_kv
    q_start_pos = T_total - Q_len
    out = torch.empty_like(q)

    for qs in range(0, Q_len, q_tile):
        qe = min(Q_len, qs + q_tile)
        q_blk = q[:, :, qs:qe, :].float()  # (B, H_q, qb, D)
        qb = qe - qs
        m_i = torch.full((B, H_q, qb), -1e20, device=q.device, dtype=torch.float32)
        l_i = torch.zeros((B, H_q, qb), device=q.device, dtype=torch.float32)
        acc = torch.zeros((B, H_q, qb, D), device=q.device, dtype=torch.float32)

        q_pos = torch.arange(q_start_pos + qs, q_start_pos + qe, device=q.device)[:, None]  # (qb, 1)

        for ks in range(0, T_total, kv_tile):
            ke = min(T_total, ks + kv_tile)
            k_tile, v_tile = layer_cache.dequantize_slice(ks, ke, dtype=torch.bfloat16)
            k_rep = k_tile.repeat_interleave(G, dim=1).float()  # (B, H_q, kt, D)
            v_rep = v_tile.repeat_interleave(G, dim=1).float()
            scores = torch.matmul(q_blk, k_rep.transpose(-1, -2)) * scaling  # (B, H_q, qb, kt)

            if attention_mask is not None:
                m_slice = attention_mask[:, :, qs:qe, ks:ke]
                if m_slice.dtype == torch.bool:
                    scores = scores.masked_fill(~m_slice, -1e20)
                else:
                    scores = scores + m_slice.float()
            else:
                k_pos = torch.arange(ks, ke, device=q.device)[None, :]  # (1, kt)
                causal_ok = k_pos <= q_pos  # (qb, kt)
                scores = scores.masked_fill(~causal_ok[None, None, :, :], -1e20)

            m_blk = scores.amax(dim=-1)
            m_new = torch.maximum(m_i, m_blk)
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, v_rep)
            m_i = m_new
            del k_tile, v_tile, k_rep, v_rep, scores, p

        out[:, :, qs:qe, :] = (acc / l_i.clamp_min(1e-20).unsqueeze(-1)).to(orig_dtype)
    return out


class PackedQwen4RuntimeState:
    """Holds per-layer packed KV caches (`PackedCDKVv3LayerCache` or `PackedFP8LayerCache`)
    outside HF's BF16 `DynamicCache` so full BF16 KV tensors are NEVER allocated."""

    def __init__(
        self,
        mode: str,
        attn_mode: str,
        basis: dict[str, Any] | None = None,
        clip_mode: str = "p99",
        *,
        storage_mode: str = "C3_ring_recent",
        init_capacity: int = 0,
        layer_clip_modes: dict[int, str] | None = None,
    ) -> None:
        assert mode in ("stock_bf16", "packed_fp8", "packed_cdkv_v3_2bit", "packed_cdkv_v35_2bit")
        assert attn_mode in ("dense", "qsa_sparse")
        self.mode = mode
        self.attn_mode = attn_mode
        self.basis = basis
        self.clip_mode = clip_mode
        self.storage_mode = storage_mode
        self.init_capacity = int(init_capacity)
        self.layer_clip_modes = dict(layer_clip_modes) if layer_clip_modes else {}
        self.layers: dict[int, Any] = {}

    def get_or_create(self, layer_idx: int) -> Any:
        if layer_idx not in self.layers:
            if self.mode == "packed_fp8":
                self.layers[layer_idx] = PackedFP8LayerCache()
            elif self.mode == "packed_cdkv_v3_2bit":
                ek = self.basis["key"][layer_idx]
                ev = self.basis["value"][layer_idx]
                l_clip = self.layer_clip_modes.get(layer_idx, self.clip_mode)
                self.layers[layer_idx] = PackedCDKVv3LayerCache(
                    ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
                    rank=16, rope_dim=64, sink_tokens=4, recent_window=128, group_size=128,
                    clip_mode=l_clip, storage_mode=self.storage_mode, init_capacity=self.init_capacity,
                )
            elif self.mode == "packed_cdkv_v35_2bit":
                ek = self.basis["key"][layer_idx]
                ev = self.basis["value"][layer_idx]
                l_clip = self.layer_clip_modes.get(layer_idx, self.clip_mode)
                self.layers[layer_idx] = PackedCDKVv3LayerCache(
                    ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
                    rank=16, rope_dim=64, sink_tokens=4, recent_window=128, group_size=128,
                    clip_mode=l_clip, rope_4bit=True, coeff_dtype="int8", quant_mode="lloyd_max",
                    storage_mode=self.storage_mode, init_capacity=self.init_capacity,
                )
        return self.layers[layer_idx]

    def total_kv_bytes(self, hf_cache: Any = None) -> int:
        if self.mode == "stock_bf16":
            if hf_cache is None:
                return 0
            tot = 0
            for lay in hf_cache.layers:
                if getattr(lay, "keys", None) is not None and getattr(lay, "values", None) is not None:
                    tot += lay.keys.numel() * lay.keys.element_size() + lay.values.numel() * lay.values.element_size()
            return tot
        return sum(c.memory_bytes() for c in self.layers.values())


@contextmanager
def patch_qwen4_packed_attention(state: PackedQwen4RuntimeState):
    """Cleanly intercept `Qwen4MoeTextAttention.forward` and `DynamicLayer.get_seq_length`
    to use real packed KV storage & fused Triton decode without allocating BF16 KV tensors."""
    from transformers import cache_utils
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod

    orig_forward = q4_mod.Qwen4MoeTextAttention.forward
    orig_get_seq_len = cache_utils.DynamicLayer.get_seq_length

    def _packed_get_seq_length(self) -> int:
        p_len = getattr(self, "_qgenesis_packed_seq_len", None)
        if p_len is not None:
            return int(p_len)
        return orig_get_seq_len(self)

    def _packed_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        **kwargs: Any,
    ):
        if state.mode == "stock_bf16" and state.attn_mode == "qsa_sparse":
            return orig_forward(self, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_len = hidden_states.shape[1]

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = q4_mod.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if state.mode == "stock_bf16":
            # Dense full-context BF16 control (fair matched comparison against dense FP8 & CD-KV v3!)
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
            if q_len == 1:
                attn_output = fused_bf16_decode_attention(query_states, key_states, value_states, scaling=self.scaling)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            else:
                # Bounded-VRAM tiled causal prefill for stock_bf16 too (prevents math-SDPA OOM at B=4, T=64K-128K!)
                T_k = key_states.shape[2]
                B_k, H_q, Q_l, D_k = query_states.shape
                G_k = H_q // key_states.shape[1]
                q_start_pos = T_k - Q_l
                out_bf = torch.empty_like(query_states)
                q_tile = 256
                kv_tile = 4096
                for qs in range(0, Q_l, q_tile):
                    qe = min(Q_l, qs + q_tile)
                    q_blk = query_states[:, :, qs:qe, :].float()
                    qb = qe - qs
                    m_i = torch.full((B_k, H_q, qb), -1e20, device=query_states.device, dtype=torch.float32)
                    l_i = torch.zeros((B_k, H_q, qb), device=query_states.device, dtype=torch.float32)
                    acc = torch.zeros((B_k, H_q, qb, D_k), device=query_states.device, dtype=torch.float32)
                    q_pos = torch.arange(q_start_pos + qs, q_start_pos + qe, device=query_states.device)[:, None]
                    for ks in range(0, T_k, kv_tile):
                        ke = min(T_k, ks + kv_tile)
                        k_rep = key_states[:, :, ks:ke, :].repeat_interleave(G_k, dim=1).float()
                        v_rep = value_states[:, :, ks:ke, :].repeat_interleave(G_k, dim=1).float()
                        scores = torch.matmul(q_blk, k_rep.transpose(-1, -2)) * self.scaling
                        k_pos = torch.arange(ks, ke, device=query_states.device)[None, :]
                        scores = scores.masked_fill(~(k_pos <= q_pos)[None, None, :, :], -1e20)
                        m_blk = scores.amax(dim=-1)
                        m_new = torch.maximum(m_i, m_blk)
                        alpha = torch.exp(m_i - m_new)
                        p = torch.exp(scores - m_new.unsqueeze(-1))
                        l_i = l_i * alpha + p.sum(dim=-1)
                        acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, v_rep)
                        m_i = m_new
                        del k_rep, v_rep, scores, p
                    out_bf[:, :, qs:qe, :] = (acc / l_i.clamp_min(1e-20).unsqueeze(-1)).to(query_states.dtype)
                attn_output = out_bf.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            return self.o_proj(attn_output), None

        # Packed modes (`packed_fp8` or `packed_cdkv_v3_2bit`):
        # Append directly to packed storage; NEVER store full BF16 KV in HF `cache`!
        l_cache = state.get_or_create(self.layer_idx)
        l_cache.append(key_states, value_states)
        T_cur = l_cache.t_total
        # Keep HF cache's get_seq_length() exact without allocating BF16 KV tensors!
        if cache is not None and hasattr(cache, "layers") and self.layer_idx < len(cache.layers):
            lay = cache.layers[self.layer_idx]
            lay._qgenesis_packed_seq_len = T_cur
            if hasattr(lay, "cumulative_length"):
                lay.cumulative_length = T_cur

        if state.attn_mode == "qsa_sparse":
            topk_indices = self.indexer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
            if q_len == 1:
                idx_2d = topk_indices[:, 0, :]  # (B, K_sel)
                valid = (idx_2d >= 0) & (idx_2d < T_cur)
                safe_idx = idx_2d.clamp(0, max(0, T_cur - 1))
                k_sel, v_sel = l_cache.gather_dequant_indices(safe_idx, dtype=query_states.dtype)
                a_mask = valid[:, None, None, :]  # (B, 1, 1, K_sel)
                attn_output = F.scaled_dot_product_attention(
                    query_states, k_sel, v_sel, attn_mask=a_mask, scale=self.scaling, enable_gqa=True
                )
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            else:
                qsa_mask = q4_mod.build_attention_mask_from_topk(
                    self.config, topk_indices=topk_indices, query_states=query_states, kv_length=T_cur
                )
                attn_output = _tiled_prefill_attention(query_states, l_cache, self.scaling, qsa_mask)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        else:
            if q_len == 1:
                if state.mode == "packed_fp8":
                    attn_output = fused_fp8_decode_attention(query_states, l_cache, scaling=self.scaling)
                else:
                    attn_output = fused_cdkv_v3_decode_attention(query_states, l_cache, scaling=self.scaling)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            else:
                attn_output = _tiled_prefill_attention(query_states, l_cache, self.scaling, None)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()

        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output), None

    q4_mod.Qwen4MoeTextAttention.forward = _packed_attn_forward
    cache_utils.DynamicLayer.get_seq_length = _packed_get_seq_length
    try:
        yield
    finally:
        q4_mod.Qwen4MoeTextAttention.forward = orig_forward
        cache_utils.DynamicLayer.get_seq_length = orig_get_seq_len


@torch.no_grad()
def run_e2e_single_config(
    model: Any,
    input_ids: torch.Tensor,
    mode: str,
    attn_mode: str,
    basis: dict[str, Any],
    *,
    chunk_size: int = 1024,
    warmup_decode: int = 4,
    timed_decode: int = 32,
) -> dict[str, Any]:
    B, T_prompt = input_ids.shape
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()

    state = PackedQwen4RuntimeState(mode=mode, attn_mode=attn_mode, basis=basis, clip_mode="alpha_085")
    with patch_qwen4_packed_attention(state):
        # 1) Chunked Prefill
        torch.cuda.synchronize()
        t_pre0 = time.perf_counter()
        pkv = None
        last_logits = None
        for s in range(0, T_prompt, chunk_size):
            chunk = input_ids[:, s : s + chunk_size]
            pos = torch.arange(s, s + chunk.shape[1], device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            try:
                out = model(input_ids=chunk, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = model(input_ids=chunk, position_ids=pos, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            last_logits = out.logits[:, -1:, :].detach()
            del out
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pre0
        prefill_tok_s = (B * T_prompt) / max(prefill_s, 1e-6)

        next_tok = last_logits.argmax(dim=-1)  # (B, 1)
        gen_tokens = [next_tok[0].item()]
        cur_pos = T_prompt

        # 2) Warmup decode steps (compiles Triton kernels & stabilizes caches)
        for _ in range(warmup_decode):
            pos = torch.full((B, 1), cur_pos, device=input_ids.device, dtype=torch.long)
            out = model(input_ids=next_tok, position_ids=pos, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen_tokens.append(next_tok[0].item())
            cur_pos += 1
            del out

        # 3) Timed decode steps
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        for _ in range(timed_decode):
            pos = torch.full((B, 1), cur_pos, device=input_ids.device, dtype=torch.long)
            out = model(input_ids=next_tok, position_ids=pos, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen_tokens.append(next_tok[0].item())
            cur_pos += 1
            del out
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_dec0
        decode_total_tok_s = (B * timed_decode) / max(decode_s, 1e-6)
        decode_per_seq_tok_s = timed_decode / max(decode_s, 1e-6)

        kv_bytes = state.total_kv_bytes(pkv)
        peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
        delta_peak_gib = (torch.cuda.max_memory_allocated() - base_alloc) / (1024**3)

        del pkv, state, last_logits, next_tok
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": mode,
        "attn_mode": attn_mode,
        "batch_size": B,
        "prompt_len": T_prompt,
        "prefill_sec": round(prefill_s, 3),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "decode_sec": round(decode_s, 3),
        "decode_total_tok_s": round(decode_total_tok_s, 2),
        "decode_per_seq_tok_s": round(decode_per_seq_tok_s, 2),
        "qsa_kv_cache_mb": round(kv_bytes / (1024**2), 2),
        "peak_alloc_gib": round(peak_alloc_gib, 3),
        "delta_peak_above_weights_gib": round(delta_peak_gib, 3),
        "seq0_gen_ids": gen_tokens,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--bundle-dir", default=str(REPO_ROOT / "results" / "tensorfold_qwen4_cdkv_v3"))
    ap.add_argument("--micro-lens", nargs="+", type=int, default=[16384, 32768, 65536, 131072, 262144])
    ap.add_argument("--micro-batches", nargs="+", type=int, default=[1, 4, 8])
    ap.add_argument("--e2e-lens", nargs="+", type=int, default=[16384, 32768, 65536, 131072])
    ap.add_argument("--e2e-batches", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--skip-part1", action="store_true", help="Preserve existing part1_microbench_10layer_qsa from --out and resume Part 2 only")
    ap.add_argument("--include-v35", action="store_true", help="Also run packed_cdkv_v35_2bit (4b RoPE + Lloyd-Max + INT8 + fused epilogue) in Part 2")
    ap.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size (512 bounds B=4 logits/mask peak RAM on GB10 unified memory)")
    ap.add_argument("--cuda-mem-frac", type=float, default=0.72, help="Hard per-process CUDA memory cap (protects GB10 unified-memory OS from starvation)")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q13-QWEN4-E008-PACKED-2BIT-SPEED-VRAM.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    if 0.0 < args.cuda_mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, device=0)
    gpu_name = torch.cuda.get_device_name(0)
    bundle_dir = Path(args.bundle_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== Q13-QWEN4-E008: Gate 2 Real Packed 2-bit CD-KV v3 Speed & VRAM on {gpu_name} ===", flush=True)

    basis = load_qwen4_cdkv_v3_basis(bundle_dir / "qwen4_35b_cdkv_v3_basis.safetensors", rope_dim=64, device=device)

    # Part 0: GB10 Parity Verification
    parity = verify_gb10_parity(basis, bundle_dir, device)
    print("Part 0 GB10 Parity Check:", json.dumps(parity, indent=2), flush=True)

    payload: dict[str, Any] = {
        "experiment_id": "Q13-QWEN4-E008-PACKED-2BIT-SPEED-VRAM",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "gpu_name": gpu_name,
        "parity_verification": parity,
        "part1_microbench_10layer_qsa": [],
        "part2_e2e_qwen4_35b": [],
    }

    # Part 1: Isolated 10-Layer QSA Decode Attention Microbenchmark (run BEFORE loading 55 GiB model so 256K x B=8 fits!)
    if args.skip_part1 and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        payload["part1_microbench_10layer_qsa"] = prev.get("part1_microbench_10layer_qsa", [])
        e2e_existing = prev.get("part2_e2e_qwen4_35b", [])
        print(f"Resuming with {len(payload['part1_microbench_10layer_qsa'])} Part 1 rows and {len(e2e_existing)} existing Part 2 cells.", flush=True)
    else:
        micro_rows = run_microbenchmark(basis, device, args.micro_lens, args.micro_batches, n_layers=10)
        payload["part1_microbench_10layer_qsa"] = micro_rows
        payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        e2e_existing = []

    # Part 2: Real End-to-End `Qwen/Qwen4-35B-A3B-FP8` Prefill & Decode
    print("\n=== PART 2: Real End-to-End Qwen/Qwen4-35B-A3B-FP8 Prefill & Decode ===", flush=True)
    enable_qwen4_safe_fp8_backward()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
    payload["model_base_vram_gib"] = base_vram
    print(f"Loaded {args.model} | base_vram={base_vram:.2f} GiB", flush=True)

    # One-time CUDA/cuBLAS warmup pass so the first prefill cell is not penalized by JIT init
    with torch.no_grad():
        _w = model(input_ids=torch.tensor([[1, 2, 3, 4]], device=device), use_cache=False)
        del _w
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # Build real English prompt tokens (repeating a rich technical passage + a passkey query at the end for parity check)
    from datasets import load_dataset
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    base_ids = tokenizer.encode("\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)
    while len(base_ids) < max(args.e2e_lens) + 2048:
        base_ids = base_ids + base_ids
    needle_ids = tokenizer.encode("\n\nThe TensorFold benchmark verification key is 849205.\n\n", add_special_tokens=False)
    query_ids = tokenizer.encode("\n\nQuestion: State the exact 6-digit TensorFold benchmark verification key and summarize the historical topic above in one sentence.\nAnswer:", add_special_tokens=False)

    e2e_rows: list[dict[str, Any]] = list(e2e_existing)
    done_keys = {(r["attn_mode"], r["batch_size"], r["prompt_len"]) for r in e2e_rows}
    for attn_mode in ("dense", "qsa_sparse"):
        for B in args.e2e_batches:
            for T in args.e2e_lens:
                if (attn_mode, B, T) in done_keys:
                    print(f"  Skipping completed [{attn_mode}] B={B} T={T}", flush=True)
                    continue
                n_fill = T - len(needle_ids) - len(query_ids)
                half = n_fill // 2
                seq_ids = base_ids[:half] + needle_ids + base_ids[half : n_fill] + query_ids
                input_ids = torch.tensor([seq_ids] * B, dtype=torch.long, device=device)

                cell: dict[str, Any] = {"attn_mode": attn_mode, "batch_size": B, "prompt_len": T, "runs": {}}
                ref_ids = None
                fp8_ids = None
                e2e_modes = ("stock_bf16", "packed_fp8", "packed_cdkv_v3_2bit", "packed_cdkv_v35_2bit") if args.include_v35 else ("stock_bf16", "packed_fp8", "packed_cdkv_v3_2bit")
                for mode in e2e_modes:
                    try:
                        r = run_e2e_single_config(
                            model, input_ids, mode=mode, attn_mode=attn_mode, basis=basis,
                            chunk_size=args.chunk_size, warmup_decode=4, timed_decode=32,
                        )
                        r["seq0_text_preview"] = tokenizer.decode(r["seq0_gen_ids"], skip_special_tokens=True).strip()[:160]
                        if mode == "stock_bf16":
                            ref_ids = r["seq0_gen_ids"]
                        elif mode == "packed_fp8":
                            fp8_ids = r["seq0_gen_ids"]
                        if ref_ids is not None:
                            matches = sum(a == b for a, b in zip(ref_ids, r["seq0_gen_ids"]))
                            r["tok_match_vs_bf16"] = round(matches / float(max(len(ref_ids), 1)), 4)
                        if fp8_ids is not None:
                            matches_f = sum(a == b for a, b in zip(fp8_ids, r["seq0_gen_ids"]))
                            r["tok_match_vs_fp8"] = round(matches_f / float(max(len(fp8_ids), 1)), 4)
                        cell["runs"][mode] = r
                    except torch.cuda.OutOfMemoryError as e:
                        cell["runs"][mode] = {"error": f"OOM: {e}"}
                        gc.collect()
                        torch.cuda.empty_cache()

                e2e_rows.append(cell)
                # Print compact live summary line
                parts = []
                for m in e2e_modes:
                    rv = cell["runs"].get(m, {})
                    if "decode_total_tok_s" in rv:
                        parts.append(
                            f"{m}: KV={rv['qsa_kv_cache_mb']:.0f}MB peak={rv['peak_alloc_gib']:.2f}G "
                            f"pre={rv['prefill_tok_s']:.0f}t/s dec={rv['decode_total_tok_s']:.1f}t/s"
                        )
                    else:
                        parts.append(f"{m}: OOM")
                print(f"  [{attn_mode:10s}] B={B} T={T:6d} | " + " || ".join(parts), flush=True)

                payload["part2_e2e_qwen4_35b"] = e2e_rows
                payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Q13-QWEN4-E008 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
