"""Q12-E001: Cone-Debiased KV-Cache Compression (`CD-KV`) on `Qwen/Qwen3-4B`.

Transfers our Paper #5 spectral cone-removal theorem directly into Transformer Attention Key/Value
caches to crush 2-bit / 3-bit / 4-bit KV-cache quantization error at matched effective bit-rate:
  Part A — Full 36-layer spectral cone audit of `Qwen3-4B` post-RoPE Keys (`K`) and Values (`V`):
    Measures mean pairwise cosine similarity, top-k singular energy (k=1,2,4,8), and effective rank.
  Part B — Live End-to-End KV-Cache Quantization on Real WikiText-2 Long-Context Perplexity
    (prefill T_ctx=1536 tokens -> compress KV cache -> evaluate continuation PPL & Logit KL on
    next 256 tokens across 8 distinct passages, zero synthetic proxies!).
  Part C — Live Long-Context Needle-in-a-Haystack (NIAH) Exact Passkey Retrieval across depths
    (15%, 35%, 55%, 75%, 90% in T=1800-token distractor haystack) at 2-bit and 3-bit KV quantization.

Strongest Matched-Bitrate Controls (reporting EXACT effective bits/element including all metadata):
  1. `bf16_oracle`             — exact uncompressed BF16 KV cache
  2. `rtn_per_token`           — standard asymmetric per-token quantization
  3. `kivi_per_channel`        — KIVI-style per-channel Key (group=128) + per-token Value quantization
  4. `mean_debiased_token`     — k=1 mean-cone removal + per-token residual quantization
  5. `cd_kv_r4_token`          — Rank-4 Spectral Cone-Debiased per-token residual quantization
  6. `cd_kv_r8_token`          — Rank-8 Spectral Cone-Debiased per-token residual quantization
  7. `cd_kv_r4_kivi`           — Rank-4 Spectral Cone-Debiased + KIVI per-channel residual (synergy)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Exact Asymmetric Quantizers & Cone-Debiased Residual Quantizers
# =============================================================================

def _asym_quant_dequant(x: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Asymmetric uniform quantization along `dim` (returns dequantized FP32 tensor)."""
    qmax = float((1 << bits) - 1)
    xmin = x.amin(dim=dim, keepdim=True)
    xmax = x.amax(dim=dim, keepdim=True)
    scale = (xmax - xmin).clamp_min(1e-8) / qmax
    q = torch.round((x - xmin) / scale).clamp(0.0, qmax)
    return q * scale + xmin


def _asym_quant_dequant_grouped_seq(x: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """KIVI-style per-channel quantization along sequence dim T in groups of `group_size`.
    x shape: (H, T, D). Quantizes along T within each group -> per-channel scales per group."""
    H, T, D = x.shape
    pad = (group_size - (T % group_size)) % group_size
    if pad > 0:
        # Repeat last token so padding does not distort min/max
        xp = torch.cat([x, x[:, -1:, :].expand(H, pad, D)], dim=1)
    else:
        xp = x
    G = xp.shape[1] // group_size
    xg = xp.view(H, G, group_size, D)
    dq = _asym_quant_dequant(xg, bits=bits, dim=2)
    return dq.view(H, G * group_size, D)[:, :T, :]


def compress_tensor_kv(
    x_bf16: torch.Tensor,
    *,
    method: str,
    bits: int,
    is_key: bool,
    sink_tokens: int = 4,
    group_size: int = 128,
) -> tuple[torch.Tensor, float]:
    """Compress a single layer's K or V tensor of shape (1, H, T, D).
    Returns (reconstructed_bf16_tensor, effective_bits_per_element).
    Sink tokens `[0:sink_tokens]` are preserved in BF16 identically across ALL methods.
    """
    assert x_bf16.ndim == 4 and x_bf16.shape[0] == 1
    _, H, T, D = x_bf16.shape
    if method == "bf16_oracle" or T <= sink_tokens + 4:
        return x_bf16, 16.0

    sink = x_bf16[:, :, :sink_tokens, :]
    body = x_bf16[0, :, sink_tokens:, :].float()  # (H, T_b, D)
    T_b = body.shape[1]
    n_elems_total = float(T * D)
    sink_bits = float(sink_tokens * D * 16)

    if method == "rtn_per_token":
        rec = _asym_quant_dequant(body, bits=bits, dim=-1)
        # Per-token: 2 FP16 (min, scale) per token per head = 32 bits / D
        body_bits = T_b * (D * bits + 32.0)

    elif method == "kivi_per_channel":
        if is_key:
            rec = _asym_quant_dequant_grouped_seq(body, bits=bits, group_size=group_size)
            n_groups = math.ceil(T_b / group_size)
            body_bits = T_b * D * bits + n_groups * D * 32.0
        else:
            rec = _asym_quant_dequant(body, bits=bits, dim=-1)
            body_bits = T_b * (D * bits + 32.0)

    elif method == "mean_debiased_token":
        mu = body.mean(dim=1, keepdim=True)  # (H, 1, D)
        res = body - mu
        rec = _asym_quant_dequant(res, bits=bits, dim=-1) + mu
        # Overhead: 1 FP16 vector mu per head (D*16 bits) + per-token min/scale (32 bits/tok)
        body_bits = T_b * (D * bits + 32.0) + D * 16.0

    elif method in ("cd_kv_r4_token", "cd_kv_r8_token", "cd_kv_r4_kivi"):
        rank = 8 if method == "cd_kv_r8_token" else 4
        # Remove mean + top-r right singular vectors per head (exact Paper #5 spectral cone removal!)
        mu = body.mean(dim=1, keepdim=True)  # (H, 1, D)
        centered = body - mu
        # Compute per-head top-r right singular vectors Vh[:r] cleanly via SVD on (H, T_b, D)
        # Note: for T_b > D, computing eigendecomposition of C = centered^T @ centered (H, D, D) is O(H T_b D^2) & super fast!
        cov = torch.bmm(centered.transpose(1, 2), centered)  # (H, D, D)
        _, eigvecs = torch.linalg.eigh(cov)  # ascending eigenvalues
        U = eigvecs[:, :, -rank:]  # (H, D, r), orthonormal columns!
        # Project onto cone basis: C = centered @ U  -> (H, T_b, r); quantize coefficients C to 8-bit!
        coeffs = torch.bmm(centered, U)  # (H, T_b, r)
        coeffs_q = _asym_quant_dequant(coeffs, bits=8, dim=1)
        cone_part = torch.bmm(coeffs_q, U.transpose(1, 2))  # (H, T_b, D)
        res = centered - cone_part

        if method == "cd_kv_r4_kivi" and is_key:
            res_q = _asym_quant_dequant_grouped_seq(res, bits=bits, group_size=group_size)
            n_groups = math.ceil(T_b / group_size)
            res_bits = T_b * D * bits + n_groups * D * 32.0
        else:
            res_q = _asym_quant_dequant(res, bits=bits, dim=-1)
            res_bits = T_b * (D * bits + 32.0)

        rec = mu + cone_part + res_q
        # EXACT overhead accounting:
        #   - mu: D * 16 bits
        #   - U (D x r): D * r * 16 bits
        #   - coeffs_q (T_b x r at 8-bit) + 2*r FP16 scales: T_b * r * 8 + r * 32 bits
        cone_overhead_bits = D * 16.0 + D * rank * 16.0 + T_b * rank * 8.0 + rank * 32.0
        body_bits = res_bits + cone_overhead_bits
    else:
        raise ValueError(f"Unknown method: {method}")

    eff_bits = (sink_bits + body_bits) / n_elems_total
    out = torch.cat([sink, rec.unsqueeze(0).to(x_bf16.dtype)], dim=2)
    return out, float(eff_bits)


def clone_and_compress_cache(
    past_kv: DynamicCache,
    *,
    method: str,
    bits: int,
    compress_values: bool = True,
    sink_tokens: int = 4,
) -> tuple[DynamicCache, dict[str, float]]:
    """Return a compressed deep copy of `past_kv` plus exact bit-rate & relative reconstruction error."""
    new_cache = DynamicCache()
    k_bits_list, v_bits_list = [], []
    k_rel_errs, v_rel_errs = [], []

    # Support both transformers 4.x (.key_cache/.value_cache) and 5.x (.layers[i].keys/.values)
    n_layers = len(past_kv)
    for l_idx in range(n_layers):
        if hasattr(past_kv, "key_cache"):
            k_orig = past_kv.key_cache[l_idx]
            v_orig = past_kv.value_cache[l_idx]
        else:
            k_orig = past_kv.layers[l_idx].keys
            v_orig = past_kv.layers[l_idx].values

        k_rec, kb = compress_tensor_kv(k_orig, method=method, bits=bits, is_key=True, sink_tokens=sink_tokens)
        k_bits_list.append(kb)
        k_rel = float((k_rec.float() - k_orig.float()).norm().item() / (k_orig.float().norm().item() + 1e-8))
        k_rel_errs.append(k_rel)

        if compress_values:
            v_rec, vb = compress_tensor_kv(v_orig, method=method, bits=bits, is_key=False, sink_tokens=sink_tokens)
        else:
            v_rec, vb = v_orig.clone(), 16.0
        v_bits_list.append(vb)
        v_rel = float((v_rec.float() - v_orig.float()).norm().item() / (v_orig.float().norm().item() + 1e-8))
        v_rel_errs.append(v_rel)

        new_cache.update(k_rec, v_rec, l_idx)

    stats = {
        "eff_bits_k": round(float(np.mean(k_bits_list)), 3),
        "eff_bits_v": round(float(np.mean(v_bits_list)), 3),
        "eff_bits_kv": round(0.5 * (float(np.mean(k_bits_list)) + float(np.mean(v_bits_list))), 3),
        "rel_err_k": round(float(np.mean(k_rel_errs)), 5),
        "rel_err_v": round(float(np.mean(v_rel_errs)), 5),
    }
    return new_cache, stats


# =============================================================================
# 2. Part A: Spectral Cone Audit of All Transformer Layers (Keys vs Values)
# =============================================================================

@torch.no_grad()
def audit_kv_spectral_cone(past_kv: DynamicCache, sink_tokens: int = 4) -> dict[str, Any]:
    n_layers = len(past_kv)
    per_layer = []
    for l_idx in range(n_layers):
        if hasattr(past_kv, "key_cache"):
            k_t, v_t = past_kv.key_cache[l_idx], past_kv.value_cache[l_idx]
        else:
            k_t, v_t = past_kv.layers[l_idx].keys, past_kv.layers[l_idx].values

        layer_entry: dict[str, Any] = {"layer": l_idx}
        for label, tensor in (("key", k_t), ("value", v_t)):
            X = tensor[0, :, sink_tokens:, :].float()  # (H, T, D)
            # Mean pairwise cosine similarity (exact formula: (||sum u_i||^2 - T) / (T*(T-1)))
            U_norm = F.normalize(X, p=2, dim=-1)  # (H, T, D)
            T = U_norm.shape[1]
            sum_u = U_norm.sum(dim=1)  # (H, D)
            mean_cos = float((((sum_u.pow(2).sum(dim=-1) - T) / max(T * (T - 1), 1))).mean().item())

            # Uncentered singular spectrum (includes mean cone!)
            cov = torch.bmm(X.transpose(1, 2), X)  # (H, D, D)
            evals = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(-1)  # descending (H, D)
            tot = evals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p = evals / tot
            e1 = float(p[:, :1].sum(dim=-1).mean().item())
            e4 = float(p[:, :4].sum(dim=-1).mean().item())
            e8 = float(p[:, :8].sum(dim=-1).mean().item())
            ent = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(dim=-1)
            eff_rank = float(ent.exp().mean().item())

            layer_entry[label] = {
                "mean_cos": round(mean_cos, 4),
                "top1_energy": round(e1, 4),
                "top4_energy": round(e4, 4),
                "top8_energy": round(e8, 4),
                "eff_rank": round(eff_rank, 2),
            }
        per_layer.append(layer_entry)

    summary = {}
    for label in ("key", "value"):
        summary[label] = {
            "mean_cos": round(float(np.mean([r[label]["mean_cos"] for r in per_layer])), 4),
            "mean_top1_energy": round(float(np.mean([r[label]["top1_energy"] for r in per_layer])), 4),
            "mean_top4_energy": round(float(np.mean([r[label]["top4_energy"] for r in per_layer])), 4),
            "mean_top8_energy": round(float(np.mean([r[label]["top8_energy"] for r in per_layer])), 4),
            "mean_eff_rank": round(float(np.mean([r[label]["eff_rank"] for r in per_layer])), 2),
        }
    return {"summary": summary, "per_layer": per_layer}


# =============================================================================
# 3. Part B & C: WikiText-2 Continuation PPL + Needle-in-a-Haystack Retrieval
# =============================================================================

@torch.no_grad()
def eval_continuation_with_cache(
    model,
    ctx_ids: torch.Tensor,
    cont_ids: torch.Tensor,
    *,
    method: str,
    bits: int,
    base_past_kv: DynamicCache,
    oracle_logprobs: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate NLL, PPL, and KL-to-BF16 on `cont_ids` given compressed `base_past_kv`."""
    comp_kv, stats = clone_and_compress_cache(base_past_kv, method=method, bits=bits, compress_values=True, sink_tokens=4)
    # Note: the last token of ctx predicts cont_ids[0]; feed [ctx_last, cont[:-1]] -> predict cont[:]
    # Wait: base_past_kv was built on ctx_ids[:, :-1], so feed ctx_ids[:, -1:] + cont_ids[:, :-1] to predict cont_ids!
    feed_ids = torch.cat([ctx_ids[:, -1:], cont_ids[:, :-1]], dim=1)
    out = model(input_ids=feed_ids, past_key_values=comp_kv, use_cache=False)
    logits = out.logits.float()  # (1, T_eval, V)
    nll = float(F.cross_entropy(logits.view(-1, logits.size(-1)), cont_ids.view(-1)).item())
    logp = F.log_softmax(logits, dim=-1)
    kl = 0.0
    if oracle_logprobs is not None:
        p_oracle = oracle_logprobs.exp()
        kl = float((p_oracle * (oracle_logprobs - logp)).sum(dim=-1).mean().item())
    stats.update({"nll": round(nll, 5), "ppl": round(math.exp(min(nll, 20.0)), 4), "kl_to_bf16": round(kl, 5)})
    return stats, logp


@torch.no_grad()
def eval_niah_passkey(
    model,
    tokenizer,
    distractor_chunks: list[str],
    *,
    methods: list[str],
    bits_list: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """Exact Needle-in-a-Haystack passkey retrieval across 5 depths (15%, 35%, 55%, 75%, 90%) x 2 seeds = 10 trials."""
    depths = [0.15, 0.35, 0.55, 0.75, 0.90]
    passkeys = ["739184", "482915", "905317", "261849", "614728", "853291", "397462", "518304", "174963", "642085"]
    trials = []
    for t_i in range(10):
        depth = depths[t_i % len(depths)]
        code = passkeys[t_i]
        # Build ~1600-token haystack from real WikiText paragraphs
        chunks = [distractor_chunks[(t_i * 7 + j) % len(distractor_chunks)] for j in range(18)]
        ins_idx = max(1, min(len(chunks) - 1, int(round(depth * len(chunks)))))
        needle = f"\nIMPORTANT ARCHIVE RECORD: The secret verification passkey for Vault Alpha is {code}. Remember {code}.\n"
        haystack = "\n\n".join(chunks[:ins_idx]) + needle + "\n\n".join(chunks[ins_idx:])
        question = "\n\nQuestion: Based on the archive record above, what is the exact 6-digit secret verification passkey for Vault Alpha?\nAnswer: The 6-digit passkey is "
        ctx_ids = tokenizer.encode(haystack + question, return_tensors="pt").to(device)
        # Prefill up to ctx_ids[:, :-1], keep last token to kick off generation cleanly with compressed cache!
        out_pre = model(input_ids=ctx_ids[:, :-1], use_cache=True)
        base_kv = out_pre.past_key_values
        trials.append((code, depth, ctx_ids, base_kv))

    results: dict[str, Any] = {}
    for bits in bits_list:
        results[f"{bits}bit"] = {}
        for method in methods:
            if bits != bits_list[0] and method == "bf16_oracle":
                continue
            hits = 0
            eff_b = []
            for code, _depth, ctx_ids, base_kv in trials:
                comp_kv, stats = clone_and_compress_cache(base_kv, method=method, bits=bits, compress_values=True, sink_tokens=4)
                eff_b.append(stats["eff_bits_kv"])
                # Greedy decode 10 tokens using the compressed KV cache
                cur = ctx_ids[:, -1:]
                gen_toks = []
                for _ in range(10):
                    step_out = model(input_ids=cur, past_key_values=comp_kv, use_cache=True)
                    comp_kv = step_out.past_key_values
                    nxt = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen_toks.append(int(nxt.item()))
                    cur = nxt
                pred = tokenizer.decode(gen_toks, skip_special_tokens=True)
                if code in pred:
                    hits += 1
            results[f"{bits}bit"][method] = {
                "niah_acc_pct": round(100.0 * hits / len(trials), 1),
                "hits": hits,
                "total": len(trials),
                "eff_bits_kv": round(float(np.mean(eff_b)), 3),
            }
            print(
                f"  NIAH [{bits}b] {method:22s}: {hits:2d}/{len(trials)} ({100.0*hits/len(trials):5.1f}%) | eff_bits_kv={np.mean(eff_b):.2f}",
                flush=True,
            )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-passages", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=1536)
    ap.add_argument("--eval-len", type=int, default=256)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q12-E001-CONE-DEBIASED-KV-CACHE.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q12-E001: Cone-Debiased KV-Cache Compression ({args.model}) on {gpu_name} ===", flush=True)

    # Load real WikiText-2 test split
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    raw_paras = [x["text"].strip() for x in ds if len(x["text"].strip()) > 180]
    full_text = "\n\n".join(raw_paras)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": device}, use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map={"": device}
        )
    model.eval()

    all_ids = tokenizer.encode(full_text, add_special_tokens=False)
    stride = args.ctx_len + args.eval_len
    passages = []
    for i in range(args.n_passages):
        st = i * stride
        if st + stride > len(all_ids):
            break
        ctx = torch.tensor([all_ids[st : st + args.ctx_len]], device=device, dtype=torch.long)
        cont = torch.tensor([all_ids[st + args.ctx_len : st + stride]], device=device, dtype=torch.long)
        passages.append((ctx, cont))
    print(f"Prepared {len(passages)} real WikiText-2 passages (ctx={args.ctx_len}, eval={args.eval_len} toks).", flush=True)

    # Part A: Spectral Cone Audit on passage 0
    print("\n--- Part A: 36-Layer Spectral Cone Audit (Keys vs Values) ---", flush=True)
    with torch.no_grad():
        p0_out = model(input_ids=passages[0][0][:, :-1], use_cache=True)
        cone_audit = audit_kv_spectral_cone(p0_out.past_key_values, sink_tokens=4)
    print(json.dumps(cone_audit["summary"], indent=2), flush=True)

    # Part B: End-to-End WikiText-2 Continuation Perplexity & KL across 2-bit, 3-bit, 4-bit
    methods = [
        "bf16_oracle",
        "rtn_per_token",
        "kivi_per_channel",
        "mean_debiased_token",
        "cd_kv_r4_token",
        "cd_kv_r8_token",
        "cd_kv_r4_kivi",
    ]
    bits_list = [2, 3, 4]
    print("\n--- Part B: WikiText-2 End-to-End Quantized KV Continuation Perplexity ---", flush=True)

    # Precompute base caches & oracle logprobs per passage (saves 20x compute!)
    ppl_table: dict[str, dict[str, list[dict[str, float]]]] = {
        f"{b}bit": {m: [] for m in methods} for b in bits_list
    }
    for p_idx, (ctx, cont) in enumerate(passages):
        with torch.no_grad():
            pre = model(input_ids=ctx[:, :-1], use_cache=True)
            base_kv = pre.past_key_values
        oracle_stats, oracle_logp = eval_continuation_with_cache(
            model, ctx, cont, method="bf16_oracle", bits=16, base_past_kv=base_kv, oracle_logprobs=None
        )
        for b in bits_list:
            ppl_table[f"{b}bit"]["bf16_oracle"].append(oracle_stats)
            for m in methods:
                if m == "bf16_oracle":
                    continue
                st, _ = eval_continuation_with_cache(
                    model, ctx, cont, method=m, bits=b, base_past_kv=base_kv, oracle_logprobs=oracle_logp
                )
                ppl_table[f"{b}bit"][m].append(st)
        del base_kv, oracle_logp
        torch.cuda.empty_cache()
        print(f"  Completed passage {p_idx+1}/{len(passages)}", flush=True)

    ppl_summary: dict[str, Any] = {}
    for b in bits_list:
        bk = f"{b}bit"
        ppl_summary[bk] = {}
        print(f"\n  === {bk} WikiText-2 Summary (N={len(passages)} passages, T_ctx={args.ctx_len}) ===", flush=True)
        for m in methods:
            rows = ppl_table[bk][m]
            mean_nll = float(np.mean([r["nll"] for r in rows]))
            rec = {
                "mean_nll": round(mean_nll, 5),
                "ppl": round(math.exp(min(mean_nll, 20.0)), 4),
                "mean_kl_to_bf16": round(float(np.mean([r["kl_to_bf16"] for r in rows])), 5),
                "eff_bits_k": round(float(np.mean([r["eff_bits_k"] for r in rows])), 3),
                "eff_bits_v": round(float(np.mean([r["eff_bits_v"] for r in rows])), 3),
                "eff_bits_kv": round(float(np.mean([r["eff_bits_kv"] for r in rows])), 3),
                "rel_err_k": round(float(np.mean([r["rel_err_k"] for r in rows])), 5),
                "rel_err_v": round(float(np.mean([r["rel_err_v"] for r in rows])), 5),
            }
            ppl_summary[bk][m] = rec
            print(
                f"    {m:22s} | bits_kv={rec['eff_bits_kv']:5.2f} (K={rec['eff_bits_k']:4.2f}) | "
                f"PPL={rec['ppl']:8.3f} | KL={rec['mean_kl_to_bf16']:.4f} | err_K={rec['rel_err_k']:.4f} | err_V={rec['rel_err_v']:.4f}",
                flush=True,
            )

    # Part C: Long-Context Needle-in-a-Haystack Retrieval at 2-bit and 3-bit
    print("\n--- Part C: Long-Context Needle-in-a-Haystack (NIAH, 10 trials across 15%-90% depth) ---", flush=True)
    niah_res = eval_niah_passkey(
        model, tokenizer, raw_paras[:60], methods=methods, bits_list=[2, 3], device=device
    )

    payload = {
        "experiment_id": "Q12-E001-CONE-DEBIASED-KV-CACHE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "gpu_name": gpu_name,
        "ctx_len": args.ctx_len,
        "eval_len": args.eval_len,
        "n_passages": len(passages),
        "cone_audit": cone_audit,
        "wikitext_ppl_summary": ppl_summary,
        "niah_summary": niah_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full Q12-E001 results to {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
