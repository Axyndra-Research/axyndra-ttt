"""Q12-E007: Full Local-SOTA Consumer-GPU Stack Verification — 4-Bit NF4 `Qwen/Qwen3-14B` + 1.58-Bit & 2-Bit
Zero-SVD Static `CD-KV` at 4,096 and 8,192 Tokens on a Single 24 GiB RTX 4090!

Uses chunked prefill (`chunk=1024`) so 8,192-token contexts fit comfortably in <14 GiB VRAM on 4-bit NF4 14B!
Completes the full consumer-GPU proof:
  - 4-bit NF4 weights (~9.3 GiB) + Zero-SVD Static `CD-KV` (calibrated ONCE on 4 WikiText-2 TRAIN passages)
  - 4 unseen WikiText-2 TEST passages (PPL & KL vs BF16 KV cache on the 4-bit NF4 model!)
  - Multi-depth passkey retrieval (10%, 30%, 50%, 70%, 90%) at 4,096 and 8,192 tokens!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache

from experiments.q12_e002_static_cone_kv_cache import (
    _get_kv,
    calibrate_static_cone_basis,
    compress_tensor_v2,
)
from experiments.q12_e006_longctx_and_ttt_synergy import measure_static_cone_and_kv_on_passages


@torch.no_grad()
def chunked_prefill_kv(model, ctx_ids: torch.Tensor, chunk_size: int = 1024) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Chunked prefill returning CPU-offloaded BF16 KV tuples so even 8K-16K 14B fits in <14 GiB VRAM."""
    n_layers = model.config.num_hidden_layers
    pkv = DynamicCache()
    T = ctx_ids.shape[1]
    for pos in range(0, T, chunk_size):
        chunk = ctx_ids[:, pos : pos + chunk_size]
        out = model(input_ids=chunk, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        del out
    base_kv = [
        (_get_kv(pkv, l)[0].cpu(), _get_kv(pkv, l)[1].cpu())
        for l in range(n_layers)
    ]
    del pkv
    torch.cuda.empty_cache()
    return base_kv


@torch.no_grad()
def eval_longctx_niah_chunked(
    model,
    tokenizer,
    basis: dict[str, list[dict[str, torch.Tensor]]],
    filler_ids: list[int],
    *,
    target_ctx_len: int,
    methods: list[tuple[str, int, str]],
    depths: list[float] = [0.10, 0.30, 0.50, 0.70, 0.90],
    device: torch.device,
) -> dict[str, Any]:
    rng = np.random.default_rng(7000 + target_ctx_len)
    n_layers = model.config.num_hidden_layers
    results: dict[str, dict[str, Any]] = {
        label: {"hits": 0, "total": 0, "bits": [], "by_depth": {}}
        for label, _, _ in methods
    }

    for d_idx, depth in enumerate(depths):
        passkey = str(int(rng.integers(100000, 999999)))
        needle = f"\n\nThe secret verification passkey for archive vault #{d_idx + 1} is {passkey}. Remember this exact 6-digit number.\n\n"
        query = f"\n\nQuestion: What is the exact 6-digit secret verification passkey for archive vault #{d_idx + 1}? Answer with only the 6 digits:"
        needle_ids = tokenizer.encode(needle, add_special_tokens=False)
        query_ids = tokenizer.encode(query, add_special_tokens=False)

        n_filler = max(256, target_ctx_len - len(needle_ids) - len(query_ids) - 4)
        start_pos = (d_idx * 3137) % max(1, len(filler_ids) - n_filler - 1)
        f_chunk = filler_ids[start_pos : start_pos + n_filler]
        ins = int(round(depth * len(f_chunk)))
        ctx_list = f_chunk[:ins] + needle_ids + f_chunk[ins:]
        ctx_ids = torch.tensor([ctx_list], dtype=torch.long, device=device)
        q_ids = torch.tensor([query_ids], dtype=torch.long, device=device)

        # Chunked prefill ONCE, offload base KV to CPU RAM so GPU stays <14 GiB!
        base_kv_cpu = chunked_prefill_kv(model, ctx_ids, chunk_size=1024)

        for label, n_levels, method in methods:
            cache = DynamicCache()
            bits_list = []
            for l_idx in range(n_layers):
                k_orig = base_kv_cpu[l_idx][0].to(device)
                v_orig = base_kv_cpu[l_idx][1].to(device)
                k_c, bk = compress_tensor_v2(
                    k_orig, method=method, n_levels=n_levels, is_key=True,
                    static_entry=basis["key"][l_idx],
                )
                v_c, bv = compress_tensor_v2(
                    v_orig, method=method, n_levels=n_levels, is_key=False,
                    static_entry=basis["value"][l_idx],
                )
                cache.update(k_c, v_c, l_idx)
                bits_list.append(0.5 * (bk + bv))
                del k_orig, v_orig

            out_q = model(input_ids=q_ids, past_key_values=cache, use_cache=True)
            next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
            gen_ids = [int(next_tok.item())]
            pkv_cur = out_q.past_key_values
            for _ in range(11):
                out_s = model(input_ids=next_tok, past_key_values=pkv_cur, use_cache=True)
                next_tok = out_s.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(int(next_tok.item()))
                pkv_cur = out_s.past_key_values
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            hit = passkey in pred

            rec = results[label]
            rec["hits"] += int(hit)
            rec["total"] += 1
            rec["bits"].append(float(np.mean(bits_list)))
            rec["by_depth"][f"{int(depth*100)}%"] = {"hit": hit, "passkey": passkey, "pred": pred[:24]}
            del cache, out_q, pkv_cur
            torch.cuda.empty_cache()

        del base_kv_cpu
        torch.cuda.empty_cache()

    out_summary = {}
    for label, rec in results.items():
        out_summary[label] = {
            "passkey_pct": round(100.0 * rec["hits"] / max(rec["total"], 1), 1),
            "hits": rec["hits"],
            "total": rec["total"],
            "eff_bits": round(float(np.mean(rec["bits"])), 3),
            "by_depth": rec["by_depth"],
        }
        print(
            f"  LongCtx[{target_ctx_len:4d}] {label:26s}: "
            f"{rec['hits']}/{rec['total']} ({out_summary[label]['passkey_pct']:5.1f}%) | "
            f"bits={out_summary[label]['eff_bits']:.2f}",
            flush=True,
        )
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "Q12-E007-4BIT-14B-LONGCTX-CDKV.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Q12-E007: 4-Bit NF4 {args.model} + 4K/8K Static CD-KV on {gpu_name} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb_cfg, device_map={"": 0}, use_kernels=False
    )
    model.eval()
    base_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Loaded 4-bit NF4 {args.model} | base_vram={base_vram:.2f} GiB", flush=True)

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    train_ids = tokenizer.encode("\n".join(x for x in ds_train["text"] if len(x.strip()) > 40), add_special_tokens=False)
    test_ids = tokenizer.encode("\n".join(x for x in ds_test["text"] if len(x.strip()) > 40), add_special_tokens=False)

    calib_passages = [
        torch.tensor([train_ids[i * 1536 : (i + 1) * 1536]], dtype=torch.long, device=device)
        for i in range(4)
    ]
    print("Calibrating ONE universal static cone basis on 4 WikiText-2 TRAIN passages (4-bit NF4 model)...", flush=True)
    basis = calibrate_static_cone_basis(model, calib_passages, max_rank=16, sink_tokens=4)

    methods = [
        ("bf16_oracle", 0, "bf16_oracle"),
        ("1.58b_rtn_token", 3, "rtn_per_token"),
        ("1.58b_kivi", 3, "kivi_per_channel"),
        ("1.58b_cd_k4_kivi", 3, "static_cd_k4_kivi"),
        ("1.58b_cd_kv8_kivi", 3, "static_cd_kv8_kivi"),
        ("2b_kivi", 4, "kivi_per_channel"),
        ("2b_cd_k4_kivi", 4, "static_cd_k4_kivi"),
        ("2b_cd_kv8_kivi", 4, "static_cd_kv8_kivi"),
    ]

    print("\n--- WikiText-2 TEST (4-Bit NF4 Weights + 1.58b/2b Static CD-KV) ---", flush=True)
    test_chunks = [
        (
            torch.tensor([test_ids[i * 1792 : i * 1792 + 1536]], dtype=torch.long, device=device),
            torch.tensor([test_ids[i * 1792 + 1536 : (i + 1) * 1792]], dtype=torch.long, device=device),
        )
        for i in range(4)
    ]
    wt_res = measure_static_cone_and_kv_on_passages(model, basis, test_chunks, methods)
    print(json.dumps(wt_res, indent=2), flush=True)

    print("\n--- 4,096-TOKEN MULTI-DEPTH NIAH (4-Bit NF4 14B) ---", flush=True)
    niah_4k = eval_longctx_niah_chunked(model, tokenizer, basis, test_ids, target_ctx_len=4096, methods=methods, device=device)

    print("\n--- 8,192-TOKEN MULTI-DEPTH NIAH (4-Bit NF4 14B) ---", flush=True)
    niah_8k = eval_longctx_niah_chunked(model, tokenizer, basis, test_ids, target_ctx_len=8192, methods=methods, device=device)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": "Q12-E007-4BIT-14B-LONGCTX-CDKV",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model": args.model,
        "quantization": "4-bit NF4 double-quant (bitsandbytes)",
        "gpu_name": gpu_name,
        "base_vram_gib": base_vram,
        "peak_vram_gib": peak_vram,
        "wikitext_test": wt_res,
        "ctx_4096": niah_4k,
        "ctx_8192": niah_8k,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Q12-E007 to {out_path} ({payload['elapsed_sec']:.1f}s, peak_vram={peak_vram:.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
