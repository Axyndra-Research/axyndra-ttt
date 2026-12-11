"""Standalone unit tests for Zero-SVD Streaming `CD-KV v3` upgrades in `src/ttt_minsr/qwen4_adapter.py`:
  1. RoPE-Split NoPE `[64:256]` vs Full-Dim `[0:256]` immunity to post-RoPE phase drift.
  2. Proportional Cone Rank `r=16` vs `r=8` on `head_dim=256`.
  3. MSE-optimal ternary clipping (`alpha_085` & `p99`) beats raw `minmax` under outliers at +0.00 bits.
  4. Sliding `128`-token BF16 recent window + `sink_tokens=4` exact preservation & bit accounting (+0.055 bits at 32K).
  5. TensorFold `.safetensors` + spec JSON + unit-vector bundle export & round-trip verification.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from safetensors.torch import load_file

from src.ttt_minsr.qwen4_adapter import (
    compress_tensor_cdkv_v3,
    export_qwen4_cdkv_v3_bundle,
)


def _make_synthetic_qwen4_basis(H: int = 2, D: int = 256, rope_dim: int = 64, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    # Build orthonormal cone on NoPE [64:256] (rank 16) and RoPE [0:64]
    D_nope = D - rope_dim
    Q_nope, _ = torch.linalg.qr(torch.randn(H, D_nope, 16, generator=gen))
    Q_full, _ = torch.linalg.qr(torch.randn(H, D, 16, generator=gen))
    mu_nope = torch.randn(H, 1, D_nope, generator=gen) * 2.5
    mu_full = torch.cat([torch.randn(H, 1, rope_dim, generator=gen) * 2.5, mu_nope], dim=-1)
    ek = {
        "mu": mu_full,
        "U": Q_full,
        "rope_dim": rope_dim,
        "mu_nope": mu_nope,
        "U_nope": Q_nope,
    }
    ev = {
        "mu": torch.randn(H, 1, D, generator=gen) * 1.5,
        "U": Q_full,
    }
    return ek, ev


def test_rope_split_phase_drift_immunity() -> None:
    ek, _ = _make_synthetic_qwen4_basis()
    H, D, rope_dim, T = 2, 256, 64, 512
    gen = torch.Generator().manual_seed(99)
    # Construct K whose NoPE [64:256] follows the calibrated cone, while RoPE [0:64] is rotated 180 deg out of phase!
    coeffs = torch.randn(1, H, T, 16, generator=gen) * 3.0
    k_nope = ek["mu_nope"].unsqueeze(0) + torch.einsum("bhtr,hdr->bhtd", coeffs, ek["U_nope"]) + 0.15 * torch.randn(1, H, T, D - rope_dim, generator=gen)
    k_rope_shifted = -ek["mu"][:, :, :rope_dim].unsqueeze(0) + 0.5 * torch.randn(1, H, T, rope_dim, generator=gen)
    k = torch.cat([k_rope_shifted, k_nope], dim=-1).to(torch.bfloat16)

    k_split, b_split = compress_tensor_cdkv_v3(
        k, is_key=True, n_levels=3, static_entry=ek, rope_split=True, rank=16, clip_mode="minmax", sink_tokens=4, recent_window=0
    )
    k_full, b_full = compress_tensor_cdkv_v3(
        k, is_key=True, n_levels=3, static_entry=ek, rope_split=False, rank=16, clip_mode="minmax", sink_tokens=4, recent_window=0
    )
    mse_split = float((k.float() - k_split.float()).pow(2).mean().item())
    mse_full = float((k.float() - k_full.float()).pow(2).mean().item())
    assert mse_split < 0.25 * mse_full, f"Expected RoPE-split to crush full-dim under phase drift: split={mse_split:.5f} vs full={mse_full:.5f}"
    assert abs(b_split - b_full) < 1e-6, f"Bit budget must match: {b_split} vs {b_full}"
    print(f"[PASS 1/5] RoPE-Split phase-drift immunity OK (MSE {mse_full:.4f} -> {mse_split:.4f}, {mse_full/mse_split:.1f}x lower, bits={b_split:.3f}).")


def test_rank16_beats_rank8_on_256d() -> None:
    ek, _ = _make_synthetic_qwen4_basis(seed=101)
    H, D, rope_dim, T = 2, 256, 64, 512
    gen = torch.Generator().manual_seed(102)
    coeffs = torch.randn(1, H, T, 16, generator=gen) * 2.5
    k_nope = ek["mu_nope"].unsqueeze(0) + torch.einsum("bhtr,hdr->bhtd", coeffs, ek["U_nope"]) + 0.1 * torch.randn(1, H, T, D - rope_dim, generator=gen)
    k = torch.cat([0.2 * torch.randn(1, H, T, rope_dim, generator=gen), k_nope], dim=-1).to(torch.bfloat16)

    k8, b8 = compress_tensor_cdkv_v3(k, is_key=True, n_levels=3, static_entry=ek, rope_split=True, rank=8, clip_mode="minmax", recent_window=0)
    k16, b16 = compress_tensor_cdkv_v3(k, is_key=True, n_levels=3, static_entry=ek, rope_split=True, rank=16, clip_mode="minmax", recent_window=0)
    mse8 = float((k.float() - k8.float()).pow(2).mean().item())
    mse16 = float((k.float() - k16.float()).pow(2).mean().item())
    assert mse16 < 0.15 * mse8, f"Expected rank-16 to beat rank-8 on 256-d cone: r16={mse16:.5f} vs r8={mse8:.5f}"
    print(f"[PASS 2/5] Proportional rank r=16 on head_dim=256 OK (MSE {mse8:.4f} -> {mse16:.4f}, bits {b8:.3f} -> {b16:.3f}).")


def test_mse_optimal_ternary_clipping_zero_extra_bits() -> None:
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(1, 2, 512, 256, generator=gen)
    # Inject 1% heavy outliers (4.5x std) that stretch raw amin/amax ternary bins
    mask = torch.rand(1, 2, 512, 256, generator=gen) < 0.008
    x[mask] *= 5.5
    x_bf = x.to(torch.bfloat16)

    y_mm, b_mm = compress_tensor_cdkv_v3(x_bf, is_key=True, n_levels=3, static_entry=None, rank=0, clip_mode="minmax", recent_window=0)
    y_a, b_a = compress_tensor_cdkv_v3(x_bf, is_key=True, n_levels=3, static_entry=None, rank=0, clip_mode="alpha_085", recent_window=0)
    y_p, b_p = compress_tensor_cdkv_v3(x_bf, is_key=True, n_levels=3, static_entry=None, rank=0, clip_mode="p99", recent_window=0)

    mse_mm = float((x_bf.float() - y_mm.float()).pow(2).mean().item())
    mse_a = float((x_bf.float() - y_a.float()).pow(2).mean().item())
    mse_p = float((x_bf.float() - y_p.float()).pow(2).mean().item())
    assert mse_a < mse_mm and mse_p < mse_mm, f"Clipping should beat minmax under outliers: mm={mse_mm:.4f}, a085={mse_a:.4f}, p99={mse_p:.4f}"
    assert abs(b_mm - b_a) < 1e-9 and abs(b_mm - b_p) < 1e-9, "Clipping must add +0.00 bits!"
    print(f"[PASS 3/5] +0.00-bit MSE ternary clipping OK (minmax={mse_mm:.4f}, alpha_085={mse_a:.4f}, p99={mse_p:.4f}, bits={b_mm:.3f}).")


def test_recent_window_128_exact_and_32k_bit_budget() -> None:
    ek, _ = _make_synthetic_qwen4_basis(seed=202)
    x = torch.randn(1, 2, 512, 256, dtype=torch.bfloat16)
    y, _ = compress_tensor_cdkv_v3(x, is_key=True, n_levels=3, static_entry=ek, rope_split=True, rank=16, clip_mode="alpha_085", sink_tokens=4, recent_window=128)
    assert torch.equal(x[:, :, :4, :], y[:, :, :4, :]), "Front 4 sink tokens must stay bit-exact!"
    assert torch.equal(x[:, :, -128:, :], y[:, :, -128:, :]), "Last 128 recent tokens must stay bit-exact!"
    # Verify exact +0.055 bits overhead at T=32768
    x32 = torch.zeros(1, 1, 32768, 256, dtype=torch.bfloat16)
    _, b_w0 = compress_tensor_cdkv_v3(x32, is_key=True, n_levels=3, static_entry=None, rank=0, clip_mode="minmax", sink_tokens=4, recent_window=0)
    _, b_w128 = compress_tensor_cdkv_v3(x32, is_key=True, n_levels=3, static_entry=None, rank=0, clip_mode="minmax", sink_tokens=4, recent_window=128)
    delta_b = b_w128 - b_w0
    assert 0.050 <= delta_b <= 0.060, f"Expected ~+0.055 bits at 32K for recent_window=128, got {delta_b:.5f}"
    print(f"[PASS 4/5] Sliding 128-token BF16 window OK (front-4 & last-128 bit-exact, 32K overhead=+{delta_b:.4f} bits).")


def test_tensorfold_export_bundle_roundtrip() -> None:
    ek, ev = _make_synthetic_qwen4_basis(seed=303)
    basis = {"key": {3: ek, 7: ek}, "value": {3: ev, 7: ev}}
    audit = {"n_full_attn_layers": 2, "full_attn_layer_indices": [3, 7], "head_dim": 256, "num_kv_heads": 2, "rope_dim": 64, "nope_dim": 192}
    with tempfile.TemporaryDirectory() as td:
        info = export_qwen4_cdkv_v3_bundle(basis, audit, td)
        st = load_file(info["basis_file"])
        assert "layer_3.k_nope_mu" in st and "layer_3.k_nope_U" in st and "layer_7.v_U" in st
        assert tuple(st["layer_3.k_nope_U"].shape) == (2, 192, 16)
        uv = load_file(info["unit_vectors_file"])
        assert tuple(uv["k_in"].shape) == (1, 2, 512, 256)
        assert tuple(uv["k_ref_158b"].shape) == (1, 2, 512, 256)
        spec = json.loads(Path(info["spec_file"]).read_text(encoding="utf-8"))
        assert spec["format_version"] == "cdkv-v3-tensorfold-1.0"
        assert spec["architecture"]["nope_dim"] == 192
        print(f"[PASS 5/5] TensorFold safetensors + spec + unit-vectors export OK ({info['basis_size_kb']} KB, checksums={info['checksums']}).")


if __name__ == "__main__":
    test_rope_split_phase_drift_immunity()
    test_rank16_beats_rank8_on_256d()
    test_mse_optimal_ternary_clipping_zero_extra_bits()
    test_recent_window_128_exact_and_32k_bit_budget()
    test_tensorfold_export_bundle_roundtrip()
    print("ALL 5 CD-KV V3 UNIT TESTS PASSED!")
