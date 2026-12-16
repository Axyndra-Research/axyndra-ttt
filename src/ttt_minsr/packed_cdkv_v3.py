"""Real Bit-Packed `uint8` (4 values/byte) 2-bit `CD-KV v3` KV Cache & Fused Triton Split-K Decode Kernels.

Implements Ash Hart's (TensorFold) algebraic query/value factorization for `Qwen/Qwen4-35B-A3B-FP8`
(`num_q_heads=16, num_kv_heads=2, head_dim=256, rope_dim=64, nope_dim=192, rank=16, group_size=128`):

1. Memory Layout (`4-plane strided uint8`, zero register shuffle in Triton):
   - Each 256-dim vector is packed into 64 `uint8` bytes (`4 values/byte`):
     - bits `[1:0]` = channels `0..63`   (exact RoPE slice for Keys; group-0 first half for Values)
     - bits `[3:2]` = channels `64..127` (NoPE slice 1 for Keys; group-0 second half for Values)
     - bits `[5:4]` = channels `128..191`(NoPE slice 2 for Keys; group-1 first half for Values)
     - bits `[7:6]` = channels `192..255`(NoPE slice 3 for Keys; group-1 second half for Values)
   - Real packed byte budget per token per KV head (`K + V`):
     - `K`: `64 B (uint8)` + `4 B (k_lo/k_scale FP16 amortized /128)` + `32 B (k_coeffs FP16 r=16)` = `100 B` (`3.125 bpp`)
     - `V`: `64 B (uint8)` + `8 B (v_lo/v_scale FP16 2 groups)`       + `32 B (v_coeffs FP16 r=16)` = `104 B` (`3.250 bpp`)
     - Total `K + V` = `204 B/tok/head` (`3.1875 bpp` asymptotic) vs `1,024 B` BF16 (`5.02x` smaller) & `516 B` FP8 (`2.53x` smaller).

2. Exact Algebraic Factorization (ZERO per-token `[T, 192]` / `[T, 256]` reconstruction!):
   - Key score:   `q_nope @ K_nope^T = (q_nope @ mu_k^T) + (q_nope @ U_k) @ C_k^T + q @ Q_2bit(r_k)^T`
                  with per-group-128 scale/lo absorbed into `q` ONCE per group!
   - Value agg:   `w @ V = (sum w) * mu_v + (w @ C_v) @ U_v^T + w @ Q_2bit(r_v)`
                  with `v_scale`/`v_lo` absorbed into `w` and `U_v^T` multiplied ONCE after reduction!

3. Matched Fused Triton Split-K Baselines Included for Honest Apples-to-Apples Speed Comparisons:
   - `PackedFP8LayerCache` + fused Triton Split-K FP8 E4M3 decode kernel (`torch.float8_e4m3fn`, `516 B/tok/head`).
   - Fused Triton Split-K BF16 decode kernel (alongside PyTorch native `F.scaled_dot_product_attention`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# Bit-Packing Helpers (4-plane strided uint8: 256 channels -> 64 bytes)
# ---------------------------------------------------------------------------

# Exact 4-level Gaussian Lloyd-Max optimal centroids:
#   c = [-1.5104176, -0.4527800, +0.4527800, +1.5104176]
#   decision boundaries = [-0.9815988, 0.0, +0.9815988]
# Exact linear decomposition in 2-bit code bits (b1 = code >> 1, b0 = code & 1):
#   c(code) = LLOYD_C_HI * b1 + LLOYD_C_LO * b0 - LLOYD_OFFSET
# Absorbing (-LLOYD_OFFSET * sigma) into `lo` yields `x_hat = (C_HI*b1 + C_LO*b0) * sigma + lo`,
# which is algebraically identical to uniform quantization with ZERO LUT loads or extra bits!
LLOYD_OFFSET = 1.5104176
LLOYD_C_LO = 1.0576376
LLOYD_C_HI = 1.9631976
LLOYD_BOUND = 0.9815988
LLOYD_CENTROIDS_SHIFTED = (0.0, LLOYD_C_LO, LLOYD_C_HI, LLOYD_C_HI + LLOYD_C_LO)


def pack_4plane_2bit(codes: torch.Tensor) -> torch.Tensor:
    """Pack integer codes in `{0,1,2,3}` of shape `(..., 256)` into `(..., 64)` `uint8`.

    Plane `p in {0,1,2,3}` stores channels `[p*64 : (p+1)*64]` at bit offset `2*p`.
    """
    assert codes.shape[-1] == 256, f"Expected head_dim=256, got {codes.shape[-1]}"
    c = codes.to(torch.uint8)
    p0 = c[..., 0:64]
    p1 = c[..., 64:128]
    p2 = c[..., 128:192]
    p3 = c[..., 192:256]
    return (p0 | (p1 << 2) | (p2 << 4) | (p3 << 6)).contiguous()


def unpack_4plane_2bit(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `(..., 64)` `uint8` back into `(..., 256)` `float32` codes in `{0,1,2,3}`."""
    p0 = (packed & 0x03).to(torch.float32)
    p1 = ((packed >> 2) & 0x03).to(torch.float32)
    p2 = ((packed >> 4) & 0x03).to(torch.float32)
    p3 = ((packed >> 6) & 0x03).to(torch.float32)
    return torch.cat([p0, p1, p2, p3], dim=-1)


def pack_rope_hi2(hi2_codes: torch.Tensor) -> torch.Tensor:
    """Pack upper 2 bits of 4-bit RoPE codes `(..., 64)` in `{0,1,2,3}` into `(..., 16)` `uint8`.

    Sub-plane `p in {0,1,2,3}` stores RoPE channels `[p*16 : (p+1)*16]` at bit offset `2*p`.
    Combined with plane-0 of `k_packed`, RoPE `[0:64]` attains full 4-bit precision (`0..15`)
    for only `+16 bytes/token` while leaving `k_packed` 4-plane layout unchanged!
    """
    assert hi2_codes.shape[-1] == 64, f"Expected rope_dim=64, got {hi2_codes.shape[-1]}"
    c = hi2_codes.to(torch.uint8)
    s0 = c[..., 0:16]
    s1 = c[..., 16:32]
    s2 = c[..., 32:48]
    s3 = c[..., 48:64]
    return (s0 | (s1 << 2) | (s2 << 4) | (s3 << 6)).contiguous()


def unpack_rope_hi2(packed_hi: torch.Tensor) -> torch.Tensor:
    """Unpack `(..., 16)` `uint8` upper-2-bit RoPE plane back to `(..., 64)` `float32` in `{0,1,2,3}`."""
    s0 = (packed_hi & 0x03).to(torch.float32)
    s1 = ((packed_hi >> 2) & 0x03).to(torch.float32)
    s2 = ((packed_hi >> 4) & 0x03).to(torch.float32)
    s3 = ((packed_hi >> 6) & 0x03).to(torch.float32)
    return torch.cat([s0, s1, s2, s3], dim=-1)


def decode_2bit_codes(codes: torch.Tensor, quant_mode: str = "uniform") -> torch.Tensor:
    """Map integer codes `{0,1,2,3}` to shifted centroid values (exact for both uniform & Lloyd-Max)."""
    if quant_mode == "uniform":
        return codes.float()
    if quant_mode == "lloyd_max":
        ci = codes.to(torch.int32)
        b0 = (ci & 1).float()
        b1 = ((ci >> 1) & 1).float()
        return LLOYD_C_HI * b1 + LLOYD_C_LO * b0
    raise ValueError(f"Unknown quant_mode: {quant_mode!r}")


def _quant_coeffs(
    coeffs_f32: torch.Tensor,
    coeff_dtype: str = "fp16",
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize cone coefficients `(B, H, T, R)` to FP16 or per-token absmax INT8.

    Returns `(coeffs_stored, coeff_scale_or_none, coeffs_dequant_f32)`.
    """
    if coeff_dtype == "fp16":
        c_fp16 = coeffs_f32.to(torch.float16).contiguous()
        return c_fp16, None, c_fp16.float()
    if coeff_dtype == "int8":
        amax = coeffs_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc_fp16 = (amax / 127.0).to(torch.float16).squeeze(-1).contiguous()  # (B, H, T)
        sc_f = sc_fp16.float().unsqueeze(-1).clamp_min(1e-12)
        c_i8 = torch.round(coeffs_f32 / sc_f).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        c_deq = c_i8.float() * sc_f
        return c_i8, sc_fp16, c_deq
    raise ValueError(f"Unknown coeff_dtype: {coeff_dtype!r}")


def _dequant_coeffs(
    coeffs: torch.Tensor,
    coeff_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Dequantize FP16 or INT8 cone coefficients to float32."""
    if coeff_scale is None:
        return coeffs.float()
    return coeffs.float() * coeff_scale.float().unsqueeze(-1)


if HAS_TRITON:
    @triton.jit
    def _triton_p01_p99_key_128_kernel(
        X_ptr,
        LO_ptr,
        HI_ptr,
        D: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Exact fused p01/p99 linear quantiles over 128 tokens for Key block (M, 128, D).

        For n=128:
          0.01 * 127 = 1.27 -> 0.73 * min2 + 0.27 * min3
          0.99 * 127 = 125.73 -> 0.27 * max3 + 0.73 * max2
        Mathematically identical to torch.quantile(x, 0.01/0.99, dim=1) with zero sorting!
        """
        m = tl.program_id(0)
        cb = tl.program_id(1)
        offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < D
        base = m * (128 * D) + offs_c

        inf = tl.full([BLOCK_C], float("inf"), dtype=tl.float32)
        ninf = tl.full([BLOCK_C], float("-inf"), dtype=tl.float32)
        max1 = ninf
        max2 = ninf
        max3 = ninf
        min1 = inf
        min2 = inf
        min3 = inf

        for t in range(128):
            v = tl.load(X_ptr + base + t * D, mask=mask_c, other=0.0)
            # Top-3 (exact tie handling)
            c1 = v > max1
            c2 = (~c1) & (v > max2)
            c3 = (~c1) & (~c2) & (v > max3)
            max3 = tl.where(c1, max2, tl.where(c2, max2, tl.where(c3, v, max3)))
            max2 = tl.where(c1, max1, tl.where(c2, v, max2))
            max1 = tl.where(c1, v, max1)
            # Bottom-3 (exact tie handling)
            b1 = v < min1
            b2 = (~b1) & (v < min2)
            b3 = (~b1) & (~b2) & (v < min3)
            min3 = tl.where(b1, min2, tl.where(b2, min2, tl.where(b3, v, min3)))
            min2 = tl.where(b1, min1, tl.where(b2, v, min2))
            min1 = tl.where(b1, v, min1)

        lo = (min2.to(tl.float64) + 0.27 * (min3.to(tl.float64) - min2.to(tl.float64))).to(tl.float32)
        hi = (max3.to(tl.float64) + 0.73 * (max2.to(tl.float64) - max3.to(tl.float64))).to(tl.float32)
        out_off = m * D + offs_c
        tl.store(LO_ptr + out_off, lo, mask=mask_c)
        tl.store(HI_ptr + out_off, hi, mask=mask_c)

    @triton.jit
    def _triton_p01_p99_val_128_kernel(
        X_ptr,
        LO_ptr,
        HI_ptr,
        M,
        BLOCK_M: tl.constexpr,
    ):
        """Exact fused p01/p99 linear quantiles over contiguous last-dim 128 for Value block (M, 128)."""
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_k = tl.arange(0, 128)
        ptrs = X_ptr + offs_m[:, None] * 128 + offs_k[None, :]
        x = tl.load(ptrs, mask=mask_m[:, None], other=0.0)

        # Top-3 via 3 register reductions with single-index tie-safe masking
        idx1 = tl.argmax(x, axis=1)
        x2 = tl.where(offs_k[None, :] == idx1[:, None], float("-inf"), x)
        max2 = tl.max(x2, axis=1)
        idx2 = tl.argmax(x2, axis=1)
        x3 = tl.where(offs_k[None, :] == idx2[:, None], float("-inf"), x2)
        max3 = tl.max(x3, axis=1)

        # Bottom-3 via 3 register reductions with single-index tie-safe masking
        nidx1 = tl.argmin(x, axis=1)
        y2 = tl.where(offs_k[None, :] == nidx1[:, None], float("inf"), x)
        min2 = tl.min(y2, axis=1)
        nidx2 = tl.argmin(y2, axis=1)
        y3 = tl.where(offs_k[None, :] == nidx2[:, None], float("inf"), y2)
        min3 = tl.min(y3, axis=1)

        lo = (min2.to(tl.float64) + 0.27 * (min3.to(tl.float64) - min2.to(tl.float64))).to(tl.float32)
        hi = (max3.to(tl.float64) + 0.73 * (max2.to(tl.float64) - max3.to(tl.float64))).to(tl.float32)
        tl.store(LO_ptr + offs_m, lo, mask=mask_m)
        tl.store(HI_ptr + offs_m, hi, mask=mask_m)


def fast_p01_p99_128(xg: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact linear-interpolated (p01, p99) over a length-128 axis via fused Triton top-3/bot-3.

    Matches `torch.quantile(xg, 0.01/0.99, dim=dim, keepdim=True)` to float32 precision (~1e-7)
    without O(N log N) sorting. Automatically falls back to exact topk(3) on CPU/non-128 dims.
    """
    ndim = xg.ndim
    d = dim % ndim
    if xg.shape[d] != 128:
        return torch.quantile(xg, 0.01, dim=d, keepdim=True), torch.quantile(xg, 0.99, dim=d, keepdim=True)

    if HAS_TRITON and xg.is_cuda:
        xf = xg.float().contiguous()
        if d == ndim - 1:
            # Contiguous last-dim 128: (..., 128) -> (M, 128)
            M = xf.numel() // 128
            lo = torch.empty((M,), device=xf.device, dtype=torch.float32)
            hi = torch.empty((M,), device=xf.device, dtype=torch.float32)
            BLOCK_M = 8
            grid = (triton.cdiv(M, BLOCK_M),)
            _triton_p01_p99_val_128_kernel[grid](xf, lo, hi, M, BLOCK_M=BLOCK_M, num_warps=4)
            out_shape = list(xf.shape)
            out_shape[d] = 1
            return lo.view(out_shape), hi.view(out_shape)
        if d == ndim - 2:
            # Key layout (..., 128, D)
            D = xf.shape[-1]
            M = xf.numel() // (128 * D)
            lo = torch.empty((M, D), device=xf.device, dtype=torch.float32)
            hi = torch.empty((M, D), device=xf.device, dtype=torch.float32)
            BLOCK_C = 64
            grid = (M, triton.cdiv(D, BLOCK_C))
            _triton_p01_p99_key_128_kernel[grid](xf, lo, hi, D=D, BLOCK_C=BLOCK_C, num_warps=4)
            out_shape = list(xf.shape)
            out_shape[d] = 1
            return lo.view(out_shape), hi.view(out_shape)

    # Exact topk(3) CPU/generic fallback (still mathematically identical to torch.quantile!)
    top3 = torch.topk(xg, k=3, dim=d, largest=True, sorted=True).values
    bot3 = torch.topk(xg, k=3, dim=d, largest=False, sorted=True).values
    hi = 0.27 * top3.select(d, 2).unsqueeze(d) + 0.73 * top3.select(d, 1).unsqueeze(d)
    lo = 0.73 * bot3.select(d, 1).unsqueeze(d) + 0.27 * bot3.select(d, 2).unsqueeze(d)
    return lo, hi


def _quant_pack_key_block(
    k_blk: torch.Tensor,
    mu_nope: torch.Tensor,
    U_nope: torch.Tensor,
    *,
    rope_dim: int = 64,
    group_size: int = 128,
    clip_mode: str = "p99",
    rope_4bit: bool = False,
    coeff_dtype: str = "fp16",
    quant_mode: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Quantize & bit-pack a middle key block `(B, H, T_blk, 256)` into real `uint8` + metadata.

    Supports both `CD-KV v3` (`rope_4bit=False, coeff_dtype='fp16', quant_mode='uniform'`)
    and `CD-KV v3.5` (`rope_4bit=True`, `coeff_dtype='int8'`, `quant_mode='lloyd_max'`).

    Returns `(k_packed [B,H,T,64], k_lo [B,H,n_grp,256], k_scale [B,H,n_grp,256], k_coeffs [B,H,T,R],
              k_rope_hi [B,H,T,16]|None, k_coeff_scale [B,H,T]|None)`.
    """
    B, H, T, D = k_blk.shape
    xf = k_blk.float()
    k_rope = xf[:, :, :, :rope_dim]
    k_nope = xf[:, :, :, rope_dim:]

    # Static cone projection strictly on position-invariant NoPE channels [64:256]
    mu_n = mu_nope.to(device=xf.device, dtype=torch.float32).unsqueeze(0)  # (1, H, 1, 192)
    U_n = U_nope.to(device=xf.device, dtype=torch.float32)  # (H, 192, R)
    centered = k_nope - mu_n
    coeffs_raw = torch.einsum("bhtd,hdr->bhtr", centered, U_n)
    k_coeffs, k_coeff_scale, coeffs_deq = _quant_coeffs(coeffs_raw, coeff_dtype=coeff_dtype)
    recon = torch.einsum("bhtr,hdr->bhtd", coeffs_deq, U_n)
    res_nope = centered - recon

    # Combine RoPE [0:64] + NoPE residual [64:256] into groups of `group_size=128`
    combined = torch.cat([k_rope, res_nope], dim=-1)  # (B, H, T, 256)
    pad = (group_size - (T % group_size)) % group_size
    c_in = torch.cat([combined, combined[:, :, -1:, :].expand(B, H, pad, D)], dim=2) if pad else combined
    n_grp = c_in.shape[2] // group_size
    xg = c_in.reshape(B, H, n_grp, group_size, D)

    # Compute uniform clipped bounds (needed for uniform mode AND for 4-bit RoPE!)
    if clip_mode == "p99":
        lo_u, hi_u = fast_p01_p99_128(xg, dim=3)
    elif clip_mode == "p99_torch":
        lo_u = torch.quantile(xg, 0.01, dim=3, keepdim=True)
        hi_u = torch.quantile(xg, 0.99, dim=3, keepdim=True)
    else:
        lo_u = xg.amin(dim=3, keepdim=True)
        hi_u = xg.amax(dim=3, keepdim=True)
        if clip_mode == "alpha_085":
            mid = 0.5 * (lo_u + hi_u)
            half = 0.5 * (hi_u - lo_u) * 0.85
            lo_u, hi_u = mid - half, mid + half
        elif clip_mode != "minmax":
            raise ValueError(f"Unknown clip_mode: {clip_mode!r}")

    if quant_mode == "uniform":
        denom = torch.full((1, 1, 1, 1, D), 3.0, device=xf.device, dtype=torch.float32)
        if rope_4bit:
            denom[..., :rope_dim] = 15.0
        scale = (hi_u - lo_u).clamp_min(1e-8) / denom
        lo_fp16 = lo_u.squeeze(3).to(torch.float16).contiguous()
        scale_fp16 = scale.squeeze(3).to(torch.float16).contiguous()
        lo_f = lo_fp16.float().unsqueeze(3)
        sc_f = scale_fp16.float().unsqueeze(3).clamp_min(1e-8)
        hi_f = lo_f + denom * sc_f
        codes_all = torch.round((xg.clamp(lo_f, hi_f) - lo_f) / sc_f)
        codes_rope = codes_all[..., :rope_dim].clamp(0.0, 15.0 if rope_4bit else 3.0)
        codes_nope = codes_all[..., rope_dim:].clamp(0.0, 3.0)
    elif quant_mode == "lloyd_max":
        # Gaussian Lloyd-Max 4-level on NoPE residual channels [64:256] (and RoPE if 2-bit)
        mu_g = xg.mean(dim=3, keepdim=True)
        std_g = xg.std(dim=3, unbiased=False, keepdim=True).clamp_min(1e-6)
        lo_l = mu_g - LLOYD_OFFSET * std_g
        sc_l = std_g

        if rope_4bit:
            # Hybrid: 4-bit uniform on RoPE [0:64] + 2-bit Gaussian Lloyd-Max on NoPE [64:256]
            sc_rope = (hi_u[..., :rope_dim] - lo_u[..., :rope_dim]).clamp_min(1e-8) / 15.0
            lo_full = torch.cat([lo_u[..., :rope_dim], lo_l[..., rope_dim:]], dim=-1)
            sc_full = torch.cat([sc_rope, sc_l[..., rope_dim:]], dim=-1)
            lo_fp16 = lo_full.squeeze(3).to(torch.float16).contiguous()
            scale_fp16 = sc_full.squeeze(3).to(torch.float16).contiguous()

            lo_rf = lo_fp16[..., :rope_dim].float().unsqueeze(3)
            sc_rf = scale_fp16[..., :rope_dim].float().unsqueeze(3).clamp_min(1e-8)
            codes_rope = torch.round((xg[..., :rope_dim].clamp(lo_rf, lo_rf + 15.0 * sc_rf) - lo_rf) / sc_rf).clamp(0.0, 15.0)

            lo_nf = lo_fp16[..., rope_dim:].float().unsqueeze(3)
            sc_nf = scale_fp16[..., rope_dim:].float().unsqueeze(3).clamp_min(1e-8)
            mu_nf = lo_nf + LLOYD_OFFSET * sc_nf
            z_n = (xg[..., rope_dim:] - mu_nf) / sc_nf
            codes_nope = (
                (z_n >= -LLOYD_BOUND).to(torch.float32)
                + (z_n >= 0.0).to(torch.float32)
                + (z_n >= LLOYD_BOUND).to(torch.float32)
            )
        else:
            lo_fp16 = lo_l.squeeze(3).to(torch.float16).contiguous()
            scale_fp16 = sc_l.squeeze(3).to(torch.float16).contiguous()
            lo_f = lo_fp16.float().unsqueeze(3)
            sc_f = scale_fp16.float().unsqueeze(3).clamp_min(1e-8)
            mu_f = lo_f + LLOYD_OFFSET * sc_f
            z = (xg - mu_f) / sc_f
            codes_all = (
                (z >= -LLOYD_BOUND).to(torch.float32)
                + (z >= 0.0).to(torch.float32)
                + (z >= LLOYD_BOUND).to(torch.float32)
            )
            codes_rope = codes_all[..., :rope_dim]
            codes_nope = codes_all[..., rope_dim:]
    else:
        raise ValueError(f"Unknown quant_mode: {quant_mode!r}")

    codes_rope_t = codes_rope.reshape(B, H, n_grp * group_size, rope_dim)[:, :, :T, :].to(torch.uint8)
    codes_nope_t = codes_nope.reshape(B, H, n_grp * group_size, D - rope_dim)[:, :, :T, :].to(torch.uint8)

    if rope_4bit:
        rope_lo2 = codes_rope_t & 0x03
        rope_hi2 = (codes_rope_t >> 2) & 0x03
        k_rope_hi = pack_rope_hi2(rope_hi2)  # (B, H, T, 16) uint8
        packed = pack_4plane_2bit(torch.cat([rope_lo2, codes_nope_t], dim=-1))
    else:
        k_rope_hi = None
        packed = pack_4plane_2bit(torch.cat([codes_rope_t, codes_nope_t], dim=-1))

    return packed, lo_fp16, scale_fp16, k_coeffs, k_rope_hi, k_coeff_scale


def _quant_pack_value_block(
    v_blk: torch.Tensor,
    mu_v: torch.Tensor,
    U_v: torch.Tensor,
    *,
    group_size: int = 128,
    clip_mode: str = "p99",
    coeff_dtype: str = "fp16",
    quant_mode: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize & bit-pack a middle value block `(B, H, T_blk, 256)` into real `uint8` + metadata.

    Returns `(v_packed [B,H,T,64], v_lo [B,H,T,2], v_scale [B,H,T,2], v_coeffs [B,H,T,R],
              v_coeff_scale [B,H,T]|None)`.
    """
    B, H, T, D = v_blk.shape
    assert D == 256 and group_size == 128
    xf = v_blk.float()
    mu = mu_v.to(device=xf.device, dtype=torch.float32).unsqueeze(0)  # (1, H, 1, 256)
    U = U_v.to(device=xf.device, dtype=torch.float32)  # (H, 256, R)
    centered = xf - mu
    coeffs_raw = torch.einsum("bhtd,hdr->bhtr", centered, U)
    v_coeffs, v_coeff_scale, coeffs_deq = _quant_coeffs(coeffs_raw, coeff_dtype=coeff_dtype)
    recon = torch.einsum("bhtr,hdr->bhtd", coeffs_deq, U)
    res = centered - recon

    xg = res.reshape(B, H, T, 2, 128)
    if quant_mode == "uniform":
        if clip_mode == "p99":
            lo, hi = fast_p01_p99_128(xg, dim=4)
        elif clip_mode == "p99_torch":
            lo = torch.quantile(xg, 0.01, dim=4, keepdim=True)
            hi = torch.quantile(xg, 0.99, dim=4, keepdim=True)
        else:
            lo = xg.amin(dim=4, keepdim=True)
            hi = xg.amax(dim=4, keepdim=True)
            if clip_mode == "alpha_085":
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * 0.85
                lo, hi = mid - half, mid + half
            elif clip_mode != "minmax":
                raise ValueError(f"Unknown clip_mode: {clip_mode!r}")

        scale = (hi - lo).clamp_min(1e-8) / 3.0
        lo_fp16 = lo.squeeze(4).to(torch.float16).contiguous()       # (B, H, T, 2)
        scale_fp16 = scale.squeeze(4).to(torch.float16).contiguous()  # (B, H, T, 2)
        lo_f = lo_fp16.float().unsqueeze(4)
        sc_f = scale_fp16.float().unsqueeze(4).clamp_min(1e-8)
        hi_f = lo_f + 3.0 * sc_f
        codes = torch.round((xg.clamp(lo_f, hi_f) - lo_f) / sc_f).clamp(0.0, 3.0).reshape(B, H, T, D)
    elif quant_mode == "lloyd_max":
        mu_g = xg.mean(dim=4, keepdim=True)
        std_g = xg.std(dim=4, unbiased=False, keepdim=True).clamp_min(1e-6)
        lo_fp16 = (mu_g - LLOYD_OFFSET * std_g).squeeze(4).to(torch.float16).contiguous()
        scale_fp16 = std_g.squeeze(4).to(torch.float16).contiguous()
        lo_f = lo_fp16.float().unsqueeze(4)
        sc_f = scale_fp16.float().unsqueeze(4).clamp_min(1e-8)
        mu_f = lo_f + LLOYD_OFFSET * sc_f
        z = (xg - mu_f) / sc_f
        codes = (
            (z >= -LLOYD_BOUND).to(torch.float32)
            + (z >= 0.0).to(torch.float32)
            + (z >= LLOYD_BOUND).to(torch.float32)
        ).reshape(B, H, T, D)
    else:
        raise ValueError(f"Unknown quant_mode: {quant_mode!r}")

    packed = pack_4plane_2bit(codes)  # (B, H, T, 64) uint8
    return packed, lo_fp16, scale_fp16, v_coeffs, v_coeff_scale


# ---------------------------------------------------------------------------
# Real Packed Layer Caches (2-bit CD-KV v3 & Stock FP8 E4M3)
# ---------------------------------------------------------------------------

class PackedCDKVv3LayerCache:
    """Real bit-packed `uint8` 2-bit `CD-KV v3` KV cache for one full-attention layer.

    Stores ONLY:
      - `k_sink, v_sink`: BF16 `(B, H, <=4, 256)`
      - `k_packed, v_packed`: `uint8` `(B, H, T_mid, 64)` (4 values/byte!)
      - `k_lo, k_scale`: FP16 `(B, H, n_grp, 256)`
      - `v_lo, v_scale`: FP16 `(B, H, T_mid, 2)`
      - `k_coeffs, v_coeffs`: FP16 `(B, H, T_mid, 16)`
      - `k_recent, v_recent`: BF16 `(B, H, <=recent_window+group_size, 256)` sliding tail buffer
    Never materializes full BF16 `[B, H, T, 256]` after packing!
    """

    def __init__(
        self,
        mu_k_nope: torch.Tensor,
        U_k_nope: torch.Tensor,
        mu_v: torch.Tensor,
        U_v: torch.Tensor,
        *,
        rank: int = 16,
        rope_dim: int = 64,
        sink_tokens: int = 4,
        recent_window: int = 128,
        group_size: int = 128,
        clip_mode: str = "p99",
        rope_4bit: bool = False,
        coeff_dtype: str = "fp16",
        quant_mode: str = "uniform",
        storage_mode: str = "C3_ring_recent",
        init_capacity: int = 0,
        chunk_grow: int = 2048,
    ) -> None:
        self.mu_k_nope = mu_k_nope.contiguous()           # (H, 1, 192)
        self.U_k_nope = U_k_nope[:, :, :rank].contiguous()  # (H, 192, R)
        self.mu_v = mu_v.contiguous()                     # (H, 1, 256)
        self.U_v = U_v[:, :, :rank].contiguous()          # (H, 256, R)
        self.rank = self.U_k_nope.shape[2]
        self.rope_dim = rope_dim
        self.sink_tokens = sink_tokens
        self.recent_window = recent_window
        self.group_size = group_size
        self.clip_mode = clip_mode
        self.rope_4bit = rope_4bit
        self.coeff_dtype = coeff_dtype
        self.quant_mode = quant_mode
        self.storage_mode = storage_mode
        self._init_capacity = int(init_capacity)
        self._chunk_grow = int(chunk_grow)

        self.k_sink: torch.Tensor | None = None
        self.v_sink: torch.Tensor | None = None
        self.k_recent: torch.Tensor | None = None
        self.v_recent: torch.Tensor | None = None

        self.k_packed: torch.Tensor | None = None
        self.k_rope_hi: torch.Tensor | None = None
        self.k_lo: torch.Tensor | None = None
        self.k_scale: torch.Tensor | None = None
        self.k_coeffs: torch.Tensor | None = None
        self.k_coeff_scale: torch.Tensor | None = None

        self.v_packed: torch.Tensor | None = None
        self.v_lo: torch.Tensor | None = None
        self.v_scale: torch.Tensor | None = None
        self.v_coeffs: torch.Tensor | None = None
        self.v_coeff_scale: torch.Tensor | None = None

        # Pre-allocated streaming buffers & Split-K workspace cache
        self.t_mid: int = 0
        self.t_total: int = 0
        self._mid_capacity: int = 0
        self._ws_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
        # C3 preallocated backing buffers (used when storage_mode == "C3_ring_recent")
        self._c3_kp_buf: torch.Tensor | None = None
        self._c3_kl_buf: torch.Tensor | None = None
        self._c3_ks_buf: torch.Tensor | None = None
        self._c3_kc_buf: torch.Tensor | None = None
        self._c3_krh_buf: torch.Tensor | None = None
        self._c3_kcs_buf: torch.Tensor | None = None
        self._c3_vp_buf: torch.Tensor | None = None
        self._c3_vl_buf: torch.Tensor | None = None
        self._c3_vs_buf: torch.Tensor | None = None
        self._c3_vc_buf: torch.Tensor | None = None
        self._c3_vcs_buf: torch.Tensor | None = None
        self._c3_rec_cap: int = self.recent_window + self.group_size + 512
        self._c3_kr_buf: torch.Tensor | None = None
        self._c3_vr_buf: torch.Tensor | None = None
        self._c3_rec_len: int = 0
        self.bytes_copied_recent: int = 0
        self.bytes_copied_flush: int = 0
        self.n_reallocations: int = 0

    @classmethod
    @torch.no_grad()
    def from_dense_kv(
        cls,
        k: torch.Tensor,
        v: torch.Tensor,
        mu_k_nope: torch.Tensor,
        U_k_nope: torch.Tensor,
        mu_v: torch.Tensor,
        U_v: torch.Tensor,
        *,
        rank: int = 16,
        rope_dim: int = 64,
        sink_tokens: int = 4,
        recent_window: int = 128,
        group_size: int = 128,
        clip_mode: str = "p99",
        rope_4bit: bool = False,
        coeff_dtype: str = "fp16",
        quant_mode: str = "uniform",
    ) -> "PackedCDKVv3LayerCache":
        cache = cls(
            mu_k_nope, U_k_nope, mu_v, U_v,
            rank=rank, rope_dim=rope_dim, sink_tokens=sink_tokens,
            recent_window=recent_window, group_size=group_size, clip_mode=clip_mode,
            rope_4bit=rope_4bit, coeff_dtype=coeff_dtype, quant_mode=quant_mode,
        )
        B, H, T, D = k.shape
        cache.t_total = T
        n_front = min(sink_tokens, T)
        n_back = min(recent_window, max(0, T - n_front))
        t_mid = T - n_front - n_back
        cache.k_sink = k[:, :, :n_front, :].contiguous()
        cache.v_sink = v[:, :, :n_front, :].contiguous()
        if t_mid > 0:
            k_mid = k[:, :, n_front : n_front + t_mid, :]
            v_mid = v[:, :, n_front : n_front + t_mid, :]
            kp, kl, ks, kc, krh, kcs = _quant_pack_key_block(
                k_mid, cache.mu_k_nope, cache.U_k_nope,
                rope_dim=rope_dim, group_size=group_size, clip_mode=clip_mode,
                rope_4bit=rope_4bit, coeff_dtype=coeff_dtype, quant_mode=quant_mode,
            )
            vp, vl, vs, vc, vcs = _quant_pack_value_block(
                v_mid, cache.mu_v, cache.U_v,
                group_size=group_size, clip_mode=clip_mode,
                coeff_dtype=coeff_dtype, quant_mode=quant_mode,
            )
            cache.k_packed, cache.k_lo, cache.k_scale, cache.k_coeffs = kp, kl, ks, kc
            cache.k_rope_hi, cache.k_coeff_scale = krh, kcs
            cache.v_packed, cache.v_lo, cache.v_scale, cache.v_coeffs = vp, vl, vs, vc
            cache.v_coeff_scale = vcs
            cache.t_mid = t_mid
            cache._mid_capacity = t_mid
        if n_back > 0:
            cache.k_recent = k[:, :, T - n_back :, :].contiguous()
            cache.v_recent = v[:, :, T - n_back :, :].contiguous()
        else:
            cache.k_recent = k[:, :, :0, :].contiguous()
            cache.v_recent = v[:, :, :0, :].contiguous()
        return cache

    def _c3_ensure_mid_capacity(
        self,
        B: int,
        H: int,
        needed: int,
        device: torch.device,
        has_krh: bool,
        has_kcs: bool,
        has_vcs: bool,
        coeff_torch_dtype: torch.dtype,
    ) -> None:
        if self._mid_capacity >= needed and self._c3_kp_buf is not None:
            return
        if self._init_capacity > 0:
            new_cap = max(needed, self._init_capacity)
            new_cap = ((new_cap + self.group_size - 1) // self.group_size) * self.group_size
        else:
            step = max(self._chunk_grow, self.group_size)
            new_cap = ((needed + step - 1) // step) * step
        n_grp_cap = new_cap // self.group_size
        new_kp = torch.empty((B, H, new_cap, 64), device=device, dtype=torch.uint8)
        new_kl = torch.empty((B, H, n_grp_cap, 256), device=device, dtype=torch.float16)
        new_ks = torch.empty((B, H, n_grp_cap, 256), device=device, dtype=torch.float16)
        new_kc = torch.empty((B, H, new_cap, self.rank), device=device, dtype=coeff_torch_dtype)
        new_vp = torch.empty((B, H, new_cap, 64), device=device, dtype=torch.uint8)
        new_vl = torch.empty((B, H, new_cap, 2), device=device, dtype=torch.float16)
        new_vs = torch.empty((B, H, new_cap, 2), device=device, dtype=torch.float16)
        new_vc = torch.empty((B, H, new_cap, self.rank), device=device, dtype=coeff_torch_dtype)
        new_krh = torch.empty((B, H, new_cap, 16), device=device, dtype=torch.uint8) if has_krh else None
        new_kcs = torch.empty((B, H, new_cap), device=device, dtype=torch.float16) if has_kcs else None
        new_vcs = torch.empty((B, H, new_cap), device=device, dtype=torch.float16) if has_vcs else None

        if self.t_mid > 0 and self._c3_kp_buf is not None:
            tm = self.t_mid
            gm = tm // self.group_size
            new_kp[:, :, :tm, :].copy_(self._c3_kp_buf[:, :, :tm, :])
            new_kl[:, :, :gm, :].copy_(self._c3_kl_buf[:, :, :gm, :])
            new_ks[:, :, :gm, :].copy_(self._c3_ks_buf[:, :, :gm, :])
            new_kc[:, :, :tm, :].copy_(self._c3_kc_buf[:, :, :tm, :])
            new_vp[:, :, :tm, :].copy_(self._c3_vp_buf[:, :, :tm, :])
            new_vl[:, :, :tm, :].copy_(self._c3_vl_buf[:, :, :tm, :])
            new_vs[:, :, :tm, :].copy_(self._c3_vs_buf[:, :, :tm, :])
            new_vc[:, :, :tm, :].copy_(self._c3_vc_buf[:, :, :tm, :])
            if has_krh and self._c3_krh_buf is not None and new_krh is not None:
                new_krh[:, :, :tm, :].copy_(self._c3_krh_buf[:, :, :tm, :])
            if has_kcs and self._c3_kcs_buf is not None and new_kcs is not None:
                new_kcs[:, :, :tm].copy_(self._c3_kcs_buf[:, :, :tm])
            if has_vcs and self._c3_vcs_buf is not None and new_vcs is not None:
                new_vcs[:, :, :tm].copy_(self._c3_vcs_buf[:, :, :tm])
            self.bytes_copied_flush += (
                tm * B * H * (64 + 64 + 4 + 4 + 2 * self.rank * coeff_torch_dtype.itemsize)
                + gm * B * H * 256 * 4
            )
            self.n_reallocations += 1

        self._c3_kp_buf, self._c3_kl_buf, self._c3_ks_buf, self._c3_kc_buf = new_kp, new_kl, new_ks, new_kc
        self._c3_vp_buf, self._c3_vl_buf, self._c3_vs_buf, self._c3_vc_buf = new_vp, new_vl, new_vs, new_vc
        self._c3_krh_buf, self._c3_kcs_buf, self._c3_vcs_buf = new_krh, new_kcs, new_vcs
        self._mid_capacity = new_cap

    @torch.no_grad()
    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Streaming append of new KV chunk `(B, H, T_new, 256)` — flushes completed 128-token
        blocks directly into bit-packed `uint8` storage while maintaining `sink=4` & `recent>=128`."""
        B, H, T_new, D = k_new.shape
        self.t_total += T_new

        # Fill sink first
        if self.k_sink is None:
            take = min(self.sink_tokens, T_new)
            self.k_sink = k_new[:, :, :take, :].contiguous()
            self.v_sink = v_new[:, :, :take, :].contiguous()
            k_new = k_new[:, :, take:, :]
            v_new = v_new[:, :, take:, :]
        elif self.k_sink.shape[2] < self.sink_tokens:
            need = self.sink_tokens - self.k_sink.shape[2]
            take = min(need, k_new.shape[2])
            self.k_sink = torch.cat([self.k_sink, k_new[:, :, :take, :]], dim=2).contiguous()
            self.v_sink = torch.cat([self.v_sink, v_new[:, :, :take, :]], dim=2).contiguous()
            k_new = k_new[:, :, take:, :]
            v_new = v_new[:, :, take:, :]

        if k_new.shape[2] == 0:
            if self.k_recent is None:
                self.k_recent = k_new.contiguous()
                self.v_recent = v_new.contiguous()
            return

        if self.storage_mode == "C3_ring_recent":
            tn = k_new.shape[2]
            need_cap = self._c3_rec_len + tn
            if self._c3_kr_buf is None or need_cap > self._c3_rec_cap:
                new_rcap = max(self._c3_rec_cap, need_cap + self.group_size)
                new_kr = torch.empty((B, H, new_rcap, D), device=k_new.device, dtype=k_new.dtype)
                new_vr = torch.empty((B, H, new_rcap, D), device=v_new.device, dtype=v_new.dtype)
                if self._c3_rec_len > 0 and self._c3_kr_buf is not None:
                    new_kr[:, :, :self._c3_rec_len, :].copy_(self._c3_kr_buf[:, :, :self._c3_rec_len, :])
                    new_vr[:, :, :self._c3_rec_len, :].copy_(self._c3_vr_buf[:, :, :self._c3_rec_len, :])
                self._c3_kr_buf, self._c3_vr_buf = new_kr, new_vr
                self._c3_rec_cap = new_rcap
            self._c3_kr_buf[:, :, self._c3_rec_len : self._c3_rec_len + tn, :].copy_(k_new)
            self._c3_vr_buf[:, :, self._c3_rec_len : self._c3_rec_len + tn, :].copy_(v_new)
            self._c3_rec_len += tn
            self.bytes_copied_recent += 2 * k_new.numel() * k_new.element_size()
            self.k_recent = self._c3_kr_buf[:, :, :self._c3_rec_len, :]
            self.v_recent = self._c3_vr_buf[:, :, :self._c3_rec_len, :]
        else:
            if self.k_recent is None or self.k_recent.shape[2] == 0:
                self.k_recent = k_new.contiguous()
                self.v_recent = v_new.contiguous()
            else:
                self.k_recent = torch.cat([self.k_recent, k_new], dim=2).contiguous()
                self.v_recent = torch.cat([self.v_recent, v_new], dim=2).contiguous()
                self.bytes_copied_recent += 2 * self.k_recent.numel() * self.k_recent.element_size()

        # Flush whole multiples of group_size=128 whenever recent exceeds recent_window + group_size
        excess = self.k_recent.shape[2] - self.recent_window
        if excess >= self.group_size:
            n_flush = (excess // self.group_size) * self.group_size
            k_flush = self.k_recent[:, :, :n_flush, :]
            v_flush = self.v_recent[:, :, :n_flush, :]

            kp, kl, ks, kc, krh, kcs = _quant_pack_key_block(
                k_flush, self.mu_k_nope, self.U_k_nope,
                rope_dim=self.rope_dim, group_size=self.group_size, clip_mode=self.clip_mode,
                rope_4bit=self.rope_4bit, coeff_dtype=self.coeff_dtype, quant_mode=self.quant_mode,
            )
            vp, vl, vs, vc, vcs = _quant_pack_value_block(
                v_flush, self.mu_v, self.U_v,
                group_size=self.group_size, clip_mode=self.clip_mode,
                coeff_dtype=self.coeff_dtype, quant_mode=self.quant_mode,
            )

            if self.storage_mode == "C3_ring_recent":
                rem = self._c3_rec_len - n_flush
                if rem > 0:
                    # Shift remaining recent tokens down to index 0 (non-overlapping when rem <= n_flush; clone otherwise)
                    src_k = self._c3_kr_buf[:, :, n_flush : self._c3_rec_len, :]
                    src_v = self._c3_vr_buf[:, :, n_flush : self._c3_rec_len, :]
                    if rem > n_flush:
                        src_k = src_k.clone()
                        src_v = src_v.clone()
                    self._c3_kr_buf[:, :, :rem, :].copy_(src_k)
                    self._c3_vr_buf[:, :, :rem, :].copy_(src_v)
                    self.bytes_copied_recent += 2 * B * H * rem * D * k_new.element_size()
                self._c3_rec_len = rem
                self.k_recent = self._c3_kr_buf[:, :, :rem, :]
                self.v_recent = self._c3_vr_buf[:, :, :rem, :]
            else:
                self.k_recent = self.k_recent[:, :, n_flush:, :].contiguous()
                self.v_recent = self.v_recent[:, :, n_flush:, :].contiguous()

            if self.storage_mode == "C3_ring_recent":
                new_t_mid = self.t_mid + n_flush
                self._c3_ensure_mid_capacity(
                    B, H, new_t_mid, kp.device,
                    has_krh=(krh is not None), has_kcs=(kcs is not None), has_vcs=(vcs is not None),
                    coeff_torch_dtype=kc.dtype,
                )
                g0 = self.t_mid // self.group_size
                g1 = new_t_mid // self.group_size
                self._c3_kp_buf[:, :, self.t_mid : new_t_mid, :].copy_(kp)
                self._c3_kl_buf[:, :, g0:g1, :].copy_(kl)
                self._c3_ks_buf[:, :, g0:g1, :].copy_(ks)
                self._c3_kc_buf[:, :, self.t_mid : new_t_mid, :].copy_(kc)
                self._c3_vp_buf[:, :, self.t_mid : new_t_mid, :].copy_(vp)
                self._c3_vl_buf[:, :, self.t_mid : new_t_mid, :].copy_(vl)
                self._c3_vs_buf[:, :, self.t_mid : new_t_mid, :].copy_(vs)
                self._c3_vc_buf[:, :, self.t_mid : new_t_mid, :].copy_(vc)
                if krh is not None and self._c3_krh_buf is not None:
                    self._c3_krh_buf[:, :, self.t_mid : new_t_mid, :].copy_(krh)
                if kcs is not None and self._c3_kcs_buf is not None:
                    self._c3_kcs_buf[:, :, self.t_mid : new_t_mid].copy_(kcs)
                if vcs is not None and self._c3_vcs_buf is not None:
                    self._c3_vcs_buf[:, :, self.t_mid : new_t_mid].copy_(vcs)
                self.bytes_copied_flush += (
                    kp.numel() * kp.element_size() + kl.numel() * kl.element_size()
                    + ks.numel() * ks.element_size() + kc.numel() * kc.element_size()
                    + vp.numel() * vp.element_size() + vl.numel() * vl.element_size()
                    + vs.numel() * vs.element_size() + vc.numel() * vc.element_size()
                )
                self.t_mid = new_t_mid
                self.k_packed = self._c3_kp_buf[:, :, :new_t_mid, :]
                self.k_lo = self._c3_kl_buf[:, :, :g1, :]
                self.k_scale = self._c3_ks_buf[:, :, :g1, :]
                self.k_coeffs = self._c3_kc_buf[:, :, :new_t_mid, :]
                self.k_rope_hi = self._c3_krh_buf[:, :, :new_t_mid, :] if self._c3_krh_buf is not None else None
                self.k_coeff_scale = self._c3_kcs_buf[:, :, :new_t_mid] if self._c3_kcs_buf is not None else None
                self.v_packed = self._c3_vp_buf[:, :, :new_t_mid, :]
                self.v_lo = self._c3_vl_buf[:, :, :new_t_mid, :]
                self.v_scale = self._c3_vs_buf[:, :, :new_t_mid, :]
                self.v_coeffs = self._c3_vc_buf[:, :, :new_t_mid, :]
                self.v_coeff_scale = self._c3_vcs_buf[:, :, :new_t_mid] if self._c3_vcs_buf is not None else None
            else:
                if self.k_packed is None:
                    self.k_packed, self.k_lo, self.k_scale, self.k_coeffs = kp, kl, ks, kc
                    self.k_rope_hi, self.k_coeff_scale = krh, kcs
                    self.v_packed, self.v_lo, self.v_scale, self.v_coeffs = vp, vl, vs, vc
                    self.v_coeff_scale = vcs
                else:
                    self.k_packed = torch.cat([self.k_packed, kp], dim=2).contiguous()
                    self.k_lo = torch.cat([self.k_lo, kl], dim=2).contiguous()
                    self.k_scale = torch.cat([self.k_scale, ks], dim=2).contiguous()
                    self.k_coeffs = torch.cat([self.k_coeffs, kc], dim=2).contiguous()
                    if krh is not None:
                        self.k_rope_hi = torch.cat([self.k_rope_hi, krh], dim=2).contiguous()
                    if kcs is not None:
                        self.k_coeff_scale = torch.cat([self.k_coeff_scale, kcs], dim=2).contiguous()
                    self.v_packed = torch.cat([self.v_packed, vp], dim=2).contiguous()
                    self.v_lo = torch.cat([self.v_lo, vl], dim=2).contiguous()
                    self.v_scale = torch.cat([self.v_scale, vs], dim=2).contiguous()
                    self.v_coeffs = torch.cat([self.v_coeffs, vc], dim=2).contiguous()
                    if vcs is not None:
                        self.v_coeff_scale = torch.cat([self.v_coeff_scale, vcs], dim=2).contiguous()
                    self.bytes_copied_flush += self.memory_bytes()
                    self.n_reallocations += 1
                self.t_mid += n_flush
                self._mid_capacity = self.t_mid

    def allocated_bytes(self) -> int:
        if self.storage_mode != "C3_ring_recent":
            return self.memory_bytes()
        total = 0
        for t in (
            self.k_sink, self.v_sink, self._c3_kr_buf, self._c3_vr_buf,
            self._c3_kp_buf, self._c3_krh_buf, self._c3_kl_buf, self._c3_ks_buf, self._c3_kc_buf, self._c3_kcs_buf,
            self._c3_vp_buf, self._c3_vl_buf, self._c3_vs_buf, self._c3_vc_buf, self._c3_vcs_buf,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def memory_bytes(self) -> int:
        total = 0
        for t in (
            self.k_sink, self.v_sink, self.k_recent, self.v_recent,
            self.k_packed, self.k_rope_hi, self.k_lo, self.k_scale, self.k_coeffs, self.k_coeff_scale,
            self.v_packed, self.v_lo, self.v_scale, self.v_coeffs, self.v_coeff_scale,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def _decode_key_residuals(self, kp: torch.Tensor, krh: torch.Tensor | None) -> torch.Tensor:
        """Decode packed key codes to shifted centroid values `(..., 256)`."""
        raw = unpack_4plane_2bit(kp)
        if self.rope_4bit:
            assert krh is not None
            rope_vals = raw[..., :self.rope_dim] + 4.0 * unpack_rope_hi2(krh)
            nope_vals = decode_2bit_codes(raw[..., self.rope_dim:], self.quant_mode)
            return torch.cat([rope_vals, nope_vals], dim=-1)
        return decode_2bit_codes(raw, self.quant_mode)

    def _decode_value_residuals(self, vp: torch.Tensor) -> torch.Tensor:
        return decode_2bit_codes(unpack_4plane_2bit(vp), self.quant_mode)

    @torch.no_grad()
    def dequantize_full(self, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference unpack (used ONLY for unit-test parity verification, NEVER during fast decode!)."""
        k_parts = [self.k_sink.to(dtype)] if self.k_sink is not None and self.k_sink.shape[2] > 0 else []
        v_parts = [self.v_sink.to(dtype)] if self.v_sink is not None and self.v_sink.shape[2] > 0 else []

        if self.t_mid > 0 and self.k_packed is not None:
            B, H, T_mid, _ = self.k_packed.shape
            k_vals = self._decode_key_residuals(self.k_packed, self.k_rope_hi)
            g_idx = torch.arange(T_mid, device=k_vals.device) // self.group_size
            lo_k = self.k_lo[:, :, g_idx, :].float()
            sc_k = self.k_scale[:, :, g_idx, :].float()
            k_res = k_vals * sc_k + lo_k
            k_rope = k_res[:, :, :, :self.rope_dim]
            kc_f = _dequant_coeffs(self.k_coeffs, self.k_coeff_scale)
            k_nope_cone = torch.einsum("bhtr,hdr->bhtd", kc_f, self.U_k_nope.float())
            k_nope = self.mu_k_nope.float().unsqueeze(0) + k_nope_cone + k_res[:, :, :, self.rope_dim:]
            k_parts.append(torch.cat([k_rope, k_nope], dim=-1).to(dtype))

            v_vals = self._decode_value_residuals(self.v_packed)
            v_lo = self.v_lo.float().repeat_interleave(128, dim=-1)
            v_sc = self.v_scale.float().repeat_interleave(128, dim=-1)
            v_res = v_vals * v_sc + v_lo
            vc_f = _dequant_coeffs(self.v_coeffs, self.v_coeff_scale)
            v_cone = torch.einsum("bhtr,hdr->bhtd", vc_f, self.U_v.float())
            v_hat = self.mu_v.float().unsqueeze(0) + v_cone + v_res
            v_parts.append(v_hat.to(dtype))

        if self.k_recent is not None and self.k_recent.shape[2] > 0:
            k_parts.append(self.k_recent.to(dtype))
            v_parts.append(self.v_recent.to(dtype))

        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    @torch.no_grad()
    def dequantize_slice(self, start: int, end: int, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize ONLY token range `[start, end)` (used for bounded-VRAM tiled prefill)."""
        end = min(end, self.t_total)
        n_sink = self.k_sink.shape[2] if self.k_sink is not None else 0
        n_mid = self.t_mid
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []

        # 1. Overlap with sink [0, n_sink)
        s0, s1 = max(start, 0), min(end, n_sink)
        if s1 > s0:
            k_parts.append(self.k_sink[:, :, s0:s1, :].to(dtype))
            v_parts.append(self.v_sink[:, :, s0:s1, :].to(dtype))

        # 2. Overlap with compressed middle [n_sink, n_sink + n_mid)
        m0, m1 = max(start, n_sink) - n_sink, min(end, n_sink + n_mid) - n_sink
        if m1 > m0 and self.k_packed is not None:
            kp = self.k_packed[:, :, m0:m1, :]
            krh = self.k_rope_hi[:, :, m0:m1, :] if self.k_rope_hi is not None else None
            kc = _dequant_coeffs(
                self.k_coeffs[:, :, m0:m1, :],
                self.k_coeff_scale[:, :, m0:m1] if self.k_coeff_scale is not None else None,
            )
            g_idx = torch.arange(m0, m1, device=kp.device) // self.group_size
            kl = self.k_lo[:, :, g_idx, :].float()
            ks = self.k_scale[:, :, g_idx, :].float()
            k_res = self._decode_key_residuals(kp, krh) * ks + kl
            k_nope = (
                self.mu_k_nope.float().unsqueeze(0)
                + torch.einsum("bhtr,hdr->bhtd", kc, self.U_k_nope.float())
                + k_res[:, :, :, self.rope_dim:]
            )
            k_parts.append(torch.cat([k_res[:, :, :, :self.rope_dim], k_nope], dim=-1).to(dtype))

            vp = self.v_packed[:, :, m0:m1, :]
            vc = _dequant_coeffs(
                self.v_coeffs[:, :, m0:m1, :],
                self.v_coeff_scale[:, :, m0:m1] if self.v_coeff_scale is not None else None,
            )
            vl = self.v_lo[:, :, m0:m1, :].float().repeat_interleave(128, dim=-1)
            vs = self.v_scale[:, :, m0:m1, :].float().repeat_interleave(128, dim=-1)
            v_hat = (
                self.mu_v.float().unsqueeze(0)
                + torch.einsum("bhtr,hdr->bhtd", vc, self.U_v.float())
                + self._decode_value_residuals(vp) * vs
                + vl
            )
            v_parts.append(v_hat.to(dtype))

        # 3. Overlap with recent [n_sink + n_mid, t_total)
        r_base = n_sink + n_mid
        r0, r1 = max(start, r_base) - r_base, min(end, self.t_total) - r_base
        if r1 > r0 and self.k_recent is not None:
            k_parts.append(self.k_recent[:, :, r0:r1, :].to(dtype))
            v_parts.append(self.v_recent[:, :, r0:r1, :].to(dtype))

        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    @torch.no_grad()
    def gather_dequant_indices(self, idx: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather a sparse subset of `K` token indices `idx: (B, K)` (e.g. Qwen4 QSA `budget=2048`)
        directly from packed `uint8` storage without ever materializing full `[B, H, T, 256]` BF16!"""
        B, K_sel = idx.shape
        H = self.k_sink.shape[1]
        dev = idx.device
        n_sink = self.k_sink.shape[2]
        n_mid = self.t_mid

        k_out = torch.empty((B, H, K_sel, 256), device=dev, dtype=dtype)
        v_out = torch.empty((B, H, K_sel, 256), device=dev, dtype=dtype)

        m_sink = idx < n_sink
        m_mid = (idx >= n_sink) & (idx < n_sink + n_mid)
        m_rec = idx >= n_sink + n_mid

        b_arange = torch.arange(B, device=dev)[:, None]
        if n_mid > 0 and self.k_packed is not None:
            mid_idx = (idx - n_sink).clamp(0, n_mid - 1)  # (B, K_sel)
            kp_sel = self.k_packed[b_arange, :, mid_idx, :].transpose(1, 2)  # (B, H, K_sel, 64)
            krh_sel = (
                self.k_rope_hi[b_arange, :, mid_idx, :].transpose(1, 2)
                if self.k_rope_hi is not None
                else None
            )
            kc_sel = self.k_coeffs[b_arange, :, mid_idx, :].transpose(1, 2)
            kcs_sel = (
                self.k_coeff_scale[b_arange, :, mid_idx].transpose(1, 2)
                if self.k_coeff_scale is not None
                else None
            )
            kc_f = _dequant_coeffs(kc_sel, kcs_sel)
            g_sel = mid_idx // self.group_size
            kl_sel = self.k_lo[b_arange, :, g_sel, :].transpose(1, 2).float()
            ks_sel = self.k_scale[b_arange, :, g_sel, :].transpose(1, 2).float()
            k_res = self._decode_key_residuals(kp_sel, krh_sel) * ks_sel + kl_sel
            k_nope = (
                self.mu_k_nope.float().unsqueeze(0)
                + torch.einsum("bhkr,hdr->bhkd", kc_f, self.U_k_nope.float())
                + k_res[:, :, :, self.rope_dim:]
            )
            k_mid_hat = torch.cat([k_res[:, :, :, :self.rope_dim], k_nope], dim=-1).to(dtype)

            vp_sel = self.v_packed[b_arange, :, mid_idx, :].transpose(1, 2)
            vc_sel = self.v_coeffs[b_arange, :, mid_idx, :].transpose(1, 2)
            vcs_sel = (
                self.v_coeff_scale[b_arange, :, mid_idx].transpose(1, 2)
                if self.v_coeff_scale is not None
                else None
            )
            vc_f = _dequant_coeffs(vc_sel, vcs_sel)
            vl_sel = self.v_lo[b_arange, :, mid_idx, :].transpose(1, 2).float().repeat_interleave(128, dim=-1)
            vs_sel = self.v_scale[b_arange, :, mid_idx, :].transpose(1, 2).float().repeat_interleave(128, dim=-1)
            v_mid_hat = (
                self.mu_v.float().unsqueeze(0)
                + torch.einsum("bhkr,hdr->bhkd", vc_f, self.U_v.float())
                + self._decode_value_residuals(vp_sel) * vs_sel
                + vl_sel
            ).to(dtype)

            k_out = torch.where(m_mid[:, None, :, None], k_mid_hat, k_out)
            v_out = torch.where(m_mid[:, None, :, None], v_mid_hat, v_out)

        if n_sink > 0:
            s_idx = idx.clamp(0, n_sink - 1)
            ks_hat = self.k_sink[b_arange, :, s_idx, :].transpose(1, 2).to(dtype)
            vs_hat = self.v_sink[b_arange, :, s_idx, :].transpose(1, 2).to(dtype)
            k_out = torch.where(m_sink[:, None, :, None], ks_hat, k_out)
            v_out = torch.where(m_sink[:, None, :, None], vs_hat, v_out)

        n_rec = self.k_recent.shape[2] if self.k_recent is not None else 0
        if n_rec > 0:
            r_idx = (idx - n_sink - n_mid).clamp(0, n_rec - 1)
            kr_hat = self.k_recent[b_arange, :, r_idx, :].transpose(1, 2).to(dtype)
            vr_hat = self.v_recent[b_arange, :, r_idx, :].transpose(1, 2).to(dtype)
            k_out = torch.where(m_rec[:, None, :, None], kr_hat, k_out)
            v_out = torch.where(m_rec[:, None, :, None], vr_hat, v_out)

        return k_out, v_out


class PackedFP8LayerCache:
    """Real `torch.float8_e4m3fn` KV cache for one full-attention layer (TensorFold FP8 baseline)."""

    def __init__(self) -> None:
        self.k_fp8: torch.Tensor | None = None    # (B, H, T, 256) float8_e4m3fn
        self.k_scale: torch.Tensor | None = None  # (B, H, T) float16
        self.v_fp8: torch.Tensor | None = None    # (B, H, T, 256) float8_e4m3fn
        self.v_scale: torch.Tensor | None = None  # (B, H, T) float16
        self.t_total: int = 0

    @staticmethod
    def _quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = (amax / 448.0).to(torch.float16)
        q = (xf / sc.float().clamp_min(1e-12)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.contiguous(), sc.squeeze(-1).contiguous()

    @classmethod
    @torch.no_grad()
    def from_dense_kv(cls, k: torch.Tensor, v: torch.Tensor) -> "PackedFP8LayerCache":
        c = cls()
        c.k_fp8, c.k_scale = cls._quant(k)
        c.v_fp8, c.v_scale = cls._quant(v)
        c.t_total = k.shape[2]
        return c

    @torch.no_grad()
    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        kq, ks = self._quant(k_new)
        vq, vs = self._quant(v_new)
        if self.k_fp8 is None:
            self.k_fp8, self.k_scale = kq, ks
            self.v_fp8, self.v_scale = vq, vs
        else:
            self.k_fp8 = torch.cat([self.k_fp8, kq], dim=2).contiguous()
            self.k_scale = torch.cat([self.k_scale, ks], dim=2).contiguous()
            self.v_fp8 = torch.cat([self.v_fp8, vq], dim=2).contiguous()
            self.v_scale = torch.cat([self.v_scale, vs], dim=2).contiguous()
        self.t_total += k_new.shape[2]

    def memory_bytes(self) -> int:
        total = 0
        for t in (self.k_fp8, self.k_scale, self.v_fp8, self.v_scale):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    @torch.no_grad()
    def dequantize_slice(self, start: int, end: int, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        end = min(end, self.t_total)
        kf = self.k_fp8[:, :, start:end, :].float() * self.k_scale[:, :, start:end].float().unsqueeze(-1)
        vf = self.v_fp8[:, :, start:end, :].float() * self.v_scale[:, :, start:end].float().unsqueeze(-1)
        return kf.to(dtype), vf.to(dtype)

    @torch.no_grad()
    def gather_dequant_indices(self, idx: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        B = idx.shape[0]
        b_arange = torch.arange(B, device=idx.device)[:, None]
        kf = self.k_fp8[b_arange, :, idx, :].transpose(1, 2).float()
        ks = self.k_scale[b_arange, :, idx].transpose(1, 2).float().unsqueeze(-1)
        vf = self.v_fp8[b_arange, :, idx, :].transpose(1, 2).float()
        vs = self.v_scale[b_arange, :, idx].transpose(1, 2).float().unsqueeze(-1)
        return (kf * ks).to(dtype), (vf * vs).to(dtype)


# ---------------------------------------------------------------------------
# Fused Triton Split-K Decode Attention Kernels (CD-KV v3 2-bit, FP8, BF16)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _cdkv_v3_2bit_splitk_kernel(
        # Query pre-projected inputs (B, H_kv, G_PAD=16, ...)
        Q_ptr,          # (B, H_kv, 16, 256) fp32 (last 8 rows padded 0 if G=8)
        Q_Uk_ptr,       # (B, H_kv, 16, 16) fp16
        Q_muk_ptr,      # (B, H_kv, 16) fp32
        # Packed KV inputs
        K_pack_ptr,     # (B, H_kv, T_mid, 64) uint8
        K_lo_ptr,       # (B, H_kv, n_grp, 256) fp16
        K_sc_ptr,       # (B, H_kv, n_grp, 256) fp16
        K_coeff_ptr,    # (B, H_kv, T_mid, 16) fp16
        V_pack_ptr,     # (B, H_kv, T_mid, 64) uint8
        V_lo_ptr,       # (B, H_kv, T_mid, 2) fp16
        V_sc_ptr,       # (B, H_kv, T_mid, 2) fp16
        V_coeff_ptr,    # (B, H_kv, T_mid, 16) fp16
        # Partial Split-K outputs
        Out_v_ptr,      # (B, H_kv, NUM_SPLITS, 16, 256) fp32
        Out_cv_ptr,     # (B, H_kv, NUM_SPLITS, 16, 16) fp32
        Out_m_ptr,      # (B, H_kv, NUM_SPLITS, 16) fp32
        Out_l_ptr,      # (B, H_kv, NUM_SPLITS, 16) fp32
        # Dimensions & strides
        T_mid,
        n_grp,
        sm_scale,
        stride_qb, stride_qh,
        stride_qub, stride_quh,
        stride_qmb, stride_qmh,
        stride_kpb, stride_kph, stride_kpt,
        stride_klb, stride_klh, stride_klg,
        stride_kcb, stride_kch, stride_kct,
        stride_vpb, stride_vph, stride_vpt,
        stride_vlb, stride_vlh, stride_vlt,
        stride_vcb, stride_vch, stride_vct,
        stride_ovb, stride_ovh, stride_ovs,
        stride_ocb, stride_och, stride_ocs,
        stride_omb, stride_omh, stride_oms,
        NUM_SPLITS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_g = tl.arange(0, 16)
        offs_d = tl.arange(0, 64)
        offs_r = tl.arange(0, 16)

        # Load query slices (4 planes of 64 dims) into registers ONCE
        q_base = Q_ptr + b_idx * stride_qb + h_idx * stride_qh
        q0 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0))
        q1 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64))
        q2 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128))
        q3 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192))

        q_uk = tl.load(Q_Uk_ptr + b_idx * stride_qub + h_idx * stride_quh + offs_g[:, None] * 16 + offs_r[None, :])
        q_muk = tl.load(Q_muk_ptr + b_idx * stride_qmb + h_idx * stride_qmh + offs_g)

        # Compute token range for this split (aligned to BLOCK_T!)
        n_blocks = tl.cdiv(T_mid, BLOCK_T)
        blocks_per_split = tl.cdiv(n_blocks, NUM_SPLITS)
        blk_start = pid_s * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)

        m_i = tl.full([16], -1e20, dtype=tl.float32)
        l_i = tl.zeros([16], dtype=tl.float32)
        acc_v0 = tl.zeros([16, 64], dtype=tl.float32)
        acc_v1 = tl.zeros([16, 64], dtype=tl.float32)
        acc_v2 = tl.zeros([16, 64], dtype=tl.float32)
        acc_v3 = tl.zeros([16, 64], dtype=tl.float32)
        acc_vlo0 = tl.zeros([16], dtype=tl.float32)
        acc_vlo1 = tl.zeros([16], dtype=tl.float32)
        acc_cv = tl.zeros([16, 16], dtype=tl.float32)

        kp_base = K_pack_ptr + b_idx * stride_kpb + h_idx * stride_kph
        kl_base = K_lo_ptr + b_idx * stride_klb + h_idx * stride_klh
        ks_base = K_sc_ptr + b_idx * stride_klb + h_idx * stride_klh
        kc_base = K_coeff_ptr + b_idx * stride_kcb + h_idx * stride_kch

        vp_base = V_pack_ptr + b_idx * stride_vpb + h_idx * stride_vph
        vl_base = V_lo_ptr + b_idx * stride_vlb + h_idx * stride_vlh
        vs_base = V_sc_ptr + b_idx * stride_vlb + h_idx * stride_vlh
        vc_base = V_coeff_ptr + b_idx * stride_vcb + h_idx * stride_vch

        offs_t = tl.arange(0, BLOCK_T)

        for blk in range(blk_start, blk_end):
            t_start = blk * BLOCK_T
            t_idx = t_start + offs_t
            t_mask = t_idx < T_mid

            # BLOCK_T (64) divides GROUP_SIZE (128), so all tokens in this tile share ONE key group!
            grp_idx = t_start // GROUP_SIZE
            k_lo0 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 0)).to(tl.float32)
            k_lo1 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 64)).to(tl.float32)
            k_lo2 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 128)).to(tl.float32)
            k_lo3 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 192)).to(tl.float32)

            k_sc0 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 0)).to(tl.float32)
            k_sc1 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 64)).to(tl.float32)
            k_sc2 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 128)).to(tl.float32)
            k_sc3 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 192)).to(tl.float32)

            # Absorb k_lo and k_scale into q ONCE per tile (algebraic factorization!)
            q_lo_bias = (
                tl.sum(q0 * k_lo0[None, :], axis=1)
                + tl.sum(q1 * k_lo1[None, :], axis=1)
                + tl.sum(q2 * k_lo2[None, :], axis=1)
                + tl.sum(q3 * k_lo3[None, :], axis=1)
            )
            qs0 = (q0 * k_sc0[None, :]).to(tl.float16)
            qs1 = (q1 * k_sc1[None, :]).to(tl.float16)
            qs2 = (q2 * k_sc2[None, :]).to(tl.float16)
            qs3 = (q3 * k_sc3[None, :]).to(tl.float16)

            # Single coalesced uint8 load for 256 key channels (64 bytes/token!)
            kb = tl.load(kp_base + t_idx[:, None] * stride_kpt + offs_d[None, :], mask=t_mask[:, None], other=0)
            k0 = (kb & 3).to(tl.float16)
            k1 = ((kb >> 2) & 3).to(tl.float16)
            k2 = ((kb >> 4) & 3).to(tl.float16)
            k3 = ((kb >> 6) & 3).to(tl.float16)

            # Low-rank NoPE key cone coefficients [BLOCK_T, 16] FP16
            ck = tl.load(kc_base + t_idx[:, None] * stride_kct + offs_r[None, :], mask=t_mask[:, None], other=0.0)

            # Exact factorized score: (q_muk + q_lo_bias + q_Uk @ C_k^T + q_scaled @ k_codes^T) * sm_scale
            s = tl.dot(q_uk, tl.trans(ck))
            s += tl.dot(qs0, tl.trans(k0))
            s += tl.dot(qs1, tl.trans(k1))
            s += tl.dot(qs2, tl.trans(k2))
            s += tl.dot(qs3, tl.trans(k3))
            s = (s + q_muk[:, None] + q_lo_bias[:, None]) * sm_scale
            s = tl.where(t_mask[None, :], s, -1e20)

            # Online softmax update
            m_blk = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            p = tl.where(t_mask[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_v0 = acc_v0 * alpha[:, None]
            acc_v1 = acc_v1 * alpha[:, None]
            acc_v2 = acc_v2 * alpha[:, None]
            acc_v3 = acc_v3 * alpha[:, None]
            acc_vlo0 = acc_vlo0 * alpha
            acc_vlo1 = acc_vlo1 * alpha
            acc_cv = acc_cv * alpha[:, None]
            m_i = m_new

            # Value cone accumulation: acc_cv += p @ C_v (NO U_v^T multiply inside loop!)
            cv = tl.load(vc_base + t_idx[:, None] * stride_vct + offs_r[None, :], mask=t_mask[:, None], other=0.0)
            acc_cv += tl.dot(p.to(tl.float16), cv)

            # Single coalesced uint8 load for 256 value channels (64 bytes/token!) + 2 scales/los
            vb = tl.load(vp_base + t_idx[:, None] * stride_vpt + offs_d[None, :], mask=t_mask[:, None], other=0)
            v_lo0 = tl.load(vl_base + t_idx * stride_vlt + 0, mask=t_mask, other=0.0).to(tl.float32)
            v_lo1 = tl.load(vl_base + t_idx * stride_vlt + 1, mask=t_mask, other=0.0).to(tl.float32)
            v_sc0 = tl.load(vs_base + t_idx * stride_vlt + 0, mask=t_mask, other=0.0).to(tl.float32)
            v_sc1 = tl.load(vs_base + t_idx * stride_vlt + 1, mask=t_mask, other=0.0).to(tl.float32)

            acc_vlo0 += tl.sum(p * v_lo0[None, :], axis=1)
            acc_vlo1 += tl.sum(p * v_lo1[None, :], axis=1)

            p0 = (p * v_sc0[None, :]).to(tl.float16)
            p1 = (p * v_sc1[None, :]).to(tl.float16)

            v0 = (vb & 3).to(tl.float16)
            v1 = ((vb >> 2) & 3).to(tl.float16)
            v2 = ((vb >> 4) & 3).to(tl.float16)
            v3 = ((vb >> 6) & 3).to(tl.float16)

            acc_v0 += tl.dot(p0, v0)
            acc_v1 += tl.dot(p0, v1)
            acc_v2 += tl.dot(p1, v2)
            acc_v3 += tl.dot(p1, v3)

        # Add per-half v_lo scalar biases cleanly into the 4 planes before storing split output
        acc_v0 += acc_vlo0[:, None]
        acc_v1 += acc_vlo0[:, None]
        acc_v2 += acc_vlo1[:, None]
        acc_v3 += acc_vlo1[:, None]

        ov_base = Out_v_ptr + b_idx * stride_ovb + h_idx * stride_ovh + pid_s * stride_ovs
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0), acc_v0)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64), acc_v1)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128), acc_v2)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192), acc_v3)

        oc_base = Out_cv_ptr + b_idx * stride_ocb + h_idx * stride_och + pid_s * stride_ocs
        tl.store(oc_base + offs_g[:, None] * 16 + offs_r[None, :], acc_cv)

        om_base = Out_m_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        ol_base = Out_l_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        tl.store(om_base + offs_g, m_i)
        tl.store(ol_base + offs_g, l_i)


    @triton.jit
    def _cdkv_v35_splitk_kernel(
        # Query pre-projected inputs (B, H_kv, 16, ...)
        Q_ptr,            # (B, H_kv, 16, 256) fp32
        Q_Uk_ptr,         # (B, H_kv, 16, RANK) fp16
        Q_muk_ptr,        # (B, H_kv, 16) fp32
        # Packed KV inputs
        K_pack_ptr,       # (B, H_kv, T_mid, 64) uint8
        K_rope_hi_ptr,    # (B, H_kv, T_mid, 16) uint8 (dummy pointer if not ROPE_4BIT)
        K_lo_ptr,         # (B, H_kv, n_grp, 256) fp16
        K_sc_ptr,         # (B, H_kv, n_grp, 256) fp16
        K_coeff_ptr,      # (B, H_kv, T_mid, RANK) fp16 or int8
        K_coeff_sc_ptr,   # (B, H_kv, T_mid) fp16 (dummy pointer if not INT8_COEFF)
        V_pack_ptr,       # (B, H_kv, T_mid, 64) uint8
        V_lo_ptr,         # (B, H_kv, T_mid, 2) fp16
        V_sc_ptr,         # (B, H_kv, T_mid, 2) fp16
        V_coeff_ptr,      # (B, H_kv, T_mid, RANK) fp16 or int8
        V_coeff_sc_ptr,   # (B, H_kv, T_mid) fp16 (dummy pointer if not INT8_COEFF)
        # Partial Split-K outputs
        Out_v_ptr,        # (B, H_kv, NUM_SPLITS, 16, 256) fp32
        Out_cv_ptr,       # (B, H_kv, NUM_SPLITS, 16, RANK) fp32
        Out_m_ptr,        # (B, H_kv, NUM_SPLITS, 16) fp32
        Out_l_ptr,        # (B, H_kv, NUM_SPLITS, 16) fp32
        # Dimensions & strides
        T_mid,
        n_grp,
        sm_scale,
        stride_qb, stride_qh,
        stride_qub, stride_quh,
        stride_qmb, stride_qmh,
        stride_kpb, stride_kph, stride_kpt,
        stride_krhb, stride_krhh, stride_krht,
        stride_klb, stride_klh, stride_klg,
        stride_kcb, stride_kch, stride_kct,
        stride_kcsb, stride_kcsh,
        stride_vpb, stride_vph, stride_vpt,
        stride_vlb, stride_vlh, stride_vlt,
        stride_vcb, stride_vch, stride_vct,
        stride_vcsb, stride_vcsh,
        stride_ovb, stride_ovh, stride_ovs,
        stride_ocb, stride_och, stride_ocs,
        stride_omb, stride_omh, stride_oms,
        NUM_SPLITS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        RANK: tl.constexpr,
        ROPE_4BIT: tl.constexpr,
        INT8_COEFF: tl.constexpr,
        USE_LLOYD_MAX: tl.constexpr,
    ):
        """Fused Split-K decode kernel supporting all CD-KV v3.5 upgrades:
        - 4-bit RoPE [0:64] + 2-bit NoPE [64:256] (`ROPE_4BIT`)
        - INT8 per-token cone coefficients (`INT8_COEFF`, supports RANK=16 or 32)
        - Zero-LUT linear Gaussian Lloyd-Max 4-level centroids (`USE_LLOYD_MAX`)
        """
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_g = tl.arange(0, 16)
        offs_d = tl.arange(0, 64)
        offs_r = tl.arange(0, RANK)

        q_base = Q_ptr + b_idx * stride_qb + h_idx * stride_qh
        q0 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0))
        q1 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64))
        q2 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128))
        q3 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192))

        q_uk = tl.load(Q_Uk_ptr + b_idx * stride_qub + h_idx * stride_quh + offs_g[:, None] * RANK + offs_r[None, :])
        q_muk = tl.load(Q_muk_ptr + b_idx * stride_qmb + h_idx * stride_qmh + offs_g)

        n_blocks = tl.cdiv(T_mid, BLOCK_T)
        blocks_per_split = tl.cdiv(n_blocks, NUM_SPLITS)
        blk_start = pid_s * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)

        m_i = tl.full([16], -1e20, dtype=tl.float32)
        l_i = tl.zeros([16], dtype=tl.float32)
        acc_v0 = tl.zeros([16, 64], dtype=tl.float32)
        acc_v1 = tl.zeros([16, 64], dtype=tl.float32)
        acc_v2 = tl.zeros([16, 64], dtype=tl.float32)
        acc_v3 = tl.zeros([16, 64], dtype=tl.float32)
        acc_vlo0 = tl.zeros([16], dtype=tl.float32)
        acc_vlo1 = tl.zeros([16], dtype=tl.float32)
        acc_cv = tl.zeros([16, RANK], dtype=tl.float32)

        kp_base = K_pack_ptr + b_idx * stride_kpb + h_idx * stride_kph
        krh_base = K_rope_hi_ptr + b_idx * stride_krhb + h_idx * stride_krhh
        kl_base = K_lo_ptr + b_idx * stride_klb + h_idx * stride_klh
        ks_base = K_sc_ptr + b_idx * stride_klb + h_idx * stride_klh
        kc_base = K_coeff_ptr + b_idx * stride_kcb + h_idx * stride_kch
        kcs_base = K_coeff_sc_ptr + b_idx * stride_kcsb + h_idx * stride_kcsh

        vp_base = V_pack_ptr + b_idx * stride_vpb + h_idx * stride_vph
        vl_base = V_lo_ptr + b_idx * stride_vlb + h_idx * stride_vlh
        vs_base = V_sc_ptr + b_idx * stride_vlb + h_idx * stride_vlh
        vc_base = V_coeff_ptr + b_idx * stride_vcb + h_idx * stride_vch
        vcs_base = V_coeff_sc_ptr + b_idx * stride_vcsb + h_idx * stride_vcsh

        offs_t = tl.arange(0, BLOCK_T)
        # Compile-time linear bit weights for 2-bit codes: (C_HI*b1 + C_LO*b0)
        c_hi = 1.9631976 if USE_LLOYD_MAX else 2.0
        c_lo = 1.0576376 if USE_LLOYD_MAX else 1.0

        for blk in range(blk_start, blk_end):
            t_start = blk * BLOCK_T
            t_idx = t_start + offs_t
            t_mask = t_idx < T_mid

            grp_idx = t_start // GROUP_SIZE
            k_lo0 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 0)).to(tl.float32)
            k_lo1 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 64)).to(tl.float32)
            k_lo2 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 128)).to(tl.float32)
            k_lo3 = tl.load(kl_base + grp_idx * stride_klg + (offs_d + 192)).to(tl.float32)

            k_sc0 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 0)).to(tl.float32)
            k_sc1 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 64)).to(tl.float32)
            k_sc2 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 128)).to(tl.float32)
            k_sc3 = tl.load(ks_base + grp_idx * stride_klg + (offs_d + 192)).to(tl.float32)

            q_lo_bias = (
                tl.sum(q0 * k_lo0[None, :], axis=1)
                + tl.sum(q1 * k_lo1[None, :], axis=1)
                + tl.sum(q2 * k_lo2[None, :], axis=1)
                + tl.sum(q3 * k_lo3[None, :], axis=1)
            )
            qs0 = (q0 * k_sc0[None, :]).to(tl.float16)
            qs1 = (q1 * k_sc1[None, :]).to(tl.float16)
            qs2 = (q2 * k_sc2[None, :]).to(tl.float16)
            qs3 = (q3 * k_sc3[None, :]).to(tl.float16)

            kb = tl.load(kp_base + t_idx[:, None] * stride_kpt + offs_d[None, :], mask=t_mask[:, None], other=0)
            if ROPE_4BIT:
                krh = tl.load(krh_base + t_idx[:, None] * stride_krht + (offs_d[None, :] & 15), mask=t_mask[:, None], other=0)
                k0_hi2 = (krh >> ((offs_d[None, :] >> 4) * 2)) & 3
                k0 = ((kb & 3) | (k0_hi2 << 2)).to(tl.float16)
            else:
                if USE_LLOYD_MAX:
                    k0 = (((kb >> 1) & 1).to(tl.float16) * c_hi + (kb & 1).to(tl.float16) * c_lo).to(tl.float16)
                else:
                    k0 = (kb & 3).to(tl.float16)

            if USE_LLOYD_MAX:
                k1 = (((kb >> 3) & 1).to(tl.float16) * c_hi + ((kb >> 2) & 1).to(tl.float16) * c_lo).to(tl.float16)
                k2 = (((kb >> 5) & 1).to(tl.float16) * c_hi + ((kb >> 4) & 1).to(tl.float16) * c_lo).to(tl.float16)
                k3 = (((kb >> 7) & 1).to(tl.float16) * c_hi + ((kb >> 6) & 1).to(tl.float16) * c_lo).to(tl.float16)
            else:
                k1 = ((kb >> 2) & 3).to(tl.float16)
                k2 = ((kb >> 4) & 3).to(tl.float16)
                k3 = ((kb >> 6) & 3).to(tl.float16)

            ck = tl.load(kc_base + t_idx[:, None] * stride_kct + offs_r[None, :], mask=t_mask[:, None], other=0)
            if INT8_COEFF:
                ck_sc = tl.load(kcs_base + t_idx, mask=t_mask, other=0.0).to(tl.float32)
                s = tl.dot(q_uk, tl.trans(ck.to(tl.float16))) * ck_sc[None, :]
            else:
                s = tl.dot(q_uk, tl.trans(ck))

            s += tl.dot(qs0, tl.trans(k0))
            s += tl.dot(qs1, tl.trans(k1))
            s += tl.dot(qs2, tl.trans(k2))
            s += tl.dot(qs3, tl.trans(k3))
            s = (s + q_muk[:, None] + q_lo_bias[:, None]) * sm_scale
            s = tl.where(t_mask[None, :], s, -1e20)

            m_blk = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            p = tl.where(t_mask[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_v0 = acc_v0 * alpha[:, None]
            acc_v1 = acc_v1 * alpha[:, None]
            acc_v2 = acc_v2 * alpha[:, None]
            acc_v3 = acc_v3 * alpha[:, None]
            acc_vlo0 = acc_vlo0 * alpha
            acc_vlo1 = acc_vlo1 * alpha
            acc_cv = acc_cv * alpha[:, None]
            m_i = m_new

            cv = tl.load(vc_base + t_idx[:, None] * stride_vct + offs_r[None, :], mask=t_mask[:, None], other=0)
            if INT8_COEFF:
                cv_sc = tl.load(vcs_base + t_idx, mask=t_mask, other=0.0).to(tl.float32)
                acc_cv += tl.dot((p * cv_sc[None, :]).to(tl.float16), cv.to(tl.float16))
            else:
                acc_cv += tl.dot(p.to(tl.float16), cv)

            vb = tl.load(vp_base + t_idx[:, None] * stride_vpt + offs_d[None, :], mask=t_mask[:, None], other=0)
            v_lo0 = tl.load(vl_base + t_idx * stride_vlt + 0, mask=t_mask, other=0.0).to(tl.float32)
            v_lo1 = tl.load(vl_base + t_idx * stride_vlt + 1, mask=t_mask, other=0.0).to(tl.float32)
            v_sc0 = tl.load(vs_base + t_idx * stride_vlt + 0, mask=t_mask, other=0.0).to(tl.float32)
            v_sc1 = tl.load(vs_base + t_idx * stride_vlt + 1, mask=t_mask, other=0.0).to(tl.float32)

            acc_vlo0 += tl.sum(p * v_lo0[None, :], axis=1)
            acc_vlo1 += tl.sum(p * v_lo1[None, :], axis=1)

            p0 = (p * v_sc0[None, :]).to(tl.float16)
            p1 = (p * v_sc1[None, :]).to(tl.float16)

            if USE_LLOYD_MAX:
                v0 = (((vb >> 1) & 1).to(tl.float16) * c_hi + (vb & 1).to(tl.float16) * c_lo).to(tl.float16)
                v1 = (((vb >> 3) & 1).to(tl.float16) * c_hi + ((vb >> 2) & 1).to(tl.float16) * c_lo).to(tl.float16)
                v2 = (((vb >> 5) & 1).to(tl.float16) * c_hi + ((vb >> 4) & 1).to(tl.float16) * c_lo).to(tl.float16)
                v3 = (((vb >> 7) & 1).to(tl.float16) * c_hi + ((vb >> 6) & 1).to(tl.float16) * c_lo).to(tl.float16)
            else:
                v0 = (vb & 3).to(tl.float16)
                v1 = ((vb >> 2) & 3).to(tl.float16)
                v2 = ((vb >> 4) & 3).to(tl.float16)
                v3 = ((vb >> 6) & 3).to(tl.float16)

            acc_v0 += tl.dot(p0, v0)
            acc_v1 += tl.dot(p0, v1)
            acc_v2 += tl.dot(p1, v2)
            acc_v3 += tl.dot(p1, v3)

        acc_v0 += acc_vlo0[:, None]
        acc_v1 += acc_vlo0[:, None]
        acc_v2 += acc_vlo1[:, None]
        acc_v3 += acc_vlo1[:, None]

        ov_base = Out_v_ptr + b_idx * stride_ovb + h_idx * stride_ovh + pid_s * stride_ovs
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0), acc_v0)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64), acc_v1)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128), acc_v2)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192), acc_v3)

        oc_base = Out_cv_ptr + b_idx * stride_ocb + h_idx * stride_och + pid_s * stride_ocs
        tl.store(oc_base + offs_g[:, None] * RANK + offs_r[None, :], acc_cv)

        om_base = Out_m_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        ol_base = Out_l_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        tl.store(om_base + offs_g, m_i)
        tl.store(ol_base + offs_g, l_i)


    @triton.jit
    def _cdkv_v3_epilogue_merge_kernel(
        # Query (padded to 16)
        Q_ptr,            # (B, H_kv, 16, 256) fp32
        # Split-K partials
        Out_v_ptr,        # (B, H_kv, NUM_SPLITS, 16, 256) fp32
        Out_cv_ptr,       # (B, H_kv, NUM_SPLITS, 16, RANK) fp32
        Out_m_ptr,        # (B, H_kv, NUM_SPLITS, 16) fp32
        Out_l_ptr,        # (B, H_kv, NUM_SPLITS, 16) fp32
        # Static value basis
        Mu_v_ptr,         # (H_kv, 256) fp32
        U_v_ptr,          # (H_kv, 256, RANK) fp32
        # BF16 edge caches (sink + recent, streamed directly with ZERO torch.cat!)
        K_sink_ptr, V_sink_ptr,
        K_rec_ptr, V_rec_ptr,
        # Final output (B, H_kv, G, 256) fp32
        Out_final_ptr,
        T_sink,
        T_rec,
        sm_scale,
        stride_qb, stride_qh,
        stride_ovb, stride_ovh, stride_ovs,
        stride_ocb, stride_och, stride_ocs,
        stride_omb, stride_omh, stride_oms,
        stride_muh,
        stride_uvh, stride_uvd,
        stride_ksb, stride_ksh, stride_kst,
        stride_krb, stride_krh, stride_krt,
        stride_ofb, stride_ofh, stride_ofg,
        G_ACTIVE: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        RANK: tl.constexpr,
        EDGE_T: tl.constexpr,
    ):
        """Fused Split-K Reduction + `U_v^T` Reconstruction + BF16 Sink/Recent Edge-Merge Epilogue.

        Replaces ~20 tiny Python eager kernel launches per layer with ONE Triton kernel launch!
        """
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)

        offs_g = tl.arange(0, 16)
        offs_d = tl.arange(0, 64)
        offs_r = tl.arange(0, RANK)
        offs_e = tl.arange(0, EDGE_T)

        om_base = Out_m_ptr + b_idx * stride_omb + h_idx * stride_omh
        ol_base = Out_l_ptr + b_idx * stride_omb + h_idx * stride_omh
        ov_base = Out_v_ptr + b_idx * stride_ovb + h_idx * stride_ovh
        oc_base = Out_cv_ptr + b_idx * stride_ocb + h_idx * stride_och

        # 1. Pass 1: global max across splits
        m_mid = tl.full([16], -1e20, dtype=tl.float32)
        for sp in range(NUM_SPLITS):
            ms = tl.load(om_base + sp * stride_oms + offs_g)
            m_mid = tl.maximum(m_mid, ms)

        # 2. Pass 2: weighted Split-K reduction
        l_mid = tl.zeros([16], dtype=tl.float32)
        v0 = tl.zeros([16, 64], dtype=tl.float32)
        v1 = tl.zeros([16, 64], dtype=tl.float32)
        v2 = tl.zeros([16, 64], dtype=tl.float32)
        v3 = tl.zeros([16, 64], dtype=tl.float32)
        cv_mid = tl.zeros([16, RANK], dtype=tl.float32)

        for sp in range(NUM_SPLITS):
            ms = tl.load(om_base + sp * stride_oms + offs_g)
            ls = tl.load(ol_base + sp * stride_oms + offs_g)
            ws = tl.exp(ms - m_mid)
            l_mid += ls * ws
            ovs = ov_base + sp * stride_ovs
            v0 += tl.load(ovs + offs_g[:, None] * 256 + (offs_d[None, :] + 0)) * ws[:, None]
            v1 += tl.load(ovs + offs_g[:, None] * 256 + (offs_d[None, :] + 64)) * ws[:, None]
            v2 += tl.load(ovs + offs_g[:, None] * 256 + (offs_d[None, :] + 128)) * ws[:, None]
            v3 += tl.load(ovs + offs_g[:, None] * 256 + (offs_d[None, :] + 192)) * ws[:, None]
            cv_mid += tl.load(oc_base + sp * stride_ocs + offs_g[:, None] * RANK + offs_r[None, :]) * ws[:, None]

        # 3. Exact value cone reconstruction ONCE: o_mid = l_mid * mu_v + cv_mid @ U_v^T + v_res_mid
        mu_base = Mu_v_ptr + h_idx * stride_muh
        uv_base = U_v_ptr + h_idx * stride_uvh
        mu0 = tl.load(mu_base + (offs_d + 0))
        mu1 = tl.load(mu_base + (offs_d + 64))
        mu2 = tl.load(mu_base + (offs_d + 128))
        mu3 = tl.load(mu_base + (offs_d + 192))

        uv0 = tl.load(uv_base + (offs_d[:, None] + 0) * stride_uvd + offs_r[None, :])
        uv1 = tl.load(uv_base + (offs_d[:, None] + 64) * stride_uvd + offs_r[None, :])
        uv2 = tl.load(uv_base + (offs_d[:, None] + 128) * stride_uvd + offs_r[None, :])
        uv3 = tl.load(uv_base + (offs_d[:, None] + 192) * stride_uvd + offs_r[None, :])

        acc0 = v0 + l_mid[:, None] * mu0[None, :] + tl.dot(cv_mid, tl.trans(uv0), input_precision="ieee")
        acc1 = v1 + l_mid[:, None] * mu1[None, :] + tl.dot(cv_mid, tl.trans(uv1), input_precision="ieee")
        acc2 = v2 + l_mid[:, None] * mu2[None, :] + tl.dot(cv_mid, tl.trans(uv2), input_precision="ieee")
        acc3 = v3 + l_mid[:, None] * mu3[None, :] + tl.dot(cv_mid, tl.trans(uv3), input_precision="ieee")

        # 4. Stream BF16 sink & recent edges directly into online softmax (ZERO torch.cat!)
        q_base = Q_ptr + b_idx * stride_qb + h_idx * stride_qh
        q0 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0))
        q1 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64))
        q2 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128))
        q3 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192))

        m_all = m_mid
        l_all = l_mid

        # 4a. Sink tokens [0..T_sink)
        ks_base = K_sink_ptr + b_idx * stride_ksb + h_idx * stride_ksh
        vs_base = V_sink_ptr + b_idx * stride_ksb + h_idx * stride_ksh
        n_sink_blk = tl.cdiv(T_sink, EDGE_T)
        for blk in range(0, n_sink_blk):
            t_idx = blk * EDGE_T + offs_e
            t_mask = t_idx < T_sink
            k0 = tl.load(ks_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0).to(tl.float32)
            k1 = tl.load(ks_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0).to(tl.float32)
            k2 = tl.load(ks_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0).to(tl.float32)
            k3 = tl.load(ks_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0).to(tl.float32)
            s = (
                tl.dot(q0, tl.trans(k0), input_precision="ieee")
                + tl.dot(q1, tl.trans(k1), input_precision="ieee")
                + tl.dot(q2, tl.trans(k2), input_precision="ieee")
                + tl.dot(q3, tl.trans(k3), input_precision="ieee")
            ) * sm_scale
            s = tl.where(t_mask[None, :], s, -1e20)
            m_new = tl.maximum(m_all, tl.max(s, axis=1))
            alpha = tl.exp(m_all - m_new)
            p = tl.where(t_mask[None, :], tl.exp(s - m_new[:, None]), 0.0)
            l_all = l_all * alpha + tl.sum(p, axis=1)
            ve0 = tl.load(vs_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0).to(tl.float32)
            ve1 = tl.load(vs_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0).to(tl.float32)
            ve2 = tl.load(vs_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0).to(tl.float32)
            ve3 = tl.load(vs_base + t_idx[:, None] * stride_kst + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0).to(tl.float32)
            acc0 = acc0 * alpha[:, None] + tl.dot(p, ve0, input_precision="ieee")
            acc1 = acc1 * alpha[:, None] + tl.dot(p, ve1, input_precision="ieee")
            acc2 = acc2 * alpha[:, None] + tl.dot(p, ve2, input_precision="ieee")
            acc3 = acc3 * alpha[:, None] + tl.dot(p, ve3, input_precision="ieee")
            m_all = m_new

        # 4b. Recent tokens [0..T_rec)
        kr_base = K_rec_ptr + b_idx * stride_krb + h_idx * stride_krh
        vr_base = V_rec_ptr + b_idx * stride_krb + h_idx * stride_krh
        n_rec_blk = tl.cdiv(T_rec, EDGE_T)
        for blk in range(0, n_rec_blk):
            t_idx = blk * EDGE_T + offs_e
            t_mask = t_idx < T_rec
            k0 = tl.load(kr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0).to(tl.float32)
            k1 = tl.load(kr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0).to(tl.float32)
            k2 = tl.load(kr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0).to(tl.float32)
            k3 = tl.load(kr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0).to(tl.float32)
            s = (
                tl.dot(q0, tl.trans(k0), input_precision="ieee")
                + tl.dot(q1, tl.trans(k1), input_precision="ieee")
                + tl.dot(q2, tl.trans(k2), input_precision="ieee")
                + tl.dot(q3, tl.trans(k3), input_precision="ieee")
            ) * sm_scale
            s = tl.where(t_mask[None, :], s, -1e20)
            m_new = tl.maximum(m_all, tl.max(s, axis=1))
            alpha = tl.exp(m_all - m_new)
            p = tl.where(t_mask[None, :], tl.exp(s - m_new[:, None]), 0.0)
            l_all = l_all * alpha + tl.sum(p, axis=1)
            ve0 = tl.load(vr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0).to(tl.float32)
            ve1 = tl.load(vr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0).to(tl.float32)
            ve2 = tl.load(vr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0).to(tl.float32)
            ve3 = tl.load(vr_base + t_idx[:, None] * stride_krt + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0).to(tl.float32)
            acc0 = acc0 * alpha[:, None] + tl.dot(p, ve0, input_precision="ieee")
            acc1 = acc1 * alpha[:, None] + tl.dot(p, ve1, input_precision="ieee")
            acc2 = acc2 * alpha[:, None] + tl.dot(p, ve2, input_precision="ieee")
            acc3 = acc3 * alpha[:, None] + tl.dot(p, ve3, input_precision="ieee")
            m_all = m_new

        inv_l = 1.0 / tl.maximum(l_all, 1e-20)
        of_base = Out_final_ptr + b_idx * stride_ofb + h_idx * stride_ofh
        g_mask = offs_g[:, None] < G_ACTIVE
        tl.store(of_base + offs_g[:, None] * stride_ofg + (offs_d[None, :] + 0), acc0 * inv_l[:, None], mask=g_mask)
        tl.store(of_base + offs_g[:, None] * stride_ofg + (offs_d[None, :] + 64), acc1 * inv_l[:, None], mask=g_mask)
        tl.store(of_base + offs_g[:, None] * stride_ofg + (offs_d[None, :] + 128), acc2 * inv_l[:, None], mask=g_mask)
        tl.store(of_base + offs_g[:, None] * stride_ofg + (offs_d[None, :] + 192), acc3 * inv_l[:, None], mask=g_mask)


    @triton.jit
    def _fp8_kv_splitk_kernel(
        Q_ptr,          # (B, H_kv, 16, 256) fp16
        K_fp8_ptr,      # (B, H_kv, T, 256) float8_e4m3fn
        K_sc_ptr,       # (B, H_kv, T) fp16
        V_fp8_ptr,      # (B, H_kv, T, 256) float8_e4m3fn
        V_sc_ptr,       # (B, H_kv, T) fp16
        Out_v_ptr,      # (B, H_kv, NUM_SPLITS, 16, 256) fp32
        Out_m_ptr,      # (B, H_kv, NUM_SPLITS, 16) fp32
        Out_l_ptr,      # (B, H_kv, NUM_SPLITS, 16) fp32
        T_len,
        sm_scale,
        stride_qb, stride_qh,
        stride_kb, stride_kh, stride_kt,
        stride_ksb, stride_ksh,
        stride_vb, stride_vh, stride_vt,
        stride_vsb, stride_vsh,
        stride_ovb, stride_ovh, stride_ovs,
        stride_omb, stride_omh, stride_oms,
        NUM_SPLITS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_g = tl.arange(0, 16)
        offs_d = tl.arange(0, 64)
        offs_t = tl.arange(0, BLOCK_T)

        q_base = Q_ptr + b_idx * stride_qb + h_idx * stride_qh
        q0 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0))
        q1 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64))
        q2 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128))
        q3 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192))

        n_blocks = tl.cdiv(T_len, BLOCK_T)
        blocks_per_split = tl.cdiv(n_blocks, NUM_SPLITS)
        blk_start = pid_s * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)

        m_i = tl.full([16], -1e20, dtype=tl.float32)
        l_i = tl.zeros([16], dtype=tl.float32)
        acc0 = tl.zeros([16, 64], dtype=tl.float32)
        acc1 = tl.zeros([16, 64], dtype=tl.float32)
        acc2 = tl.zeros([16, 64], dtype=tl.float32)
        acc3 = tl.zeros([16, 64], dtype=tl.float32)

        k_base = K_fp8_ptr + b_idx * stride_kb + h_idx * stride_kh
        ks_base = K_sc_ptr + b_idx * stride_ksb + h_idx * stride_ksh
        v_base = V_fp8_ptr + b_idx * stride_vb + h_idx * stride_vh
        vs_base = V_sc_ptr + b_idx * stride_vsb + h_idx * stride_vsh

        for blk in range(blk_start, blk_end):
            t_idx = blk * BLOCK_T + offs_t
            t_mask = t_idx < T_len

            k0 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0).to(tl.float16)
            k1 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0).to(tl.float16)
            k2 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0).to(tl.float16)
            k3 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0).to(tl.float16)
            k_sc = tl.load(ks_base + t_idx, mask=t_mask, other=0.0).to(tl.float32)

            s = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2)) + tl.dot(q3, tl.trans(k3))
            s = s * (k_sc[None, :] * sm_scale)
            s = tl.where(t_mask[None, :], s, -1e20)

            m_blk = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            p = tl.where(t_mask[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc2 = acc2 * alpha[:, None]
            acc3 = acc3 * alpha[:, None]
            m_i = m_new

            v_sc = tl.load(vs_base + t_idx, mask=t_mask, other=0.0).to(tl.float32)
            ps = (p * v_sc[None, :]).to(tl.float16)
            v0 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0).to(tl.float16)
            v1 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0).to(tl.float16)
            v2 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0).to(tl.float16)
            v3 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0).to(tl.float16)

            acc0 += tl.dot(ps, v0)
            acc1 += tl.dot(ps, v1)
            acc2 += tl.dot(ps, v2)
            acc3 += tl.dot(ps, v3)

        ov_base = Out_v_ptr + b_idx * stride_ovb + h_idx * stride_ovh + pid_s * stride_ovs
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0), acc0)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64), acc1)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128), acc2)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192), acc3)

        om_base = Out_m_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        ol_base = Out_l_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        tl.store(om_base + offs_g, m_i)
        tl.store(ol_base + offs_g, l_i)


    @triton.jit
    def _bf16_kv_splitk_kernel(
        Q_ptr,          # (B, H_kv, 16, 256) bf16
        K_ptr,          # (B, H_kv, T, 256) bf16
        V_ptr,          # (B, H_kv, T, 256) bf16
        Out_v_ptr,      # (B, H_kv, NUM_SPLITS, 16, 256) fp32
        Out_m_ptr,      # (B, H_kv, NUM_SPLITS, 16) fp32
        Out_l_ptr,      # (B, H_kv, NUM_SPLITS, 16) fp32
        T_len,
        sm_scale,
        stride_qb, stride_qh,
        stride_kb, stride_kh, stride_kt,
        stride_vb, stride_vh, stride_vt,
        stride_ovb, stride_ovh, stride_ovs,
        stride_omb, stride_omh, stride_oms,
        NUM_SPLITS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_g = tl.arange(0, 16)
        offs_d = tl.arange(0, 64)
        offs_t = tl.arange(0, BLOCK_T)

        q_base = Q_ptr + b_idx * stride_qb + h_idx * stride_qh
        q0 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0))
        q1 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64))
        q2 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128))
        q3 = tl.load(q_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192))

        n_blocks = tl.cdiv(T_len, BLOCK_T)
        blocks_per_split = tl.cdiv(n_blocks, NUM_SPLITS)
        blk_start = pid_s * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)

        m_i = tl.full([16], -1e20, dtype=tl.float32)
        l_i = tl.zeros([16], dtype=tl.float32)
        acc0 = tl.zeros([16, 64], dtype=tl.float32)
        acc1 = tl.zeros([16, 64], dtype=tl.float32)
        acc2 = tl.zeros([16, 64], dtype=tl.float32)
        acc3 = tl.zeros([16, 64], dtype=tl.float32)

        k_base = K_ptr + b_idx * stride_kb + h_idx * stride_kh
        v_base = V_ptr + b_idx * stride_vb + h_idx * stride_vh

        for blk in range(blk_start, blk_end):
            t_idx = blk * BLOCK_T + offs_t
            t_mask = t_idx < T_len

            k0 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0)
            k1 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0)
            k2 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0)
            k3 = tl.load(k_base + t_idx[:, None] * stride_kt + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0)

            s = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2)) + tl.dot(q3, tl.trans(k3))) * sm_scale
            s = tl.where(t_mask[None, :], s, -1e20)

            m_blk = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            p = tl.where(t_mask[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc2 = acc2 * alpha[:, None]
            acc3 = acc3 * alpha[:, None]
            m_i = m_new

            pb = p.to(tl.bfloat16)
            v0 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 0), mask=t_mask[:, None], other=0.0)
            v1 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 64), mask=t_mask[:, None], other=0.0)
            v2 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 128), mask=t_mask[:, None], other=0.0)
            v3 = tl.load(v_base + t_idx[:, None] * stride_vt + (offs_d[None, :] + 192), mask=t_mask[:, None], other=0.0)

            acc0 += tl.dot(pb, v0)
            acc1 += tl.dot(pb, v1)
            acc2 += tl.dot(pb, v2)
            acc3 += tl.dot(pb, v3)

        ov_base = Out_v_ptr + b_idx * stride_ovb + h_idx * stride_ovh + pid_s * stride_ovs
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 0), acc0)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 64), acc1)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 128), acc2)
        tl.store(ov_base + offs_g[:, None] * 256 + (offs_d[None, :] + 192), acc3)

        om_base = Out_m_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        ol_base = Out_l_ptr + b_idx * stride_omb + h_idx * stride_omh + pid_s * stride_oms
        tl.store(om_base + offs_g, m_i)
        tl.store(ol_base + offs_g, l_i)


# ---------------------------------------------------------------------------
# High-Level Decode Attention Entrypoints (Exact Online-Softmax Merge)
# ---------------------------------------------------------------------------

def _choose_num_splits(B: int, H_kv: int, T_len: int) -> int:
    # Target >= 64 threadblocks to saturate Blackwell GB10 (48 SMs) / RTX 3090 (82 SMs)
    target_blocks = 64 if B == 1 else (96 if B <= 4 else 128)
    s = max(1, (target_blocks + B * H_kv - 1) // (B * H_kv))
    # Cap splits so each split handles at least 4 tiles of 64 tokens
    max_s = max(1, T_len // 256)
    s = min(s, max_s, 64)
    # Round to power of 2 for Triton specialization cache hit rate!
    p = 1
    while p * 2 <= s:
        p *= 2
    return p


def _get_splitk_workspace(
    layer_cache: PackedCDKVv3LayerCache,
    device: torch.device,
    B: int,
    H_kv: int,
    n_splits: int,
    rank: int,
    G: int,
    D: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reusable preallocated Split-K scratch buffers (zero per-step `torch.empty` churn)."""
    key = (device, B, H_kv, n_splits, rank, G, D)
    ws = layer_cache._ws_cache.get(key)
    if ws is None:
        out_v = torch.empty((B, H_kv, n_splits, 16, D), device=device, dtype=torch.float32)
        out_cv = torch.empty((B, H_kv, n_splits, 16, rank), device=device, dtype=torch.float32)
        out_m = torch.empty((B, H_kv, n_splits, 16), device=device, dtype=torch.float32)
        out_l = torch.empty((B, H_kv, n_splits, 16), device=device, dtype=torch.float32)
        out_final = torch.empty((B, H_kv, G, D), device=device, dtype=torch.float32)
        ws = (out_v, out_cv, out_m, out_l, out_final)
        layer_cache._ws_cache[key] = ws
    return ws


@torch.no_grad()
def reference_cdkv_v35_decode_attention(
    q: torch.Tensor,
    layer_cache: PackedCDKVv3LayerCache,
    scaling: float | None = None,
) -> torch.Tensor:
    """Pure-PyTorch exact algebraic-factorization decode attention (works on Windows/CPU/CUDA without Triton).

    Matches `_cdkv_v35_splitk_kernel` + `_cdkv_v3_epilogue_merge_kernel` mathematically:
      - Pre-projects `q_nope @ U_k` and `q_nope @ mu_k` once.
      - Uses per-group `k_lo`/`k_scale` absorbed into `q`, plus 4-bit RoPE / INT8 coeffs / Lloyd-Max codes.
      - Reconstructs `U_v^T` ONCE after attention aggregation (never per token!).
      - Merges BF16 `sink + recent` edges via exact online softmax.
    """
    orig_dtype = q.dtype
    B, H_q, q_len, D = q.shape
    assert q_len == 1 and D == 256
    H_kv = layer_cache.mu_v.shape[0]
    G = H_q // H_kv
    if scaling is None:
        scaling = D ** -0.5

    qf = q[:, :, 0, :].reshape(B, H_kv, G, D).float()

    # Exact BF16 edge attention (sink + recent)
    k_edges = [t for t in (layer_cache.k_sink, layer_cache.k_recent) if t is not None and t.shape[2] > 0]
    v_edges = [t for t in (layer_cache.v_sink, layer_cache.v_recent) if t is not None and t.shape[2] > 0]
    if k_edges:
        k_edge = torch.cat(k_edges, dim=2) if len(k_edges) > 1 else k_edges[0]
        v_edge = torch.cat(v_edges, dim=2) if len(v_edges) > 1 else v_edges[0]
        s_edge = torch.einsum("bhgd,bhtd->bhgt", qf, k_edge.float()) * scaling
        m_edge = s_edge.amax(dim=-1)
        p_edge = torch.exp(s_edge - m_edge.unsqueeze(-1))
        l_edge = p_edge.sum(dim=-1)
        o_edge = torch.einsum("bhgt,bhtd->bhgd", p_edge, v_edge.float())
    else:
        m_edge = torch.full((B, H_kv, G), -1e20, device=q.device, dtype=torch.float32)
        l_edge = torch.zeros((B, H_kv, G), device=q.device, dtype=torch.float32)
        o_edge = torch.zeros((B, H_kv, G, D), device=q.device, dtype=torch.float32)

    if layer_cache.t_mid == 0 or layer_cache.k_packed is None:
        return (o_edge / l_edge.clamp_min(1e-20).unsqueeze(-1)).reshape(B, H_q, 1, D).to(orig_dtype)

    T_mid = layer_cache.t_mid
    q_nope = qf[:, :, :, layer_cache.rope_dim:]
    mu_k = layer_cache.mu_k_nope.float().squeeze(1)
    U_k = layer_cache.U_k_nope.float()
    q_muk = torch.einsum("bhgd,hd->bhg", q_nope, mu_k)
    q_Uk = torch.einsum("bhgd,hdr->bhgr", q_nope, U_k)

    # Key score via exact algebraic factorization
    kc_f = _dequant_coeffs(layer_cache.k_coeffs, layer_cache.k_coeff_scale)
    s_cone = torch.einsum("bhgr,bhtr->bhgt", q_Uk, kc_f)

    k_vals = layer_cache._decode_key_residuals(layer_cache.k_packed, layer_cache.k_rope_hi)
    g_idx = torch.arange(T_mid, device=q.device) // layer_cache.group_size
    # Absorb k_lo and k_scale per group into q (exact match to Triton inner loop)
    q_lo_grp = torch.einsum("bhgd,bhnd->bhgn", qf, layer_cache.k_lo.float())  # (B, H, G, n_grp)
    q_sc_grp = qf.unsqueeze(3) * layer_cache.k_scale.float().unsqueeze(2)      # (B, H, G, n_grp, 256)
    s_res = torch.einsum("bhgtd,bhtd->bhgt", q_sc_grp[:, :, :, g_idx, :], k_vals)
    s_mid = (q_muk.unsqueeze(-1) + q_lo_grp[:, :, :, g_idx] + s_cone + s_res) * scaling

    m_mid = s_mid.amax(dim=-1)
    p_mid = torch.exp(s_mid - m_mid.unsqueeze(-1))
    l_mid = p_mid.sum(dim=-1)

    # Value aggregation via exact algebraic factorization (multiply by U_v^T ONCE!)
    vc_f = _dequant_coeffs(layer_cache.v_coeffs, layer_cache.v_coeff_scale)
    cv_mid = torch.einsum("bhgt,bhtr->bhgr", p_mid, vc_f)
    v_vals = layer_cache._decode_value_residuals(layer_cache.v_packed)
    v_lo0 = layer_cache.v_lo[:, :, :, 0].float()
    v_lo1 = layer_cache.v_lo[:, :, :, 1].float()
    v_sc0 = layer_cache.v_scale[:, :, :, 0].float()
    v_sc1 = layer_cache.v_scale[:, :, :, 1].float()

    acc_vlo0 = torch.einsum("bhgt,bht->bhg", p_mid, v_lo0).unsqueeze(-1)
    acc_vlo1 = torch.einsum("bhgt,bht->bhg", p_mid, v_lo1).unsqueeze(-1)
    v_res_0 = torch.einsum("bhgt,bhtd->bhgd", p_mid * v_sc0.unsqueeze(2), v_vals[:, :, :, :128]) + acc_vlo0
    v_res_1 = torch.einsum("bhgt,bhtd->bhgd", p_mid * v_sc1.unsqueeze(2), v_vals[:, :, :, 128:]) + acc_vlo1
    v_res_mid = torch.cat([v_res_0, v_res_1], dim=-1)

    mu_v = layer_cache.mu_v.float().squeeze(1)
    U_v = layer_cache.U_v.float()
    o_mid = l_mid.unsqueeze(-1) * mu_v[None, :, None, :] + torch.einsum("bhgr,hdr->bhgd", cv_mid, U_v) + v_res_mid

    m_all = torch.maximum(m_mid, m_edge)
    w_mid = torch.exp(m_mid - m_all)
    w_edge = torch.exp(m_edge - m_all)
    l_all = l_mid * w_mid + l_edge * w_edge
    o_all = (o_mid * w_mid.unsqueeze(-1) + o_edge * w_edge.unsqueeze(-1)) / l_all.clamp_min(1e-20).unsqueeze(-1)
    return o_all.reshape(B, H_q, 1, D).to(orig_dtype)


@torch.no_grad()
def fused_cdkv_v3_decode_attention(
    q: torch.Tensor,
    layer_cache: PackedCDKVv3LayerCache,
    scaling: float | None = None,
    *,
    num_splits: int | None = None,
    use_fused_epilogue: bool = True,
) -> torch.Tensor:
    """Fused Triton Split-K decode attention for `q: (B, H_q, 1, 256)` over `PackedCDKVv3LayerCache`.

    Supports both `CD-KV v3` and `CD-KV v3.5` (`rope_4bit`, `coeff_dtype='int8'`, `quant_mode='lloyd_max'`,
    `rank in {16, 32}`) and replaces ~20 tiny Python eager epilogue ops with a single fused
    `_cdkv_v3_epilogue_merge_kernel` + preallocated Split-K workspace when `use_fused_epilogue=True`!
    """
    assert HAS_TRITON, "Triton is required for fused_cdkv_v3_decode_attention"
    orig_dtype = q.dtype
    B, H_q, q_len, D = q.shape
    assert q_len == 1 and D == 256
    H_kv = layer_cache.mu_v.shape[0]
    G = H_q // H_kv
    assert G <= 16
    if scaling is None:
        scaling = D ** -0.5

    qf = q[:, :, 0, :].reshape(B, H_kv, G, D).float()

    if layer_cache.t_mid == 0 or layer_cache.k_packed is None:
        return reference_cdkv_v35_decode_attention(q, layer_cache, scaling=scaling)

    # Pre-project q_nope ONCE per decode step
    q_nope = qf[:, :, :, layer_cache.rope_dim:]      # (B, H_kv, G, 192)
    mu_k = layer_cache.mu_k_nope.float().squeeze(1)  # (H_kv, 192)
    U_k = layer_cache.U_k_nope.float()               # (H_kv, 192, R)
    q_muk = torch.einsum("bhgd,hd->bhg", q_nope, mu_k)
    q_Uk = torch.einsum("bhgd,hdr->bhgr", q_nope, U_k).to(torch.float16)

    if G < 16:
        q_pad = F.pad(qf, (0, 0, 0, 16 - G)).contiguous()
        q_Uk_pad = F.pad(q_Uk, (0, 0, 0, 16 - G)).contiguous()
        q_muk_pad = F.pad(q_muk, (0, 16 - G)).contiguous()
    else:
        q_pad = qf.contiguous()
        q_Uk_pad = q_Uk.contiguous()
        q_muk_pad = q_muk.contiguous()

    T_mid = layer_cache.t_mid
    n_grp = layer_cache.k_lo.shape[2]
    rank = layer_cache.rank
    n_splits = num_splits if num_splits is not None else _choose_num_splits(B, H_kv, T_mid)

    out_v, out_cv, out_m, out_l, out_final = _get_splitk_workspace(
        layer_cache, q.device, B, H_kv, n_splits, rank, G, D
    )

    is_v35 = (
        layer_cache.rope_4bit
        or layer_cache.coeff_dtype != "fp16"
        or layer_cache.quant_mode != "uniform"
        or rank != 16
    )

    grid = (B, H_kv, n_splits)
    if not is_v35:
        _cdkv_v3_2bit_splitk_kernel[grid](
            q_pad, q_Uk_pad, q_muk_pad,
            layer_cache.k_packed, layer_cache.k_lo, layer_cache.k_scale, layer_cache.k_coeffs,
            layer_cache.v_packed, layer_cache.v_lo, layer_cache.v_scale, layer_cache.v_coeffs,
            out_v, out_cv, out_m, out_l,
            T_mid, n_grp, float(scaling),
            q_pad.stride(0), q_pad.stride(1),
            q_Uk_pad.stride(0), q_Uk_pad.stride(1),
            q_muk_pad.stride(0), q_muk_pad.stride(1),
            layer_cache.k_packed.stride(0), layer_cache.k_packed.stride(1), layer_cache.k_packed.stride(2),
            layer_cache.k_lo.stride(0), layer_cache.k_lo.stride(1), layer_cache.k_lo.stride(2),
            layer_cache.k_coeffs.stride(0), layer_cache.k_coeffs.stride(1), layer_cache.k_coeffs.stride(2),
            layer_cache.v_packed.stride(0), layer_cache.v_packed.stride(1), layer_cache.v_packed.stride(2),
            layer_cache.v_lo.stride(0), layer_cache.v_lo.stride(1), layer_cache.v_lo.stride(2),
            layer_cache.v_coeffs.stride(0), layer_cache.v_coeffs.stride(1), layer_cache.v_coeffs.stride(2),
            out_v.stride(0), out_v.stride(1), out_v.stride(2),
            out_cv.stride(0), out_cv.stride(1), out_cv.stride(2),
            out_m.stride(0), out_m.stride(1), out_m.stride(2),
            NUM_SPLITS=n_splits,
            BLOCK_T=64,
            GROUP_SIZE=layer_cache.group_size,
            num_warps=4,
            num_stages=2,
        )
    else:
        assert rank in (16, 32), f"Triton v3.5 Split-K kernel supports rank in (16, 32), got {rank}"
        krh_ptr = layer_cache.k_rope_hi if layer_cache.k_rope_hi is not None else layer_cache.k_packed
        kcs_ptr = layer_cache.k_coeff_scale if layer_cache.k_coeff_scale is not None else layer_cache.k_lo
        vcs_ptr = layer_cache.v_coeff_scale if layer_cache.v_coeff_scale is not None else layer_cache.v_lo
        _cdkv_v35_splitk_kernel[grid](
            q_pad, q_Uk_pad, q_muk_pad,
            layer_cache.k_packed, krh_ptr, layer_cache.k_lo, layer_cache.k_scale,
            layer_cache.k_coeffs, kcs_ptr,
            layer_cache.v_packed, layer_cache.v_lo, layer_cache.v_scale,
            layer_cache.v_coeffs, vcs_ptr,
            out_v, out_cv, out_m, out_l,
            T_mid, n_grp, float(scaling),
            q_pad.stride(0), q_pad.stride(1),
            q_Uk_pad.stride(0), q_Uk_pad.stride(1),
            q_muk_pad.stride(0), q_muk_pad.stride(1),
            layer_cache.k_packed.stride(0), layer_cache.k_packed.stride(1), layer_cache.k_packed.stride(2),
            krh_ptr.stride(0), krh_ptr.stride(1), krh_ptr.stride(2),
            layer_cache.k_lo.stride(0), layer_cache.k_lo.stride(1), layer_cache.k_lo.stride(2),
            layer_cache.k_coeffs.stride(0), layer_cache.k_coeffs.stride(1), layer_cache.k_coeffs.stride(2),
            kcs_ptr.stride(0), kcs_ptr.stride(1),
            layer_cache.v_packed.stride(0), layer_cache.v_packed.stride(1), layer_cache.v_packed.stride(2),
            layer_cache.v_lo.stride(0), layer_cache.v_lo.stride(1), layer_cache.v_lo.stride(2),
            layer_cache.v_coeffs.stride(0), layer_cache.v_coeffs.stride(1), layer_cache.v_coeffs.stride(2),
            vcs_ptr.stride(0), vcs_ptr.stride(1),
            out_v.stride(0), out_v.stride(1), out_v.stride(2),
            out_cv.stride(0), out_cv.stride(1), out_cv.stride(2),
            out_m.stride(0), out_m.stride(1), out_m.stride(2),
            NUM_SPLITS=n_splits,
            BLOCK_T=64,
            GROUP_SIZE=layer_cache.group_size,
            RANK=rank,
            ROPE_4BIT=layer_cache.rope_4bit,
            INT8_COEFF=(layer_cache.coeff_dtype == "int8"),
            USE_LLOYD_MAX=(layer_cache.quant_mode == "lloyd_max"),
            num_warps=4,
            num_stages=2,
        )

    if use_fused_epilogue:
        # Cache FP32 contiguous mu_v / U_v once on layer_cache so epilogue has zero per-step casts
        mu_v_f32 = getattr(layer_cache, "_mu_v_f32", None)
        if mu_v_f32 is None or mu_v_f32.device != q.device:
            mu_v_f32 = layer_cache.mu_v.float().squeeze(1).contiguous()
            layer_cache._mu_v_f32 = mu_v_f32
        U_v_f32 = getattr(layer_cache, "_U_v_f32", None)
        if U_v_f32 is None or U_v_f32.device != q.device:
            U_v_f32 = layer_cache.U_v.float().contiguous()
            layer_cache._U_v_f32 = U_v_f32

        t_sink = layer_cache.k_sink.shape[2] if layer_cache.k_sink is not None else 0
        t_rec = layer_cache.k_recent.shape[2] if layer_cache.k_recent is not None else 0
        ks_ptr = layer_cache.k_sink if t_sink > 0 else q_pad
        vs_ptr = layer_cache.v_sink if t_sink > 0 else q_pad
        kr_ptr = layer_cache.k_recent if t_rec > 0 else q_pad
        vr_ptr = layer_cache.v_recent if t_rec > 0 else q_pad

        _cdkv_v3_epilogue_merge_kernel[(B, H_kv)](
            q_pad,
            out_v, out_cv, out_m, out_l,
            mu_v_f32, U_v_f32,
            ks_ptr, vs_ptr, kr_ptr, vr_ptr,
            out_final,
            t_sink, t_rec, float(scaling),
            q_pad.stride(0), q_pad.stride(1),
            out_v.stride(0), out_v.stride(1), out_v.stride(2),
            out_cv.stride(0), out_cv.stride(1), out_cv.stride(2),
            out_m.stride(0), out_m.stride(1), out_m.stride(2),
            mu_v_f32.stride(0),
            U_v_f32.stride(0), U_v_f32.stride(1),
            ks_ptr.stride(0), ks_ptr.stride(1), ks_ptr.stride(2),
            kr_ptr.stride(0), kr_ptr.stride(1), kr_ptr.stride(2),
            out_final.stride(0), out_final.stride(1), out_final.stride(2),
            G_ACTIVE=G,
            NUM_SPLITS=n_splits,
            RANK=rank,
            EDGE_T=16,
            num_warps=4,
            num_stages=1,
        )
        return out_final.reshape(B, H_q, 1, D).to(orig_dtype)

    # Unfused Python fallback (retained for A/B benchmarking of epilogue launch savings)
    k_edges = [t for t in (layer_cache.k_sink, layer_cache.k_recent) if t is not None and t.shape[2] > 0]
    v_edges = [t for t in (layer_cache.v_sink, layer_cache.v_recent) if t is not None and t.shape[2] > 0]
    if k_edges:
        k_edge = torch.cat(k_edges, dim=2) if len(k_edges) > 1 else k_edges[0]
        v_edge = torch.cat(v_edges, dim=2) if len(v_edges) > 1 else v_edges[0]
        s_edge = torch.einsum("bhgd,bhtd->bhgt", qf, k_edge.float()) * scaling
        m_edge = s_edge.amax(dim=-1)
        p_edge = torch.exp(s_edge - m_edge.unsqueeze(-1))
        l_edge = p_edge.sum(dim=-1)
        o_edge = torch.einsum("bhgt,bhtd->bhgd", p_edge, v_edge.float())
    else:
        m_edge = torch.full((B, H_kv, G), -1e20, device=q.device, dtype=torch.float32)
        l_edge = torch.zeros((B, H_kv, G), device=q.device, dtype=torch.float32)
        o_edge = torch.zeros((B, H_kv, G, D), device=q.device, dtype=torch.float32)

    m_s = out_m[:, :, :, :G]
    l_s = out_l[:, :, :, :G]
    v_s = out_v[:, :, :, :G, :]
    cv_s = out_cv[:, :, :, :G, :]

    m_mid = m_s.amax(dim=2)
    w_s = torch.exp(m_s - m_mid.unsqueeze(2))
    l_mid = (l_s * w_s).sum(dim=2)
    v_res_mid = (v_s * w_s.unsqueeze(-1)).sum(dim=2)
    cv_mid = (cv_s * w_s.unsqueeze(-1)).sum(dim=2)

    mu_v = layer_cache.mu_v.float().squeeze(1)
    U_v = layer_cache.U_v.float()
    o_mid = (
        l_mid.unsqueeze(-1) * mu_v[None, :, None, :]
        + torch.einsum("bhgr,hdr->bhgd", cv_mid, U_v)
        + v_res_mid
    )

    m_all = torch.maximum(m_mid, m_edge)
    w_mid = torch.exp(m_mid - m_all)
    w_edge = torch.exp(m_edge - m_all)
    l_all = l_mid * w_mid + l_edge * w_edge
    o_all = (o_mid * w_mid.unsqueeze(-1) + o_edge * w_edge.unsqueeze(-1)) / l_all.clamp_min(1e-20).unsqueeze(-1)
    return o_all.reshape(B, H_q, 1, D).to(orig_dtype)


@torch.no_grad()
def fused_fp8_decode_attention(
    q: torch.Tensor,
    layer_cache: PackedFP8LayerCache,
    scaling: float | None = None,
    *,
    num_splits: int | None = None,
) -> torch.Tensor:
    """Fused Triton Split-K FP8 E4M3 decode attention baseline (zero BF16 cache materialization on sm>=89)."""
    assert HAS_TRITON
    orig_dtype = q.dtype
    B, H_q, q_len, D = q.shape
    assert q_len == 1 and D == 256
    H_kv = layer_cache.k_fp8.shape[1]
    G = H_q // H_kv
    if scaling is None:
        scaling = D ** -0.5

    # Native float8_e4m3fn (fp8e4nv) Triton loads require sm >= 89 (Ada/Hopper/Blackwell GB10)
    cc = torch.cuda.get_device_capability(q.device)
    if cc < (8, 9):
        k_bf16 = (layer_cache.k_fp8.float() * layer_cache.k_scale.float().unsqueeze(-1)).to(torch.bfloat16)
        v_bf16 = (layer_cache.v_fp8.float() * layer_cache.v_scale.float().unsqueeze(-1)).to(torch.bfloat16)
        return fused_bf16_decode_attention(q, k_bf16, v_bf16, scaling=scaling, num_splits=num_splits)

    q_h = q[:, :, 0, :].reshape(B, H_kv, G, D).to(torch.float16)
    q_pad = F.pad(q_h, (0, 0, 0, 16 - G)).contiguous() if G < 16 else q_h.contiguous()

    T_len = layer_cache.t_total
    n_splits = num_splits if num_splits is not None else _choose_num_splits(B, H_kv, T_len)
    out_v = torch.empty((B, H_kv, n_splits, 16, D), device=q.device, dtype=torch.float32)
    out_m = torch.empty((B, H_kv, n_splits, 16), device=q.device, dtype=torch.float32)
    out_l = torch.empty((B, H_kv, n_splits, 16), device=q.device, dtype=torch.float32)

    _fp8_kv_splitk_kernel[(B, H_kv, n_splits)](
        q_pad,
        layer_cache.k_fp8, layer_cache.k_scale,
        layer_cache.v_fp8, layer_cache.v_scale,
        out_v, out_m, out_l,
        T_len, float(scaling),
        q_pad.stride(0), q_pad.stride(1),
        layer_cache.k_fp8.stride(0), layer_cache.k_fp8.stride(1), layer_cache.k_fp8.stride(2),
        layer_cache.k_scale.stride(0), layer_cache.k_scale.stride(1),
        layer_cache.v_fp8.stride(0), layer_cache.v_fp8.stride(1), layer_cache.v_fp8.stride(2),
        layer_cache.v_scale.stride(0), layer_cache.v_scale.stride(1),
        out_v.stride(0), out_v.stride(1), out_v.stride(2),
        out_m.stride(0), out_m.stride(1), out_m.stride(2),
        NUM_SPLITS=n_splits,
        BLOCK_T=64,
        num_warps=4,
        num_stages=2,
    )

    m_s = out_m[:, :, :, :G]
    l_s = out_l[:, :, :, :G]
    v_s = out_v[:, :, :, :G, :]
    m_all = m_s.amax(dim=2)
    w_s = torch.exp(m_s - m_all.unsqueeze(2))
    l_all = (l_s * w_s).sum(dim=2)
    o_all = (v_s * w_s.unsqueeze(-1)).sum(dim=2) / l_all.clamp_min(1e-20).unsqueeze(-1)
    return o_all.reshape(B, H_q, 1, D).to(orig_dtype)


@torch.no_grad()
def fused_bf16_decode_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: float | None = None,
    *,
    num_splits: int | None = None,
) -> torch.Tensor:
    """Fused Triton Split-K BF16 decode attention baseline."""
    assert HAS_TRITON
    orig_dtype = q.dtype
    B, H_q, q_len, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    if scaling is None:
        scaling = D ** -0.5

    q_h = q[:, :, 0, :].reshape(B, H_kv, G, D).to(torch.bfloat16)
    q_pad = F.pad(q_h, (0, 0, 0, 16 - G)).contiguous() if G < 16 else q_h.contiguous()

    T_len = k.shape[2]
    n_splits = num_splits if num_splits is not None else _choose_num_splits(B, H_kv, T_len)
    out_v = torch.empty((B, H_kv, n_splits, 16, D), device=q.device, dtype=torch.float32)
    out_m = torch.empty((B, H_kv, n_splits, 16), device=q.device, dtype=torch.float32)
    out_l = torch.empty((B, H_kv, n_splits, 16), device=q.device, dtype=torch.float32)

    _bf16_kv_splitk_kernel[(B, H_kv, n_splits)](
        q_pad, k, v,
        out_v, out_m, out_l,
        T_len, float(scaling),
        q_pad.stride(0), q_pad.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out_v.stride(0), out_v.stride(1), out_v.stride(2),
        out_m.stride(0), out_m.stride(1), out_m.stride(2),
        NUM_SPLITS=n_splits,
        BLOCK_T=64,
        num_warps=4,
        num_stages=2,
    )

    m_s = out_m[:, :, :, :G]
    l_s = out_l[:, :, :, :G]
    v_s = out_v[:, :, :, :G, :]
    m_all = m_s.amax(dim=2)
    w_s = torch.exp(m_s - m_all.unsqueeze(2))
    l_all = (l_s * w_s).sum(dim=2)
    o_all = (v_s * w_s.unsqueeze(-1)).sum(dim=2) / l_all.clamp_min(1e-20).unsqueeze(-1)
    return o_all.reshape(B, H_q, 1, D).to(orig_dtype)
