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


def _quant_pack_key_block(
    k_blk: torch.Tensor,
    mu_nope: torch.Tensor,
    U_nope: torch.Tensor,
    *,
    rope_dim: int = 64,
    group_size: int = 128,
    clip_mode: str = "alpha_085",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize & bit-pack a middle key block `(B, H, T_blk, 256)` into real `uint8` + FP16 metadata.

    Returns `(k_packed [B,H,T_blk,64] uint8, k_lo [B,H,n_grp,256] fp16, k_scale [B,H,n_grp,256] fp16, k_coeffs [B,H,T_blk,R] fp16)`.
    """
    B, H, T, D = k_blk.shape
    xf = k_blk.float()
    k_rope = xf[:, :, :, :rope_dim]
    k_nope = xf[:, :, :, rope_dim:]

    # Static cone projection strictly on position-invariant NoPE channels [64:256]
    mu_n = mu_nope.to(device=xf.device, dtype=torch.float32).unsqueeze(0)  # (1, H, 1, 192)
    U_n = U_nope.to(device=xf.device, dtype=torch.float32)  # (H, 192, R)
    centered = k_nope - mu_n
    coeffs_fp16 = torch.einsum("bhtd,hdr->bhtr", centered, U_n).to(torch.float16)
    recon = torch.einsum("bhtr,hdr->bhtd", coeffs_fp16.float(), U_n)
    res_nope = centered - recon

    # Combine RoPE [0:64] + NoPE residual [64:256] for unified group-128 per-channel 2-bit KIVI packing
    combined = torch.cat([k_rope, res_nope], dim=-1)  # (B, H, T, 256)
    pad = (group_size - (T % group_size)) % group_size
    c_in = torch.cat([combined, combined[:, :, -1:, :].expand(B, H, pad, D)], dim=2) if pad else combined
    n_grp = c_in.shape[2] // group_size
    xg = c_in.reshape(B, H, n_grp, group_size, D)

    if clip_mode == "p99":
        lo = torch.quantile(xg, 0.01, dim=3, keepdim=True)
        hi = torch.quantile(xg, 0.99, dim=3, keepdim=True)
    else:
        lo = xg.amin(dim=3, keepdim=True)
        hi = xg.amax(dim=3, keepdim=True)
        if clip_mode == "alpha_085":
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.85
            lo, hi = mid - half, mid + half
        elif clip_mode != "minmax":
            raise ValueError(f"Unknown clip_mode: {clip_mode!r}")

    scale = (hi - lo).clamp_min(1e-8) / 3.0
    # Store lo/scale in FP16 and compute codes using FP16-rounded lo/scale for exact parity!
    lo_fp16 = lo.squeeze(3).to(torch.float16).contiguous()       # (B, H, n_grp, 256)
    scale_fp16 = scale.squeeze(3).to(torch.float16).contiguous()  # (B, H, n_grp, 256)
    lo_f = lo_fp16.float().unsqueeze(3)
    sc_f = scale_fp16.float().unsqueeze(3).clamp_min(1e-8)
    hi_f = lo_f + 3.0 * sc_f
    codes = torch.round((xg.clamp(lo_f, hi_f) - lo_f) / sc_f).clamp(0.0, 3.0)
    codes = codes.reshape(B, H, n_grp * group_size, D)[:, :, :T, :]
    packed = pack_4plane_2bit(codes)  # (B, H, T, 64) uint8
    return packed, lo_fp16, scale_fp16, coeffs_fp16.contiguous()


def _quant_pack_value_block(
    v_blk: torch.Tensor,
    mu_v: torch.Tensor,
    U_v: torch.Tensor,
    *,
    group_size: int = 128,
    clip_mode: str = "alpha_085",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize & bit-pack a middle value block `(B, H, T_blk, 256)` into real `uint8` + FP16 metadata.

    Returns `(v_packed [B,H,T_blk,64] uint8, v_lo [B,H,T_blk,2] fp16, v_scale [B,H,T_blk,2] fp16, v_coeffs [B,H,T_blk,R] fp16)`.
    """
    B, H, T, D = v_blk.shape
    assert D == 256 and group_size == 128
    xf = v_blk.float()
    mu = mu_v.to(device=xf.device, dtype=torch.float32).unsqueeze(0)  # (1, H, 1, 256)
    U = U_v.to(device=xf.device, dtype=torch.float32)  # (H, 256, R)
    centered = xf - mu
    coeffs_fp16 = torch.einsum("bhtd,hdr->bhtr", centered, U).to(torch.float16)
    recon = torch.einsum("bhtr,hdr->bhtd", coeffs_fp16.float(), U)
    res = centered - recon

    xg = res.reshape(B, H, T, 2, 128)
    if clip_mode == "p99":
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
    packed = pack_4plane_2bit(codes)  # (B, H, T, 64) uint8
    return packed, lo_fp16, scale_fp16, coeffs_fp16.contiguous()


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
        clip_mode: str = "alpha_085",
    ) -> None:
        self.mu_k_nope = mu_k_nope.contiguous()           # (H, 1, 192)
        self.U_k_nope = U_k_nope[:, :, :rank].contiguous()  # (H, 192, R)
        self.mu_v = mu_v.contiguous()                     # (H, 1, 256)
        self.U_v = U_v[:, :, :rank].contiguous()          # (H, 256, R)
        self.rank = rank
        self.rope_dim = rope_dim
        self.sink_tokens = sink_tokens
        self.recent_window = recent_window
        self.group_size = group_size
        self.clip_mode = clip_mode

        self.k_sink: torch.Tensor | None = None
        self.v_sink: torch.Tensor | None = None
        self.k_recent: torch.Tensor | None = None
        self.v_recent: torch.Tensor | None = None

        self.k_packed: torch.Tensor | None = None
        self.k_lo: torch.Tensor | None = None
        self.k_scale: torch.Tensor | None = None
        self.k_coeffs: torch.Tensor | None = None

        self.v_packed: torch.Tensor | None = None
        self.v_lo: torch.Tensor | None = None
        self.v_scale: torch.Tensor | None = None
        self.v_coeffs: torch.Tensor | None = None

        # Pre-allocated streaming buffers (optional for zero-realloc decode!)
        self.t_mid: int = 0
        self.t_total: int = 0
        self._mid_capacity: int = 0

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
        clip_mode: str = "alpha_085",
    ) -> "PackedCDKVv3LayerCache":
        cache = cls(
            mu_k_nope, U_k_nope, mu_v, U_v,
            rank=rank, rope_dim=rope_dim, sink_tokens=sink_tokens,
            recent_window=recent_window, group_size=group_size, clip_mode=clip_mode,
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
            kp, kl, ks, kc = _quant_pack_key_block(
                k_mid, cache.mu_k_nope, cache.U_k_nope,
                rope_dim=rope_dim, group_size=group_size, clip_mode=clip_mode,
            )
            vp, vl, vs, vc = _quant_pack_value_block(
                v_mid, cache.mu_v, cache.U_v,
                group_size=group_size, clip_mode=clip_mode,
            )
            cache.k_packed, cache.k_lo, cache.k_scale, cache.k_coeffs = kp, kl, ks, kc
            cache.v_packed, cache.v_lo, cache.v_scale, cache.v_coeffs = vp, vl, vs, vc
            cache.t_mid = t_mid
            cache._mid_capacity = t_mid
        if n_back > 0:
            cache.k_recent = k[:, :, T - n_back :, :].contiguous()
            cache.v_recent = v[:, :, T - n_back :, :].contiguous()
        else:
            cache.k_recent = k[:, :, :0, :].contiguous()
            cache.v_recent = v[:, :, :0, :].contiguous()
        return cache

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

        if self.k_recent is None or self.k_recent.shape[2] == 0:
            self.k_recent = k_new.contiguous()
            self.v_recent = v_new.contiguous()
        else:
            self.k_recent = torch.cat([self.k_recent, k_new], dim=2).contiguous()
            self.v_recent = torch.cat([self.v_recent, v_new], dim=2).contiguous()

        # Flush whole multiples of group_size=128 whenever recent exceeds recent_window + group_size
        excess = self.k_recent.shape[2] - self.recent_window
        if excess >= self.group_size:
            n_flush = (excess // self.group_size) * self.group_size
            k_flush = self.k_recent[:, :, :n_flush, :]
            v_flush = self.v_recent[:, :, :n_flush, :]
            self.k_recent = self.k_recent[:, :, n_flush:, :].contiguous()
            self.v_recent = self.v_recent[:, :, n_flush:, :].contiguous()

            kp, kl, ks, kc = _quant_pack_key_block(
                k_flush, self.mu_k_nope, self.U_k_nope,
                rope_dim=self.rope_dim, group_size=self.group_size, clip_mode=self.clip_mode,
            )
            vp, vl, vs, vc = _quant_pack_value_block(
                v_flush, self.mu_v, self.U_v,
                group_size=self.group_size, clip_mode=self.clip_mode,
            )
            if self.k_packed is None:
                self.k_packed, self.k_lo, self.k_scale, self.k_coeffs = kp, kl, ks, kc
                self.v_packed, self.v_lo, self.v_scale, self.v_coeffs = vp, vl, vs, vc
            else:
                self.k_packed = torch.cat([self.k_packed, kp], dim=2).contiguous()
                self.k_lo = torch.cat([self.k_lo, kl], dim=2).contiguous()
                self.k_scale = torch.cat([self.k_scale, ks], dim=2).contiguous()
                self.k_coeffs = torch.cat([self.k_coeffs, kc], dim=2).contiguous()
                self.v_packed = torch.cat([self.v_packed, vp], dim=2).contiguous()
                self.v_lo = torch.cat([self.v_lo, vl], dim=2).contiguous()
                self.v_scale = torch.cat([self.v_scale, vs], dim=2).contiguous()
                self.v_coeffs = torch.cat([self.v_coeffs, vc], dim=2).contiguous()
            self.t_mid += n_flush
            self._mid_capacity = self.t_mid

    def memory_bytes(self) -> int:
        total = 0
        for t in (
            self.k_sink, self.v_sink, self.k_recent, self.v_recent,
            self.k_packed, self.k_lo, self.k_scale, self.k_coeffs,
            self.v_packed, self.v_lo, self.v_scale, self.v_coeffs,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    @torch.no_grad()
    def dequantize_full(self, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference unpack (used ONLY for unit-test parity verification, NEVER during fast decode!)."""
        k_parts = [self.k_sink.to(dtype)] if self.k_sink is not None and self.k_sink.shape[2] > 0 else []
        v_parts = [self.v_sink.to(dtype)] if self.v_sink is not None and self.v_sink.shape[2] > 0 else []

        if self.t_mid > 0 and self.k_packed is not None:
            B, H, T_mid, _ = self.k_packed.shape
            k_codes = unpack_4plane_2bit(self.k_packed)  # (B, H, T_mid, 256)
            g_idx = torch.arange(T_mid, device=k_codes.device) // self.group_size
            lo_k = self.k_lo[:, :, g_idx, :].float()
            sc_k = self.k_scale[:, :, g_idx, :].float()
            k_res = k_codes * sc_k + lo_k
            k_rope = k_res[:, :, :, :self.rope_dim]
            k_nope_cone = torch.einsum("bhtr,hdr->bhtd", self.k_coeffs.float(), self.U_k_nope.float())
            k_nope = self.mu_k_nope.float().unsqueeze(0) + k_nope_cone + k_res[:, :, :, self.rope_dim:]
            k_parts.append(torch.cat([k_rope, k_nope], dim=-1).to(dtype))

            v_codes = unpack_4plane_2bit(self.v_packed)
            v_lo = self.v_lo.float().repeat_interleave(128, dim=-1)
            v_sc = self.v_scale.float().repeat_interleave(128, dim=-1)
            v_res = v_codes * v_sc + v_lo
            v_cone = torch.einsum("bhtr,hdr->bhtd", self.v_coeffs.float(), self.U_v.float())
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
            kc = self.k_coeffs[:, :, m0:m1, :].float()
            g_idx = torch.arange(m0, m1, device=kp.device) // self.group_size
            kl = self.k_lo[:, :, g_idx, :].float()
            ks = self.k_scale[:, :, g_idx, :].float()
            k_res = unpack_4plane_2bit(kp) * ks + kl
            k_nope = (
                self.mu_k_nope.float().unsqueeze(0)
                + torch.einsum("bhtr,hdr->bhtd", kc, self.U_k_nope.float())
                + k_res[:, :, :, self.rope_dim:]
            )
            k_parts.append(torch.cat([k_res[:, :, :, :self.rope_dim], k_nope], dim=-1).to(dtype))

            vp = self.v_packed[:, :, m0:m1, :]
            vc = self.v_coeffs[:, :, m0:m1, :].float()
            vl = self.v_lo[:, :, m0:m1, :].float().repeat_interleave(128, dim=-1)
            vs = self.v_scale[:, :, m0:m1, :].float().repeat_interleave(128, dim=-1)
            v_hat = (
                self.mu_v.float().unsqueeze(0)
                + torch.einsum("bhtr,hdr->bhtd", vc, self.U_v.float())
                + unpack_4plane_2bit(vp) * vs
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

        # Clamped index per region (vectorized branchless gather across B)
        # Region 1: sink [0, n_sink)
        m_sink = idx < n_sink
        # Region 2: mid [n_sink, n_sink + n_mid)
        m_mid = (idx >= n_sink) & (idx < n_sink + n_mid)
        # Region 3: recent [n_sink + n_mid, t_total)
        m_rec = idx >= n_sink + n_mid

        b_arange = torch.arange(B, device=dev)[:, None]
        if n_mid > 0 and self.k_packed is not None:
            mid_idx = (idx - n_sink).clamp(0, n_mid - 1)  # (B, K_sel)
            # Gather packed uint8 (B, H, K_sel, 64) + coeffs (B, H, K_sel, 16)
            kp_sel = self.k_packed[b_arange, :, mid_idx, :].transpose(1, 2)  # (B, H, K_sel, 64)
            kc_sel = self.k_coeffs[b_arange, :, mid_idx, :].transpose(1, 2)  # (B, H, K_sel, 16)
            g_sel = mid_idx // self.group_size
            kl_sel = self.k_lo[b_arange, :, g_sel, :].transpose(1, 2).float()
            ks_sel = self.k_scale[b_arange, :, g_sel, :].transpose(1, 2).float()
            k_res = unpack_4plane_2bit(kp_sel) * ks_sel + kl_sel
            k_nope = self.mu_k_nope.float().unsqueeze(0) + torch.einsum("bhkr,hdr->bhkd", kc_sel.float(), self.U_k_nope.float()) + k_res[:, :, :, self.rope_dim:]
            k_mid_hat = torch.cat([k_res[:, :, :, :self.rope_dim], k_nope], dim=-1).to(dtype)

            vp_sel = self.v_packed[b_arange, :, mid_idx, :].transpose(1, 2)
            vc_sel = self.v_coeffs[b_arange, :, mid_idx, :].transpose(1, 2)
            vl_sel = self.v_lo[b_arange, :, mid_idx, :].transpose(1, 2).float().repeat_interleave(128, dim=-1)
            vs_sel = self.v_scale[b_arange, :, mid_idx, :].transpose(1, 2).float().repeat_interleave(128, dim=-1)
            v_mid_hat = (self.mu_v.float().unsqueeze(0) + torch.einsum("bhkr,hdr->bhkd", vc_sel.float(), self.U_v.float()) + unpack_4plane_2bit(vp_sel) * vs_sel + vl_sel).to(dtype)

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


@torch.no_grad()
def fused_cdkv_v3_decode_attention(
    q: torch.Tensor,
    layer_cache: PackedCDKVv3LayerCache,
    scaling: float | None = None,
    *,
    num_splits: int | None = None,
) -> torch.Tensor:
    """Fused Triton Split-K decode attention for `q: (B, H_q, 1, 256)` over `PackedCDKVv3LayerCache`.

    Uses exact algebraic query/value factorization:
      - Pre-projects `q_nope @ U_k` (`[B, H_q, 16]`) ONCE per step.
      - Runs Split-K Triton kernel directly on bit-packed `uint8` `K_packed`/`V_packed` + `FP16` coeffs.
      - Multiplies by `U_v^T` ONCE after Split-K reduction!
      - Merges exact BF16 `sink + recent` edges via exact log-sum-exp online softmax.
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

    # Gather BF16 edge tokens (sink + recent, typically 4 + 128 = 132 tokens)
    k_edges = [t for t in (layer_cache.k_sink, layer_cache.k_recent) if t is not None and t.shape[2] > 0]
    v_edges = [t for t in (layer_cache.v_sink, layer_cache.v_recent) if t is not None and t.shape[2] > 0]
    k_edge = torch.cat(k_edges, dim=2) if len(k_edges) > 1 else (k_edges[0] if k_edges else None)
    v_edge = torch.cat(v_edges, dim=2) if len(v_edges) > 1 else (v_edges[0] if v_edges else None)

    qf = q[:, :, 0, :].reshape(B, H_kv, G, D).float()

    # Edge attention in exact FP32 (tiny: <= 132 tokens)
    if k_edge is not None and k_edge.shape[2] > 0:
        s_edge = torch.einsum("bhgd,bhtd->bhgt", qf, k_edge.float()) * scaling  # (B, H_kv, G, T_e)
        m_edge = s_edge.amax(dim=-1)  # (B, H_kv, G)
        p_edge = torch.exp(s_edge - m_edge.unsqueeze(-1))
        l_edge = p_edge.sum(dim=-1)  # (B, H_kv, G)
        o_edge = torch.einsum("bhgt,bhtd->bhgd", p_edge, v_edge.float())  # unnormalized (B, H_kv, G, 256)
    else:
        m_edge = torch.full((B, H_kv, G), -1e20, device=q.device, dtype=torch.float32)
        l_edge = torch.zeros((B, H_kv, G), device=q.device, dtype=torch.float32)
        o_edge = torch.zeros((B, H_kv, G, D), device=q.device, dtype=torch.float32)

    if layer_cache.t_mid == 0 or layer_cache.k_packed is None:
        out = (o_edge / l_edge.clamp_min(1e-20).unsqueeze(-1)).reshape(B, H_q, 1, D).to(orig_dtype)
        return out

    # Pre-project q_nope ONCE per decode step:
    #   q_muk = (q_nope * mu_k_nope).sum(-1)   [B, H_kv, G]
    #   q_Uk  = q_nope @ U_k_nope              [B, H_kv, G, 16]
    q_nope = qf[:, :, :, layer_cache.rope_dim:]  # (B, H_kv, G, 192)
    mu_k = layer_cache.mu_k_nope.float().squeeze(1)  # (H_kv, 192)
    U_k = layer_cache.U_k_nope.float()               # (H_kv, 192, 16)
    q_muk = torch.einsum("bhgd,hd->bhg", q_nope, mu_k)
    q_Uk = torch.einsum("bhgd,hdr->bhgr", q_nope, U_k).to(torch.float16)

    # Pad G -> 16 for Tensor Core tl.dot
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
    n_splits = num_splits if num_splits is not None else _choose_num_splits(B, H_kv, T_mid)

    out_v = torch.empty((B, H_kv, n_splits, 16, D), device=q.device, dtype=torch.float32)
    out_cv = torch.empty((B, H_kv, n_splits, 16, 16), device=q.device, dtype=torch.float32)
    out_m = torch.empty((B, H_kv, n_splits, 16), device=q.device, dtype=torch.float32)
    out_l = torch.empty((B, H_kv, n_splits, 16), device=q.device, dtype=torch.float32)

    grid = (B, H_kv, n_splits)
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

    # Reduce across Split-K (only G active query heads!)
    m_s = out_m[:, :, :, :G]     # (B, H_kv, S, G)
    l_s = out_l[:, :, :, :G]     # (B, H_kv, S, G)
    v_s = out_v[:, :, :, :G, :]  # (B, H_kv, S, G, 256)
    cv_s = out_cv[:, :, :, :G, :]  # (B, H_kv, S, G, 16)

    m_mid = m_s.amax(dim=2)  # (B, H_kv, G)
    w_s = torch.exp(m_s - m_mid.unsqueeze(2))  # (B, H_kv, S, G)
    l_mid = (l_s * w_s).sum(dim=2)  # (B, H_kv, G)
    v_res_mid = (v_s * w_s.unsqueeze(-1)).sum(dim=2)    # unnormalized (B, H_kv, G, 256)
    cv_mid = (cv_s * w_s.unsqueeze(-1)).sum(dim=2)      # unnormalized (B, H_kv, G, 16)

    # EXACT VALUE RECONSTRUCTION ONCE PER DECODE STEP (NOT PER TOKEN!):
    #   o_mid_unnorm = l_mid * mu_v + cv_mid @ U_v^T + v_res_mid
    mu_v = layer_cache.mu_v.float().squeeze(1)  # (H_kv, 256)
    U_v = layer_cache.U_v.float()               # (H_kv, 256, 16)
    o_mid = (
        l_mid.unsqueeze(-1) * mu_v[None, :, None, :]
        + torch.einsum("bhgr,hdr->bhgd", cv_mid, U_v)
        + v_res_mid
    )

    # Exact online-softmax merge of compressed middle + BF16 edges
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
