"""Meaningful SHA-256 model & adapter weight fingerprinting for Night 2 reset integrity (B08 / C01).

Replaces the legacy broken substring check (`e3b0c44298fc1c14` == sha256(b"")[:16], which matched
0 tensors because LoRALinear wraps base weights under `.base.weight`, not `.base_layer.weight`).

Guarantees:
  - Ordered hashing of `(name, dtype, shape, numel, raw_bytes)` across selected tensors.
  - Explicit rejection (`ValueError`) of empty parameter selections.
  - Separate full base-weight digest (once per verified load + spot/full reset audit) and
    mutable adapter digest (`lora_A`, `lora_B`) at every task reset.
  - Disposable-copy positive perturbation controls without exposing raw weight values.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable

import torch
import torch.nn as nn


def legacy_base_weight_fingerprint_audit(model: nn.Module) -> dict[str, Any]:
    """Reproduce the exact historical B01/B02/B06 function and explain why it returned e3b0c44298fc1c14."""
    h = hashlib.sha256()
    matched_names: list[str] = []
    matched_bytes = 0
    for name, p in model.named_parameters():
        if "layers.0.self_attn.q_proj.base_layer.weight" in name or "layers.0.self_attn.q_proj.weight" in name:
            arr = p.detach().float().cpu().numpy()[:4, :16].tobytes()
            h.update(arr)
            matched_names.append(name)
            matched_bytes += len(arr)
            break
    actual_q0 = [
        name for name, _ in model.named_parameters()
        if "layers.0.self_attn.q_proj" in name
    ]
    return {
        "algorithm": "sha256",
        "legacy_digest_16": h.hexdigest()[:16],
        "matches_sha256_empty": (h.hexdigest() == hashlib.sha256(b"").hexdigest()),
        "legacy_matched_tensor_count": len(matched_names),
        "legacy_matched_names": matched_names,
        "legacy_matched_bytes": matched_bytes,
        "actual_layer0_q_proj_param_names": actual_q0,
        "root_cause": (
            "LoRALinear stores the wrapped linear layer as `.base` (`layers.0.self_attn.q_proj.base.weight`), "
            "whereas the legacy predicate checked `.base_layer.weight` or `.q_proj.weight`, matching 0 tensors."
        ),
    }


@torch.no_grad()
def compute_parameter_digest(
    model: nn.Module,
    predicate: Callable[[str, nn.Parameter], bool],
    *,
    label: str = "selection",
    chunk_bytes: int = 8 * 1024 * 1024,
) -> dict[str, Any]:
    """Hash ordered `(name, dtype, shape, raw_bytes)` for all parameters matching `predicate`.

    Raises ValueError if zero parameters match (explicit empty-selection rejection).
    Never exposes raw weight values.
    """
    selected: list[tuple[str, nn.Parameter]] = sorted(
        [(n, p) for n, p in model.named_parameters() if predicate(n, p)],
        key=lambda kv: kv[0],
    )
    if not selected:
        raise ValueError(f"Empty parameter selection for digest '{label}' (0 tensors matched).")

    h = hashlib.sha256()
    total_bytes = 0
    total_numel = 0
    sample_names: list[str] = []

    for idx, (name, p) in enumerate(selected):
        meta = f"{name}|{str(p.dtype)}|{tuple(p.shape)}|{p.numel()}\n".encode("utf-8")
        h.update(meta)
        t_cpu = p.detach().contiguous().cpu().view(torch.uint8).reshape(-1)
        nbytes = int(t_cpu.numel())
        total_bytes += nbytes
        total_numel += int(p.numel())
        if idx < 6 or idx >= len(selected) - 3:
            sample_names.append(name)
        if nbytes <= chunk_bytes:
            h.update(t_cpu.numpy().tobytes())
        else:
            for start in range(0, nbytes, chunk_bytes):
                end = min(start + chunk_bytes, nbytes)
                h.update(t_cpu[start:end].numpy().tobytes())

    full_hex = h.hexdigest()
    return {
        "label": label,
        "algorithm": "sha256",
        "digest_16": full_hex[:16],
        "digest_full": full_hex,
        "tensor_count": len(selected),
        "numel_total": total_numel,
        "byte_count": total_bytes,
        "sample_names": sample_names,
    }


def compute_full_base_digest(model: nn.Module) -> dict[str, Any]:
    """Hash ALL frozen base parameters (excludes `lora_A` / `lora_B`)."""
    return compute_parameter_digest(
        model,
        lambda n, p: ("lora_A" not in n and "lora_B" not in n),
        label="full_base_weights",
    )


def compute_mutable_adapter_digest(model: nn.Module, *, only_b: bool = False) -> dict[str, Any]:
    """Hash ALL LoRA adapter tensors (`lora_A` & `lora_B`, or `lora_B` only)."""
    if only_b:
        pred = lambda n, p: ("lora_B" in n)
        lbl = "mutable_lora_B"
    else:
        pred = lambda n, p: ("lora_A" in n or "lora_B" in n)
        lbl = "mutable_lora_AB"
    res = compute_parameter_digest(model, pred, label=lbl)
    max_b = 0.0
    max_a = 0.0
    for n, p in model.named_parameters():
        if "lora_B" in n:
            max_b = max(max_b, float(p.detach().abs().max().item()))
        elif "lora_A" in n:
            max_a = max(max_a, float(p.detach().abs().max().item()))
    res["max_abs_lora_B"] = max_b
    res["max_abs_lora_A"] = max_a
    return res


@torch.no_grad()
def run_fingerprint_positive_controls(model: nn.Module, lora_mods: list[Any]) -> dict[str, Any]:
    """Mandatory B08/C01 positive controls:
      1. Deliberate empty-selection test -> must raise ValueError.
      2. Isolated disposable copy of a base weight tensor -> perturb 1 value -> digest changes -> restore -> matches.
      3. Live mutable lora_B perturbation -> digest changes -> zero reset -> digest restores identically.
    """
    # 1. Deliberate empty-selection rejection
    empty_rejected = False
    empty_error = ""
    try:
        compute_parameter_digest(model, lambda n, p: False, label="deliberate_empty")
    except ValueError as e:
        empty_rejected = True
        empty_error = str(e)
    assert empty_rejected, "Empty selection was NOT rejected!"

    # 2. Disposable copy perturbation test on real base weight tensor
    target_name = None
    target_tensor = None
    for n, p in model.named_parameters():
        if "layers.0.self_attn.q_proj" in n and "weight" in n and "lora_" not in n:
            target_name = n
            target_tensor = p
            break
    assert target_name is not None and target_tensor is not None, "Could not locate layer 0 q_proj base weight!"

    class _DisposableWrapper(nn.Module):
        def __init__(self, w: torch.Tensor):
            super().__init__()
            self.w = nn.Parameter(w.detach().clone().cpu(), requires_grad=False)

    disp = _DisposableWrapper(target_tensor)
    d_orig = compute_parameter_digest(disp, lambda n, p: True, label="disposable_base_orig")
    orig_val = disp.w.data.view(-1)[0].clone()
    disp.w.data.view(-1)[0] = orig_val + torch.tensor(1.0, dtype=disp.w.dtype)
    d_pert = compute_parameter_digest(disp, lambda n, p: True, label="disposable_base_perturbed")
    disp.w.data.view(-1)[0] = orig_val
    d_rest = compute_parameter_digest(disp, lambda n, p: True, label="disposable_base_restored")

    base_perturb_changed = d_pert["digest_full"] != d_orig["digest_full"]
    base_restore_matched = d_rest["digest_full"] == d_orig["digest_full"]
    assert base_perturb_changed, "Perturbing 1 base weight value did NOT change digest!"
    assert base_restore_matched, "Restoring base weight value did NOT restore original digest!"

    # 3. Mutable lora_B positive control (zero -> perturb 1 entry -> zero)
    for m in lora_mods:
        m.lora_B.zero_()
    mb_orig = compute_mutable_adapter_digest(model, only_b=True)
    lora_mods[0].lora_B.data[0, 0] = 0.25
    mb_pert = compute_mutable_adapter_digest(model, only_b=True)
    lora_mods[0].lora_B.zero_()
    mb_rest = compute_mutable_adapter_digest(model, only_b=True)

    mut_perturb_changed = mb_pert["digest_full"] != mb_orig["digest_full"]
    mut_restore_matched = mb_rest["digest_full"] == mb_orig["digest_full"]
    assert mut_perturb_changed, "Perturbing lora_B[0,0] did NOT change mutable digest!"
    assert mut_restore_matched, "Zeroing lora_B did NOT restore original mutable digest!"

    return {
        "empty_selection_rejected": empty_rejected,
        "empty_selection_error": empty_error,
        "disposable_base_target": target_name,
        "disposable_base_tensor_bytes": d_orig["byte_count"],
        "disposable_orig_16": d_orig["digest_16"],
        "disposable_perturbed_16": d_pert["digest_16"],
        "disposable_restored_16": d_rest["digest_16"],
        "disposable_perturb_changed": base_perturb_changed,
        "disposable_restore_matched": base_restore_matched,
        "mutable_B_orig_16": mb_orig["digest_16"],
        "mutable_B_perturbed_16": mb_pert["digest_16"],
        "mutable_B_restored_16": mb_rest["digest_16"],
        "mutable_B_perturb_changed": mut_perturb_changed,
        "mutable_B_restore_matched": mut_restore_matched,
        "all_positive_controls_passed": bool(
            empty_rejected and base_perturb_changed and base_restore_matched and mut_perturb_changed and mut_restore_matched
        ),
    }


def sha256_file(path: str | Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
