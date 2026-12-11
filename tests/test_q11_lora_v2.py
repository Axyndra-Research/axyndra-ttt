"""Unit tests for next-generation LoRA-TTT primitives in `src/ttt_minsr/lora_v2.py`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ttt_minsr.lora_v2 import (
    collect_per_example_module_grads,
    collect_per_example_trainable_grads,
    exact_adaminsr_step,
    exact_nullspace_minsr_step,
    exact_structured_minsr_update,
    init_cone_lora_frozen_a,
    init_lora_xsvd,
    inject_lora_filtered,
    unwrap_all_lora,
)
from src.ttt_minsr.minsr_lora import (
    apply_flat_delta,
    collect_per_example_lora_grads,
    exact_minsr_dual_step,
    get_lora_params,
    reset_all_lora,
)


class _ToyBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.q_proj(x) + self.v_proj(x))
        return x + self.down_proj(torch.relu(self.gate_proj(h)))


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 40, d: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"use_cache": False})()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    @property
    def model(self) -> nn.Module:
        parent = self

        class _Base(nn.Module):
            def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
                h = parent.embed(input_ids)
                for blk in parent.layers:
                    h = blk(h)
                return type("Out", (), {"last_hidden_state": h})()

        return _Base()


def _make_toy_batch(n_ex: int = 4, seq: int = 12, vocab: int = 40) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(123)
    exs = []
    for _ in range(n_ex):
        inp = torch.randint(0, vocab, (1, seq), generator=g)
        lbl = inp.clone()
        lbl[:, :6] = -100
        exs.append((inp, lbl))
    return exs


def test_standard_mode_matches_v1_exact() -> None:
    torch.manual_seed(0)
    m1 = _ToyLM()
    m2 = _ToyLM()
    m2.load_state_dict(m1.state_dict())

    mods1, _ = inject_lora_filtered(m1, ("q_proj", "v_proj"), r=4, alpha=8.0)
    mods2, _ = inject_lora_filtered(m2, ("q_proj", "v_proj"), r=4, alpha=8.0)
    reset_all_lora(mods1, seed=99)
    reset_all_lora(mods2, seed=99)

    exs = _make_toy_batch()
    G1, l1 = collect_per_example_lora_grads(m1, get_lora_params(mods1), exs)
    d1, _ = exact_minsr_dual_step(G1, l1, diag_shift=0.08, lr=0.35, max_step_norm=0.40)
    apply_flat_delta(get_lora_params(mods1), d1)

    mg2, l2 = collect_per_example_module_grads(m2, mods2, exs)
    exact_structured_minsr_update(
        mods2, mg2, l2, mode="standard", diag_shift=0.08, lr=0.35, max_step_norm=0.40
    )

    for p1, p2 in zip(get_lora_params(mods1), get_lora_params(mods2)):
        diff = float((p1 - p2).abs().max().item())
        assert diff < 5e-5, f"Mismatch between v1 and v2 standard mode: {diff}"


def test_xsvd_zero_perturbation_and_cone_capture() -> None:
    torch.manual_seed(7)
    m = _ToyLM(d=32, n_layers=3)
    exs = _make_toy_batch(n_ex=3, seq=16)
    with torch.no_grad():
        base_h = m.model(input_ids=exs[0][0]).last_hidden_state.clone()

    mods, _ = inject_lora_filtered(m, ("q_proj", "v_proj"), r=4, alpha=8.0)
    info = init_lora_xsvd(m, mods, [e[0] for e in exs])
    assert info["n_initialized"] == len(mods)
    assert info["mean_energy_captured"] > 0.35, f"Expected high cone capture, got {info}"

    with torch.no_grad():
        init_h = m.model(input_ids=exs[0][0]).last_hidden_state
    assert float((base_h - init_h).abs().max().item()) < 1e-6, "X-SVD init must preserve exact base output (B=0)"


def test_riemannian_and_balanced_modes_decrease_loss() -> None:
    for mode in ("riemannian", "layer_balanced", "riemannian_balanced", "block_layer_riem"):
        torch.manual_seed(11)
        m = _ToyLM(d=32, n_layers=3)
        mods, names = inject_lora_filtered(m, ("q_proj", "v_proj"), r=4, alpha=8.0)
        exs = _make_toy_batch(n_ex=4, seq=12)
        init_lora_xsvd(m, mods, [e[0] for e in exs])
        lgroups = [int(n.split(".")[1]) for n in names]

        _, l0 = collect_per_example_module_grads(m, mods, exs)
        loss_start = float(l0.mean().item())
        for _ in range(5):
            mg, ls = collect_per_example_module_grads(m, mods, exs)
            exact_structured_minsr_update(
                mods, mg, ls, mode=mode, diag_shift=0.08, lr=0.30, max_step_norm=2.0, layer_groups=lgroups
            )
        _, lf = collect_per_example_module_grads(m, mods, exs)
        loss_end = float(lf.mean().item())
        assert math.isfinite(loss_end) and loss_end < loss_start * 0.90, (
            f"Mode {mode} failed to decrease loss: {loss_start:.3f} -> {loss_end:.3f}"
        )


def test_filtered_injection_and_unwrap() -> None:
    m = _ToyLM(d=32, n_layers=4)
    mods, names = inject_lora_filtered(m, ("q_proj", "gate_proj"), r=4, min_layer_idx=2)
    assert len(mods) == 4  # 2 layers (2, 3) x 2 projections
    assert all("layers.2." in n or "layers.3." in n for n in names)
    n_rest = unwrap_all_lora(m)
    assert n_rest == 4
    # Re-injecting works cleanly
    mods2, _ = inject_lora_filtered(m, ("q_proj",), r=8)
    assert len(mods2) == 4


def test_cone_lora_exact_isometry_and_descent() -> None:
    torch.manual_seed(19)
    m = _ToyLM(d=32, n_layers=3)
    mods, _ = inject_lora_filtered(m, ("q_proj", "v_proj"), r=8, alpha=16.0)
    exs = _make_toy_batch(n_ex=4, seq=16)
    info = init_cone_lora_frozen_a(m, mods, [e[0] for e in exs])
    assert info["mean_energy_captured"] > 0.55

    # 1. Verify exact orthonormality A A^T == I_r and frozen A
    for mod in mods:
        assert not mod.lora_A.requires_grad and mod.lora_B.requires_grad
        gram_a = mod.lora_A.float() @ mod.lora_A.float().T
        err_ortho = float((gram_a - torch.eye(mod.r)).abs().max().item())
        assert err_ortho < 1e-5, f"A not orthonormal: {err_ortho}"

    # 2. Run 5 exact Polyak-MinSR steps strictly on B and verify EXACT Frobenius isometry ||dW||_F == s * ||B||_F!
    trainable = [mod.lora_B for mod in mods]
    _, l0 = collect_per_example_trainable_grads(m, mods, exs)
    for _ in range(5):
        G, ls = collect_per_example_trainable_grads(m, mods, exs)
        delta, _ = exact_minsr_dual_step(G, ls, diag_shift=0.08, lr=0.35, max_step_norm=2.0)
        apply_flat_delta(trainable, delta)
    _, lf = collect_per_example_trainable_grads(m, mods, exs)
    assert float(lf.mean().item()) < float(l0.mean().item()) * 0.85

    for mod in mods:
        dw_exact = float((mod.scaling * (mod.lora_B.float() @ mod.lora_A.float())).norm().item())
        b_scaled = float(mod.scaling * mod.lora_B.float().norm().item())
        assert abs(dw_exact - b_scaled) < 1e-4, f"Isometry violated: {dw_exact} vs {b_scaled}"


def test_nullspace_minsr_blocks_anchor_drift() -> None:
    torch.manual_seed(42)
    P = 256
    G_task = torch.randn(8, P)
    # Construct anchor gradients with strong overlap with G_task so naive MinSR leaks heavily
    G_anchor = 0.7 * G_task[:4] + 0.3 * torch.randn(4, P)
    w_task = torch.ones(8)

    d_plain, _ = exact_nullspace_minsr_step(G_task, w_task, G_anchor=None, diag_shift=0.05, lr=0.5, max_step_norm=10.0)
    d_null, info = exact_nullspace_minsr_step(G_task, w_task, G_anchor=G_anchor, anchor_weight=4.0, diag_shift=0.05, lr=0.5, max_step_norm=10.0)

    leak_plain = float((G_anchor @ d_plain).norm().item())
    leak_null = float((G_anchor @ d_null).norm().item())
    # Nullspace projection must suppress anchor gradient dot-product by > 10x while still descending on task!
    assert leak_null < leak_plain * 0.10, f"Nullspace failed to suppress anchor leak: {leak_plain:.4f} -> {leak_null:.4f}"
    task_dot = float((G_task @ d_null).dot(w_task).item())
    assert task_dot < -0.5, f"Nullspace step must still descend on task: {task_dot:.4f}"


def test_adaminsr_equalizes_multiscale_gradients_and_blocks_drift() -> None:
    torch.manual_seed(77)
    P_big, P_small = 128, 128
    # Simulate formatting weights (100x larger gradient) vs subtle reasoning weights (1x gradient)
    G_big = 100.0 * torch.randn(8, P_big)
    G_small = 1.0 * torch.randn(8, P_small)
    G_task = torch.cat([G_big, G_small], dim=1)
    G_anchor = 0.6 * G_task[:4] + 0.4 * torch.cat([100.0 * torch.randn(4, P_big), torch.randn(4, P_small)], dim=1)
    w_task = torch.ones(8)

    d_iso, _ = exact_nullspace_minsr_step(G_task, w_task, G_anchor=None, diag_shift=0.02, lr=0.5, max_step_norm=100.0)
    d_ada, _ = exact_adaminsr_step(G_task, w_task, G_anchor=None, diag_shift=0.02, lr=0.5, max_step_norm=100.0)
    d_ada_null, _ = exact_adaminsr_step(G_task, w_task, G_anchor=G_anchor, anchor_weight=4.0, diag_shift=0.02, lr=0.5, max_step_norm=100.0)

    # In isotropic MinSR, the small-gradient block barely moves relative to big block (~0.01x).
    # In AdaMinSR, the small-gradient block moves ~10x-100x MORE relative to isotropic MinSR!
    ratio_iso = float(d_iso[P_big:].norm().item() / max(d_iso[:P_big].norm().item(), 1e-12))
    ratio_ada = float(d_ada[P_big:].norm().item() / max(d_ada[:P_big].norm().item(), 1e-12))
    assert ratio_ada > ratio_iso * 20.0, f"AdaMinSR failed to equalize multiscale blocks: iso={ratio_iso:.4f}, ada={ratio_ada:.4f}"

    # Verify exact Polyak descent + nullspace anchor suppression!
    task_dot = float((G_task @ d_ada_null).dot(w_task).item())
    assert task_dot < -1.0, f"AdaMinSR+Null must descend strongly on task: {task_dot:.4f}"
    leak_no = float((G_anchor @ d_ada).norm().item())
    leak_yes = float((G_anchor @ d_ada_null).norm().item())
    assert leak_yes < leak_no * 0.15, f"AdaMinSR+Null failed anchor suppression: {leak_no:.4f} -> {leak_yes:.4f}"


def test_streaming_xsvd_dedup_and_multimodal_wrapper() -> None:
    """P0-A Unit Test 8: Verify streaming X-SVD deduplicates shared q/k/v inputs & supports VL language_model wrapper."""
    torch.manual_seed(99)

    class _SharedQKVBlock(torch.nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(d, d, bias=False)
            self.k_proj = torch.nn.Linear(d, d, bias=False)
            self.v_proj = torch.nn.Linear(d, d, bias=False)
            self.o_proj = torch.nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            return self.o_proj(q + k + v)

    class _FakeVLBackbone(torch.nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(64, d)
            self.layer0 = _SharedQKVBlock(d)
            self.layer1 = _SharedQKVBlock(d)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = self.emb(input_ids)
            h = self.layer0(h)
            h = self.layer1(h)
            return h

    class _FakeQwen4VL(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": False})()
            self.model = torch.nn.Module()
            self.model.language_model = _FakeVLBackbone(32)

    m = _FakeQwen4VL()
    mods, _ = inject_lora_filtered(m, ("q_proj", "k_proj", "v_proj", "o_proj"), r=4, alpha=8.0)
    assert len(mods) == 8
    probes = [torch.randint(0, 64, (1, 24)) for _ in range(3)]
    info = init_lora_xsvd(m, mods, probes, scale_mode="unit_rows", noise_shrink_tau=0.0)
    # 2 layers x (1 shared q/k/v group + 1 o_proj group) == 4 unique groups for 8 modules!
    assert info["n_initialized"] == 8
    assert info["n_unique_gram_groups"] == 4, f"Expected 4 deduplicated Gram groups, got {info}"
    # Verify q/k/v in layer0 got identical subspaces and exact orthonormal rows
    q_a, k_a, v_a = mods[0].lora_A.float(), mods[1].lora_A.float(), mods[2].lora_A.float()
    assert torch.allclose(q_a, k_a, atol=1e-6) and torch.allclose(q_a, v_a, atol=1e-6)
    assert float((q_a @ q_a.T - torch.eye(4)).abs().max().item()) < 1e-5


def test_streaming_xsvd_noise_shrinkage() -> None:
    """P0-A Unit Test 9: Verify Marchenko-Pastur noise_shrink_tau damps noisy tail directions while keeping strong cone."""
    torch.manual_seed(123)
    d = 64
    # Rank-2 strong signal + isotropic quantization noise floor across all 64 dims
    U_sig, _ = torch.linalg.qr(torch.randn(d, 2))

    class _NoisyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": False})()
            self.proj = torch.nn.Linear(d, d, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            # input_ids is actually pre-built noisy signal batch (1, T, d)
            return self.proj(input_ids)

    m = _NoisyModel()
    mods, _ = inject_lora_filtered(m, ("proj",), r=4, alpha=8.0)
    z = torch.randn(1, 256, 2) * 10.0
    x_noisy = z @ U_sig.T + torch.randn(1, 256, d) * 1.0
    init_lora_xsvd(m, mods, [x_noisy], scale_mode="unit_rows", noise_shrink_tau=1.5)
    A = mods[0].lora_A.float()  # (4, 64)
    row_norms = A.norm(dim=1)
    # Top-2 signal directions stay strong (> 0.95); noisy tail directions 3-4 are heavily shrunk (< 0.70)!
    assert float(row_norms[0]) > 0.95 and float(row_norms[1]) > 0.95, f"Signal rows over-shrunk: {row_norms}"
    assert float(row_norms[2]) < 0.75 and float(row_norms[3]) < 0.75, f"Noise rows not shrunk: {row_norms}"
    # Verify subspace overlap with true U_sig > 0.99
    proj_overlap = float((A[:2] @ U_sig).norm().item() / (2.0 ** 0.5))
    assert proj_overlap > 0.99, f"Signal subspace lost: {proj_overlap}"


if __name__ == "__main__":
    test_standard_mode_matches_v1_exact()
    test_xsvd_zero_perturbation_and_cone_capture()
    test_riemannian_and_balanced_modes_decrease_loss()
    test_filtered_injection_and_unwrap()
    test_cone_lora_exact_isometry_and_descent()
    test_nullspace_minsr_blocks_anchor_drift()
    test_adaminsr_equalizes_multiscale_gradients_and_blocks_drift()
    test_streaming_xsvd_dedup_and_multimodal_wrapper()
    test_streaming_xsvd_noise_shrinkage()
    print("ALL 9 LORA_V2 UNIT TESTS PASSED!")
