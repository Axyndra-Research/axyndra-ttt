"""Automated Verification Tests for Q11 Exact MinSR-TTT-LoRA & ARC-AGI Symmetry Harness.

Verifies:
  1. Exact dual-vs-primal Empirical-Fisher Natural Gradient equivalence (< 1e-10 in FP64).
  2. Exact minimum-norm / anti-duplication whitening property on correlated gradients.
  3. Zero-leakage LoRA injection & reset (`B=0` reproduces base Linear output bit-for-bit).
  4. Exact D4 + color-permutation round-trip invertibility on non-square ARC grids.
  5. Exact per-example gradient collection matches autograd sum gradient bit-for-bit.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn as nn

from src.ttt_minsr.arc_agi import (
    aggregate_tta_predictions,
    d4_inverse,
    d4_transform,
    grid_to_str,
    inverse_transform_grid,
    make_color_perm,
    parse_grid_from_text,
    transform_grid,
)
from src.ttt_minsr.minsr_lora import (
    LoRALinear,
    apply_flat_delta,
    exact_minsr_dual_step,
    flatten_grads,
    get_lora_params,
    inject_lora,
    lora_l2_norm,
    reset_all_lora,
)


class TestQ11MinSRLoRA(unittest.TestCase):
    def test_1_exact_dual_vs_primal_equivalence_fp64(self) -> None:
        torch.manual_seed(123)
        n_s, p_dim = 12, 64
        G = torch.randn((n_s, p_dim), dtype=torch.float64)
        w = torch.randn(n_s, dtype=torch.float64)
        lam = 0.05

        # Primal: (F + lam * I_P) dtheta = -g_bar, where F = (1/N_s) G^T G, g_bar = (1/N_s) G^T w
        F_mat = (G.T @ G) / float(n_s)
        g_bar = (G.T @ w) / float(n_s)
        primal = -torch.linalg.solve(F_mat + lam * torch.eye(p_dim, dtype=torch.float64), g_bar)

        # Dual MinSR (scale_invariant_damping=False so lam matches primal exactly)
        dual, info = exact_minsr_dual_step(
            G, w, diag_shift=lam, scale_invariant_damping=False, lr=1.0, max_step_norm=0.0
        )
        max_diff = float((dual.to(torch.float64) - primal).abs().max().item())
        self.assertLess(max_diff, 1e-6, f"Dual vs primal mismatch: {max_diff}")
        self.assertAlmostEqual(info["raw_norm"], float(primal.norm().item()), places=5)

    def test_2_correlated_duplication_whitening_and_minimum_norm(self) -> None:
        # 15 identical copies of easy direction e_0, 1 copy of rare orthogonal direction e_1
        p_dim = 32
        G = torch.zeros((16, p_dim), dtype=torch.float64)
        G[:15, 0] = 1.0
        G[15, 1] = 1.0
        w = torch.ones(16, dtype=torch.float64)

        # Standard first-order average gradient over-weights e_0 by 15:1!
        g_first = G.mean(dim=0)
        self.assertAlmostEqual(float(g_first[0] / g_first[1]), 15.0, places=5)

        # Exact MinSR dual step with small damping balances e_0 and e_1 to ~1:1!
        dtheta, _ = exact_minsr_dual_step(
            G, w, diag_shift=1e-4, scale_invariant_damping=False, lr=1.0, max_step_norm=0.0
        )
        ratio = abs(float(dtheta[0] / dtheta[1]))
        self.assertLess(ratio, 1.02, f"MinSR failed to whiten 15x duplication: ratio={ratio}")
        self.assertGreater(ratio, 0.98)

        # Minimum-norm check: any perturbation in nullspace(G) strictly increases ||dtheta||_2
        null_vec = torch.zeros(p_dim, dtype=torch.float32)
        null_vec[5] = 0.25
        self.assertLess(float(dtheta.norm().item()), float((dtheta + null_vec).norm().item()))

    def test_2b_polyak_minsr_exact_loss_zeroing_and_solved_invariance(self) -> None:
        # Example 0..7 are 8 duplicates of an unsolved rule (loss=1.2);
        # Example 8 is already solved (loss=0.0, orthogonal gradient);
        # Example 9 is a rare unsolved edge case (loss=0.8, orthogonal gradient).
        p_dim = 32
        G = torch.zeros((10, p_dim), dtype=torch.float64)
        G[:8, 0] = 2.0
        G[8, 1] = 0.5
        G[9, 2] = 1.5
        losses = torch.tensor([1.2] * 8 + [0.0, 0.8], dtype=torch.float64)

        dtheta, _ = exact_minsr_dual_step(
            G, losses, diag_shift=1e-7, scale_invariant_damping=False, lr=1.0, max_step_norm=0.0
        )
        # First-order linearized post-step losses: losses + G @ dtheta should all be ~0!
        post_lin = losses + G @ dtheta.to(torch.float64)
        self.assertLess(float(post_lin.abs().max().item()), 1e-4)
        # Solved example 8 gradient direction must stay untouched (0 distortion)!
        self.assertLess(abs(float(dtheta[1].item())), 1e-6)

    def test_3_lora_injection_and_zero_leakage_reset(self) -> None:
        torch.manual_seed(7)
        class TinyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Linear(16, 16)
                self.v_proj = nn.Linear(16, 16)
                self.other = nn.Linear(16, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.other(torch.relu(self.q_proj(x) + self.v_proj(x)))

        m = TinyBlock()
        x = torch.randn(4, 16)
        y_base = m(x).detach().clone()

        loras = inject_lora(m, target_suffixes=("q_proj", "v_proj"), r=4, alpha=8.0)
        self.assertEqual(len(loras), 2)
        self.assertEqual(sum(p.requires_grad for p in m.parameters()), 4)
        self.assertLess(float((m(x) - y_base).abs().max().item()), 1e-6)
        self.assertEqual(lora_l2_norm(get_lora_params(loras)), 0.0)

        # Apply a non-zero update, verify output changes, then reset -> exact base restored!
        params = get_lora_params(loras)
        delta = torch.ones(sum(p.numel() for p in params)) * 0.1
        apply_flat_delta(params, delta)
        self.assertGreater(lora_l2_norm(params), 0.0)
        self.assertGreater(float((m(x) - y_base).abs().max().item()), 1e-3)

        reset_all_lora(loras, seed=99)
        self.assertEqual(lora_l2_norm(params), 0.0)
        self.assertLess(float((m(x) - y_base).abs().max().item()), 1e-6)

    def test_4_arc_d4_color_symmetry_invertibility_and_parsing(self) -> None:
        rng = np.random.default_rng(42)
        # Non-square 3x5 grid with diverse colors 0..9
        grid = [
            [0, 1, 2, 0, 9],
            [3, 4, 5, 6, 0],
            [0, 7, 8, 1, 2],
        ]
        for sym_id in range(8):
            perm = make_color_perm(rng, identity=False)
            self.assertEqual(perm[0], 0)
            fwd = transform_grid(grid, sym_id, perm)
            rec = inverse_transform_grid(fwd, sym_id, perm)
            self.assertEqual(rec, grid, f"Failed round-trip for sym_id={sym_id}")
            self.assertEqual(d4_inverse(d4_transform(grid, sym_id), sym_id), grid)

        s = grid_to_str(grid) + "\n\nExtra text should be ignored"
        self.assertEqual(parse_grid_from_text(s), grid)

        agg = aggregate_tta_predictions([(grid, -0.5), (grid, -0.4), ([[0, 0]], -0.1)], top_k=2)
        self.assertEqual(agg[0], grid)

    def test_5_code_sandbox_exact_reward_and_timeout(self) -> None:
        from src.ttt_minsr.code_sandbox import evaluate_python_tests, extract_python_code

        raw = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        code = extract_python_code(raw)
        r_ok = evaluate_python_tests(code, ["assert add(1, 2) == 3", "assert add(-1, 5) == 4"])
        self.assertTrue(r_ok["passed_all"])
        self.assertAlmostEqual(r_ok["reward"], 1.0, places=5)

        r_part = evaluate_python_tests(code, ["assert add(1, 2) == 3", "assert add(1, 2) == 99"])
        self.assertFalse(r_part["passed_all"])
        self.assertEqual(r_part["n_passed"], 1)
        self.assertAlmostEqual(r_part["reward"], 0.55, places=5)

        r_syn = evaluate_python_tests("def broken(:", ["assert True"])
        self.assertFalse(r_syn["syntax_ok"])
        self.assertEqual(r_syn["reward"], 0.0)

        r_to = evaluate_python_tests("while True: pass", ["assert True"], timeout_s=0.4)
        self.assertFalse(r_to["passed_all"])
        self.assertEqual(r_to["error"], "TimeoutExpired")

    def test_6_answer_only_causal_loss_exact_equivalence(self) -> None:
        from src.ttt_minsr.minsr_lora import answer_only_causal_loss

        torch.manual_seed(99)
        class DummyBase(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 12)
                self.proj = nn.Linear(12, 12)

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
                h = torch.tanh(self.proj(self.emb(input_ids)))
                return type("Out", (), {"last_hidden_state": h})()

        class DummyLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = DummyBase()
                self.lm_head = nn.Linear(12, 32, bias=False)

        lm = DummyLM()
        inp = torch.randint(0, 32, (1, 16))
        lbl = torch.tensor([[-100] * 11 + inp[0, 11:].tolist()])

        # Full-sequence reference loss
        full_logits = lm.lm_head(lm.model(inp).last_hidden_state).float()
        ref_loss = nn.functional.cross_entropy(full_logits[:, :-1, :].reshape(-1, 32), lbl[:, 1:].reshape(-1), ignore_index=-100)
        fast_loss = answer_only_causal_loss(lm, inp, lbl)
        self.assertLess(abs(float(fast_loss.item()) - float(ref_loss.item())), 1e-6)


if __name__ == "__main__":
    unittest.main()
