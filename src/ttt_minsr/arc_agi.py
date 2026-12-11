"""Official ARC-AGI-1 Dataset Loader, Exact D4 + Color-Permutation Symmetry Augmentations,
Leave-One-Out TTT Prompt Builder, and Exact Grid Scorer.

Zero leakage guarantee:
  - Test outputs (`test[i]["output"]`) are NEVER exposed to prompts, augmentations, or TTT updates.
  - Exact D4 dihedral (8 symmetries) + bijective color permutations (fixing 0) are verified
    to satisfy `inv(fwd(grid)) == grid` on arbitrary non-square H x W grids.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

CACHE_DIR = Path(__file__).resolve().parents[2] / ".research-state" / "arc_agi"


def ensure_arc_agi_tasks(split: str = "evaluation", max_tasks: int | None = None) -> list[dict[str, Any]]:
    """Download & cache official fchollet/ARC-AGI JSON tasks locally (deterministic sorted order)."""
    split_dir = CACHE_DIR / split
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = split_dir / "_manifest.json"

    if manifest_path.exists():
        names = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        url = f"https://api.github.com/repos/fchollet/ARC-AGI/contents/data/{split}"
        req = urllib.request.Request(url, headers={"User-Agent": "axyndra-qgenesis"})
        entries = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        names = sorted(e["name"] for e in entries if e["name"].endswith(".json"))
        manifest_path.write_text(json.dumps(names, indent=2), encoding="utf-8")

    selected = names[:max_tasks] if max_tasks is not None else names
    tasks = []
    for name in selected:
        p = split_dir / name
        if not p.exists():
            raw_url = f"https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/{split}/{name}"
            req = urllib.request.Request(raw_url, headers={"User-Agent": "axyndra-qgenesis"})
            p.write_text(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"), encoding="utf-8")
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["task_id"] = name.replace(".json", "")
        tasks.append(obj)
    return tasks


def d4_transform(grid: list[list[int]], sym_id: int) -> list[list[int]]:
    """Apply exact D4 dihedral symmetry sym_id in 0..7 to an H x W integer grid."""
    arr = np.asarray(grid, dtype=np.int32)
    rot = sym_id % 4
    flip = sym_id >= 4
    if flip:
        arr = np.fliplr(arr)
    if rot:
        arr = np.rot90(arr, k=rot)
    return arr.tolist()


def d4_inverse(grid: list[list[int]], sym_id: int) -> list[list[int]]:
    """Exact inverse of `d4_transform(grid, sym_id)` for any H x W grid."""
    arr = np.asarray(grid, dtype=np.int32)
    rot = sym_id % 4
    flip = sym_id >= 4
    if rot:
        arr = np.rot90(arr, k=(4 - rot) % 4)
    if flip:
        arr = np.fliplr(arr)
    return arr.tolist()


def color_permute(grid: list[list[int]], perm: list[int]) -> list[list[int]]:
    """Apply bijective color mapping perm (length 10, perm[c] in 0..9)."""
    return [[perm[c] for c in row] for row in grid]


def invert_color_perm(perm: list[int]) -> list[int]:
    inv = [0] * 10
    for c, mapped in enumerate(perm):
        inv[mapped] = c
    return inv


def make_color_perm(rng: np.random.Generator, identity: bool = False) -> list[int]:
    """Generate a bijective color permutation fixing background color 0."""
    if identity:
        return list(range(10))
    p = list(range(1, 10))
    rng.shuffle(p)
    return [0] + p


def transform_grid(grid: list[list[int]], sym_id: int, perm: list[int]) -> list[list[int]]:
    return color_permute(d4_transform(grid, sym_id), perm)


def inverse_transform_grid(grid: list[list[int]], sym_id: int, perm: list[int]) -> list[list[int]]:
    return d4_inverse(color_permute(grid, invert_color_perm(perm)), sym_id)


def grid_to_str(grid: list[list[int]]) -> str:
    """Compact, tokenizer-friendly 1-digit-per-cell grid representation (1 token per digit in Qwen3)."""
    return "\n".join("".join(str(c) for c in row) for row in grid)


def parse_grid_from_text(text: str) -> list[list[int]] | None:
    """Parse the first valid rectangular digit grid (digits 0-9) from model output."""
    lines = [ln.strip() for ln in text.strip().splitlines()]
    rows: list[list[int]] = []
    for ln in lines:
        if not ln:
            if rows:
                break
            continue
        # Stop at delimiters or non-grid commentary once grid started
        cleaned = re.sub(r"[^0-9]", "", ln)
        if cleaned and len(cleaned) == len(ln.replace(" ", "")):
            rows.append([int(ch) for ch in cleaned])
        elif rows:
            break
    if not rows:
        return None
    w = len(rows[0])
    if w == 0 or w > 30 or len(rows) > 30:
        return None
    if any(len(r) != w for r in rows):
        return None
    return rows


def format_arc_prompt(demos: list[dict[str, Any]], query_input: list[list[int]]) -> str:
    """Format an ARC few-shot grid completion prompt cleanly."""
    parts = [
        "Solve the grid transformation puzzle. Follow the exact pattern from the input-output examples and output ONLY the output grid digits.\n"
    ]
    for idx, pair in enumerate(demos, start=1):
        parts.append(f"Example {idx} Input:\n{grid_to_str(pair['input'])}\nExample {idx} Output:\n{grid_to_str(pair['output'])}\n")
    parts.append(f"Test Input:\n{grid_to_str(query_input)}\nTest Output:\n")
    return "\n".join(parts)


def build_loo_ttt_examples(
    task: dict[str, Any],
    *,
    n_examples: int = 16,
    seed: int = 100,
    include_identity_first: bool = True,
) -> list[tuple[str, str]]:
    """Build N_s leak-free Leave-One-Out (LOO) supervised TTT `(prompt, target_str)` pairs
    strictly from `task["train"]` using D4 dihedral + color-permutation symmetries.
    """
    train_pairs = task["train"]
    k = len(train_pairs)
    assert k >= 2, "ARC task requires at least 2 training demos for LOO TTT"
    rng = np.random.default_rng(seed)

    out: list[tuple[str, str]] = []
    # First cover all K leave-one-out demos under identity transform
    if include_identity_first:
        id_perm = list(range(10))
        for hold_idx in range(k):
            if len(out) >= n_examples:
                break
            demos = [train_pairs[j] for j in range(k) if j != hold_idx]
            target_pair = train_pairs[hold_idx]
            prompt = format_arc_prompt(demos, target_pair["input"])
            target = grid_to_str(target_pair["output"]) + "\n\n"
            out.append((prompt, target))

    # Fill remaining slots with balanced D4 + color-permutation LOO augmentations
    step = 0
    while len(out) < n_examples:
        hold_idx = step % k
        sym_id = (step // k + 1) % 8
        use_id_color = (step < k * 8) and (step % 2 == 0)
        perm = make_color_perm(rng, identity=use_id_color)

        aug_demos = [
            {
                "input": transform_grid(train_pairs[j]["input"], sym_id, perm),
                "output": transform_grid(train_pairs[j]["output"], sym_id, perm),
            }
            for j in range(k)
            if j != hold_idx
        ]
        # Shuffle demo order to prevent order memorization
        order = rng.permutation(len(aug_demos)).tolist()
        aug_demos = [aug_demos[o] for o in order]

        q_in = transform_grid(train_pairs[hold_idx]["input"], sym_id, perm)
        q_out = transform_grid(train_pairs[hold_idx]["output"], sym_id, perm)
        out.append((format_arc_prompt(aug_demos, q_in), grid_to_str(q_out) + "\n\n"))
        step += 1

    return out


def build_tta_test_queries(
    task: dict[str, Any],
    test_idx: int = 0,
    *,
    n_views: int = 8,
    seed: int = 777,
) -> list[tuple[str, int, list[int]]]:
    """Build `n_views` symmetry-augmented test prompts `(prompt, sym_id, perm)` for exact inverse voting.
    NEVER inspects `task["test"][test_idx]["output"]`!
    """
    train_pairs = task["train"]
    test_in = task["test"][test_idx]["input"]
    rng = np.random.default_rng(seed)

    views: list[tuple[str, int, list[int]]] = []
    for v in range(n_views):
        sym_id = v % 8
        perm = make_color_perm(rng, identity=(v < 4))
        aug_demos = [
            {
                "input": transform_grid(p["input"], sym_id, perm),
                "output": transform_grid(p["output"], sym_id, perm),
            }
            for p in train_pairs
        ]
        q_in = transform_grid(test_in, sym_id, perm)
        views.append((format_arc_prompt(aug_demos, q_in), sym_id, perm))
    return views


def aggregate_tta_predictions(
    preds: list[tuple[list[list[int]] | None, float]],
    *,
    top_k: int = 2,
) -> list[list[list[int]]]:
    """Aggregate inverse-transformed TTA grid predictions by vote count + cumulative score."""
    counts: Counter[str] = Counter()
    score_sum: dict[str, float] = {}
    grid_map: dict[str, list[list[int]]] = {}
    for grid, sc in preds:
        if grid is None:
            continue
        key = grid_to_str(grid)
        counts[key] += 1
        score_sum[key] = score_sum.get(key, 0.0) + float(sc)
        grid_map[key] = grid
    ranked = sorted(counts.keys(), key=lambda k: (counts[k], score_sum[k]), reverse=True)
    return [grid_map[k] for k in ranked[:top_k]]


def grid_cell_accuracy(pred: list[list[int]] | None, gold: list[list[int]]) -> float:
    """Partial per-cell exact accuracy (0.0 if shape mismatch or None) for fine-grained diagnostics."""
    if pred is None:
        return 0.0
    if len(pred) != len(gold) or len(pred[0]) != len(gold[0]):
        return 0.0
    h, w = len(gold), len(gold[0])
    correct = sum(1 for r in range(h) for c in range(w) if pred[r][c] == gold[r][c])
    return float(correct) / float(h * w)
