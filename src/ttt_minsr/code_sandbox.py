"""Deterministic Local Python Execution Verifier for Executable-Feedback Test-Time Training (`Q11` Part 2).

Provides:
  - Sandboxed subprocess execution with strict per-test wall-clock timeout.
  - Strict separation between visible/public tests (available at test time for TTT reward/filtering)
    and hidden held-out tests (evaluated strictly AFTER test-time adaptation finishes).
  - Smooth, zero-hallucination execution reward in [0.0, 1.0]:
      0.00 : syntax error / extraction failure
      0.10 : syntactically valid Python
      0.10 + 0.90 * (passed_visible / total_visible) : partial & full test passage
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from typing import Any


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences or raw completion cleanly."""
    # Prefer fenced ```python ... ``` block if present
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Otherwise strip leading/trailing prose or fences
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned)
    return cleaned.strip()


def check_python_syntax(code: str) -> bool:
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def evaluate_python_tests(
    code: str,
    tests: list[str],
    *,
    setup_code: str = "",
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Execute `code` against each test assertion in `tests` in an isolated subprocess.

    Returns exact counts (`n_passed`, `n_total`, `passed_all`, `reward`, `error`).
    """
    n_total = len(tests)
    if not check_python_syntax(code):
        return {
            "syntax_ok": False,
            "n_passed": 0,
            "n_total": n_total,
            "passed_all": False,
            "reward": 0.0,
            "error": "SyntaxError",
        }
    if n_total == 0:
        return {
            "syntax_ok": True,
            "n_passed": 0,
            "n_total": 0,
            "passed_all": True,
            "reward": 1.0,
            "error": "",
        }

    # Run all tests inside one isolated subprocess script that prints per-test pass bits
    runner = (
        "import sys, json\n"
        f"setup = {setup_code!r}\n"
        f"code = {code!r}\n"
        f"tests = {tests!r}\n"
        "ns = {}\n"
        "try:\n"
        "    if setup:\n"
        "        exec(setup, ns)\n"
        "    exec(code, ns)\n"
        "except Exception as e:\n"
        "    print('__RES__' + json.dumps({'passed': 0, 'err': f'{type(e).__name__}: {e}'}))\n"
        "    sys.exit(0)\n"
        "passed = 0\n"
        "first_err = ''\n"
        "for t in tests:\n"
        "    try:\n"
        "        exec(t, ns)\n"
        "        passed += 1\n"
        "    except Exception as e:\n"
        "        if not first_err:\n"
        "            first_err = f'{type(e).__name__}: {e}'\n"
        "print('__RES__' + json.dumps({'passed': passed, 'err': first_err}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = proc.stdout
        marker = out.rfind("__RES__")
        if marker == -1:
            return {
                "syntax_ok": True,
                "n_passed": 0,
                "n_total": n_total,
                "passed_all": False,
                "reward": 0.10,
                "error": (proc.stderr or "NoResult")[:160],
            }
        rec = __import__("json").loads(out[marker + 7 :].splitlines()[0])
        n_pass = int(rec["passed"])
        rew = 0.10 + 0.90 * (float(n_pass) / float(n_total))
        return {
            "syntax_ok": True,
            "n_passed": n_pass,
            "n_total": n_total,
            "passed_all": n_pass == n_total,
            "reward": round(rew, 5),
            "error": str(rec.get("err", ""))[:160],
        }
    except subprocess.TimeoutExpired:
        return {
            "syntax_ok": True,
            "n_passed": 0,
            "n_total": n_total,
            "passed_all": False,
            "reward": 0.05,
            "error": "TimeoutExpired",
        }
