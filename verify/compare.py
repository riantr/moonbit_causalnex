#!/usr/bin/env python
"""Compare the Python reference output with the MoonBit port output.

Both sides print the same canonical, line based format:

    # case <name>
    key=value
    key = <number>

Lines whose value parses as a float are compared numerically with a
tolerance; everything else is compared as an exact string.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY_REFERENCE = ROOT / "verify" / "reference.py"
MOON_CMD = ROOT / "cmd" / "verify"

# The reference environment with the versions causalnex pins
# (pgmpy 0.1.19, numpy 1.23.5, pandas 1.5.3, sklearn 1.2).
# The interpreter lives outside this repository, so its location is machine
# specific: set `CAUSALNEX_PYTHON` to point at another environment.
DEFAULT_PYTHON = Path(
    os.environ.get("CAUSALNEX_PYTHON", r"C:\Users\hp\miniconda3\envs\cnref\python.exe")
)

NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")

# The weights of a learned structure come out of a non-convex optimisation.
# Two implementations that both converge can land on slightly different points
# of the same optimum, so the weights are compared with a relaxed tolerance.
# The learned structure itself is compared exactly, like the upstream Python
# tests do.
#
# The port uses scipy's own L-BFGS-B thresholds, so it reproduces the output of
# the Python implementation rather than a more converged optimum. The largest
# observed relative deviation is 0.85 %.
RELAXED_KEY_PREFIXES = ("weight[",)
RELAXED_TOL = 1.5e-2


def _tolerance_for(key: str, default_tol: float) -> float:
    if key.startswith(RELAXED_KEY_PREFIXES):
        return RELAXED_TOL
    return default_tol


def _is_number(text: str) -> bool:
    return bool(NUMBER.match(text))


def parse_output(text: str) -> dict[str, list[str]]:
    """Turn the canonical output into an ordered mapping of key -> values.

    A key may repeat (for example one ``edge=`` line per edge), so the value
    is the list of all values seen for that key, in order.
    """
    out: dict[str, list[str]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            out.setdefault(f"__raw__{line}", []).append("")
            continue
        key, _, value = line.partition("=")
        out.setdefault(key.strip(), []).append(value.strip())
    return out


def _same_value(key: str, left: str, right: str, tol: float) -> bool:
    if left == right:
        return True
    if left.lower() in ("true", "false") and right.lower() in ("true", "false"):
        return left.lower() == right.lower()
    if _is_number(left) and _is_number(right):
        a = float(left)
        b = float(right)
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return False
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return False


def compare_values(key: str, left: str, right: str, tol: float) -> str | None:
    """Return an error message when the two values disagree."""
    if _same_value(key, left, right, tol):
        return None
    if _is_number(left) and _is_number(right):
        a = float(left)
        b = float(right)
        return f"{key}: {left} != {right} (delta={a - b:.3e})"
    return f"{key}: {left!r} != {right!r}"


def run(cmd: list[str], cwd: Path) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout, proc.stderr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="case names to run (default: all cases known to both sides)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-9,
        help="relative tolerance for numeric comparison",
    )
    parser.add_argument(
        "--python",
        default=str(DEFAULT_PYTHON),
        help="the Python interpreter that runs the reference side",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="print the cases the reference side knows about and exit",
    )
    args = parser.parse_args()

    code, out, err = run([args.python, str(PY_REFERENCE), "--list-cases"], ROOT)
    if code != 0:
        print("reference side failed to list cases:\n" + err, file=sys.stderr)
        return 2
    all_cases = [line.strip() for line in out.splitlines() if line.strip()]

    if args.list_cases:
        for case in all_cases:
            print(case)
        return 0

    cases = args.cases or all_cases
    failures = 0
    for case in cases:
        py_code, py_out, py_err = run(
            [args.python, str(PY_REFERENCE), case], ROOT
        )
        moon_code, moon_out, moon_err = run(
            ["moon", "run", "--target", "native", str(MOON_CMD), "--", case], ROOT
        )
        if py_code != 0:
            print(f"[FAIL] {case}: python exited {py_code}\n{py_err}")
            failures += 1
            continue
        if moon_code != 0:
            print(f"[FAIL] {case}: moonbit exited {moon_code}\n{moon_err}")
            failures += 1
            continue
        left = parse_output(py_out)
        right = parse_output(moon_out)
        problems = []
        for key in sorted(set(left) | set(right)):
            if key not in left:
                problems.append(f"{key}: missing on the python side")
                continue
            if key not in right:
                problems.append(f"{key}: missing on the moonbit side")
                continue
            lv = left[key]
            rv = right[key]
            tol = _tolerance_for(key, args.tol)
            if len(lv) != len(rv):
                problems.append(
                    f"{key}: python produced {len(lv)} values, moonbit {len(rv)}"
                )
                continue
            for index, (a, b) in enumerate(zip(lv, rv)):
                message = compare_values(f"{key}[{index}]", a, b, tol)
                if message:
                    problems.append(message)
        if problems:
            print(f"[FAIL] {case}")
            for problem in problems:
                print("       " + problem)
            failures += 1
        else:
            print(f"[ OK ] {case} ({len(left)} fields)")

    total = len(cases)
    print(f"\n{total - failures}/{total} cases match")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
