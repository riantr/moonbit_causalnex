#!/usr/bin/env python
"""Measure how closely the MoonBit port reproduces `causalnex`'s DYNOTEARS.

The port solves the same non-convex problem as the Python implementation, but
with a different L-BFGS-B, so the two land on slightly different points of the
same optimum. This script quantifies that difference for the three fixtures of
the upstream test suite (`p1`, `p2`, `p3`).

The MoonBit side has to dump its learned weights first. The helper
`src/dynotears/fixtures.mbt` provides the same data as the Python fixtures; the
dump format is one line per edge:

    MB <fixture> <source>><target>:<weight>

Usage:
    python verify/dynotears_fidelity.py <moonbit dump file>
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt

# The upstream Python tree this harness compares against. It is not part of
# this repository, so its location is machine specific: set `CAUSALNEX_ROOT`
# to point at another checkout.
CAUSALNEX_ROOT = Path(
    os.environ.get("CAUSALNEX_ROOT", r"D:\src\MiniMax\Projects\CausalInference\causalnex")
)
if str(CAUSALNEX_ROOT) not in sys.path:
    sys.path.insert(0, str(CAUSALNEX_ROOT))

from causalnex.structure.dynotears import _reshape_wa  # noqa: E402

CONFTEST = CAUSALNEX_ROOT / "tests" / "conftest.py"
FIXTURES = ("p1", "p2", "p3")


def load_fixture(name: str) -> dict:
    """Call the `data_dynotears_<name>` fixture of the upstream test suite."""
    tree = ast.parse(CONFTEST.read_text(encoding="utf-8"))
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "data_dynotears_" + name
    )
    fn.decorator_list = []
    namespace = {"np": np, "Dict": dict}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(CONFTEST), "exec"), namespace)
    return namespace["data_dynotears_" + name]()


def learn(X: np.ndarray, Xlags: np.ndarray, bnds, d: int, p: int):
    """A copy of `causalnex.structure.dynotears._learn_dynamic_structure`."""
    n = X.shape[0]
    state = {"rho": 1.0, "alpha": 0.0}

    def _h(wa_vec):
        w_mat, _ = _reshape_wa(wa_vec, d, p)
        return np.trace(slin.expm(w_mat * w_mat)) - d

    def _func(wa_vec):
        w_mat, a_mat = _reshape_wa(wa_vec, d, p)
        loss = (
            0.5
            / n
            * np.square(
                np.linalg.norm(X.dot(np.eye(d) - w_mat) - Xlags.dot(a_mat), "fro")
            )
        )
        h_value = _h(wa_vec)
        l1 = 0.1 * wa_vec[: 2 * d**2].sum() + 0.1 * wa_vec[2 * d**2 :].sum()
        return (
            loss
            + 0.5 * state["rho"] * h_value * h_value
            + state["alpha"] * h_value
            + l1
        )

    def _grad(wa_vec):
        w_mat, a_mat = _reshape_wa(wa_vec, d, p)
        e_mat = slin.expm(w_mat * w_mat)
        loss_grad_w = (
            -1.0
            / n
            * (X.T.dot(X.dot(np.eye(d) - w_mat) - Xlags.dot(a_mat)))
        )
        obj_grad_w = loss_grad_w + (
            state["rho"] * (np.trace(e_mat) - d) + state["alpha"]
        ) * e_mat.T * w_mat * 2
        obj_grad_a = (
            -1.0
            / n
            * (Xlags.T.dot(X.dot(np.eye(d) - w_mat) - Xlags.dot(a_mat)))
        )
        grad_vec_w = np.append(obj_grad_w, -obj_grad_w, axis=0).flatten() + 0.1 * np.ones(
            2 * d**2
        )
        grad_vec_a = obj_grad_a.reshape(p, d**2)
        grad_vec_a = np.hstack((grad_vec_a, -grad_vec_a)).flatten() + 0.1 * np.ones(
            2 * p * d**2
        )
        return np.append(grad_vec_w, grad_vec_a, axis=0)

    wa_est = np.zeros(2 * (p + 1) * d**2)
    wa_new = np.zeros(2 * (p + 1) * d**2)
    rho, alpha, h_value, h_new = 1.0, 0.0, np.inf, np.inf
    for _ in range(100):
        while (rho < 1e20) and (h_new > 0.25 * h_value or h_new == np.inf):
            state["rho"], state["alpha"] = rho, alpha
            wa_new = sopt.minimize(
                _func, wa_est, method="L-BFGS-B", jac=_grad, bounds=bnds
            ).x
            h_new = _h(wa_new)
            if h_new > 0.25 * h_value:
                rho *= 10
        wa_est = wa_new
        h_value = h_new
        alpha += rho * h_value
        if h_value <= 1e-8:
            break
    return wa_est


def to_edges(wa: np.ndarray, d: int, p: int) -> dict:
    """The learned weights as a mapping of node pairs to weights."""
    w_mat, a_mat = _reshape_wa(wa, d, p)
    out = {}
    for i in range(w_mat.shape[0]):
        for j in range(w_mat.shape[1]):
            if w_mat[i, j] != 0.0:
                out[(f"{i}_lag0", f"{j}_lag0")] = float(w_mat[i, j])
    for i in range(a_mat.shape[0]):
        for j in range(a_mat.shape[1]):
            if a_mat[i, j] != 0.0:
                lag = 1 + i // d
                out[(f"{i % d}_lag{lag}", f"{j}_lag0")] = float(a_mat[i, j])
    return out


def read_dump(path: Path) -> dict:
    """Read the MoonBit dump into a mapping of fixture name to edges."""
    out = {name: {} for name in FIXTURES}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("MB "):
            continue
        _, name, pair = line.split(" ", 2)
        src, rest = pair.split(">")
        dst, value = rest.split(":")
        out[name][(src, dst)] = float(value)
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    moonbit = read_dump(Path(sys.argv[1]))
    worst_rel = 0.0
    worst_abs = 0.0
    for name in FIXTURES:
        data = load_fixture(name)
        X, Y = data["X"], data["Y"]
        d = X.shape[1]
        p = Y.shape[1] // d
        bnds = 2 * [(0, 0) if i == j else (0, None) for i in range(d) for j in range(d)]
        bnds = [(float(lo), None if hi is None else float(hi)) for lo, hi in bnds]
        bnds = bnds + 2 * p * d * d * [(0, None)]
        python = to_edges(learn(X, Y, bnds, d, p), d, p)
        port = moonbit[name]
        common = sorted(set(python) & set(port))
        only_python = sorted(set(python) - set(port))
        only_port = sorted(set(port) - set(python))
        abs_devs = sorted(
            ((abs(python[k] - port[k]), k) for k in common), reverse=True
        )
        rels = [
            (abs(python[k] - port[k]) / abs(python[k]), k)
            for k in common
            if abs(python[k]) > 1e-9
        ]
        rels.sort(reverse=True)
        # The significant edges are the ones the upstream tests reason about.
        significant = [k for k in common if abs(python[k]) >= 0.1]
        sig_abs = max((abs(python[k] - port[k]) for k in significant), default=0.0)
        sig_rel = max(
            (
                abs(python[k] - port[k]) / abs(python[k])
                for k in significant
                if abs(python[k]) > 0
            ),
            default=0.0,
        )
        print(f"=== {name}: python edges={len(python)} port edges={len(port)}")
        print(f"    only in python : {only_python[:6]}")
        print(f"    only in port   : {only_port[:6]}")
        if abs_devs:
            print(
                f"    max abs dev    = {abs_devs[0][0]:.6f} at {abs_devs[0][1]}"
            )
        if rels:
            print(f"    max rel dev    = {rels[0][0] * 100:.2f}% at {rels[0][1]}")
        print(
            f"    significant edges (|w| >= 0.1): {len(significant)}  "
            f"max abs={sig_abs:.6f}  max rel={sig_rel * 100:.2f}%"
        )
        worst_abs = max(worst_abs, sig_abs)
        worst_rel = max(worst_rel, sig_rel)
    print()
    print(f"worst over all fixtures: max abs dev = {worst_abs:.6f}, "
          f"max rel dev = {worst_rel * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
