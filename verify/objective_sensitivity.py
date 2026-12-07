"""Does the Python reference, when it computes the loss from the sum of
squares instead of squaring the Frobenius norm, land closer to the MoonBit
port?

The port uses the sum of squares so that a duplicated data set gives exactly
the same objective as the single one, which the upstream test
`test_list_of_dfs_as_input` requires. This script measures whether that
choice also brings the port closer to the Python implementation.

Usage: python verify/objective_sensitivity.py
"""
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
sys.path.insert(0, str(CAUSALNEX_ROOT))

from causalnex.structure.dynotears import _reshape_wa  # noqa: E402

CONFTEST = CAUSALNEX_ROOT / "tests" / "conftest.py"


def load_fixture(name):
    tree = ast.parse(CONFTEST.read_text(encoding="utf-8"))
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "data_dynotears_" + name
    )
    fn.decorator_list = []
    ns = {"np": np, "Dict": dict}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(CONFTEST), "exec"), ns)
    return ns["data_dynotears_" + name]()


def learn(X, Xlags, d, p, use_sum_of_squares):
    n = X.shape[0]
    state = {"rho": 1.0, "alpha": 0.0}

    def _h(wa):
        w, _ = _reshape_wa(wa, d, p)
        return np.trace(slin.expm(w * w)) - d

    def _func(wa):
        w, a = _reshape_wa(wa, d, p)
        m = X.dot(np.eye(d) - w) - Xlags.dot(a)
        if use_sum_of_squares:
            loss = 0.5 / n * np.sum(m * m)
        else:
            loss = 0.5 / n * np.square(np.linalg.norm(m, "fro"))
        h = _h(wa)
        l1 = 0.1 * wa[: 2 * d**2].sum() + 0.1 * wa[2 * d**2 :].sum()
        return loss + 0.5 * state["rho"] * h * h + state["alpha"] * h + l1

    def _grad(wa):
        w, a = _reshape_wa(wa, d, p)
        e = slin.expm(w * w)
        m = X.dot(np.eye(d) - w) - Xlags.dot(a)
        lgw = -1.0 / n * (X.T.dot(m))
        ogw = lgw + (state["rho"] * (np.trace(e) - d) + state["alpha"]) * e.T * w * 2
        oga = -1.0 / n * (Xlags.T.dot(m))
        gw = np.append(ogw, -ogw, axis=0).flatten() + 0.1 * np.ones(2 * d**2)
        ga = oga.reshape(p, d**2)
        ga = np.hstack((ga, -ga)).flatten() + 0.1 * np.ones(2 * p * d**2)
        return np.append(gw, ga, axis=0)

    wa_est = np.zeros(2 * (p + 1) * d**2)
    wa_new = np.zeros(2 * (p + 1) * d**2)
    rho, alpha, h_value, h_new = 1.0, 0.0, np.inf, np.inf
    for _ in range(100):
        while (rho < 1e20) and (h_new > 0.25 * h_value or h_new == np.inf):
            state["rho"], state["alpha"] = rho, alpha
            wa_new = sopt.minimize(
                _func, wa_est, method="L-BFGS-B", jac=_grad, bounds=BNDS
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


def to_edges(wa, d, p):
    w, a = _reshape_wa(wa, d, p)
    out = {}
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            if w[i, j] != 0.0:
                out[(f"{i}_lag0", f"{j}_lag0")] = float(w[i, j])
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if a[i, j] != 0.0:
                out[(f"{i % d}_lag{1 + i // d}", f"{j}_lag0")] = float(a[i, j])
    return out


data = load_fixture("p1")
X, Y = data["X"], data["Y"]
d = X.shape[1]
p = Y.shape[1] // d
BNDS = 2 * [(0, 0) if i == j else (0, None) for i in range(d) for j in range(d)]
BNDS = [(float(lo), None if hi is None else float(hi)) for lo, hi in BNDS]
BNDS = BNDS + 2 * p * d * d * [(0, None)]

a = to_edges(learn(X, Y, d, p, False), d, p)
b = to_edges(learn(X, Y, d, p, True), d, p)
common = sorted(set(a) & set(b))
print("python with np.square(norm)   edges=%d" % len(a))
print("python with sum(m*m)          edges=%d" % len(b))
print("only in the first :", sorted(set(a) - set(b))[:8])
print("only in the second:", sorted(set(b) - set(a))[:8])
devs = sorted(((abs(a[k] - b[k]), k) for k in common), reverse=True)
print("max abs difference between the two objectives: %.6f at %s" % devs[0])
for dev, k in devs[:5]:
    print("   %s  norm=%.6f sumsq=%.6f" % (k, a[k], b[k]))
