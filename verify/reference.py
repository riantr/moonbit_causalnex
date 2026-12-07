#!/usr/bin/env python
"""Python reference side of the cross-language verification harness.

Each case computes a value with the original `causalnex` implementation and
prints it in a canonical, line based format. The MoonBit port prints the same
format from `cmd/verify`; `verify/compare.py` diffs the two.

Usage:
    python verify/reference.py --list-cases
    python verify/reference.py <case>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The upstream Python tree this harness compares against. It is not part of
# this repository, so its location is machine specific: set `CAUSALNEX_ROOT`
# to point at another checkout.
CAUSALNEX_ROOT = Path(
    os.environ.get("CAUSALNEX_ROOT", r"D:\src\MiniMax\Projects\CausalInference\causalnex")
)
if str(CAUSALNEX_ROOT) not in sys.path:
    sys.path.insert(0, str(CAUSALNEX_ROOT))

from causalnex.inference import InferenceEngine  # noqa: E402
from causalnex.network import BayesianNetwork  # noqa: E402
from causalnex.structure import StructureModel  # noqa: E402
from causalnex.structure.notears import from_pandas  # noqa: E402
from causalnex.structure.notears import from_pandas_lasso  # noqa: E402


# --------------------------------------------------------------------------
# shared fixtures (mirrors tests/conftest.py)
# --------------------------------------------------------------------------
def _fixture(name: str):
    import tests.conftest as cf

    fn = getattr(cf, name)
    return fn.__wrapped__()


def train_model() -> StructureModel:
    return _fixture("train_model")


def train_data() -> pd.DataFrame:
    return _fixture("train_data")


def _fmt(value) -> str:
    """Format a float so that both languages can be compared numerically."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


# --------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------
def case_structure_model() -> list[str]:
    import networkx as nx

    sm = train_model()
    lines = [
        "nodes=" + ",".join(sm.nodes),
        "n_edges=" + str(len(sm.edges)),
        "is_dag=" + _fmt(nx.is_directed_acyclic_graph(sm)),
        "n_weak_components=" + str(nx.number_weakly_connected_components(sm)),
        "n_parents_b=" + str(len(list(sm.predecessors("b")))),
        "n_children_b=" + str(len(list(sm.successors("b")))),
    ]
    for u, v in sm.edges:
        lines.append(f"edge={u}->{v}")
    return lines


def _numeric_frame() -> pd.DataFrame:
    """The deterministic linear SCM used by the notears cases.

    ``a`` is the exogenous variable, ``b = 1.5 * a + noise`` and
    ``c = -0.8 * b + noise``, with a periodic noise pattern so that both
    implementations see bit-identical inputs.
    """
    n = 60
    a, b, c = [], [], []
    for i in range(n):
        u1 = (i % 7) * 0.1 - 0.3
        u2 = ((i % 5) - 2) * 0.1
        u3 = ((i % 3) - 1) * 0.1
        av = u1
        bv = 1.5 * av + u2
        cv = -0.8 * bv + u3
        a.append(av)
        b.append(bv)
        c.append(cv)
    return pd.DataFrame({"a": a, "b": b, "c": c})


def case_notears_linear() -> list[str]:
    sm = from_pandas(_numeric_frame(), max_iter=50, h_tol=1e-8, w_threshold=0.3)
    return _weighted_edge_lines(sm)


def _weighted_edge_lines(sm) -> list[str]:
    """The structure as exact edge lines plus the weights as numeric fields.

    The edges are compared as strings, the weights numerically with a
    relaxed tolerance: NOTEARS minimises a non-convex objective, so two
    implementations that both converge land on slightly different points of
    the same optimum. The upstream Python tests assert the structure, not the
    exact weights.
    """
    lines = ["n_edges=" + str(len(sm.edges))]
    for u, v, w in sorted(sm.edges(data="weight")):
        lines.append(f"edge={u}->{v}")
        lines.append(f"weight[{u}->{v}]=" + _fmt(w))
    return lines


def case_notears_lasso() -> list[str]:
    sm = from_pandas_lasso(
        _numeric_frame(), beta=0.1, max_iter=50, h_tol=1e-8, w_threshold=0.3
    )
    return _weighted_edge_lines(sm)


def _fitted_network() -> BayesianNetwork:
    sm = train_model()
    data = train_data()
    bn = BayesianNetwork(sm)
    bn = bn.fit_node_states(data)
    bn = bn.fit_cpds(data)
    return bn


def case_network_fit_cpds() -> list[str]:
    bn = _fitted_network()
    lines = []
    for node in sorted(bn.nodes):
        cpd = bn.cpds[node]
        states = sorted(bn.node_states[node])
        # The state labels are sorted as strings on both sides, so that the
        # comparison does not depend on the order of the states.
        lines.append(f"node={node} states=" + ",".join(sorted(str(s) for s in states)))
        for state in cpd.index:
            row = np.asarray(cpd.loc[state]).ravel()
            for col, value in enumerate(row):
                lines.append(f"cpd[{node}|{state}|{col}]=" + _fmt(value))
    return lines


def case_network_predict() -> list[str]:
    bn = _fitted_network()
    data = train_data()
    test = data[["b", "d", "e"]].head(10)
    pred = bn.predict(test, "a")
    prob = bn.predict_probability(test, "a")
    lines = ["pred_columns=" + ",".join(pred.columns)]
    for i, row in pred.iterrows():
        lines.append(f"pred[{i}]={row.iloc[0]}")
    lines.append("prob_columns=" + ",".join(sorted(prob.columns)))
    for i, row in prob.iterrows():
        for column in prob.columns:
            # The column is named `{node}_{state}`; the state is the part
            # behind the node, so that the comparison does not depend on the
            # order of the columns.
            state = str(column)[len("a_") :]
            lines.append(f"prob[{i}|{state}]=" + _fmt(row[column]))
    return lines


def case_inference_query() -> list[str]:
    bn = _fitted_network()
    engine = InferenceEngine(bn)
    result = engine.query({"b": "x"})
    lines = []
    for node in sorted(result):
        for state in sorted(result[node]):
            lines.append(f"marginal[{node}|{state}]=" + _fmt(result[node][state]))
    return lines


def case_inference_intervention() -> list[str]:
    bn = _fitted_network()
    engine = InferenceEngine(bn)
    before = engine.query({"b": "x"})
    # The node `d` is a boolean, and `bool` is a subclass of `int` in Python,
    # so the implementation turns the state into the distribution
    # `{False: 0.0, True: 1.0}`.
    engine.do_intervention("d", True)
    after = engine.query({"b": "x"})
    lines = []
    for node in sorted(after):
        for state in sorted(after[node]):
            lines.append(f"before[{node}|{state}]=" + _fmt(before[node][state]))
            lines.append(f"after[{node}|{state}]=" + _fmt(after[node][state]))
    return lines


def _roc_frame() -> pd.DataFrame:
    """The data of the ROC case: `c` is more likely for the larger `a` and `b`."""
    rows = []
    for a in range(3):
        for b in range(3):
            rows += [[a, b, 0]] * 1
            rows += [[a, b, 1]] * (a + b + 1)
    return pd.DataFrame(rows, columns=["a", "b", "c"])


def case_evaluation_roc_auc() -> list[str]:
    from causalnex.evaluation import roc_auc

    frame = _roc_frame()
    cg = StructureModel()
    cg.add_weighted_edges_from([("a", "c", 1), ("b", "c", 1)])
    bn = BayesianNetwork(cg)
    bn.fit_node_states(frame)
    bn.fit_cpds(frame)
    roc, auc = roc_auc(bn, frame, "c")
    lines = ["auc=" + _fmt(auc)]
    for i, (fpr, tpr) in enumerate(roc):
        lines.append(f"roc_fpr[{i}]=" + _fmt(fpr))
        lines.append(f"roc_tpr[{i}]=" + _fmt(tpr))
    return lines


CASES = {
    "structure_model": case_structure_model,
    "notears_linear": case_notears_linear,
    "notears_lasso": case_notears_lasso,
    "network_fit_cpds": case_network_fit_cpds,
    "network_predict": case_network_predict,
    "inference_query": case_inference_query,
    "inference_intervention": case_inference_intervention,
    "evaluation_roc_auc": case_evaluation_roc_auc,
}


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: reference.py <case> | --list-cases", file=sys.stderr)
        return 2
    name = sys.argv[1]
    if name == "--list-cases":
        for case in sorted(CASES):
            print(case)
        return 0
    if name not in CASES:
        print(f"unknown case: {name}", file=sys.stderr)
        return 2
    for line in CASES[name]():
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
