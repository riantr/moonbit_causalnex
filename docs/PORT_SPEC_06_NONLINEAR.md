PORT SPEC — nonlinear NOTEARS + sklearn wrappers (worker 6)

PROJECT ROOT (MoonBit): D:\src\MiniMax\Projects\CausalInference\moonbit_causalnex
PYTHON SOURCE OF TRUTH: D:\src\MiniMax\Projects\CausalInference\causalnex\causalnex
PYTHON TESTS: D:\src\MiniMax\Projects\CausalInference\causalnex\tests

READ FIRST: docs\FOUNDATION_API.md (foundation API + MoonBit syntax rules) and
AGENTS.md (conventions). Warnings are build errors.

SCOPE (exclusive):
  src\autodiff\   (new — a minimal reverse-mode autodiff engine)
  src\nonlinearnotears\   (new)
  src\dagsklearn\        (new)

PYTHON SOURCES:
  causalnex/structure/pytorch/notears.py        -> src/nonlinear_notears/
  causalnex/structure/pytorch/nonlinear.py      -> src/nonlinear_notears/
  causalnex/structure/pytorch/core.py           -> src/nonlinear_notears/
  causalnex/structure/pytorch/sklearn/*.py      -> src/dagsklearn/
  causalnex/structure/pytorch/dist_type/*       -> ALREADY PORTED in src/disttype

PYTHON TESTS:
  tests/structure/test_pytorch_notears.py  -> src/nonlinear_notears/*_test.mbt
  tests/structure/test_nonlinear.py        -> src/nonlinear_notears/*_test.mbt
  tests/structure/test_sklearn.py          -> src/dagsklearn/*_test.mbt

WHAT IS NEEDED

1) src/autodiff — a minimal reverse-mode autodiff engine over a small
   dense-matrix tensor type. It needs at least:
     - Tensor: shape (rows x cols) of Double, plus a gradient slot
     - ops: add, sub, mul (scalar), matmul, transpose, tanh, sum, mean,
       sum-of-squares, scalar mul, reshape/flatten as needed
     - a tape: each op records its inputs and the local derivative
     - backward() that accumulates gradients back to the leaves
     - a leaf for the NOTEARS weight matrix W
   Keep it small and explicit; no generality beyond what the port needs.
   Note @linalg.Matrix is a plain (non-differentiable) matrix — you may reuse
   its algorithms but the autodiff Tensor needs its own storage.

2) src/nonlinear_notears — the port of causalnex/structure/pytorch/notears.py
   and nonlinear.py:
     - the MLP used by the nonlinear NOTEARS objective
       (see causalnex/structure/pytorch/nonlinear.py for the exact layer
       sizes, activation and initialisation),
     - `from_numpy(X, lambda, max_iter, h_tol, w_threshold, tabu_edges,
        tabu_parent_nodes, tabu_child_nodes)` and `from_pandas(...)`,
     - the objective  loss = 0.5/n * ||X - g(X, W)||_F^2 + lambda * h(W)
       with  h(W) = trace(expm(W*W)) - d,
     - the dual-ascent loop (rho, alpha, h, h_new) exactly as in
       causalnex/structure/notears.py,
     - the gradient obtained through the autodiff engine,
     - the error conditions the Python tests assert (empty data, non-numeric
       data, the "failed to converge" warning path, the tabu arguments).
   @optim.lbfgsb is the optimiser to use, with the gradient coming from the
   autodiff engine.

3) src/dagsklearn — the port of causalnex/structure/pytorch/sklearn/:
   DAGClassifier and DAGRegressor, which fit a DAG structure by optimising a
   logistic / linear likelihood with gradient descent. Read the Python
   `_base.py`, `clf.py`, `reg.py` carefully and reproduce their public API:
   fit, predict, predict_proba, score, get_params, set_params, and the
   `edges` / `features` attributes.

USE PYTHON AS THE ORACLE:
  $py = 'C:\Users\hp\miniconda3\envs\cnref\python.exe'
  Set-Location 'D:\src\MiniMax\Projects\CausalInference\causalnex'
  & $py -c "from causalnex.structure.pytorch.notears import from_pandas; ..."
The reference env has ONE pre-existing failure
(tests/structure/data_generators/test_core.py::TestNonlinearGenerator::test_run)
which is unrelated.

ON RANDOMNESS: torch initialises the MLP weights randomly. The Python test
tests/structure/test_pytorch_notears.py asserts the LEARNED STRUCTURE for a
fixed small dataset — that structure is stable across random initialisations
for that dataset (that is why the Python test can assert it). Your port must
be deterministic for a given seed; assert the same learned structure. If a
specific numeric weight is asserted, take it from the reference run and
report the seed dependence honestly.

ACCEPTANCE:
 - the three packages build with zero errors and zero warnings;
 - the ported tests pass and assert the same expectations as the Python
   tests;
 - public API names mirror the Python names.

REPORT BACK (max 500 words): files created, public API per package, test
counts, concrete agreement evidence (the learned edge set in Python vs
MoonBit), and anything not reproducible.
