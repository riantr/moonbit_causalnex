# Port overview — `causalnex` → MoonBit

This document describes how the Python library
[`causalnex`](https://github.com/quantumblacklabs/causalnex) is reproduced in
MoonBit, what the acceptance criteria are, and where the port deliberately
differs from the original.

## 1. What "reproducing the results" means

The specification is the Python test suite in
`D:\src\MiniMax\Projects\CausalInference\causalnex\tests`. For every test file
of that suite there is a MoonBit package that carries a `<name>_test.mbt`
asserting **the same expectations** — the same learned structures, the same
conditional probability tables, the same metrics, the same error messages.

The reference environment is the authority for every expected value. It is a
dedicated conda environment with the versions `causalnex` pins:

```powershell
$py = 'C:\Users\hp\miniconda3\envs\cnref\python.exe'
Set-Location 'D:\src\MiniMax\Projects\CausalInference\causalnex'
& $py -m pytest tests -q -o addopts="" --tb=line -p no:cacheprovider
# 1 failed, 1338 passed
```

The single failure is `tests/structure/data_generators/test_core.py::TestNonlinearGenerator::test_run`,
which fails in the reference environment itself: it asserts a torch value that
drifted with the torch version. It is a property of the upstream test, not of
the port, and is not chased.

## 2. Two verification layers

**Layer 1 — ported unit tests.** Each package asserts the expected values
computed by the Python reference. The expected values are embedded in the test
files, together with a comment naming the Python call that produced them. This
is the primary acceptance criterion.

**Layer 2 — a cross-language harness.** `verify/reference.py` runs the real
Python implementation and prints a canonical `key=value` listing;
`cmd/verify/main.mbt` prints the same listing from the MoonBit port;
`verify/compare.py` diffs the two.

```powershell
cd D:\src\MiniMax\Projects\CausalInference\moonbit_causalnex
python verify\compare.py --cases structure_model notears_linear notears_lasso
```

The harness is not a duplicate of the unit tests. It has already caught two
real bugs that the unit tests did not cover:

* `DataFrame::assign` truncated the data to zero rows when the first column was
  assigned to an empty frame, which made NOTEARS report *"Input data X is
  empty"*.
* `StructureModel::weakly_connected_components` pushed the predecessors into
  the array returned by `successors`, i.e. into the graph's own adjacency list,
  which silently grew the children of a node.

Both sides are fed the *same* deterministic data, so the comparison is a real
cross-implementation check and not a replay of recorded numbers.

**Layer 3 — a fidelity report for the non-convex learners.** The two
implementations of `NOTEARS` and `DYNOTEARS` solve the same non-convex
problem with a different L-BFGS-B, so they stop on slightly different points
of the same optimum. `verify/dynotears_fidelity.py` quantifies that
difference for the three fixtures of the upstream test suite:

```powershell
cd D:\src\MiniMax\Projects\CausalInference\moonbit_causalnex
moon run --target native cmd/verify -- dynotears_dump > _dump.txt
python verify\dynotears_fidelity.py _dump.txt
```

It reports, per fixture, the edges that only one side found and the largest
absolute and relative deviation of the significant edges.

The fixture data comes from the upstream `tests/conftest.py`, and it is
*read* there, not run: `verify/upstream_fixtures.py` parses the file with
`ast` and lifts the literal arrays out of it, so the harness never executes
upstream code. The numbers are byte-identical to the ones the upstream
fixtures produce.

The deviations are not a defect that can be removed: the objective of
`NOTEARS` and `DYNOTEARS` is not convex, and the two implementations follow
different trajectories through it. The *structure* the port learns is the
ground truth, and the weights of the significant edges agree with the Python
implementation to about one percent, but a handful of edges that sit near the
threshold move by more. The Python implementation is not immune to this
either: computing its loss from the sum of squares instead of from the squared
Frobenius norm already moves the edge `4_lag0 -> 2_lag0` of the `p1` fixture
by 0.0041.

## 3. Package map

| Python module | MoonBit package | notes |
| --- | --- | --- |
| `causalnex.structure.structuremodel` | `src/graph` | `StructureModel`, `EdgeOrigin` |
| `causalnex.structure.notears` | `src/notears` | linear NOTEARS, lasso variant |
| `causalnex.structure.dynotears` | `src/dynotears` | dynamic NOTEARS |
| `causalnex.structure.transformers` | `src/transformers` | `DynamicDataTransformer` |
| `causalnex.structure.categorical_variable_mapper` | `src/cvm` | schema → features |
| `causalnex.structure.data_generators` | `src/datagen` | linear, binary, count, categorical |
| `causalnex.structure.pytorch.dist_type` | `src/disttype` | conditional distributions |
| `causalnex.structure.pytorch.nonlinear` | `src/nonlinear_notears` | `LocallyConnected` |
| `causalnex.structure.pytorch.notears` | `src/nonlinear_notears` | torch NOTEARS |
| `causalnex.structure.pytorch.sklearn` | `src/dagsklearn` | `DAGClassifier`, `DAGRegressor` |
| `causalnex.discretiser` | `src/discretiser` | uniform, quantile, MDLP strategies |
| `causalnex.network` | `src/network`, `src/cpd` | `BayesianNetwork`, CPD tables |
| `causalnex.network.sklearn` | `src/network` | `BayesianNetworkClassifier` |
| `causalnex.inference` | `src/inference` | `InferenceEngine` (join tree) |
| `causalnex.ebaybbn` | `src/ebaybbn` | BBN factors and join tree |
| `causalnex.estimator.em` | `src/estimator` | `EMSingleLatentVariable` |
| `causalnex.evaluation` | `src/evaluation` | `roc_auc`, `classification_report` |
| `causalnex.plots` | `src/plots` | `plot_structure` |
| — (new) | `src/util`, `src/data`, `src/linalg`, `src/optim` | the numeric foundation |
| — (new) | `src/dtree`, `src/mdlp`, `src/autodiff` | scikit-learn tree, MDLP, autodiff |

The four foundation packages replace the Python stack the original depends on:
pandas (`src/data`), numpy/scipy linear algebra (`src/linalg`),
`scipy.optimize.minimize(method="L-BFGS-B")` (`src/optim`) and networkx
(`src/graph`). `docs/FOUNDATION_API.md` is their contract.

## 4. Deliberate deviations

| Topic | Python | MoonBit port | Why |
| --- | --- | --- | --- |
| Random numbers | `numpy.random.RandomState` (MT19937) | ChaCha8 in `src/datagen`, MT19937 in `src/dtree` | The data generators only need a reproducible stream, and the task allows causalnex's own upstream data as input. The decision tree, whose output depends on the exact random stream, reproduces numpy's MT19937 so that the tree matches scikit-learn node for node. |
| `from_numpy_lasso` bounds | `(0, None)` | `(0, 1e30)` | The MoonBit optimiser offers `Bound::range`, i.e. a two sided box. `1e30` is far outside any reachable weight, so the bound is equivalent. |
| Unknown edge origin | `ValueError` | falls back to `Unknown`, `EdgeOrigin::is_valid` reports the problem | MoonBit has no exceptions in this code path. |
| NOTEARS / DYNOTEARS weights | scipy's L-BFGS-B defaults, `ftol=2.220446049250313e-09` and `gtol=1e-5` | the same thresholds | The Python implementation calls `scipy.optimize.minimize(method="L-BFGS-B")` without any `options`, so those are the thresholds its output is produced with. The port uses them too, which makes it reproduce the *output of the Python implementation* rather than a more converged optimum: the largest relative deviation is 0.52 % for `from_numpy` and 0.09 % for `from_numpy_lasso`. The fully converged Python optimum (`ftol=0`, `gtol=1e-12`) is kept as a secondary reference; it is at most 1.2 % away. An earlier version of the port used `ftol=0` and `gtol=1e-8`, which made the whole test suite more than five times slower without improving the agreement. |
| DYNOTEARS weights | the same scipy thresholds | `ftol=0` and `gtol=1e-8` | Here the trade-off is the other way round than in `NOTEARS`. The dual ascent loop of `DYNOTEARS` calls the inner solve again for every value of `rho`, and the *stopping point* of the inner solve decides the whole trajectory. Measured over the three fixtures of the upstream test suite, the tighter thresholds agree with the Python implementation three to thirteen times better than scipy's own ones, so the port uses them. The cost is the runtime: the `DYNOTEARS` suite takes about twenty minutes. |
| `DataFrame` dtype system | pandas dtypes | `Value` variant (null / bool / int / float / str) | Only the dtype distinctions causalnex actually uses are modelled. |

## 5. Numerical fidelity notes

`src/optim/lbfgsb.mbt` is a *simplified* limited-memory BFGS with box
constraints, not a transliteration of the Fortran `L-BFGS-B` that scipy calls.
The two therefore follow different trajectories through the non-convex NOTEARS
objective, and they can stop on slightly different points of the same optimum.
Three consequences:

* The **structure** is compared exactly, like the upstream Python tests do. It
  is robust: every edge of the ground truth is recovered and no spurious edge
  appears.
* The **weights** are compared with a relative tolerance. The tolerance that is
  actually asserted is 1 % for `from_numpy` and 0.5 % for `from_numpy_lasso`
  against the output of the Python implementation; the observed deviations are
  0.52 % and 0.09 %.
* The **stopping criteria** are scipy's, so the two implementations agree on
  *when* to stop as well as *where* to stop. See the NOTEARS row of section 4.

The `moon test --target native` suite runs every package's test targets, so a
single slow package slows the whole suite down. This is why the optimiser
tolerances matter for the runtime as well as for the agreement: with the old
`ftol=0` the suite did not finish within ten minutes, with scipy's thresholds it
takes about two.

The target matters for the runtime too. `moon test` without `--target` repeats
the same 508 cases on all five backends, and the interpreted ones are two to
three times slower on the float heavy optimisation packages: the
`src/dynotears` case `from_numpy_dynamic_learns_the_expected_structure_p1`
takes 56 s natively and 114 s under `wasm`. The acceptance gate is
`moon test --target native`.

### 5.1 The summation order is part of the contract

The `DYNOTEARS` objective carries a factor `1/n`, so the loss of a data set
that is stacked with itself is *the same* as the loss of the single data set.
The Python implementation keeps that invariance down to the last bit, and the
upstream test `test_list_of_dfs_as_input` relies on it: learning from a list
of two data frames must give exactly the same structure as learning from one.

That only works if the summation order is such that a duplicated range sums to
exactly twice the single range, and if the objective does not make a round
trip through a square root. A plain left-to-right accumulation does not have
the first property, and `np.square(np.linalg.norm(residual))` does not have
the second one, because a square root and a square do not undo each other
exactly. The rounding noise — of the order of `1e-16` — does not show up as a
small numerical difference: it sends the optimiser down a different path, and
the port learns a *different structure* than the Python implementation.

`src/linalg/matrix.mbt` therefore

* accumulates the dot products and the sums of squares with a midpoint
  bisection, the order that numpy's BLAS uses, so that a duplicated range
  sums to exactly twice the single range, and
* exposes `Matrix::sum_of_squares`, which `src/dynotears` uses in place of
  squaring the Frobenius norm.

The regression test `a matrix stacked with itself gives exactly twice the
product` in `src/linalg/linalg_test.mbt` pins the property down.

### 5.2 Two bugs that the port's own tests did not catch

Both were found while porting `DYNOTEARS` and are now covered by tests:

* `lbfgsb` did not recompute the directional derivative after it fell back to
  steepest descent, so the Armijo condition could accept a step that
  *increased* the objective.
* `least_squares` summed over `a.n_cols()` where it had to sum over
  `at.n_cols()`, so it only ever solved the square case correctly: the fit of
  `[[1], [1], [1]]` against `[1, 3, 5]` returned `1/3` instead of `3`.

Two of the expectations in `src/linalg/linalg_test.mbt` were wrong as well and
were corrected against numpy: `identity_minus` returns `[[0, -2], [-3, -3]]`
and the infinity norm of `[[1, 2], [3, 4]]` is `7`, not `4`.

### 5.3 The memory safety runs

The port is pure MoonBit, so the runtime bounds checks every array access and
the garbage collector owns every allocation. The memory that a sanitizer can
see is the raw memory of the C interop, and the language has no compiler
instrumentation pass that could insert a check into the port's own code.

Two dynamic runs therefore cover what is there, both with a negative control
that has to fire:

* `qa/memsafety` builds a WASM artefact that links the AddressSanitizer
  runtime of `riantr/LunaSanitizer`, runs the shipped algorithms on the
  shipped fixtures under it, writes every serialised byte into a sanitizer
  owned buffer and reads it back through the checked accessors, and then
  provokes an out-of-bounds write, a use after free and a leak. The artefact
  is clean and catches all three.
* `qa/memsafety/run_native_asan.ps1` builds the whole test suite with the
  native AddressSanitizer — through the `CL` environment variable, which
  `cl.exe` reads for the compile step and for the link step — after checking
  that a C program with a deliberate heap overflow is reported by the same
  toolchain. The instrumented run of a single package is clean; the run of the
  whole suite was still in progress when this record was written.

`docs/QA_REPORT.md` records the numbers and the limits of both.

## 6. Ground rules for contributors

1. The Python tree is **read only**. It is the specification. Only the
   *installed* dependency environment may be patched (that is how the
   `mdlp-discretization` extension and the `pgmpy` 1.x rename shim were
   handled).
2. `moon build` must be **completely clean** — warnings are errors.
3. `import` blocks and `pkgtype` live in `moon.pkg`, never in a `.mbt` file.
4. One package per directory, one `moon.pkg` per package.
5. Public names mirror the Python names wherever that is practical.
6. A new package needs a test file that asserts the *Python* expected values,
   not the values the implementation happens to produce.
