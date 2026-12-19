# moonbit_causalnex - Causal Inference in MoonBit

[![CI](https://github.com/riantr/moonbit_causalnex/actions/workflows/check.yml/badge.svg)](https://github.com/riantr/moonbit_causalnex/actions/workflows/check.yml)

A pure-MoonBit port of QuantumBlack Labs'
[`causalnex`](https://github.com/quantumblacklabs/causalnex) Python package
(Apache-2.0): structure learning, Bayesian networks, probabilistic inference,
discretisation, data transformers, causal data generators, evaluation metrics
and a command line interface.

The port targets library authors and tool developers who need causal discovery
or probabilistic graphical models inside the MoonBit ecosystem. It ships as one
module, `riantr/moonbit_causalnex`, with **26 library packages**, **2 command
packages** and **549 test cases**. The Python test suite in the upstream tree
is the specification: every ported package carries a `<name>_test.mbt` that
asserts the same expectations as the corresponding Python test file. Where the
Python implementation is stochastic, the port is deterministic for a given
seed and may reuse causalnex's own upstream data as the input.

> **Status**: Apache-2.0, pure MoonBit, `0.1.2`. The acceptance gate is
> `moon test --target native`; `Development status` below states what is
> verified against upstream and what is **not** claimed.

## Features

- ✅ **Structure learning** — linear `NOTEARS` (`from_numpy`, `from_pandas`),
  the lasso variants, tabu edge/node constraints, dynamic `DYNOTEARS`
  (`from_numpy_dynamic`, `from_pandas_dynamic`), nonlinear `NOTEARS` on a
  pure-MoonBit reverse-mode autodiff tensor implementation, and the
  scikit-learn style `DAGRegressor` / `DAGClassifier`.
- ✅ **Bayesian networks and inference** — `BayesianNetwork`, `TabularCPD`,
  MLE and Bayesian CPD estimators, `InferenceEngine` with marginals, evidence
  queries and do-interventions, plus the `ebaybbn` factor and join-tree
  machinery.
- ✅ **Data pipeline** — `Value` / `Series` / `DataFrame` (pandas ports),
  CSV and JSON interchange (`src/io`), `DynamicDataTransformer`, the
  `Discretiser` strategies (`uniform`, `quantile`, `outlier`, `fixed`,
  `percentiles`) with supervised tree and MDLP discretisers, the CART
  decision tree, `VariableFeatureMapper`, the five `disttype`
  distributions, and the linear/nonlinear/count/categorical/dynamic data
  generators.
- ✅ **Command line interface** — `cmd/causalnex` exposes `learn`, `infer`,
  `discretise` and `generate` over CSV files and writes structures as JSON;
  `cmd/verify` prints the canonical listing used by the cross-language
  harness. Exit codes are `0` on success, `1` on failure and `2` on a usage
  error.
- ✅ **Cross-language verification** — `verify/compare.py` runs the Python
  implementation and the MoonBit port on the same deterministic inputs and
  diffs the listings case by case (8 of 8 cases match);
  `verify/dynotears_fidelity.py` quantifies the non-convex `DYNOTEARS`
  weight agreement.
- ✅ **Memory safety** — `qa/memsafety` builds a sanitizer WASM artefact that
  runs the shipped algorithms under the AddressSanitizer of
  `riantr/LunaSanitizer` (zero findings, all three negative controls
  detected), and an instrumented native run recorded 545 of 545 tests passing
  with zero AddressSanitizer reports at that tree; see `Not covered, so not
  claimed` for the four regression tests added afterwards.
- ✅ **Small dependency surface** — the published module imports only
  `moonbitlang/core` and `moonbitlang/x@0.5.5` (the file system helpers used
  by `src/io` and `src/cli`). No NumPy, pandas, SciPy, pgmpy, scikit-learn or
  torch runtime is required.
- ✅ **Deterministic generators** — the data generators use ChaCha8 seeded by
  `seed`; the decision tree and the EM estimator reproduce numpy's MT19937
  where the upstream output depends on the exact random stream.

## Scope

What this package covers, and what a reader must not take it for.

| Area | Current scope |
|---|---|
| Structure learning | NOTEARS, lasso NOTEARS, DYNOTEARS and nonlinear NOTEARS, plus the DAG regressor/classifier wrappers. The learned structure is compared exactly; the weights are non-convex and agree within a recorded tolerance (see **Numerical fidelity of the non-convex learners**). |
| Probabilistic models | Bayesian networks with tabular CPDs, CPD estimators, inference queries and do-interventions, EM with a single latent variable, and evaluation metrics. Every distinct value of a column is a state, so continuous columns have to be discretised first. |
| Data preparation | Data frames, CSV/JSON interchange, dynamic lag transformers, discretisers, MDLP, CART tree, categorical variable mapping and distribution types. |
| Command line | CSV in, CSV/JSON/standard output out: `learn`, `infer`, `discretise`, `generate`; the cross-language dump is `cmd/verify`. |
| Verification | Native acceptance gate, ported unit tests, the Python cross-language harness and the two memory-safety runs. See **Verification** and **Development status**. |
| Not included | No production-load testing and no speed comparison against upstream; no dependency-vulnerability scan; the sanitizer cannot see the interior of MoonBit arrays; CI gates only the `native` target. |

## Installation

**Verified on `moon 0.1.20261207` (`moonc v1.0.0-rc2+ca74ebe6d`).** The CI
workflows pin that toolchain (`1.0.0-rc2+ca74ebe6d`), so the checks in this
repository run on the compiler whose native target the tests were validated
on.

**`git` is the other prerequisite.** Moon resolves the package registry by
cloning it with git, so a machine without `git` cannot fetch the registry at
all and `moon add` fails before resolving anything.

```bash
moon add riantr/moonbit_causalnex
```

Then reference it from `moon.mod`:

```moonbit nocheck
///|
import {
  "riantr/moonbit_causalnex@0.1.2",
}
```

The library packages live under the module's `src/` directory. Import the
ones a package uses in its `moon.pkg`:

```moonbit nocheck
import {
  "riantr/moonbit_causalnex/src/datagen",
  "riantr/moonbit_causalnex/src/graph",
  "riantr/moonbit_causalnex/src/notears",
}
```

## Quick Start

Run these from the **repository root** — the directory holding `moon.mod`.
`moon test --target native` works from either directory, while
`moon run --target native cmd/causalnex` and `python verify\compare.py` are
repo-root paths.

```console
$ moon run --target native cmd/causalnex -- --help
Usage: causalnex [options] [command]

MoonBit port of the causalnex causal inference library

Commands:
  learn       Learn a causal structure from a CSV file.
  infer       Query or intervene on a learned structure.
  discretise  Discretise the continuous columns of a CSV file.
  generate    Generate synthetic causal data.
  help        Show this message and exit.

Options:
  -h, --help     Show help information.
  -V, --version  Show version information.
```

A minimal library flow — generate a linear structural causal model, then
learn its structure from the samples:

```moonbit
// inside a function body
let sm = @graph.StructureModel::from_edges(
  [("x", "y"), ("y", "z")],
  @graph.EdgeOrigin::Expert,
)
match @datagen.generate_continuous_data(sm, 200, seed=7) {
  Ok(samples) =>
    match @notears.from_numpy(samples, w_threshold=0.3) {
      Ok(learned) => {
        for edge in learned.edges() {
          println(edge.0 + " -> " + edge.1)
        }
      }
      Err(message) => println(message)
    }
  Err(message) => println(message)
}
```

`moon test --target native --deny-warn` prints the suite total quoted in
**Development status**; `moon run --target native cmd/causalnex -- generate
--rows 100 --cols 5 --seed 0` writes a CSV file, and `learn` and `infer`
consume it.

## Packages

26 library packages under `src/`, plus two command packages. The last column
names the upstream module each package is ported from.

| Package | Ported from | Main entry points |
|---|---|---|
| root (`riantr/moonbit_causalnex`) | — (facade) | `structure_model`, `structure_model_with_origin`, `dataframe_from_strings`, `identity_matrix`, `minimize`, `plot_structure` |
| `src/util` | — (new) | `zeros`, `zeros_int`, `iota`, `range`, `sum`, `mean`, `filled` |
| `src/data` | pandas | `Value`, `Series`, `DataFrame` |
| `src/linalg` | numpy / scipy | `Matrix`, `matrix_exp`, `matrix_inverse`, `matrix_solve`, `least_squares`, `symmetric_eigen` |
| `src/optim` | `scipy.optimize.minimize(method="L-BFGS-B")` | `Bound`, `OptResult`, `lbfgsb` |
| `src/graph` | `causalnex.structure.structuremodel` (networkx.DiGraph) | `StructureModel`, `EdgeOrigin`, `Edge` |
| `src/notears` | `causalnex.structure.notears` | `from_numpy`, `from_numpy_lasso`, `from_pandas`, `from_pandas_lasso` |
| `src/dynotears` | `causalnex.structure.dynotears` | `from_numpy_dynamic`, `from_pandas_dynamic` |
| `src/nonlinear_notears` | `causalnex.structure.pytorch.nonlinear`, `causalnex.structure.pytorch.notears` | `from_numpy`, `from_pandas`, `NotearsMLP`, `LocallyConnected` |
| `src/autodiff` | torch (new) | reverse-mode autodiff on tensors |
| `src/dagsklearn` | `causalnex.structure.pytorch.sklearn` | `DAGRegressor`, `DAGClassifier`, `DAGParams` |
| `src/transformers` | `causalnex.structure.transformers` | `TimeSeries`, `DynamicDataTransformer` |
| `src/disttype` | `causalnex.structure.pytorch.dist_type` | `DistType`, `select_columns` |
| `src/cvm` | `causalnex.structure.categorical_variable_mapper` | `VariableFeatureMapper`, `validate_schema` |
| `src/datagen` | `causalnex.structure.data_generators` | `generate_structure`, `generate_continuous_data`, `generate_binary_data`, `generate_count_dataframe`, `generate_categorical_dataframe`, `generate_dataframe_dynamic`, `Rng`, `Kernel` |
| `src/discretiser` | `causalnex.discretiser` | `Discretiser`, `DecisionTreeSupervisedDiscretiserMethod`, `MDLPSupervisedDiscretiserMethod` |
| `src/mdlp` | `mdlp-discretization` (new) | `MDLP` |
| `src/dtree` | scikit-learn CART (new) | decision tree training and prediction, MT19937 random state |
| `src/network` | `causalnex.network` | `BayesianNetwork`, `predict`, `predict_probability` |
| `src/cpd` | pgmpy | `TabularCPD`, `CpdTable`, `estimate_cpd_mle`, `estimate_cpd_bayesian` |
| `src/inference` | `causalnex.inference` | `InferenceEngine`, `NodeCpd` |
| `src/ebaybbn` | `causalnex.ebaybbn` | `BBN`, `Factor`, `Potential`, `build_bbn` |
| `src/estimator` | `causalnex.estimator.em` | `EMSingleLatentVariable`, `BoxConstraints` |
| `src/evaluation` | `causalnex.evaluation` | `roc_curve`, `auc`, `precision_recall_fscore_support`, `ClassificationReport` |
| `src/plots` | `causalnex.plots` | `plot_structure`, `PlotGraph` |
| `src/io` | — (new) | `parse_csv`, `render_csv`, `read_csv`, `write_csv`, `structure_to_json`, `structure_from_json` |
| `src/cli` | — (new) | `run`, `VERSION`, `EXIT_OK`, `EXIT_FAILURE`, `EXIT_USAGE` |
| `cmd/causalnex` | — (new) | user facing executable |
| `cmd/verify` | — (new) | cross-language verification executable |

## API reference

The public names mirror the Python names where practical. The complete
signatures of the foundation packages are in `docs/FOUNDATION_API.md`; the
summary below names the entry points a caller reaches for first.

### Structure models and learning

`StructureModel` is the port of `causalnex.structure.StructureModel` (a
`networkx.DiGraph` subclass). It exposes `new`, `from_edges`,
`from_weighted_edges`, `add_node`, `add_nodes_from`, `add_edge`,
`add_weighted_edge`, `edges`, `weighted_edges`, `get_edge`, `edge_origin`,
`edge_weight`, `remove_edge`, `successors`, `predecessors`, `parents`,
`children`, `in_degree`, `out_degree`, `edges_with_origin`,
`remove_edges_below_threshold`, `weakly_connected_components`,
`is_directed_acyclic_graph`, `find_cycle`, `topological_sort`, `subgraph`,
`copy`, `get_largest_subgraph`, `get_target_subgraph`, `threshold_till_dag`,
`get_markov_blanket` and `equals`.

Learning functions return `Result[StructureModel, String]`:

| Entry point | Input |
|---|---|
| `@notears.from_numpy(x, max_iter?, h_tol?, w_threshold?, tabu_edges?, tabu_parent_nodes?, tabu_child_nodes?)` | row-oriented `Array[Array[Double]]`; nodes are named `"0" .. "d-1"` |
| `@notears.from_numpy_lasso(x, beta, max_iter?, h_tol?, w_threshold?, ...)` | same, with an l1 penalty |
| `@notears.from_pandas(df, ...)` / `from_pandas_lasso(df, beta, ...)` | `@data.DataFrame`; nodes carry the column names |
| `from_numpy_with_status` / `from_numpy_lasso_with_status` | also report whether the optimisation converged |
| `@dynotears.from_numpy_dynamic(x, xlags, lambda_w?, lambda_a?, max_iter?, h_tol?, w_threshold?, ...)` | current matrix `x` and lagged matrix `xlags` |
| `@dynotears.from_pandas_dynamic(series, p, ...)` | `Array[TimeSeries]` from `@transformers` |
| `@nonlinear_notears.from_numpy` / `from_pandas` | nonlinear NOTEARS with the `NotearsMLP` network |
| `@dagsklearn.DAGRegressor::new(params).fit(...)` / `DAGClassifier::new(params).fit(...)` | scikit-learn style wrappers configured by `DAGParams` |

`StructureModel::threshold_till_dag()` removes the weakest edges until the
structure is acyclic, and `EdgeOrigin` distinguishes `Unknown`, `Learned` and
`Expert` edges.

### Bayesian networks and inference

- `BayesianNetwork::new(structure)` validates that the structure is a single
  weakly connected component and acyclic, returning
  `Result[BayesianNetwork, BayesianNetworkError]`.
- `fit_node_states`, `fit_cpds` and `fit_node_states_and_cpds` learn the state
  sets and conditional probability tables from a `DataFrame`; `set_cpd`
  installs a table explicitly.
- `InferenceEngine::new(bn)` builds the join tree and exposes `marginals()`,
  `query(observations)`, `query_many(queries)`, `do_intervention(intervention)`
  and `do_intervention_with(...)`; `reset_do()` restores the pre-intervention
  network.
- `@ebaybbn` provides `Factor`, `Potential`, `BBN`, `build_bbn` and the join
  tree structures the engine is built on.

### Data, preprocessing and contents

- `DataFrame` has `new`, `from_columns`, `from_records`, `from_column`,
  `n_rows`, `n_cols`, `columns`, `get_column`, `assign`, `assign_series`,
  `select`, `drop`, `iloc`, `filter_mask`, `filter_rows`, `head`, `tail`,
  `row`, `to_records`, `to_matrix`, `numeric_columns`, `non_numeric_columns`,
  `sort_by_column`, `concat`, `equals` and `copy`.
- `Discretiser::new(method_name, num_buckets, outlier_percentile,
  numeric_split_points, percentile_split_points)` accepts the five
  strategies; `fit` learns split points from `Array[Double]` and
  `transform` / `fit_transform` return the binned values. The supervised
  variants `DecisionTreeSupervisedDiscretiserMethod` and
  `MDLPSupervisedDiscretiserMethod` take a frame plus a target column.
- `DynamicDataTransformer::new(p)` with `fit(TimeSeries)`,
  `transform(TimeSeries)` and `fit_transform(TimeSeries)` produces the lagged
  representation of a time series.
- `@io.parse_csv` / `render_csv` work on strings; `read_csv` / `write_csv`
  take paths and raise `IoError`. `structure_to_json` /
  `structure_from_json` round-trip the structure model's nodes, edges and
  weights.
- `@evaluation` exports `roc_curve`, `auc`,
  `precision_recall_fscore_support` (with `Average::PerClass`, `Micro`,
  `Macro`, `Weighted`) and `ClassificationReport` with `get`, `keys`, `items`
  and `accuracy`.
- `@datagen.generate_structure(num_nodes, degree, graph_type?, w_min?,
  w_max?, seed?)` builds an Erdos-Renyi, Barabasi-Albert or full DAG;
  `generate_continuous_data`, `generate_binary_data`,
  `generate_count_dataframe`, `generate_categorical_dataframe` and
  `generate_dataframe_dynamic` sample from it. `kernel=Some(Kernel::rbf(1.0))`
  selects the Gaussian-process nonlinear generator.

## Command line interface

`cmd/causalnex` is the user facing tool. Every command reads a CSV file,
does one thing with it and writes the result to standard output or to a file.
The exit code is `0` on success, `1` when the command failed and `2` when the
arguments were wrong.

```powershell
moon run --target native cmd/causalnex -- --help
moon run --target native cmd/causalnex -- learn --input data.csv --output graph.json
moon run --target native cmd/causalnex -- infer --input data.csv --graph graph.json
moon run --target native cmd/causalnex -- discretise --input data.csv --method quantile
moon run --target native cmd/causalnex -- generate --rows 100 --cols 5 --seed 0
```

`learn` runs NOTEARS (linear, or lasso when `--lasso` is greater than zero)
over the numeric columns of the file, drops edges below `--threshold`
(default `0.3`) and writes the structure as JSON. `infer` fits the
conditional probability tables of that structure on the same file and reports
the marginals, optionally under evidence (`--evidence "A=state"`) or after an
intervention (`--intervene "A=state"`), and accepts `--query` to select the
reported variables. `discretise` bins the continuous columns with `uniform`,
`quantile`, `outlier`, `fixed` or `percentiles` (`--buckets` defaults to `4`,
`--outlier-percentile` to `0.05`) and `generate` writes synthetic causal data
to a CSV file.

A CSV file starts with a line of column names. A field may be wrapped in
double quotes, in which case a doubled quote is a literal quote and the field
may hold commas and newlines. The type of a cell is read from its text: an
empty field is null, `true` and `false` are booleans, a number is a number and
anything else is a string.

The conditional probability tables of the port are tabular, so every distinct
value of a column is a state of that node. A continuous column therefore has
one state per row; run `discretise` first to bin the columns.

## Development status

| Item | Value |
|---|---|
| Repository | `https://github.com/riantr/moonbit_causalnex` |
| Author | `riantr` |
| License | Apache-2.0 (port of upstream `causalnex`, Apache-2.0) |
| `moon.mod` version | **0.1.2** |
| Toolchain | `moon 0.1.20261207` (`454d7df`), `moonc v1.0.0-rc2+ca74ebe6d`; CI pins the same core version |
| Source layout | 26 library packages under `src/`, two command packages under `cmd/` |
| `.mbt` file count | **112** in the published module: **39** `*_test.mbt` files and **73** non-test files (71 under `src/`, 2 under `cmd/`) |
| Tests | **549** test cases; 26 packages with tests (the two command packages have none) |
| Acceptance gate | `moon test --target native --deny-warn` — **549 / 549** |
| Other targets | `moon test` without `--target` repeats the suite on `wasm`, `wasm-gc`, `js`, `native` and `llvm`; the interpreted backends are two to three times slower on the float-heavy optimisation packages, so the release gate is `native` |
| Python reference | 1338 passed and 1 failed in the pinned `cnref` environment; the failure is an upstream torch drift (`tests/structure/data_generators/test_core.py::TestNonlinearGenerator::test_run`) shown by the reference environment on its own |
| Python cross-checks | `verify/compare.py`: **8 / 8** cases match |
| `DYNOTEARS` weights | `verify/dynotears_fidelity.py`: p2 structure matches exactly; p1 and p3 differ by a few edges; largest weight deviation 0.025 on p1 and 0.34 on p3 |
| Memory safety | sanitizer WASM: zero findings and 3 / 3 negative controls detected; native AddressSanitizer: 545 / 545 tests at the recorded tree, zero reports |
| Static QA | `moonx riantr/moonbit_static_analysis@latest`: no actionable defect; `docs/QA_REPORT.md` records the analysis tools and their limits |

### Validated against upstream, not only against ourselves

**Layer 1 — ported unit tests.** Each package under `src/` carries a
`<name>_test.mbt` that asserts the expectations of the corresponding Python
test file: the same learned structures, conditional probability tables,
metrics and error messages. The expected values were computed in the pinned
reference environment (`cnref`: pgmpy 0.1.19, numpy 1.23.5, pandas 1.5.3,
scikit-learn 1.2) and are embedded next to the Python call that produced
them.

**Layer 2 — the cross-language harness.** `verify/reference.py` runs the real
Python implementation and prints a canonical `key=value` listing;
`cmd/verify` prints the same listing from the MoonBit port; and
`verify/compare.py` diffs the two:

```powershell
python verify\compare.py
```

The eight cases are `structure_model`, `notears_linear`, `notears_lasso`,
`network_fit_cpds`, `network_predict`, `inference_query`,
`inference_intervention` and `evaluation_roc_auc`; all 8 match. Both sides are
fed the same deterministic data, so the comparison is a real
cross-implementation check rather than a replay of recorded numbers. The
structure of a learned model is compared exactly, like the upstream tests;
weights are compared numerically with a relative tolerance of `1.5e-2`.

**Layer 3 — fidelity of the non-convex learners.** `NOTEARS` and
`DYNOTEARS` solve non-convex problems with two different L-BFGS-B
implementations, so they stop on slightly different points of the same
optimum. `verify/dynotears_fidelity.py` quantifies the difference on the
three fixtures of the upstream test suite:

```powershell
moon run --target native cmd/verify -- dynotears_dump > _dump.txt
python verify\dynotears_fidelity.py _dump.txt
```

It reports, per fixture, the edges that only one side found and the largest
absolute and relative deviation of the significant edges. The fixture data
comes from the upstream `tests/conftest.py`; `verify/upstream_fixtures.py`
reads the literal arrays out of that file with `ast` and never executes
upstream code. `verify/objective_sensitivity.py` shows that the Python
implementation itself is sensitive to the way the objective is written
(computing the loss from the sum of squares instead of the squared Frobenius
norm already moves the edge `4_lag0 -> 2_lag0` of the `p1` fixture by
0.0041), so a small weight deviation is a property of the objective, not a
port defect.

### Numerical fidelity of the non-convex learners

The two implementations solve the same problem but follow different
trajectories through it:

- The learned **structure** is the ground truth: every expected edge is
  recovered and no spurious edge appears, which is what the upstream tests
  assert.
- The **weights** of the significant edges agree with the Python
  implementation to about one percent; edges that sit near the threshold move
  by more. The assertions use a relative tolerance of 1 % for `from_numpy` and
  0.5 % for `from_numpy_lasso`; the observed deviations are 0.52 % and 0.09 %.
- `src/optim/lbfgsb.mbt` is a simplified box-constrained limited-memory BFGS
  rather than a transliteration of scipy's Fortran L-BFGS-B. For NOTEARS the
  port matches scipy's thresholds (`ftol = 2.220446049250313e-09`,
  `gtol = 1e-5`) so that it reproduces the Python output rather than a more
  converged optimum; for DYNOTEARS it uses tighter thresholds
  (`ftol = 0`, `gtol = 1e-8`), which agreed three to thirteen times better on
  the upstream fixtures.
- The summation order is part of the contract: `src/linalg/matrix.mbt`
  accumulates dot products and sums of squares with midpoint bisection and
  exposes `Matrix::sum_of_squares`, so that duplicating a data set sums to
  exactly twice the single range and `NOTEARS` / `DYNOTEARS` keep the
  invariance the upstream test `test_list_of_dfs_as_input` relies on.

### Not covered, so not claimed

- No production-load testing and no speed comparison against the Python
  implementation; every comparison here is a numerical-agreement comparison.
- The recorded native AddressSanitizer run covers the suite as it stood at
  that tree: 545 of 545 tests over 28 packages with zero reports. Four
  regression tests were added by the follow-up QA round (`src/datagen`,
  `src/disttype`, `src/transformers`), so "549 of 549 under AddressSanitizer"
  is **not** claimed.
- The AddressSanitizer sees the generated C of the port and the buffers the
  harness hands to it; it cannot see the interior of MoonBit arrays, which
  are checked by the runtime, and the prebuilt MoonBit runtime itself is not
  instrumented. `ASAN_OPTIONS=detect_stack_use_after_return=0` turns off
  stack-use-after-return detection in the native run because the sanitizer's
  fake stack could not commit its 8 MB on the machine.
- The QA runs are described in `docs/QA_REPORT.md`; the latest static
  analysis reports no actionable defect. The three LunaShield 0.4.17 findings
  (a trust-propagation false positive in `src/cli/run.mbt` and two
  unresolved-input reports on the public `src/io` entry points) were judged
  not to be actionable defects in this tree; that is not a claim that every
  path is sanitised.
- `moon test` without `--target` repeats the suite on all five backends, but
  the release gate and the recorded counts are the `native` target. CI runs
  `check`, `build` and `test --target native`.
- The Python cross-language harness and the two memory-safety scripts need
  external resources (`CAUSALNEX_ROOT`, `CAUSALNEX_PYTHON`, the `cnref` conda
  environment, Visual Studio's AddressSanitizer) and are not run by CI.
- CI does not compile the README code blocks; the Quick Start library snippet
  was checked with `moon check --target native --deny-warn` against this
  tree.

## Project layout

```
moonbit_causalnex/
  moon.mod                 <- module riantr/moonbit_causalnex 0.1.2 (readme = README.mbt.md)
  moon.pkg                 <- root facade package imports
  causalnex.mbt            <- root facade functions
  README.mbt.md            <- this document
  README.md                <- points at README.mbt.md (the file moon.mod declares)
  src/
    util/ data/ linalg/ optim/ graph/          <- numeric and graph foundation
    notears/ dynotears/ nonlinear_notears/     <- structure learning
    autodiff/ dagsklearn/                      <- tensor autodiff and sklearn wrappers
    network/ cpd/ inference/ ebaybbn/          <- Bayesian networks and join tree
    estimator/ evaluation/ plots/              <- EM, metrics and plot HTML
    transformers/ datagen/ disttype/ cvm/      <- data pipeline
    discretiser/ mdlp/ dtree/                  <- discretisation and CART
    io/ cli/                                   <- CSV/JSON interchange and CLI core
  cmd/
    causalnex/             <- user facing CLI
    verify/                <- canonical dump used by verify/compare.py
  verify/
    reference.py           <- Python side of the cross-language harness
    compare.py             <- runs both sides and diffs the listings
    dynotears_fidelity.py  <- fidelity report for DYNOTEARS weights
    objective_sensitivity.py
    upstream_fixtures.py   <- reads the upstream fixtures with ast
  docs/
    PORT_OVERVIEW.md       <- verification strategy and deliberate deviations
    FOUNDATION_API.md      <- contract of the foundation packages
    QA_REPORT.md           <- static analysis and memory-safety record
    PORT_SPEC_06_NONLINEAR.md
  qa/
    moon.work              <- the QA workspace (root + memsafety)
    memsafety/             <- sanitizer WASM artefact and native ASAN scripts
  .github/
    workflows/check.yml    <- CI on main/master and pull requests
    workflows/publish.yml  <- tag-triggered publish to Mooncakes and GitHub Releases
  AGENTS.md                <- repository conventions for contributors
```

## Dependency rule

- The published module depends only on `moonbitlang/core` and one official
  package, `moonbitlang/x@0.5.5` (imported by `src/io` and `src/cli` for file
  system access). Everything else — pandas, NumPy/SciPy, networkx, pgmpy,
  scikit-learn, torch and MDLP — is re-implemented in pure MoonBit inside this
  module.
- No third-party dependency may be added to the published module without a
  deliberate change to `moon.mod`.
- The QA workspace under `qa/` is a separate workspace and is never
  published: it links `riantr/LunaSanitizer@0.1.4` and resolves
  `moonbitlang/x` to 0.5.10 because the sanitizer depends on that version.
  `moon check --deny-warn` stays clean in both graphs.
- Every deliberate deviation from Python is listed in `docs/PORT_OVERVIEW.md`.

## Attribution

`moonbit_causalnex` is a port of
[`quantumblacklabs/causalnex`](https://github.com/quantumblacklabs/causalnex)
(QuantumBlack Labs, Apache-2.0). The port re-implements the same structure
learning, scoring, CPD estimation, Bayesian network and inference logic in
pure MoonBit and uses the upstream Python test suite as its specification.

### Differences from upstream `causalnex`

- Native MoonBit package layout, type system and test organization; the
  number of packages is not the upstream module layout (26 library packages
  under `src/` plus 2 commands).
- Independent foundation packages replace the Python stack: `src/data`
  (pandas), `src/linalg` (numpy/scipy), `src/optim`
  (`scipy.optimize.minimize(method="L-BFGS-B")`), `src/graph`
  (networkx.DiGraph), `src/dtree` (scikit-learn CART), `src/mdlp`
  (`mdlp-discretization`) and `src/autodiff` (torch).
- Random numbers: the data generators use ChaCha8 (`src/datagen`), while the
  decision tree and EM estimator reproduce numpy's MT19937 where matching
  scikit-learn depends on the exact stream. A seeded run is deterministic.
- `DataFrame` uses a `Value` variant (null / bool / int / 64-bit int / float /
  string) instead of pandas dtypes; only the distinctions `causalnex` uses
  are modelled.
- Error handling uses `Result` / `raise` where MoonBit cannot carry Python's
  exceptions on the same path. For example `EdgeOrigin::parse` falls back to
  `Unknown` and `EdgeOrigin::is_valid` reports the problem, and
  `StructureModel` validation returns errors instead of raising.
- The lasso bounds `(0, None)` become `(0, 1e30)` because the MoonBit
  optimiser takes a two-sided box; the bound is far outside any reachable
  weight.
- Additions that have no upstream counterpart: CSV/JSON interchange
  (`src/io`), the command line interface (`src/cli`, `cmd/causalnex`), the
  cross-language dump (`cmd/verify`) and the memory-safety harness under
  `qa/`.

## Development

```powershell
moon check --deny-warn   # every package, warnings are errors
moon build --deny-warn   # the root package and its dependencies
moon test --target native --deny-warn   # the acceptance gate, about twenty minutes
moon test --package src/dynotears --target native
moon run --target native cmd/causalnex -- --help
```

`moon build` only reaches the root package and the packages it depends on;
`moon check` is the command that covers every package, including the `cmd/`
executables. `moon test --package` resolves a short path fuzzily, so pass the
full coordinate (`riantr/moonbit_causalnex/src/notears`) when the exact
package matters. `-f` matches the **whole** test name, not a substring.

Run the MoonBit commands one at a time. Two `moon` builds or tests against
the same `_build` tree collide: the linker fails with `LNK1104` while the
other run holds the test executables open.

The memory-safety scripts are serialised by their own lock and refuse to
start while another `moon` builder is alive:

```powershell
powershell -File qa\memsafety\run_wasm_sanitizer.ps1
powershell -File qa\memsafety\run_native_asan.ps1
powershell -File qa\memsafety\aggregate_native_asan.ps1
```

The native run takes `-Resume`, `-Exclude` and `-Filter` (see `AGENTS.md`);
the instrumented suite runs one package per invocation and takes hours.

## Verification

```console
$ moon check --deny-warn
$ moon build --deny-warn
$ moon test --target native --deny-warn
Total tests: 549, passed: 549, failed: 0.
```

The cross-language comparison needs the upstream Python checkout and the
`cnref` interpreter. On another machine, point `CAUSALNEX_ROOT` at the
upstream checkout and `CAUSALNEX_PYTHON` at the reference interpreter:

```powershell
$env:CAUSALNEX_ROOT = 'D:\src\MiniMax\Projects\CausalInference\causalnex'
$env:CAUSALNEX_PYTHON = 'C:\Users\hp\miniconda3\envs\cnref\python.exe'
python verify\compare.py
```

The Python reference suite itself is run from the upstream tree:

```powershell
conda activate cnref
python -m pytest tests -q -o addopts=""
# 1 failed, 1338 passed
```

The single failure is `tests/structure/data_generators/test_core.py::TestNonlinearGenerator::test_run`,
which fails in the reference environment itself: it asserts a torch value that
drifted with the torch version, not a property of the port.

**What is not claimed.** No production-load testing has been done, no speed
claim is made over upstream's Python, and the recorded AddressSanitizer run
predates the four regression tests added in the QA follow-up. See
**Not covered, so not claimed** for the full list.

## License

Apache-2.0. The upstream package,
[`quantumblacklabs/causalnex`](https://github.com/quantumblacklabs/causalnex),
is Apache-2.0 as well; this port is Apache-2.0 and credits it (see
**Attribution** above).
