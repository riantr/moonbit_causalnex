# moonbit_causalnex

A MoonBit port of the Python library
[`causalnex`](https://github.com/quantumblacklabs/causalnex) (QuantumBlack
Labs, Apache-2.0).

The port reproduces the results asserted by the Python test suite in
`D:\src\MiniMax\Projects\CausalInference\causalnex\tests`. Where the Python
implementation is stochastic, the port is deterministic for a given seed and
may reuse causalnex's own upstream data as the input.

## Packages

| package | ported from |
| --- | --- |
| `src/util` | — (new) |
| `src/data` | pandas |
| `src/linalg` | numpy / scipy |
| `src/optim` | `scipy.optimize.minimize(method="L-BFGS-B")` |
| `src/graph` | `causalnex.structure.structuremodel` (networkx.DiGraph) |
| `src/network`, `src/cpd` | `causalnex.network` (pgmpy) |
| `src/inference` | `causalnex.inference` |
| `src/ebaybbn` | `causalnex.ebaybbn` |
| `src/estimator` | `causalnex.estimator.em` |
| `src/evaluation` | `causalnex.evaluation` |
| `src/notears` | `causalnex.structure.notears` |
| `src/dynotears` | `causalnex.structure.dynotears` |
| `src/nonlinear_notears` | `causalnex.structure.pytorch.nonlinear`, `...pytorch.notears` |
| `src/autodiff` | torch (new) |
| `src/dagsklearn` | `causalnex.structure.pytorch.sklearn` |
| `src/transformers` | `causalnex.structure.transformers` |
| `src/datagen` | `causalnex.structure.data_generators` |
| `src/disttype` | `causalnex.structure.pytorch.dist_type` |
| `src/cvm` | `causalnex.structure.categorical_variable_mapper` |
| `src/dtree` | scikit-learn (new) |
| `src/mdlp` | `mdlp-discretization` (new) |
| `src/discretiser` | `causalnex.discretiser` |
| `src/plots` | `causalnex.plots` |
| `src/io` | CSV and JSON interchange (new) |
| `src/cli` | the command line interface (new) |

## Building and testing

```powershell
moon build                 # warnings are errors
moon test --target native # every package's tests, about twenty minutes
moon test --package src/dynotears
```

`moon test` without `--target` runs all five backends and repeats the same
508 cases five times; `--target native` is the acceptance gate.

`moon build` only reaches the root package and its dependencies, so
`moon check --deny-warn` is the command that covers every package.

## Command line interface

`cmd/causalnex` is the user facing tool. Every command reads a CSV file, does
one thing with it and writes the result to the standard output or to a file.
The exit code is `0` on success, `1` when the command failed and `2` when the
arguments were wrong.

```powershell
moon run --target native cmd/causalnex -- --help
moon run --target native cmd/causalnex -- learn --input data.csv --output graph.json
moon run --target native cmd/causalnex -- infer --input data.csv --graph graph.json
moon run --target native cmd/causalnex -- discretise --input data.csv --method quantile
moon run --target native cmd/causalnex -- generate --rows 100 --cols 5 --seed 0
```

The `learn` command runs NOTEARS over the numeric columns of the file and
writes the structure as JSON. The `infer` command fits the conditional
probability tables of that structure on the same file and reports the
marginals, optionally under evidence (`--evidence "A=state"`) or after an
intervention (`--intervene "A=state"`).

The conditional probability tables of the port are tabular, so every distinct
value of a column is a state of that node. A continuous column therefore has
one state per row; run `discretise` first to bin the columns.

## Verifying against the Python implementation

`verify/reference.py` runs the original Python code and prints a canonical
listing, `cmd/verify` prints the same listing from the MoonBit port, and
`verify/compare.py` diffs the two.

```powershell
python verify\compare.py
```

`verify/dynotears_fidelity.py` quantifies how closely the port reproduces the
non-convex `DYNOTEARS` weights, and `verify/objective_sensitivity.py` shows
how sensitive the Python implementation itself is to the way the objective is
written.

The reference environment is a dedicated conda environment (`cnref`) that
carries the versions causalnex pins. See `AGENTS.md` for the details.

## Documentation

`docs/PORT_OVERVIEW.md` describes the verification strategy, the numerical
fidelity rules and every deliberate deviation from the Python implementation.
`docs/FOUNDATION_API.md` is the contract of the foundation packages.
