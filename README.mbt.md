# moonbit_causalnex

A MoonBit port of the Python library
[`causalnex`](https://github.com/quantumblacklabs/causalnex) (QuantumBlack
Labs, Apache-2.0).

The port reproduces the results asserted by the upstream Python test suite.
Where the Python implementation is stochastic, the port is deterministic for a
given seed and may reuse causalnex's own upstream data as the input.

## Status

| what | how it is verified |
| --- | --- |
| 545 test cases over 26 packages | `moon test --target native`, all green |
| parity with the Python implementation | `verify/compare.py` runs both sides and diffs them case by case: 8 of 8 cases match |
| the non-convex `DYNOTEARS` weights | `verify/dynotears_fidelity.py`: the structure of p2 matches exactly, p1 and p3 differ by a few edges, and the largest weight deviation is 0.025 on p1 and 0.34 on p3 |
| the Python reference itself | the pinned `cnref` environment gives 1338 passed and 1 failed; the failure is an upstream torch drift that the reference environment shows on its own |
| the sources under static analysis | `moonx riantr/moonbit_static_analysis@latest` reports no actionable defect; `docs/QA_REPORT.md` records what all four analysis tools found |
| the memory safety of the port | `qa/memsafety` builds a sanitizer WASM artefact that runs the shipped algorithms under the MoonBit AddressSanitizer: no finding, and the three negative controls that have to fire all fire. `qa/memsafety/run_native_asan.ps1` builds the test suite with the native AddressSanitizer: 545 of 545 tests pass with zero AddressSanitizer reports, and `docs/QA_REPORT.md` records the per-package table and the limits of the run |

Every deliberate deviation from the Python implementation is listed in
`docs/PORT_OVERVIEW.md`.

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
| `cmd/verify` | the cross language verification executable (new) |
| `cmd/causalnex` | the user facing command line tool (new) |

## Building and testing

```powershell
moon check --deny-warn   # every package, warnings are errors
moon build --deny-warn   # the root package and its dependencies
moon test --target native # every package's tests, about twenty minutes
moon test --package src/dynotears
```

`moon build` only reaches the root package and the packages it depends on, so
`moon check` is the command that covers every package, the `cmd/` executables
included.

`moon test` without `--target` runs all five backends (`wasm`, `wasm-gc`,
`js`, `native`, `llvm`) and repeats the same 545 cases five times. The
interpreted backends are two to three times slower on the float heavy
optimisation packages, so `--target native` is the acceptance gate.

## Memory safety

The port is pure MoonBit. The arrays are garbage collected and every access is
bounds checked by the runtime, so the only unsafe memory in the process is the
one the C interop touches. Two dynamic runs cover what is there, and both of
them carry a negative control, so that a clean result means something.

**The sanitizer WASM artefact.** `qa/memsafety` is a small MoonBit workspace with
one extra module that links the AddressSanitizer runtime of
`riantr/LunaSanitizer` and the library packages of this repository. Its
executable runs the shipped algorithms on the shipped fixtures under the
sanitizer, writes every byte the library serialises into a sanitizer owned
buffer and reads it back through the checked accessors, and then runs three
negative controls that the sanitizer has to catch: an out-of-bounds write, a
write to freed memory and a leak.

```powershell
powershell -File qa\memsafety\run_wasm_sanitizer.ps1
```

The artefact itself is a single WASM file of about 350 kB that runs on its own:

```powershell
moon build memsafety/cmd/main --target wasm --release   # from the qa directory
moonrun qa\_build\wasm\release\build\riantr\moonbit_causalnex-memsafety\cmd\main\main.wasm
```

**The native AddressSanitizer run.** The MoonBit native backend generates C and
hands it to the C compiler, so the instrumentation can be switched on for the
whole test suite:

```powershell
powershell -File qa\memsafety\run_native_asan.ps1
```

The script compiles a C program that writes one byte past the end of a heap
block and requires the AddressSanitizer to report it, then builds and runs the
test suite with the instrumentation and fails if the sanitizer reports
anything. The instrumented run of the whole suite is complete and clean: 545
of 545 tests pass over 28 packages with zero AddressSanitizer reports. The
script runs one package per invocation with the full package coordinate,
because `moon test --package` resolves a short path fuzzily; `docs/QA_REPORT.md`
section 5.2 has the per-package table.

Run it on its own: two MoonBit runs against the same `_build` tree collide,
and the second one fails to link the test executables.

The workspace lives outside the repository root on purpose: the published
module keeps no dependency on the sanitizer, and the release gate
(`moon check --deny-warn`, `moon test --target native`) is unchanged.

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

`learn` runs NOTEARS over the numeric columns of the file and writes the
structure as JSON. `infer` fits the conditional probability tables of that
structure on the same file and reports the marginals, optionally under
evidence (`--evidence "A=state"`) or after an intervention
(`--intervene "A=state"`). `discretise` bins the continuous columns and
`generate` writes synthetic causal data.

A CSV file starts with a line of column names. A field may be wrapped in
double quotes, in which case a doubled quote is a literal quote and the field
may hold commas and newlines. The type of a cell is read from its text: an
empty field is null, `true` and `false` are booleans, a number is a number and
anything else is a string.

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

Both the upstream Python tree and that interpreter live outside this
repository, so their locations are machine specific. Set `CAUSALNEX_ROOT` to
the upstream checkout and `CAUSALNEX_PYTHON` to the reference interpreter to
run the harness on another machine.

## Documentation

`docs/PORT_OVERVIEW.md` describes the verification strategy, the numerical
fidelity rules and every deliberate deviation from the Python implementation.
`docs/FOUNDATION_API.md` is the contract of the foundation packages.
`docs/QA_REPORT.md` records the results of the four static analysis tools
that were run against this repository.
