# AGENTS.md — moonbit_causalnex

MoonBit port of the Python library
[`causalnex`](https://github.com/quantumblacklabs/causalnex) (QuantumBlack
Labs, Apache-2.0).

## Goal

Reproduce, in MoonBit, the results asserted by the Python test suite in
`D:\src\MiniMax\Projects\CausalInference\causalnex\tests`. Where the Python
implementation is stochastic, the port must be deterministic for a given seed
and may reuse causalnex's own upstream data as the input.

## Layout

| path | contents | ported from |
| --- | --- | --- |
| `src/util` | tiny array helpers | — (new) |
| `src/data` | `Value`, `Series`, `DataFrame` | pandas |
| `src/linalg` | `Matrix`, `matrix_exp`, `matrix_inverse`, `matrix_solve`, `least_squares`, `symmetric_eigen` | numpy / scipy |
| `src/optim` | `lbfgsb` (L-BFGS-B with box constraints) | `scipy.optimize.minimize(method="L-BFGS-B")` |
| `src/graph` | `StructureModel`, `EdgeOrigin`, `Edge` | `causalnex.structure.structuremodel` (networkx.DiGraph) |
| `src/network` | `BayesianNetwork` | `causalnex.network.network` |
| `src/cpd` | `TabularCPD`, estimators | pgmpy |
| `src/inference` | `InferenceEngine` | `causalnex.inference.inference` |
| `src/ebaybbn` | BBN + join tree | `causalnex.ebaybbn` |
| `src/notears` | NOTEARS structure learning | `causalnex.structure.notears` |
| `src/transformers` | data transformers | `causalnex.structure.transformers` |
| `src/datagen` | causal data generators | `causalnex.structure.data_generators` |
| `src/disttype` | conditional distributions | `causalnex.structure.pytorch.dist_type` |
| `src/cvm` | categorical variable mapper | `causalnex.structure.categorical_variable_mapper` |
| `src/dtree` | CART decision tree | sklearn (new) |
| `src/mdlp` | MDLP discretisation | `mdlp-discretization` (new) |
| `src/discretiser` | `Discretiser` strategies | `causalnex.discretiser` |
| `src/evaluation` | `roc_auc`, `classification_report` | `causalnex.evaluation` |
| `src/estimator` | `EMSingleLatentVariable` | `causalnex.estimator.em` |
| `src/plots` | `plot_structure` | `causalnex.plots` |
| `src/dynotears` | dynamic NOTEARS | `causalnex.structure.dynotears` |
| `src/autodiff` | reverse mode autodiff on tensors | torch (new) |
| `src/nonlinear_notears` | nonlinear NOTEARS | `causalnex.structure.pytorch.nonlinear`, `causalnex.structure.pytorch.notears` |
| `src/dagsklearn` | `DAGClassifier`, `DAGRegressor` | `causalnex.structure.pytorch.sklearn` |
| `src/io` | CSV and JSON interchange | — (new) |
| `src/cli` | the command line interface | — (new) |
| `cmd/verify` | cross-language verification executable | — (new) |
| `cmd/causalnex` | the user facing command line tool | — (new) |
| `verify/` | Python reference + comparator | — (new) |
| `qa/memsafety` | the memory safety harness and the sanitizer runs | — (new) |

See `docs/PORT_OVERVIEW.md` for the verification strategy and the list of
deliberate deviations from the Python implementation.

## Ground rules

1. **The Python tree is read-only.** Never edit
   `D:\src\MiniMax\Projects\CausalInference\causalnex\causalnex` or its
   `tests`. It is the specification. The only exception is the *installed*
   dependency environment, which may be shimmed so the reference runs.
2. **`docs/FOUNDATION_API.md` is the contract** for the foundation packages.
   Read it before writing code in a package that depends on them.
3. **Warnings are errors.** `moon build` must be completely clean: no unused
   `mut`, no deprecated APIs, no unused imports.
4. **Tests live next to the code** as `<package>/<name>_test.mbt` and assert
   the same expectations as the corresponding Python test file.
5. **Public names mirror the Python names** where practical so the two
   implementations can be compared line by line.

## Commands

```powershell
cd D:\src\MiniMax\Projects\CausalInference\moonbit_causalnex
moon check --deny-warn   # compile and check every package
moon build --deny-warn   # compile the root package and its dependencies
moon test --target native # run every package's tests (about 20 minutes)
moon test --package src/network   # run one package
python verify\compare.py   # cross-language parity against the Python reference
moon run --target native cmd/causalnex -- --help   # the user facing interface
```

The verification scripts need the upstream Python tree and the reference
interpreter, and both live outside this repository. They read them from the
`CAUSALNEX_ROOT` and `CAUSALNEX_PYTHON` environment variables and fall back to
the locations used on the development machine.

`moon build` only builds the root package and the packages it depends on, so it
does not reach the `cmd/` executables. `moon check` covers every package, and
both accept `--deny-warn`.

`moon test` without `--target` runs **all five backends** (`wasm`, `wasm-gc`,
`js`, `native`, `llvm`), so the same 545 cases execute five times. The
interpreted backends also pay a two to three times slowdown on the float heavy
optimisation packages: one `src/dynotears` case that takes 56 s natively takes
114 s under `wasm`. The acceptance gate is therefore
`moon test --target native`, which is what the "about twenty minutes" refers
to; most of it is `src/dynotears`, where every one of the forty cases solves
the complete non-convex problem.

Use `moon test --package src/<pkg>` while iterating and `-f "<test name>"` to
run a single case. The `-f` filter matches the **whole** test name, not a
substring: `-f 'from_numpy_dynamic_rejects_empty_data'` selects one case,
while `-f 'rejects_empty_data'` selects none.

To measure how closely the port reproduces the Python `DYNOTEARS`:

```powershell
moon run --target native cmd/verify -- dynotears_dump > _dump.txt
python verify\dynotears_fidelity.py _dump.txt
```

## Memory safety runs

The `qa/` directory is a MoonBit workspace, not a package of this module. Its
second member, `qa/memsafety`, is a QA-only module that links the
AddressSanitizer runtime of `riantr/LunaSanitizer` and the library packages of
this repository, so the published module keeps no dependency on the sanitizer
and the release gate is unchanged.

```powershell
powershell -File qa\memsafety\run_wasm_sanitizer.ps1   # the sanitizer WASM artefact
powershell -File qa\memsafety\run_native_asan.ps1       # the native AddressSanitizer run
powershell -File qa\memsafety\aggregate_native_asan.ps1 # per-package table from the logs
```

The native run calls `moon test` once per package with the full coordinate
(`riantr/moonbit_causalnex/src/notears`): a short path is resolved fuzzily by
the toolchain (`--package src/notears` also runs `src/dynotears` and
`src/nonlinear_notears`, and `--package src/io` also runs `src/estimator`,
`src/evaluation` and `src/nonlinear_notears`). Under the instrumentation the
suite takes hours, longer than one shell session usually lives, so the script
takes `-Resume` (keep the packages whose log already holds a clean summary and
skip the clean), `-Exclude` (leave one package out of a resumed run) and
`-Filter` (run the tests of one package whose name matches a glob, so that
`src/dynotears` can be split into `from_numpy_dynamic_*` and
`from_pandas_dynamic_*`).

The workspace resolves `moonbitlang/x` to 0.5.10 (the sanitizer depends on it),
while the published module pins 0.5.5. `moon check --deny-warn` has to be clean
in both graphs.

The native run injects the instrumentation through the `CL` environment
variable, which `cl.exe` reads for the compile step and for the link step.
The AddressSanitizer runtime is the dynamic one of the Visual Studio build
tools, so its directory has to be on `PATH` when the test binaries run — the
script does that. The script also compiles `qa/memsafety/asan_negative_control.c`
and requires the sanitizer to report its deliberate overflow, so a clean run of
the suite cannot be mistaken for a run without instrumentation.

**Run the sanitizer scripts one at a time.** Two MoonBit runs against the same
`_build` tree collide: the second one relinks the test executables while the
first still holds them open, and the linker fails with `LNK1104`. Both scripts
now refuse to start when they find another `moon` process that is building or
testing, and they hold a lock file with their own process id, so a second copy
of the same script refuses as well. The scripts also avoid
`Start-Process -Wait`, because in Windows PowerShell 5.1 that switch waits for
the whole process tree and `cl.exe` leaves a `vctip.exe` behind that would
keep the script waiting forever.

The native run sets `ASAN_OPTIONS=detect_stack_use_after_return=0`. The
AddressSanitizer otherwise gives every thread an 8 MB fake stack, and that
allocation failed on this machine with the error code 1455
(`ERROR_COMMITMENT_LIMIT`) when the commit charge of the machine was at its
limit. Turning the check off removes the allocation; the cost is that a use
of stack memory after the frame returned is not detected.

## Python reference environment

The pinned `causalnex` requirements (`pgmpy>=0.1.14,<0.1.20`,
`numpy<1.24`, `pandas<2.0`) do not build on Python 3.13, so the reference
runs in a dedicated conda environment:

```powershell
conda activate cnref
cd D:\src\MiniMax\Projects\CausalInference\causalnex
python -m pytest tests -q -o addopts=""
```

The base environment (`C:\Users\hp\miniconda3`) carries a compatibility shim
for `pgmpy.models.BayesianNetwork`, which pgmpy 1.x renamed to
`DiscreteBayesianNetwork`. The shim lives in site-packages, never in the
causalnex source tree.
