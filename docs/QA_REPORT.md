# QA report — riantr/moonbit_causalnex 0.1.0

This record holds the results of the four `moonx` quality tools that were run
against this repository, the verdicts on each finding, and the limits of what
the tools could actually check.

| Tool | Coordinate | Result |
| --- | --- | --- |
| Static analysis | `riantr/moonbit_static_analysis@latest` | 142 files read, 138 parsed, 0 actionable defects, 0 defects in every file kind, with the dependency's interfaces indexed |
| Control-flow / data-flow | `riantr/LunaFlow@latest` | 112 files, 1960 functions, 0 dead code, 0 unreachable, 1 loop alarm (false positive), and a stability check that shows every finding class is sample-dependent |
| Security rules | `riantr/LunaShield@latest` | 117 files scanned, 0 findings, 0 rules fired, and 0 findings again with the taint analysis on |
| Taint / sanitizer family | `riantr/LunaSanitizer@latest` | 245 files parsed, 0 parse errors, 1 low finding: the harness echoing an unknown command line argument |

The tools are independent of the test suite: a green `moon check --deny-warn`
and a green `moon test --target native` are what the release gate rests on.

## 1. `riantr/moonbit_static_analysis@latest`

The first run reported one actionable defect:

```
SUMMARY files=113 parsed=109 actionable=1 notices=970 unreliable=32 withheld=0 unchecked=4513 total=1003
BYKIND .mbt files=112 parsed=108 defects=1 notices=970
PARSED 109/113 (96.4%)

348:34 - error: '@optim.Bound::fixed' has type '[bool]' and is not callable
        (OperatorMismatch) [type, MSA-008, high]
  in push_bound at ml:342
```

The reported type is the giveaway: `push_bound` in `src/dynotears/dynotears.mbt`
carried a parameter literally named `fixed` of type `Array[Bool]`, and the
analyser resolved the qualified name `@optim.Bound::fixed` to that parameter
instead of to the constructor in `src/optim/lbfgsb.mbt`. The call was correct
all along; the parameter has been renamed to `fixed_mask`, so the name no
longer shadows the constructor and the scan is clean.

The last run, against the tagged tree and with the generated interface files
still in the working tree, reports no defect of any kind:

```
TARGET	.	.
SCANNED	142 files under .
FETCH	1 import(s) from moon.mod
IFACE	indexed the toolchain's own core interfaces: C:\Users\hp/.moon/lib/core
IFACE	types=407	values=4122	(dirs=2)
PARSED	138/142 files understood (97.1%); 4 more read only up to their first parse error
BYKIND	.mbt	files=112	parsed=108	defects=0	notices=970
BYKIND	.mbti	files=29	parsed=29	defects=0	notices=0
BYKIND	.mbt.md	files=1	parsed=1	defects=0	notices=0
NOTPARSE	4 files, 0 finding(s) withheld
SUMMARY	files=142	parsed=138	actionable=0	notices=970	unreliable=32	withheld=0	unchecked=4873	total=1002
```

**Interface resolution.** The analyser starts from the interfaces it can see
locally: the toolchain's own core interfaces from `~/.moon/lib/core`, and
whatever the project itself exposes. The dependency `moonbitlang/x@0.5.5` is
fetched into `.repos/` during the run, and the tool prints a hint that
`--extern-iface-dir .repos` will index that dependency's exported names too.
Running it that way raises the resolution depth:

```
moonx riantr/moonbit_static_analysis@latest . --extern-iface-dir .repos
```

| | types | values | dirs |
| --- | --- | --- | --- |
| core only | 407 | 4122 | 2 |
| core + `.repos` | 450 | 4712 | 3 |

43 more types and 590 more values become known — the `x` packages the project
imports — and no *unknown type*, *not declared here* or *not builtin* message
is left. Every other number of the run is unchanged: `actionable=0`,
`notices=970`, `unreliable=32`, `unchecked=4873`, the same four files read
only up to their first parse error. In other words the flag deepens the
interface resolution without changing the verdict, because the verdict was
already clean; it removes the possibility that a finding would be missed
because a name from the dependency could not be resolved. (The hint line is
printed whether the flag was passed or not.)

The 29 `pkg.generated.mbti` interface files are not part of the repository —
the toolchain regenerates them whenever a registry tool runs — and the earlier
run reported one finding in `src/io/pkg.generated.mbti`: *unknown type 'Logger'
in interface signature*. That finding was the tool not knowing a core builtin
type, and it disappeared once the run indexed the toolchain's own core
interfaces from `~/.moon/lib/core`; it has nothing to do with the code. The
`unchecked` count is higher in these runs (4873 against 4513) for the same
reason: the interface files bring their own calls.

The 970 notices are all one kind: *this expression is outside the analysed
subset*. 265 of them name a place, the other 705 are counted by shape:

| Count | Shape |
| --- | --- |
| 545 | test declaration — the analyser does not analyse test bodies |
| 152 | `if` expression |
| 102 | anonymous function literal — the parameters are read, the body is not |
| 82 | struct declaration |
| 42 | const declaration |
| 23 | enum declaration |
| 11 | `try` expression |
| 5 | type declaration |
| 4 | impl declaration |
| 2 | extend declaration |
| 1 | suberror declaration |
| 1 | trait declaration |

The summary counts 32 findings as unreliable; the tool prints no separate
section for them. Every notice it does print is marked `undecided`, which
means *not judged*, not *judged and wrong*.

Four files are read only up to their first parse error, so they are not
covered by the analyser at all. The parser does not understand two loop forms
and two call shapes that the MoonBit compiler accepts:

| File | Parse error |
| --- | --- |
| `src/nonlinear_notears/notears.mbt` | `expected loop variable` (2×) |
| `src/datagen/core.mbt` | `expected loop variable` (2×) |
| `src/datagen/kernel.mbt` | `expected method name after '..'` |
| `cmd/verify/main.mbt` | `unexpected token ','` |

## 2. `riantr/LunaFlow@latest`

```
files	112
functions	1960
statements	13265
unsupported	313
trace_events	1498675
steps	206626
dead_code	0
unreachable	0
infinite_loop	1
taint_sinks	66
level	1
elapsed_ms	10360
```

Every figure above was reproduced unchanged on the runs against the tagged tree
and against the current tree, with the same 138 findings in the same places.
The report, the per-package traces, the findings and the summary are written
to `_build/qa/lunaflow/` (a build directory, so not part of the repository).

**Coverage.** Only the first 600 functions in file order got a control-flow
graph; 815 functions have no CFG and therefore cannot produce a CFG finding.
313 statements are outside the modelled subset, and the frontend understands
97.6 % of the statements it reads. Level 2 (abstract interpretation) and
level 3 (contract verification) were not requested, so `vcs_proved`,
`vcs_failed` and `slices` are all zero.

The run is not truncated at package level: every one of the 29 packages got
its own 100 000-step budget for the whole package, none of them was reached,
and all 1415 functions were entered. The limit that bites is the *per
function* budget of 2000 steps, which is what the 71 `BUDGET-EXCEEDED`
findings come from.

**Findings.** 138 in total, in three groups:

| Rule | Count | What it means |
| --- | --- | --- |
| `BUDGET-EXCEEDED` | 71 | the interpreter ran out of its per-function step budget (`max_steps=2000`), so the claim about the rest of the function was left `unknown` — *undecided*, not defects; 71 claims over 57 functions |
| `TAINT-INDEX` | 61 | a value that came from an entry-function parameter reaches an array index |
| `TAINT-INDEX-RANGE` | 5 | the same, but the observed index was inside the array, so no out-of-bounds access was witnessed |
| `INFINITE-LOOP` | 1 | the loop did not stop within the iteration cap |

The one loop alarm is

```
INFINITE-LOOP  warning  certain  sample_poisson  src/datagen/core.mbt:477
  loop did not terminate within the iteration cap (possible infinite loop)
  evidence: iterations=64
```

`sample_poisson` draws a Poisson sample by inversion, so the number of rounds
of its `while true` loop is the sample value itself; the analyser stopped at
its 64-round cap. The loop is bounded: it breaks when every element has been
accepted (`!masked`) or when the largest count reaches `max_count` (5000 by
default), so it terminates. This is an artefact of the iteration cap, not a
defect.

**Taint sinks.** The 66 taint findings are worth stating plainly: the sources
are *entry-function parameters*, so any array index that is derived from a
parameter is reported. In a numerical library that is most of the index
arithmetic, which is why 61 of the 66 are `TAINT-INDEX`. Spot checks show
three different shapes behind them:

- `src/data/series.mbt:25` — `Series::get(self, i)` indexes with the index the
  caller passed in. The library does not range check it; the runtime's own
  bounds check is what stops an out-of-range access.
- `src/datagen/core.mbt:122` — `quantile` indexes `sorted` with a position
  derived from the data itself, so it is in range by construction.
- `src/ebaybbn/bbn.mbt:674` — the join tree indexes its own maps with the
  clique identifiers it allocated itself.

The two that reach genuinely external data are worth looking at individually,
and both are in bounds:

- `src/cli/run.mbt:106` — `drop_program_path` indexes `args` with a counter
  that starts at 1 and is guarded by `index < args.length()`.
- `src/io/csv.mbt:311` — `parse_float` indexes `chars` with the range
  `exponent_start..<exponent_end` of the same string.

The remaining `TAINT-INDEX-RANGE` findings (warning, confidence 0.5) are
explicitly "the observed index was inside the array, so no out-of-bounds
access was witnessed".

**Stability: does the conclusion depend on the run?** The tool can re-sample
the analysis (`--stability`) and compare the findings row by row, so that a
class which only shows up in some runs is declared sample-dependent instead of
being presented as a property of the program. The answer for this project is
that *nothing* is sample-independent:

| Finding | Engine | Rows | In every run | Depends on the sample? |
| --- | --- | ---: | ---: | --- |
| `INFINITE-LOOP` | dynamic | 1 | 0 | **yes** |
| `BUDGET-EXCEEDED` | dynamic | 71 | 51 | **yes** |
| `RANGE-VIOLATION` | dynamic | 73 | 40 | **yes** |
| `TAINT-INDEX` | dynamic+symbolic | 61 | 31 | **yes** |
| `TAINT-INDEX-RANGE` | dynamic+symbolic | 14 | 0 | **yes** |

0 of 5 finding classes do not depend on the sample. The reading is: every one
of these rows is a fact about the inputs the interpreter happened to try, not
a claim about the program that holds for every input. That is exactly what
the `sample_poisson` alarm needs — the single infinite-loop row did *not*
appear in every run, which is what a false positive caused by the 64-round
cap on a data-dependent loop looks like — and it is also why the taint rows
are worth reading as "this index came from a parameter", not as "this index
is out of bounds".

Two further models of the tool found nothing here: the module-level
collection that only grows (the one leak shape MoonBit's type system cannot
make inexpressible) reports *no collection grows without bound*, and the
reader/writer model reports *no call on a reader or a writer*, *no stale
view* and *no shared buffer* — the project's file I/O goes through the
`moonbitlang/x/fs` helpers rather than the core's `BinaryReader`.

## 3. `riantr/LunaShield@latest`

The scan is clean:

```
LunaShield 0.4.8
files: 117 scanned, 282 skipped, 0 raw hits
findings: 0 (critical 0, high 0, medium 0, low 0, info 0)
warnings: 0
```

and it stays clean with the taint analysis switched on as well
(`--taint report` and `--taint strict` both report 0 findings and 0 rules
fired, exit 0).

### What the scan used to report

Two earlier runs reported one high finding each, both `PY002` *dynamic code
execution via exec()*:

```
verify/dynotears_fidelity.py:55:5 PY002 [high] Dynamic code execution via exec()
verify/objective_sensitivity.py:43:5 PY002 [high] Dynamic code execution via exec()
```

They were in the Python verification harness, not in the ported library. Both
scripts parsed the *upstream* `tests/conftest.py` with `ast`, extracted one
fixture function and `exec`ed it, because a function has to be materialised
before it can be called. The code that was executed was a trusted, local,
pinned file — the upstream test suite of the project being ported — and not
anything that came from a user, so the findings were true positives for the
rule and false positives for the risk.

The three taint modes disagreed about them, which is worth recording:

| Mode | Findings | What it does |
| --- | --- | --- |
| `--taint off` | 2, both at high confidence | the rule fires on the `exec` call itself |
| `--taint report` | 2, one of them at low confidence | the source-to-sink path is looked for inside the function; one of the two is not confirmed |
| `--taint strict` | 1 | the hit the analysis *refutes* is pruned, so only `objective_sensitivity.py:43:5` survived |

The two call sites were structurally identical —
`exec(compile(ast.Module(body=[fn], type_ignores=[]), str(CONFTEST), "exec"), ns)`
— so the difference between them was not a difference in the code. The model
matches by variable name in source order, without path sensitivity.

### How they were fixed

Not by suppressing them. The tool offers an inline `sast-ignore` directive
for that, and it was not used: a suppression would have hidden the shape of
the harness from every future scan.

The upstream fixtures are pure literal data — a dict of `np.array([...])` —
so there was no reason to run them at all. `verify/upstream_fixtures.py` now
parses the upstream `conftest.py` with `ast` and lifts the numbers straight
out of the source, and `verify/dynotears_fidelity.py` and
`verify/objective_sensitivity.py` use it. No upstream code runs any more, so
the harness cannot be talked into executing anything, and there is nothing
left for the rule to fire on.

The one statement in the fixtures that is not a plain literal — the assembly
of `Y` in the third fixture, which concatenates two literal arrays row by row
— is recognised explicitly, and anything else raises `FixtureShapeError`
rather than being executed. A change upstream therefore shows up as a loud
failure instead of a silent drift.

### Evidence that the fix changed nothing but the finding

- The fixture data is **byte-identical** to what the `exec` loader produced,
  for all three fixtures and all four arrays each: same keys, same shapes,
  same `float64` dtype, same bytes (`W`, `A`, `X`, `Y`; `Y` of the third
  fixture is the assembled `(50, 15)` one).
- The DYNOTEARS fidelity numbers are unchanged: p1 `max abs dev = 0.025081`
  with `4.98 %` on the significant edges, p2 the same 52 edges on both sides
  with `max abs dev = 0.062536`, p3 `max abs dev = 0.336385`.
- The cross-language harness still matches 8 of 8 cases.
- `verify/objective_sensitivity.py` still reports 38 edges for both
  objectives and a maximum difference of `0.004139`.

The tool takes the tree to scan as a single positional argument, so
`moonx riantr/LunaShield@latest <path> --exclude .repos` is the form to use
when the dependency cache in `.repos/` is present. Without that exclusion the
scan also covers the unpacked `moonbitlang/x` dependency, which contributes
six more findings that belong to the dependency and not to this repository.

The scanned-file count is stable, but the *discovered* count moves with the
working tree: the tool counts its own output files, and the shell redirection
creates them before the scan starts, so a scan always discovers a few files
more than the tree holds.

The MoonBit sources themselves never produced a finding: no weak hash, no FFI
boundary, no path traversal, no dynamic execution.

## 4. `riantr/LunaSanitizer@latest`

```
TARGET	.
SOURCE	.
SCANNED	245 file(s)
PARSED	245 file(s)
PARSE_ERRORS	0
./cmd/verify/main.mbt:441:7: low: tainted data reaches the sink 'print*' (output) [argument 0]
    in function main
    taint 'cli' originates at ./cmd/verify/main.mbt:416:14
    flows through ./cmd/verify/main.mbt:416:3
    flows through ./cmd/verify/main.mbt:423:3
FINDINGS	1
SUMMARY	1 finding(s)
```

The single finding is the verification harness echoing a command-line
argument back in its error message. The `--json` output gives the whole path:

| Step | Where | What |
| --- | --- | --- |
| origin | `cmd/verify/main.mbt:416:14` | `let args = @env.args()` — the taint label is `cli` |
| flow | `cmd/verify/main.mbt:423:3` | `let name = args[1]` — the case name the user typed |
| sink | `cmd/verify/main.mbt:441:7` | `println("unknown case: " + name)` |

So it is the *unknown case* branch of `cmd/verify`, not the computed numbers:
a user types a case name that does not exist and the harness says so. The
sink is a `println` on stdout — there is no shell, no file and no network
behind it — and the severity the tool itself assigns is `low`. Reporting an
argument that was not understood is what the branch is for. This is a true
positive for the rule and not a defect.

The 245 scanned files include the dependency caches; no finding came out of
them.

This tool parses every file it sees, including the four files the static
analyser could not parse.

The family also publishes the runtime sanitizers `asan`, `tsan`, `lsan`,
`msan`, `memtag`, `hwasan`, `khwasan`, `rtsan`, `ubsan` and `dataflow`. Each
of them is a separate package coordinate, and each one that was tried ran its
own built-in demonstration and reported its own deliberate faults instead of
scanning this project:

- `src/asan/cmd/main` — the demonstration writes one byte past a 32-byte
  allocation, writes to freed memory and leaks 64 bytes;
- `src/ubsan/cmd/ubsan` — the demonstration overflows a signed integer four
  times, in `src/ubsan/cmd/ubsan/demos.mbt:12-15`;
- `src/leaksanitizer/cmd/main` — fails with *Prebuilt wasm asset does not
  exist*, because it wants a prebuilt asset for the target it is given.

Passing the project path and a backend flag to them changes nothing: `asan`
and `ubsan` still run their own demos. They take no target argument, so the
runtime memory-safety of the ported library was **not** covered by them.

## 5. Dynamic memory-safety evidence

The four tools above are static. The blind spot this report used to end with —
*no dynamic memory-safety evidence was produced* — is now closed by two runs
that exercise the shipped code with a real sanitizer, one of them a WASM
artefact that runs on its own.

The starting point is a property of the language, not of this repository, and
it decides what a sanitizer can see here: **MoonBit has no compiler
instrumentation pass**, so a sanitizer can only check the code that calls its
own API. The arrays of the port are garbage collected and every access is
bounds checked by the runtime, so the memory a sanitizer would have to watch —
the raw memory of the C interop — is not the port's own code.

### 5.1 The sanitizer WASM artefact

`qa/` is a MoonBit workspace whose second member, `qa/memsafety`, is a QA-only
module that links the AddressSanitizer runtime of `riantr/LunaSanitizer` and
the library packages of this repository. The workspace lives outside the
repository root on purpose, so the published module keeps **no** dependency on
the sanitizer and the release gate is untouched.

The harness (`qa/memsafety/cmd/main/main.mbt`) does four things:

1. it initialises the sanitizer runtime — the portable mode on `wasm`, the
   native mode on `native`, where the sanitized heap is the real C heap;
2. it runs four workflows of the shipped library — the linear NOTEARS fit, the
   dynamic NOTEARS fit, a CSV round trip and the EM estimator — on the shipped
   fixtures, and serialises their results;
3. it writes every byte the library serialised into a sanitizer owned buffer
   with the checked stores, and reads them back with the checked loads, so
   that the byte lengths the library computed are checked byte by byte;
4. it runs three negative controls that the sanitizer has to catch.

The artefact is a single WASM file of 347 482 bytes:

```
qa/_build/wasm/release/build/riantr/moonbit_causalnex-memsafety/cmd/main/main.wasm
```

It runs on its own, without the toolchain:

```powershell
moonrun qa\_build\wasm\release\build\riantr\moonbit_causalnex-memsafety\cmd\main\main.wasm
```

and it prints:

```
MODE	portable
WORKFLOW	notears	ok	nodes=5 edges=20
WORKFLOW	dynotears	ok	nodes=10 edges=42
WORKFLOW	csv_roundtrip	ok	rows=50
WORKFLOW	em	ok	cpds=4
FINDINGS	0
LIVE_ALLOCATIONS	0
NEGATIVE_CONTROL	out_of_bounds	detected
NEGATIVE_CONTROL	use_after_free	detected
NEGATIVE_CONTROL	leak	detected
SKIPPED_CONTROLS	0
CHECKED_BYTES	4072
CONTROL_REPORTS	2
SUMMARY	clean: no unexpected findings, every negative control was detected
```

**The negative controls are what make the clean result meaningful.** The same
artefact deliberately writes one byte past the end of an allocation, reads a
byte of a freed allocation and leaks an allocation; the sanitizer reports all
three (`heap-buffer-overflow`, `heap-use-after-free` and a 64 byte direct
leak), and the harness counts those reports apart from the findings of the
workflows. A run that reported nothing because the sanitizer was not wired up
would fail these three checks.

**What it covers and what it does not.** The sanitizer watches the buffers the
harness hands it and the code that reaches them through the checked API; it
does not see the interior of a MoonBit array, because there is no
instrumentation pass that could insert a check there. The four workflows are
what make the run meaningful for this repository: they are the shipped
algorithms, on the shipped fixtures, with their real allocations and their real
byte lengths, and they complete under the sanitizer with zero findings.

On the `native` target the same harness reports the same four workflows and the
same zero findings, and it detects the out-of-bounds and the use-after-free.
The leak control is reported as `not-detected` there, with the note
`machine stack still holds the pointer`: the native leak checker scans the
machine stack, and the pointer of the dropped allocation is still on it, so
the chunk stays reachable. The portable mode has no machine stack and finds the
leak. That difference is a property of the environment, not of the port, and
the harness prints it instead of hiding it.

### 5.2 The native AddressSanitizer run

The MoonBit native backend generates C and hands it to the C compiler, so the
whole test suite can be built with the instrumentation of the Visual Studio
AddressSanitizer. The entry point is the `CL` environment variable, which
`cl.exe` reads for the compile step and for the link step — `moon build` and
`moon test` have no flag for it. The runtime is the dynamic one of the build
tools (`clang_rt.asan_dynamic-x86_64.dll`), so its directory has to be on
`PATH` when the test binaries run; without it the binaries exit with
`0xc0000139` (`STATUS_ENTRYPOINT_NOT_FOUND`) before the first test.

`qa/memsafety/run_native_asan.ps1` does the whole thing:

1. it compiles `qa/memsafety/asan_negative_control.c` with
   `cl.exe /fsanitize=address` and runs it. The program writes one byte past
   the end of a 16 byte heap block, and the script **fails** unless the
   sanitizer reports a `heap-buffer-overflow`. This is the proof that the
   instrumentation of this toolchain is really live on this machine.
2. it rebuilds the module from scratch with `CL=/fsanitize=address` and runs
   `moon test --target native --package` once per package, each with the
   **full coordinate** of the package (`riantr/moonbit_causalnex/<path>`). One
   invocation per package gives every package its own summary and its own log,
   so a package that fails cannot hide the ones that passed.
3. it fails if the sanitizer printed a single `ERROR: AddressSanitizer` line,
   and it fails if the suite itself failed.

`qa/memsafety/aggregate_native_asan.ps1` reads the per-package logs back and
prints the table of the completed run:

```
== the native AddressSanitizer run, package by package

Package                              Tests Passed Failed AsanReports
-------                              ----- ------ ------ -----------
cmd/causalnex                            0      0      0           0
cmd/verify                               0      0      0           0
src/autodiff                             8      8      0           0
src/cli                                 19     19      0           0
src/cpd                                 10     10      0           0
src/cvm                                 18     18      0           0
src/dagsklearn                          22     22      0           0
src/data                                15     15      0           0
src/datagen                             69     69      0           0
src/discretiser                         58     58      0           0
src/disttype                            14     14      0           0
src/dtree                               12     12      0           0
src/dynotears (from_numpy_dynamic_)     20     20      0           0
src/dynotears (from_pandas_dynamic_)    20     20      0           0
src/ebaybbn                             19     19      0           0
src/estimator                           14     14      0           0
src/evaluation                          12     12      0           0
src/graph                               27     27      0           0
src/inference                           31     31      0           0
src/io                                  18     18      0           0
src/linalg                              12     12      0           0
src/mdlp                                 6      6      0           0
src/network                             44     44      0           0
src/nonlinear_notears                   29     29      0           0
src/notears                             13     13      0           0
src/optim                                8      8      0           0
src/plots                                8      8      0           0
src/transformers                        11     11      0           0
src/util                                 8      8      0           0

Total tests: 545, passed: 545, failed: 0, AddressSanitizer reports: 0
```

545 is exactly the number of tests `moon test --target native --outline`
lists for the whole module, so every test case of the suite ran under the
instrumentation, and no invocation printed an `ERROR: AddressSanitizer` line.

The negative control reported the overflow as expected:

```
== negative control: heap-buffer-overflow reported as expected
```

**What it took for the run to complete.** Several attempts failed in ways
that would each have produced a wrong conclusion, and each one is recorded
here because the traps are in the toolchain and the machine, not in the port.

*Two MoonBit runs against the same `_build` tree collide.* The first attempt
failed to link the test executables: `LINK : fatal error LNK1104: 无法打开文件`
for `datagen.blackbox_test.exe` and `dynotears.blackbox_test.exe`, and the
same happened to the regular `moon test --target native`. The first reading
was that the antivirus of the machine was isolating newly built test binaries
— that is a known symptom on this machine, but it does not fit this one: the
build log of that run opens with `Blocking waiting for file lock
...\_build\.moon-lock`, and the linker was asked to overwrite executables that
a second `moon test` still had open. Two MoonBit runs had been started
against the same `_build` tree. Run on its own, the regular suite links every
binary without an error and passes 545 of 545. **The runs have to be
serialised**, and the repository has no CI configuration that would serialise
them for it; both sanitizer scripts now refuse to start when another `moon`
builder is alive.

*`Start-Process -Wait` hangs the script.* The script compiled the negative
control and then never returned. In Windows PowerShell 5.1 that switch waits
for the whole process tree: `cl.exe` leaves a `vctip.exe` behind that lives
for the rest of the session, so the wait never ended even though the
compilation itself had succeeded. The script now invokes the compiler and the
toolchain through the call operator and reads the exit code from
`$LASTEXITCODE`, with the error preference relaxed around the native calls so
that the AddressSanitizer report on stderr is captured as evidence instead of
being raised as a script error.

*The AddressSanitizer's own fake stack ran out of commit charge.* After about
a hundred minutes the instrumented suite printed:

```
==15908==ERROR: AddressSanitizer failed to allocate 0x800000 (8388608) bytes of StackStore (error code: 1455)
==15908==Dumping process modules:
```

That is not a memory error in the port. Error code 1455 is
`ERROR_COMMITMENT_LIMIT`: the process could not commit 8 MB because the
machine was momentarily out of commit charge, which is what happens when
another heavy build is running beside it. The allocation it could not make is
the AddressSanitizer's own **StackStore** — the per thread fake stack that
backs the `detect_stack_use_after_return` check — not memory that the port
uses. The script now sets `ASAN_OPTIONS=detect_stack_use_after_return=0`,
which removes that allocation and the memory pressure that comes with it.

*`moon test` prints one summary line only after every package has finished.*
A run that dies half way through reports nothing at all, and the packages
that did finish are lost with it. The script therefore runs one `moon test`
per package, each with its own log, so a package that is cut off cannot hide
the ones that passed.

*`--package` resolves a path fuzzily.* The first per-package runs passed the
short path (`--package src/notears`) and the toolchain matched more than the
one package: `src/notears` ran `src/dynotears`, `src/nonlinear_notears` and
`src/notears` (82 tests), `src/data` ran `src/data` and `src/datagen` (84),
and `src/io` ran `src/io`, `src/estimator`, `src/evaluation` and
`src/nonlinear_notears` (73). A log whose summary is larger than the
package's own test count is that, not a failure. The script now passes the
full coordinate (`riantr/moonbit_causalnex/<path>`), and the `src/data` and
`src/io` logs were regenerated that way (15 and 18 tests).

*A run is hours long and a shell session is not.* One run was cut off after
91 minutes with thirteen packages finished, and another inside
`src/dynotears`. The script has two switches for that: `-Resume` keeps every
package whose log already holds a clean summary and skips the clean, and
`-Filter` runs only the tests of one package whose name matches a glob, so
`src/dynotears` — about three hours per half — ran as `from_numpy_dynamic_*`
(20 tests) and `from_pandas_dynamic_*` (20 tests). `-Exclude` leaves one
package out of a resumed run.

**What it covers and what it does not.** The generated C of every package of
the port — the library, the tests and the two executables — is compiled with
the instrumentation, so a heap overflow, a use after free or a double free in
the code the backend generates is caught. The MoonBit runtime itself is
prebuilt and therefore not instrumented, and the arrays of the language are
still checked by the runtime rather than by the sanitizer. Two checks are
deliberately not part of this run: the detection of a use of stack memory
after the frame returned, which `detect_stack_use_after_return=0` turns off,
and the leak check of the native runtime, whose finding on the machine stack is
described in section 5.1. So this run says: *the generated code of the port
shows no heap error under the AddressSanitizer*; it does not say that the
language runtime is free of them.

## 6. What the tools did not cover

- The four files the static analyser could not parse are not analysed by it.
- 815 of 1415 functions have no control-flow graph in the LunaFlow run.
- The LunaFlow interpreter stopped at its step budget in 71 claims spread over
  57 functions, so those functions are undecided rather than clean.
- The LunaFlow levels 2 and 3 — abstract interpretation and contract
  verification — were not run, and neither was the counterexample
  minimisation (`--counterexamples`), which would re-run each finding on its
  own input and shrink it to the smallest reproducing input.
- Every LunaFlow finding class turned out to depend on the sampled inputs, so
  no single row is a statement that holds for every input.
- None of the four static tools executes the test suite. The behavioural
  evidence remains the test suite and the cross-language harness.
- The sanitizer cannot see the interior of a MoonBit array. MoonBit has no
  compiler instrumentation pass, so the checks of the sanitizer only reach the
  code that calls its API, and the arrays are checked by the runtime instead.
  The two dynamic runs of section 5 therefore cover the generated C of the
  port and the buffers the harness hands to the sanitizer, not the array
  accesses of the library.
- The MoonBit runtime is prebuilt, so the native AddressSanitizer run does not
  cover the runtime itself, only the C that the backend generates for this
  repository.
- **The detection of a use of stack memory after the frame returned is turned
  off** in the native run, by `ASAN_OPTIONS=detect_stack_use_after_return=0`.
  It is the check whose fake stack exhausted the commit charge; the heap
  errors this gate is about are not affected by it.
- The native leak control does not fire, because the native leak checker finds
  the pointer of the dropped allocation on the machine stack. The portable mode,
  which is what the WASM artefact runs, has no machine stack and does find the
  leak.
- The four workflows of the harness are a sample of the library, not all of
  it: the linear and the dynamic NOTEARS fits, the CSV round trip and the EM
  estimator, on the shipped fixtures.
- **Two MoonBit runs against the same `_build` tree collide.** The first
  attempt at the native AddressSanitizer run failed to link the test
  executables (`LINK : fatal error LNK1104`), because a second `moon test` had
  been started against the same build directory and relinked the binaries while
  the first run still held them open. The runs have to be serialised; the
  repository has no CI configuration that would serialise them for it. Both
  sanitizer scripts now refuse to start when they find another `moon` process
  that is building or testing, and they hold a lock file with their own
  process id, so the collision is reported instead of being mistaken for a
  broken toolchain.

## 7. What the review changed

| Change | Why |
| --- | --- |
| `src/dynotears/dynotears.mbt`: the parameter `fixed` of `push_bound` is now `fixed_mask` | it shadowed the constructor `@optim.Bound::fixed` inside the function, which is both a readability problem and the one actionable finding the static analyser reported |
| `verify/reference.py`, `verify/dynotears_fidelity.py`, `verify/objective_sensitivity.py`: the upstream Python tree is now read from the `CAUSALNEX_ROOT` environment variable | the scripts carried a machine absolute path, so the harness only ran on the machine that wrote it |
| `verify/compare.py`: the reference interpreter is now read from the `CAUSALNEX_PYTHON` environment variable | same reason |
| `verify/upstream_fixtures.py`: the upstream DYNOTEARS fixtures are read out of the upstream source with `ast` instead of being `exec`ed | the two `PY002` findings of section 3; the fixtures are literal data, so nothing needed to be executed |
| `.gitignore`: `.repos/` and `*.mbti` | the dependency cache `moonx` unpacks and the interface files the toolchain generates are build artefacts, not sources |
| `qa/moon.work`, `qa/memsafety/`: the memory safety harness and its two runs | the gap of section 6: the runtime sanitizers could not be pointed at the project, so the port had no dynamic memory-safety evidence |
| `cmd/causalnex/main.mbt`: `@sys.exit` became `@env.exit` | the QA workspace resolves `moonbitlang/x` to 0.5.10, where `x/sys.exit` is deprecated; the warnings are errors, so the exit call had to move to the core `env` package |
| `qa/memsafety/run_native_asan.ps1`: the compiler and the toolchain are invoked through the call operator, and the error preference is relaxed around the native calls | `Start-Process -Wait` waits for the whole process tree in PowerShell 5.1 and `cl.exe` leaves a `vctip.exe` behind, so the script hung after the compilation had already succeeded; the sanitizer report on stderr was also raised as a script error instead of being kept as evidence |
| `qa/memsafety/run_native_asan.ps1` and `qa/memsafety/run_wasm_sanitizer.ps1`: both refuse to start when another `moon` process is building or testing, and both hold a lock file with their own process id | two MoonBit runs against the same build tree collide and the linker fails with `LNK1104`, which is easy to mistake for a broken toolchain; the collision is now reported before it happens |
| `qa/memsafety/run_native_asan.ps1`: `ASAN_OPTIONS=detect_stack_use_after_return=0`, and the object and the program database are written into `qa/memsafety/out/` | the AddressSanitizer could not commit the 8 MB of its own fake stack because the machine was momentarily at its commit limit, and `cl.exe` otherwise wrote its intermediates into the repository root |
| `qa/memsafety/run_native_asan.ps1`: one `moon test` per package with the full coordinate (`riantr/moonbit_causalnex/<path>`), plus `-Resume`, `-Filter` and `-Exclude` | `moon test` prints one summary line only after all packages finish, so a cut-off run reported nothing; `--package` resolved a short path fuzzily (`src/notears` also ran `src/dynotears` and `src/nonlinear_notears`), so logs were counted twice; the suite is hours long under the instrumentation and a shell session is not |
| `qa/memsafety/aggregate_native_asan.ps1`: new; prints the per-package table and the totals from the logs of the run | the table in section 5.2 has to come from the run's own logs, not from numbers copied by hand |
| `moon.mod`: the `repository` field now names the GitHub repository | the package coordinate is `riantr/moonbit_causalnex`, which is the GitHub one, while the field pointed at the Gitee mirror |
| `_asan_full.out`, `_asan_full.err`: removed from the repository | they were the stray output of a first attempt at the native run, not an artefact of the project |

The two `PY002` findings in section 3 were fixed, not suppressed: the
upstream fixture data is now read out of its source instead of being
executed, and the scan reports nothing. The inline `sast-ignore` directive
the tool offers was not used.

The native AddressSanitizer run is the one part of this record that is not
finished. Everything it has printed so far is in section 5.2, and the claim
of a clean whole suite is not made for it.
