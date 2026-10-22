# MoonBit foundation API (causalnex port)

Everything below already compiles. Import it from a package with, in that
package's `moon.pkg`:

```
import {
  "riantr/moonbit_causalnex/src/data",
  "riantr/moonbit_causalnex/src/linalg",
  "riantr/moonbit_causalnex/src/graph",
  "riantr/moonbit_causalnex/src/optim",
  "riantr/moonbit_causalnex/src/util",
}
```

Only list the packages you actually use — an unused import is a build warning
and warnings are errors in this project.

## Module `util` (`@util`)

| function | signature |
| --- | --- |
| `filled` | `fn[T] filled(n : Int, v : T) -> Array[T]` |
| `zeros` | `fn zeros(n : Int) -> Array[Double]` |
| `zeros_int` | `fn zeros_int(n : Int) -> Array[Int]` |
| `iota` | `fn iota(n : Int) -> Array[Int]` |
| `range` | `fn range(start : Int, n : Int) -> Array[Int]` |
| `repeat_value` | `fn[T] repeat_value(n : Int, v : T) -> Array[T]` |
| `sum` | `fn sum(xs : Array[Double]) -> Double` |
| `mean` | `fn mean(xs : Array[Double]) -> Double` |

## Module `data` (`@data`)

### `Value`

```moonbit
pub(all) enum Value {
  Null
  Bool(Bool)
  Int(Int)
  Int64(Int64)
  Float(Double)
  Str(String)
}
```

`pub(all)` means other packages can construct the variants directly
(`@data.Value::Bool(true)`). The same applies to `@graph.EdgeOrigin`.

Methods: `compare(other) -> Int` (total order: Null < Bool < Int < Int64 <
Float < Str), `equal(other) -> Bool`, `key() -> String` (canonical map key),
`to_repr() -> String` (Python-like repr: `True`, `1`, `1.0`, `"a"`), `as_float()
-> Double`, `as_int() -> Int`, `as_str() -> String`, `as_bool() -> Bool`,
`is_numeric() -> Bool`, `is_bool() -> Bool`, `is_null() -> Bool`,
`to_numeric() -> Double?`.

### `Series`

`Series::new(values)`, `Series::named(name, values)`, `len()`, `get(i)`,
`set(i, v)`, `to_values()`, `copy()`, `is_numeric()`, `is_bool()`,
`to_float_array()`, `to_int_array()`, `unique()`, `unique_sorted()`,
`value_counts() -> Array[(Value, Int)]` (sorted by count desc), `map_values(f)`,
`filter(mask)`, `sort_values()`, `equals(other)`, `to_repr_list()`.

### `DataFrame`

`DataFrame::new()`, `DataFrame::from_columns(Map[String, Array[Value]])`,
`DataFrame::from_records(records, columns)`, `DataFrame::from_column(name,
strings)`, `n_rows()`, `n_cols()`, `columns()`, `column_index(name)`,
`has_column(name)`, `get_column(name) -> Series`, `column(name) -> Series?`,
`assign(name, values)`, `assign_series(series)`, `select(cols)`,
`drop(cols)`, `iloc(indices)`, `filter_mask(mask)`, `filter_rows(pred)`,
`head(n)`, `tail(n)`, `row(i) -> Array[Value]`, `to_records()`,
`to_matrix() -> Array[Array[Double]]`, `numeric_columns()`,
`non_numeric_columns()`, `select_numeric()`, `equals(other)`, `copy()`,
`sort_by_column(name)`, `concat(a, b)`.

## Module `linalg` (`@linalg`)

### `Matrix`

`Matrix::zeros(r, c)`, `Matrix::identity(n)`, `Matrix::from_rows(rows)`,
`Matrix::from_flat(r, c, flat)`, `n_rows()`, `n_cols()`, `get(i, j)`,
`set(i, j, v)`, `to_flat()`, `to_rows()`, `transpose()`, `matmul(other)`,
`add(other)`, `sub(other)`, `hadamard(other)`, `scale(k)`, `trace()`,
`frobenius_norm()`, `inf_norm()`, `identity_minus()` (= `I - self`),
`copy()`.

### Free functions

- `matrix_exp(a : Matrix) -> Matrix` — scaling & squaring Taylor series.
- `matrix_inverse(a : Matrix) -> Matrix?`
- `matrix_solve(a : Matrix, b : Array[Double]) -> Array[Double]?`
- `least_squares(a : Matrix, b : Array[Double]) -> Array[Double]`
- `symmetric_eigen(a : Matrix) -> (Array[Double], Matrix)` — cyclic Jacobi.

## Module `graph` (`@graph`)

`StructureModel` is the port of `causalnex.structure.StructureModel`
(a `networkx.DiGraph` subclass).

- `EdgeOrigin` enum: `Unknown | Learned | Expert`; `EdgeOrigin::label()`,
  `EdgeOrigin::is_valid(s)`.
- `Edge` struct: `origin`, `weight : Double?`; `Edge::new(origin)`,
  `Edge::weighted(origin, weight)`, `Edge::get_weight() -> Double?`.

`StructureModel` API:

`new()`, `from_edges(list, origin)`, `from_weighted_edges(list, origin)`,
`add_node(name)`, `add_nodes_from(names)`, `has_node(name)`, `nodes()`,
`number_of_nodes()`, `add_edge(u, v, origin)`, `add_weighted_edge(u, v, w,
origin)`, `add_edges_from(list, origin)`, `add_weighted_edges_from(list,
origin)`, `edges() -> Array[(String, String)]`, `weighted_edges() ->
Array[(String, String, Double)]`, `get_edge(u, v) -> Edge?`, `edge_origin(u,
v)`, `edge_weight(u, v) -> Double?`, `remove_edge(u, v)`,
`remove_edges_from(list)`, `successors(n)`, `predecessors(n)`, `parents(n)`,
`children(n)`, `in_degree(n)`, `out_degree(n)`, `edges_with_origin(origins)`,
`remove_edges_below_threshold(threshold)`, `weakly_connected_components()`,
`number_weakly_connected_components()`, `is_directed_acyclic_graph()`,
`find_cycle() -> Array[String]?`, `topological_sort() -> Array[String]?`,
`subgraph(nodes)`, `copy()`, `get_largest_subgraph()`,
`get_target_subgraph(node) -> StructureModel?`, `threshold_till_dag()`,
`get_markov_blanket(nodes) -> StructureModel?`, `equals(other)`.

`EdgeOrigin` is declared `pub(all) enum`, so other packages can construct
`@graph.EdgeOrigin::Unknown` (and `Learned`, `Expert`) directly. Use
`@graph.contains_origin(list, origin)` to test membership, because
`Array::contains` needs `Eq` and `EdgeOrigin` deliberately does not derive it.

## Module `optim` (`@optim`)

- `Bound` struct: `lower : Double?`, `upper : Double?`; `Bound::free()`,
  `Bound::fixed(v)`, `Bound::range(lo, hi)`, `Bound::is_fixed()`,
  `Bound::clamp(v)`.
- `OptResult` struct: `x()`, `fun()`, `nit()`, `success()`.
- `lbfgsb(x0, bounds, f, grad, max_iter, ftol, gtol) -> OptResult`
  — `f : (Array[Double]) -> Double`, `grad : (Array[Double]) -> Array[Double]`.
- `dot(a, b)`, `axpy(a, b, alpha)`, `scale_vec(a, k)`, `is_finite(x)`.

## MoonBit syntax rules that bite in this project

1. Generics: `pub fn[T] name(...) -> T` — the type parameter goes **before**
   the name. `pub fn name[T](...)` is a parse error.
2. A `let` binding must be declared `mut` before it is reassigned.
3. `+=`, `-=` etc. do not exist. Write `x = x + y`.
4. Float literals need a decimal point: `1.0e-18`, not `1e-18`.
5. `Map::get(k)` returns `Option`; there is **no** `contains_key`, it is
   `Map::contains(k)`.
6. `Map::new()` is deprecated → `Map([], capacity=0)`. `Array::new()` is
   deprecated → `Array(capacity=0)`. `StringBuilder::new()` is deprecated →
   `StringBuilder()`. Use `@util.filled(n, v)` for a filled array.
7. Ranges are `0..<n` (exclusive) or `0..<=n` (inclusive).
8. A `match` used as an expression needs parentheses: `if !(match v { ... })`.
9. `derive` goes after the type body: `pub enum E { ... } derive(Eq)`.
   - `derive(Eq)` on an enum triggers the `implicit_impl_as_method` warning
     (promoted `equal` / `not_equal`). Prefer implementing `equal` by hand and
     comparing via a helper, or add
     `pub extend E with Eq::{not_equal, equal}`.
   - Enum constructors are **package-private** by default even when the enum
     is `pub`. To construct a variant from another package, declare the enum
     `pub(all) enum E { ... }`. Writing `pub` on an individual variant is an
     error ("No individual visibility for enum constructor").
   - `derive(Eq)` is not needed for `Array::contains` on a custom enum; use a
     label-based helper instead.
10. `Option` checks: `x is None` / `x is Some(v)`. `x.is_none()` is deprecated.
    `x.flatten()` is deprecated → `x.bind(fn(y) { y })`.
11. Imports and `pkgtype(kind: "library")` belong in `moon.pkg`, never in a
    `.mbt` file.
12. `moon build` and `moon test` run from the project root.
    `moon test` picks up `*_test.mbt` inside every package directory.
13. The build treats several lint categories as errors: unused `mut`, unused
    private constructors, deprecated APIs. Keep the build clean.
14. Optional arguments are *labelled*: `fn f(x : Int, y? : Int = 0)`, called
    as `f(x, y=3)`. Passing an optional argument positionally is an error.
15. `with` is a reserved word and cannot be used as a function name.
16. `moon build --package src/<pkg>` still compiles the WHOLE project, so
    diagnostics from other packages show up — read only the ones that point
    into your own files.
17. `Double` has no `is_finite` method; use `@optim.is_finite(x)`.

## Test conventions

- A test file is `<package>/<name>_test.mbt` and contains `test "name" { ... }`
  blocks.
- `assert_eq(a, b)` and `assert_true(x)` are available in test files
  (from `moonbitlang/core/test`; the root package already depends on it —
  add `"moonbitlang/core/test"` to the package's `moon.pkg` if needed).
- Prefer `assert_eq` with a tolerance helper for doubles:

```moonbit
fn assert_close(a : Double, b : Double, tol : Double) -> Unit {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}
```

## Porting rules

- The Python source of truth lives in
  `D:\src\MiniMax\Projects\CausalInference\causalnex\causalnex\`.
- The Python tests live in
  `D:\src\MiniMax\Projects\CausalInference\causalnex\tests\`.
- Port the **behaviour**, not the class layout. Keep the same public names
  where practical so the port is easy to compare against the original.
- Where the Python code depends on numpy / pandas / sklearn / torch, provide a
  MoonBit implementation of just the part that is needed.
- Where a Python result is stochastic, the port must be deterministic given
  the same seed and the same input data. The objective explicitly allows
  reusing causalnex's own upstream data as the input.
- Every ported module should come with a `*_test.mbt` that reproduces the
  corresponding Python test's assertions.
