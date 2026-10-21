///| The tests of the conditional probability distributions.
///
///| The port of `causalnex/utils/pgmpy_utils.py`; the Python original has no
///| dedicated test file, the expectations are the values computed by the
///| reference implementation.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit {
  let d = if a > b { a - b } else { b - a }
  if d > tol {
    abort(
      "actual=" + a.to_string() + " expected=" + b.to_string() + " diff=" +
      d.to_string() + " tol=" + tol.to_string(),
    )
  }
}

///| Assert that two doubles are equal, `NaN` included.
fn assert_same(a : Double, b : Double) -> Unit {
  if a.is_nan() && b.is_nan() {
    return
  }
  assert_close(a, b, 1.0e-12)
}

///| The conditional probability distribution of the node b.
fn cpd_b() -> @cpd.CpdTable {
  @cpd.CpdTable::new(
    "b",
    ["x", "y", "z"],
    ["d", "e"],
    [["False", "True"], ["False", "True"]],
    [
      0.75, 0.4117647058823529, 0.65, 0.2,
      0.25, 0.058823529411764705, 0.35, 0.2,
      0.0, 0.5294117647058824, 0.0, 0.6,
    ],
  )
}

///| The conditional probability distribution of the node a.
fn cpd_a() -> @cpd.CpdTable {
  @cpd.CpdTable::new(
    "a",
    ["a", "b", "c", "d"],
    ["b", "d"],
    [["x", "y", "z"], ["False", "True"]],
    [
      0.2653061224489796, 0.21428571428571427, 0.06666666666666667, 0.25,
      0.4444444444444444, 0.0,
      0.1836734693877551, 0.21428571428571427, 0.2, 0.25, 0.2222222222222222,
      0.6666666666666666,
      0.2857142857142857, 0.2857142857142857, 0.4, 0.25, 0.3333333333333333,
      0.3333333333333333,
      0.2653061224489796, 0.2857142857142857, 0.3333333333333333, 0.25, 0.0, 0.0,
    ],
  )
}

test "pd to tabular cpd" {
  let cpd = @cpd.pd_to_tabular_cpd(cpd_b())
  assert_eq(cpd.variable(), "b")
  assert_eq(cpd.evidence(), ["d", "e"])
  assert_eq(cpd.evidence_card(), [2, 2])
  assert_eq(cpd.variable_card(), 3)
  assert_eq(cpd.n_cols(), 4)
  assert_close(cpd.get(0, 0), 0.75, 1.0e-12)
  assert_close(cpd.get(1, 3), 0.2, 1.0e-12)
  assert_true(cpd.is_normalized())
}

test "tabular cpd to pd" {
  let cpd = @cpd.pd_to_tabular_cpd(cpd_b())
  let table = @cpd.tabular_cpd_to_pd(cpd)
  assert_eq(table.variable(), "b")
  assert_eq(table.states(), ["x", "y", "z"])
  assert_eq(table.parents(), ["d", "e"])
  assert_eq(table.parent_states(), [["False", "True"], ["False", "True"]])
  assert_eq(table.values(), cpd_b().values())
}

test "the column of a parent configuration" {
  // the columns follow the order of the MultiIndex of the pandas original:
  // the last parent varies fastest
  let cpd = @cpd.pd_to_tabular_cpd(cpd_b())
  assert_eq(cpd.column_index([0, 0]), 0)
  assert_eq(cpd.column_index([0, 1]), 1)
  assert_eq(cpd.column_index([1, 0]), 2)
  assert_eq(cpd.column_index([1, 1]), 3)
}

test "the configurations of the parents" {
  let table = @cpd.CpdTable::new(
    "c",
    ["0", "1"],
    ["b", "d", "e"],
    [["x", "y", "z"], ["False", "True"], ["False", "True"]],
    [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
      13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
      24.0,
    ],
  )
  let configs = table.column_configs()
  assert_eq(configs.length(), 12)
  assert_eq(configs[0], ["x", "False", "False"])
  assert_eq(configs[1], ["x", "False", "True"])
  assert_eq(configs[2], ["x", "True", "False"])
  assert_eq(configs[4], ["y", "False", "False"])
  assert_eq(configs[6], ["y", "True", "False"])
  assert_eq(configs[11], ["z", "True", "True"])
}

test "the names of the columns" {
  let table = @cpd.CpdTable::new(
    "c",
    ["0", "1"],
    ["b", "d"],
    [["x", "y"], ["False", "True"]],
    [1.0, 2.0, 3.0, 4.0],
  )
  assert_eq(
    table.column_names(),
    ["b=x|d=False", "b=x|d=True", "b=y|d=False", "b=y|d=True"],
  )
}

test "the product of two conditional probability distributions" {
  let product = @cpd.cpd_multiplication([cpd_a(), cpd_b()], true)
  assert_eq(product.variable(), "a")
  assert_eq(product.states(), ["a", "b", "c", "d"])
  assert_eq(product.parents(), ["b", "d", "e"])
  assert_eq(product.parent_states(), [
    ["x", "y", "z"],
    ["False", "True"],
    ["False", "True"],
  ])
  let expected = [
    0.2653061224489796, 0.2653061224489796, 0.21428571428571427,
    0.21428571428571427, 0.06666666666666667, 0.06666666666666667, 0.25, 0.25,
    0.0 / 0.0, 0.4444444444444444, 0.0 / 0.0, 0.0,
    0.1836734693877551, 0.1836734693877551, 0.21428571428571427,
    0.21428571428571427, 0.2, 0.2, 0.25, 0.25, 0.0 / 0.0, 0.2222222222222222,
    0.0 / 0.0, 0.6666666666666666,
    0.2857142857142857, 0.2857142857142857, 0.2857142857142857,
    0.2857142857142857, 0.4, 0.4, 0.25, 0.25, 0.0 / 0.0, 0.3333333333333333,
    0.0 / 0.0, 0.3333333333333333,
    0.2653061224489796, 0.2653061224489796, 0.2857142857142857,
    0.2857142857142857, 0.3333333333333333, 0.3333333333333333, 0.25, 0.25,
    0.0 / 0.0, 0.0, 0.0 / 0.0, 0.0,
  ]
  let values = product.values()
  assert_eq(values.length(), expected.length())
  for i = 0; i < expected.length(); i = i + 1 {
    assert_same(values[i], expected[i])
  }
}

test "the product without normalisation" {
  let product = @cpd.cpd_multiplication([cpd_a(), cpd_b()], false)
  // the first column is the product of the first columns of both tables
  assert_close(product.get(0, 0), 0.2653061224489796 * 0.75, 1.0e-12)
  assert_close(product.get(1, 0), 0.1836734693877551 * 0.75, 1.0e-12)
}

test "the product of two tables" {
  let product = @cpd.cpd_product(cpd_a(), cpd_b())
  assert_eq(product.variable(), "a")
  assert_eq(product.parents(), ["b", "d", "e"])
  assert_close(product.get(0, 0), 0.2653061224489796 * 0.75, 1.0e-12)
}

test "the normalisation of a conditional probability distribution" {
  let cpd = @cpd.pd_to_tabular_cpd(cpd_b())
  assert_true(cpd.is_normalized())
}

test "an unnormalised conditional probability distribution" {
  let table = @cpd.CpdTable::new(
    "b",
    ["x", "y", "z"],
    ["d", "e"],
    [["False", "True"], ["False", "True"]],
    [
      0.2, 1.0, 0.4, 0.1,
      0.7, 2.0, 3.0, 0.1,
      0.3, 1.0, 0.6, 5.8,
    ],
  )
  let cpd = @cpd.pd_to_tabular_cpd(table)
  assert_true(!cpd.is_normalized())
  cpd.normalize()
  assert_true(cpd.is_normalized())
}
