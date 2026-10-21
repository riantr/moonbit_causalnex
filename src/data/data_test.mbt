// The pandas stand-in: Value, Series and DataFrame.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

test "Value compares and renders like a Python scalar" {
  assert_true(@data.Value::Int(1).equal(@data.Value::Int(1)))
  assert_false(@data.Value::Int(1).equal(@data.Value::Int(2)))
  assert_true(@data.Value::Float(1.0).equal(@data.Value::Float(1.0)))
  assert_true(@data.Value::Str("a").equal(@data.Value::Str("a")))
  assert_eq(@data.Value::Int(1).compare(@data.Value::Int(2)), -1)
  assert_eq(@data.Value::Int(2).compare(@data.Value::Int(2)), 0)
  assert_eq(@data.Value::Int(3).compare(@data.Value::Int(2)), 1)
  // Numbers sort before strings, mirroring the intuition of a mixed column.
  assert_eq(@data.Value::Int(3).compare(@data.Value::Str("a")), -1)
  assert_eq(@data.Value::Null.to_repr(), "None")
  assert_eq(@data.Value::Bool(true).to_repr(), "True")
  assert_eq(@data.Value::Bool(false).to_repr(), "False")
  assert_eq(@data.Value::Int(3).to_repr(), "3")
  assert_eq(@data.Value::Float(3.0).to_repr(), "3.0")
  assert_eq(@data.Value::Str("x").to_repr(), "\"x\"")
}

test "Value exposes numeric and textual views" {
  assert_true(@data.Value::Int(3).is_numeric())
  assert_true(@data.Value::Float(3.5).is_numeric())
  assert_false(@data.Value::Str("3").is_numeric())
  assert_true(@data.Value::Null.is_null())
  assert_true(@data.Value::Bool(true).is_bool())
  assert_false(@data.Value::Int(1).is_bool())
  assert_close(@data.Value::Int(3).as_float(), 3.0, 1.0e-12)
  assert_close(@data.Value::Bool(true).as_float(), 1.0, 1.0e-12)
  assert_eq(@data.Value::Float(3.7).as_int(), 3)
  assert_eq(@data.Value::Str("x").as_str(), "x")
  assert_true(@data.Value::Bool(true).as_bool())
  assert_false(@data.Value::Null.as_bool())
  assert_close(@data.Value::Int(3).to_numeric().unwrap(), 3.0, 1.0e-12)
  assert_true(@data.Value::Str("3").to_numeric() is None)
  // The key is unique per value so it can be used to key a map.
  assert_true(@data.Value::Int(1).key() != @data.Value::Str("1").key())
  assert_eq(@data.Value::Int(1).key(), @data.Value::Int(1).key())
}

test "Series keeps values, uniques and counts" {
  let s = @data.Series::named("x", [
    @data.Value::Str("b"),
    @data.Value::Str("a"),
    @data.Value::Str("b"),
  ])
  assert_eq(s.len(), 3)
  assert_true(s.get(0).equal(@data.Value::Str("b")))
  assert_eq(s.unique().length(), 2)
  assert_eq(
    s.unique_sorted().map(fn(v) { v.as_str() }),
    ["a", "b"],
  )
  let counts = s.value_counts()
  assert_eq(counts.length(), 2)
  assert_eq(counts[0].0.as_str(), "b")
  assert_eq(counts[0].1, 2)
  assert_eq(counts[1].0.as_str(), "a")
  assert_eq(counts[1].1, 1)
  assert_eq(s.to_repr_list(), ["\"b\"", "\"a\"", "\"b\""])
}

test "Series supports mapping, filtering, sorting and equality" {
  let s = @data.Series::new([
    @data.Value::Int(3),
    @data.Value::Int(1),
    @data.Value::Int(2),
  ])
  assert_true(s.is_numeric())
  assert_false(s.is_bool())
  assert_eq(s.to_float_array(), [3.0, 1.0, 2.0])
  assert_eq(s.to_int_array(), [3, 1, 2])
  let doubled = s.map_values(fn(v) { @data.Value::Int(v.as_int() * 2) })
  assert_eq(doubled.to_int_array(), [6, 2, 4])
  let filtered = s.filter([true, false, true])
  assert_eq(filtered.to_int_array(), [3, 2])
  assert_eq(s.sort_values().to_int_array(), [1, 2, 3])
  assert_true(s.equals(s.copy()))
  assert_false(s.equals(filtered))
}

test "DataFrame keeps columns rectangular" {
  let df = @data.DataFrame::from_records(
    [
      [@data.Value::Int(1), @data.Value::Str("a")],
      [@data.Value::Int(2), @data.Value::Str("b")],
    ],
    ["n", "s"],
  )
  assert_eq(df.n_rows(), 2)
  assert_eq(df.n_cols(), 2)
  assert_eq(df.columns(), ["n", "s"])
  assert_true(df.has_column("n"))
  assert_false(df.has_column("missing"))
  assert_eq(df.column_index("s"), 1)
  assert_eq(df.column_index("missing"), -1)
  assert_eq(df.get_column("n").to_int_array(), [1, 2])
  assert_true(df.column("s") is Some(_))
  assert_true(df.column("missing") is None)
}

test "assigning to an empty frame keeps the given length" {
  // Regression: the first assignment used to be truncated to zero rows.
  let df = @data.DataFrame::new()
  df.assign("x", [@data.Value::Int(1), @data.Value::Int(2), @data.Value::Int(3)])
  assert_eq(df.n_rows(), 3)
  df.assign("y", [@data.Value::Int(4), @data.Value::Int(5), @data.Value::Int(6)])
  assert_eq(df.n_rows(), 3)
  assert_eq(df.get_column("y").to_int_array(), [4, 5, 6])
}

test "assigning a mismatched length pads with nulls" {
  let df = @data.DataFrame::new()
  df.assign("x", [@data.Value::Int(1), @data.Value::Int(2), @data.Value::Int(3)])
  df.assign("y", [@data.Value::Int(9)])
  assert_eq(df.n_rows(), 3)
  assert_true(df.get_column("y").get(1).is_null())
  assert_eq(df.get_column("y").get(0).as_int(), 9)
}

test "DataFrame selection, dropping and slicing" {
  let df = @data.DataFrame::from_records(
    [
      [@data.Value::Int(1), @data.Value::Str("a")],
      [@data.Value::Int(2), @data.Value::Str("b")],
      [@data.Value::Int(3), @data.Value::Str("c")],
    ],
    ["n", "s"],
  )
  assert_eq(df.select(["s"]).columns(), ["s"])
  assert_eq(df.drop(["s"]).columns(), ["n"])
  assert_eq(df.iloc([0, 2]).get_column("n").to_int_array(), [1, 3])
  assert_eq(df.filter_mask([true, false, true]).get_column("n").to_int_array(), [1, 3])
  assert_eq(
    df.filter_rows(fn(i, _f) { i > 0 }).get_column("n").to_int_array(),
    [2, 3],
  )
  assert_eq(df.head(2).get_column("n").to_int_array(), [1, 2])
  assert_eq(df.tail(2).get_column("n").to_int_array(), [2, 3])
  assert_eq(df.head(10).n_rows(), 3)
  assert_eq(df.row(1).length(), 2)
  assert_eq(df.to_records().length(), 3)
}

test "DataFrame numeric helpers" {
  let df = @data.DataFrame::from_records(
    [
      [@data.Value::Int(1), @data.Value::Str("a")],
      [@data.Value::Int(2), @data.Value::Str("b")],
    ],
    ["n", "s"],
  )
  assert_eq(df.numeric_columns(), ["n"])
  assert_eq(df.non_numeric_columns(), ["s"])
  assert_eq(df.select_numeric().columns(), ["n"])
  assert_eq(df.to_matrix(), [[1.0, 0.0], [2.0, 0.0]])
  assert_eq(df.to_dict().get("n").unwrap().length(), 2)
}

test "DataFrame copying, equality and sorting" {
  let df = @data.DataFrame::from_records(
    [
      [@data.Value::Int(2), @data.Value::Str("b")],
      [@data.Value::Int(1), @data.Value::Str("a")],
    ],
    ["n", "s"],
  )
  let c = df.copy()
  assert_true(df.equals(c))
  c.assign("n", [@data.Value::Int(9), @data.Value::Int(9)])
  assert_false(df.equals(c))
  let sorted = df.sort_by_column("n")
  assert_eq(sorted.get_column("n").to_int_array(), [1, 2])
  assert_eq(df.get_column("n").to_int_array(), [2, 1])
}

test "DataFrame concatenation keeps the row order" {
  let a = @data.DataFrame::from_column("x", ["1", "2"])
  let b = @data.DataFrame::from_column("x", ["3"])
  let c = @data.DataFrame::concat(a, b)
  assert_eq(c.n_rows(), 3)
  assert_eq(c.get_column("x").to_values().length(), 3)
}

test "DataFrame null handling" {
  let df = @data.DataFrame::from_records(
    [[@data.Value::Int(1)], [@data.Value::Null]],
    ["x"],
  )
  assert_eq(df.isnull("x"), [false, true])
  let filled = df.fillna(@data.Value::Int(0))
  assert_eq(filled.get_column("x").to_int_array(), [1, 0])
}

test "DataFrame row and column application" {
  let df = @data.DataFrame::from_records(
    [[@data.Value::Int(1), @data.Value::Int(2)], [@data.Value::Int(3), @data.Value::Int(4)]],
    ["a", "b"],
  )
  let doubled = df.apply_rows(fn(row) {
    [@data.Value::Int(row[0].as_int() * 2), @data.Value::Int(row[1].as_int() * 2)]
  })
  assert_eq(doubled.columns(), ["col0", "col1"])
  assert_eq(doubled.get_column("col0").to_int_array(), [2, 6])
  let shifted = df.apply_column("a", fn(v) { @data.Value::Int(v.as_int() + 10) })
  assert_eq(shifted.to_int_array(), [11, 13])
}

test "get_dummies one hot encodes a categorical column" {
  let df = @data.DataFrame::from_records(
    [[@data.Value::Int(1)], [@data.Value::Int(2)], [@data.Value::Int(1)]],
    ["c"],
  )
  let dummies = df.get_dummies("c")
  assert_eq(dummies.columns(), ["1", "2"])
  assert_eq(dummies.get_column("1").to_int_array(), [1, 0, 1])
  assert_eq(dummies.get_column("2").to_int_array(), [0, 1, 0])
}

test "group_by_sum aggregates the numeric columns" {
  let df = @data.DataFrame::from_records(
    [
      [@data.Value::Str("a"), @data.Value::Float(1.0)],
      [@data.Value::Str("b"), @data.Value::Float(2.0)],
      [@data.Value::Str("a"), @data.Value::Float(3.0)],
    ],
    ["g", "v"],
  )
  let grouped = df.group_by_sum(["g"])
  assert_eq(grouped.columns(), ["g", "v"])
  assert_eq(grouped.n_rows(), 2)
  assert_eq(
    grouped.get_column("g").to_values().map(fn(v) { v.as_str() }),
    ["a", "b"],
  )
  assert_eq(grouped.get_column("v").to_float_array(), [4.0, 2.0])
}
