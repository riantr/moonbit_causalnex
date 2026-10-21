// Port of `tests/structure/test_categorical_variable_mapper.py`.
//
// The Python test uses arbitrary hashables as variable names (`True`, `0`
// and the tuple `(0, 1)`). The MoonBit `StructureModel` addresses nodes by
// name, so the variables are spelled with their Python `str()` form:
// "B", "C", "True", "0" and "(0, 1)".

///| The schema used by the Python test fixture.
fn fixture_schema() -> @cvm.Schema {
  [
    ("B", "binary"),
    ("C", "categorical:5"),
    ("True", "binary"),
    ("0", "categorical:3"),
    ("(0, 1)", "continuous"),
  ]
}

fn fixture_mapper() -> @cvm.VariableFeatureMapper {
  @cvm.VariableFeatureMapper::new(fixture_schema()).unwrap()
}

///| Parse a run of decimal digits.
fn parse_int(s : String) -> Int {
  let mut acc = 0
  for ch in s.iter() {
    if ch >= '0' && ch <= '9' {
      acc = acc * 10 + (ch.to_int() - 48)
    }
  }
  acc
}

///| The cardinality declared by a `categorical:<n>` type string.
fn cardinality_of(type_string : String) -> Int {
  let parts = type_string.split(":").to_array()
  parse_int(parts[parts.length() - 1].to_owned())
}

///| Assert that a result is an error carrying the given message fragment.
fn[T] assert_err_contains(
  res : Result[T, String],
  fragment : String,
) -> Unit raise {
  match res {
    Ok(_) => assert_true(false)
    Err(e) => assert_true(e.contains(fragment))
  }
}

test "test_get_indices" {
  let mapper = fixture_mapper()
  assert_eq(mapper.get_indices("B").unwrap()[0], 0)

  // binary + continuous first (3 variables), C comes before 0 in the
  // schema, hence the first index is 4
  assert_eq(mapper.get_indices("C").unwrap(), [3, 4, 5, 6, 7])
}

test "test_get_feature_index" {
  let mapper = fixture_mapper()
  assert_eq(mapper.get_feature_index("B").unwrap(), 0)
  assert_eq(mapper.get_feature_index("C_0").unwrap(), 3)
  // The 0 variable will be converted to a string when we
  assert_eq(mapper.get_feature_index("0_0").unwrap(), 8)
}

test "test_is_var_of_type" {
  let mapper = fixture_mapper()
  assert_true(mapper.is_var_of_type("B", "binary").unwrap())
  assert_true(mapper.is_var_of_type("(0, 1)", "continuous").unwrap())
  assert_true(mapper.is_var_of_type("0", "categorical").unwrap())
  assert_true(mapper.is_var_of_type("C", "categorical").unwrap())

  assert_false(mapper.is_var_of_type("B", "continuous").unwrap())

  assert_err_contains(
    mapper.is_var_of_type("B", "unknown"),
    "Unsupported variable type unknown",
  )
}

test "test_get_feature_index_valueerror" {
  // Using a categorical variable instead of the one-hot encoded feature.
  let mapper = fixture_mapper()
  assert_err_contains(
    mapper.get_feature_index("C"),
    "Input is not a feature",
  )
}

test "test_get_indices_squeeze" {
  let mapper = fixture_mapper()
  // squeeze for binary
  let x = mapper.get_indices_squeeze("B").unwrap()
  let y = mapper.get_indices("B").unwrap()
  assert_eq(x, y[0])

  // squeeze for continuous
  let x = mapper.get_indices_squeeze("(0, 1)").unwrap()
  let y = mapper.get_indices("(0, 1)").unwrap()
  assert_eq(x, y[0])

  // no effect for categorical variables: they keep the full index list
  let y = mapper.get_indices("C").unwrap()
  assert_eq(y, [3, 4, 5, 6, 7])
  assert_err_contains(
    mapper.get_indices_squeeze("C"),
    "Categorical variable C has no single index",
  )
}

test "test_get_indices_empty_iterator" {
  let graph = @graph.StructureModel::new()
  // add node without parents:
  graph.add_node("10")
  let mapper = fixture_mapper()
  let x = mapper.get_indices_list(graph.predecessors("10")).unwrap()
  assert_eq(x.length(), 0)
}

test "test_get_indices_valuerror" {
  let mapper = fixture_mapper()
  assert_err_contains(
    mapper.get_indices("A"),
    "Provide a valid variable name",
  )
  assert_err_contains(
    mapper.get_indices_list(["A"]),
    "Provide a valid variable name",
  )
}

test "test_get_categorical_indices" {
  let mapper = fixture_mapper()
  let schema = fixture_schema()
  let cat_indices = mapper.get_categorical_indices()
  let mut n_cat_features = 0
  for kv in schema {
    if kv.1.contains("categorical") {
      n_cat_features = n_cat_features + 1
    }
  }
  assert_eq(cat_indices.length(), n_cat_features)

  let cat_cardinality = [5, 3]
  for ix = 0; ix < cat_cardinality.length(); ix = ix + 1 {
    assert_eq(cat_indices[ix].length(), cat_cardinality[ix])
  }
}

test "test_get_feature_names" {
  let mapper = fixture_mapper()
  let schema = fixture_schema()
  for kv in schema {
    let var_name = kv.0
    let var_schema = kv.1
    if var_schema == "binary" || var_schema == "continuous" {
      assert_eq(mapper.get_feature_names_of(var_name), [var_name])
    } else if var_schema.contains("categorical") {
      let names = mapper.get_feature_names_of(var_name)
      for n in names {
        assert_true(n.has_prefix(var_name))
      }
      assert_eq(names.length(), cardinality_of(var_schema))
    }
  }
  let all = mapper.get_feature_names()
  for f in mapper.feature_list() {
    assert_true(all.contains(f))
  }
}

test "test_n_variables_len" {
  let mapper = fixture_mapper()
  assert_eq(mapper.n_variables(), fixture_schema().length())
}

test "test_n_features_len" {
  let mapper = fixture_mapper()
  let mut expected = 0
  for kv in fixture_schema() {
    if kv.1.contains("categorical") {
      expected = expected + cardinality_of(kv.1)
    } else {
      expected = expected + 1
    }
  }
  assert_eq(mapper.n_features(), expected)
}

test "test_single_data_type" {
  for data_type in ["continuous", "binary", "categorical:3"] {
    let schema = [
      ("A", data_type),
      ("b", data_type),
      ("0", data_type),
      ("(0, 1)", data_type),
      ("True", data_type),
    ]
    let mapper = @cvm.VariableFeatureMapper::new(schema).unwrap()
    let key = if data_type.contains("categorical") {
      "categorical"
    } else {
      data_type
    }
    for kv in schema {
      assert_true(mapper.get_var_of_type(key).unwrap().contains(kv.0))
    }
  }
}

test "test_all_but_one_data_type" {
  let data_types = @cvm.permissible_types()
  for excluded_data_type in ["continuous", "binary", "categorical"] {
    // create schema with all data types but one, each data type has 3 entries:
    let schema : @cvm.Schema = []
    for iy in 0..<3 {
      for ix in 0..<data_types.length() {
        let dtype = data_types[ix]
        if dtype != excluded_data_type {
          schema.push(((data_types.length() * iy + ix).to_string(), dtype))
        }
      }
    }
    let schema_with_cardinality : @cvm.Schema = []
    for kv in schema {
      let v = if kv.1.contains("categorical") {
        kv.1 + ":3"
      } else {
        kv.1
      }
      schema_with_cardinality.push((kv.0, v))
    }
    let mapper = @cvm.VariableFeatureMapper::new(schema_with_cardinality).unwrap()
    for kv in schema {
      assert_true(mapper.get_var_of_type(kv.1).unwrap().contains(kv.0))
    }
  }
}

test "TestValidateSchema::test_unknown_data_type" {
  assert_err_contains(
    @cvm.validate_schema(["new"], "continuous", [("new", "unknown")]),
    "Unknown data type",
  )
}

test "TestValidateSchema::test_missing_cardinality" {
  assert_err_contains(
    @cvm.validate_schema(["new"], "continuous", [("new", "categorical:")]),
    "Missing cardinality for categorical",
  )
  assert_err_contains(
    @cvm.validate_schema(["new"], "continuous", [("new", "categorical:01")]),
    "Missing cardinality for categorical",
  )
  let ok = @cvm.validate_schema(["new"], "continuous", [("new", "categorical:100")])
  assert_eq(ok.unwrap(), [("new", "categorical:100")])
}

test "TestValidateSchema::test_unknown_default_schema" {
  assert_err_contains(
    @cvm.validate_schema(["new"], "unknown", []),
    "Unknown default data type",
  )
}

test "TestValidateSchema::test_imputation" {
  let default_schema = "continuous"
  let new_schema = @cvm.validate_schema(["new"], default_schema, []).unwrap()
  assert_eq(new_schema[0].1, default_schema)
}

test "TestValidateSchema::test_correct_schema" {
  let schema = fixture_schema()
  let new_schema = @cvm.validate_schema(
    ["B", "C", "True", "0", "(0, 1)"],
    "continuous",
    schema,
  ).unwrap()
  assert_eq(new_schema, schema)
}
