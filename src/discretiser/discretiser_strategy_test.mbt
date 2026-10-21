///| The port of `tests/discretiser/test_decision_tree.py`.

///| One column of the iris matrix.
fn iris_values(j : Int) -> Array[Double] {
  let matrix = @dtree.iris_matrix()
  let out = Array(capacity=matrix.length())
  for row in matrix {
    out.push(row[j])
  }
  out
}

///| The columns of the iris matrix, one column per requested feature.
fn iris_columns(indices : Array[Int]) -> Array[Array[Double]] {
  let out = Array(capacity=indices.length())
  for j in indices {
    out.push(iris_values(j))
  }
  out
}

///| The names of the four iris features.
fn iris_names() -> Array[String] {
  ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
}

///| The iris target as doubles.
fn iris_target_double() -> Array[Double] {
  let out = Array(capacity=0)
  for v in @dtree.iris_target() {
    out.push(v.to_double())
  }
  out
}

///| The bins of one transformed column.
fn bins_of(values : Array[Double]) -> Array[Int] {
  let out = Array(capacity=values.length())
  for v in values {
    out.push(v.to_int())
  }
  out
}

///| The bins, grouped in rows of `width` values.
fn reshape(values : Array[Int], width : Int) -> Array[Array[Int]] {
  let n_rows = values.length() / width
  let rows = Array(capacity=n_rows)
  for i = 0; i < n_rows; i = i + 1 {
    let row = Array(capacity=width)
    for j = 0; j < width; j = j + 1 {
      row.push(values[i * width + j])
    }
    rows.push(row)
  }
  rows
}

///| The parameters of the decision trees of the tests.
fn classifier_params(
  max_depth : Int,
  random_state : Int?,
) -> @dtree.TreeParams {
  @dtree.TreeParams::new(
    Some(max_depth),
    random_state,
    2,
    1,
    @dtree.Criterion::Gini,
  )
}

///| The parameters of the regressor of the tests.
fn regressor_params(max_depth : Int) -> @dtree.TreeParams {
  @dtree.TreeParams::new(
    Some(max_depth),
    None,
    2,
    1,
    @dtree.Criterion::SquaredError,
  )
}

test "the single mode discretises a continuous feature" {
  let column = [@dtree.diabetes_s6()]
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="single",
    split_unselected_feat=false,
    tree_params=regressor_params(2),
  ).unwrap()
  let fitted = d
    .fit(["s6"], column, @dtree.diabetes_target(), true)
    .unwrap()
  let out = fitted.transform(["s6"], column)
  assert_eq(reshape(bins_of(out.values[0]), 13), diabetes_ground_truth())
}

test "the single mode discretises a categorical feature" {
  let column = iris_columns([3])
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="single",
    split_unselected_feat=false,
    tree_params=classifier_params(2, None),
  ).unwrap()
  let fitted = d
    .fit(["petal width (cm)"], column, iris_target_double(), false)
    .unwrap()
  let out = fitted.transform(["petal width (cm)"], column)
  assert_eq(reshape(bins_of(out.values[0]), 15), petal_width_single_ground_truth())
}

test "an invalid mode is rejected" {
  match
    @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
      mode="invalid",
      split_unselected_feat=false,
      tree_params=classifier_params(2, None),
    ) {
    Err(message) => assert_true(
      message.contains(
        "mode, `invalid` is not valid, please choose in ['single', 'multi']",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "a column that is not a feature is left unchanged" {
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="multi",
    split_unselected_feat=false,
    tree_params=classifier_params(3, Some(2020)),
  ).unwrap()
  let fitted = d
    .fit(
      ["sepal length (cm)", "petal length (cm)"],
      iris_columns([0, 2]),
      iris_target_double(),
      false,
    )
    .unwrap()
  let out = fitted.transform(["sepal width (cm)"], iris_columns([1]))
  assert_eq(out.values[0], iris_values(1))
  assert_eq(out.warnings.length(), 1)
  assert_true(out.warnings[0].contains("The column is left unchanged"))
}

test "the unselected features are split when they are asked for" {
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="multi",
    split_unselected_feat=true,
    tree_params=classifier_params(3, Some(2020)),
  ).unwrap()
  let fitted = d
    .fit(iris_names(), iris_columns([0, 1, 2, 3]), iris_target_double(), false)
    .unwrap()
  let out = fitted.transform(["sepal width (cm)"], iris_columns([1]))
  assert_eq(reshape(bins_of(out.values[0]), 15), sepal_width_kept_ground_truth())
}

test "the multi mode discretises the features the tree selected" {
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="multi",
    split_unselected_feat=false,
    tree_params=classifier_params(3, Some(2020)),
  ).unwrap()
  let fitted = d
    .fit(iris_names(), iris_columns([0, 1, 2, 3]), iris_target_double(), false)
    .unwrap()
  let petal_length = fitted.transform(["petal length (cm)"], iris_columns([2]))
  let petal_width = fitted.transform(["petal width (cm)"], iris_columns([3]))
  assert_eq(
    reshape(bins_of(petal_length.values[0]), 15),
    petal_length_multi_ground_truth(),
  )
  assert_eq(
    reshape(bins_of(petal_width.values[0]), 15),
    petal_width_multi_ground_truth(),
  )
}

test "the unselected features keep their values" {
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="multi",
    split_unselected_feat=false,
    tree_params=classifier_params(3, Some(2020)),
  ).unwrap()
  let fitted = d
    .fit(iris_names(), iris_columns([0, 1, 2, 3]), iris_target_double(), false)
    .unwrap()
  let out = fitted.transform(["sepal width (cm)"], iris_columns([1]))
  assert_eq(out.values[0], iris_values(1))
  // The feature is one of the fitted features, so no warning is logged.
  assert_eq(out.warnings.length(), 0)
}

test "the default arguments use a tree of depth two" {
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new().unwrap()
  assert_eq(d.tree_params().max_depth(), Some(2))
  assert_eq(d.mode().name(), "single")
}

test "the single mode discretises every feature" {
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="single",
    split_unselected_feat=false,
    tree_params=classifier_params(2, Some(2020)),
  ).unwrap()
  let fitted = d
    .fit(iris_names(), iris_columns([0, 1, 2, 3]), iris_target_double(), false)
    .unwrap()
  let out = fitted.transform(iris_names(), iris_columns([0, 1, 2, 3]))
  assert_eq(
    reshape(bins_of(out.values[0]), 15),
    sepal_length_single_ground_truth(),
  )
  assert_eq(
    reshape(bins_of(out.values[1]), 15),
    sepal_width_single_ground_truth(),
  )
  assert_eq(
    reshape(bins_of(out.values[2]), 15),
    petal_length_single_ground_truth(),
  )
  assert_eq(
    reshape(bins_of(out.values[3]), 15),
    petal_width_single_ground_truth(),
  )
}

test "the multi mode discretises every feature" {
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="multi",
    split_unselected_feat=false,
    tree_params=classifier_params(3, Some(2020)),
  ).unwrap()
  let fitted = d
    .fit(iris_names(), iris_columns([0, 1, 2, 3]), iris_target_double(), false)
    .unwrap()
  let out = fitted.transform(iris_names(), iris_columns([0, 1, 2, 3]))
  // The tree did not select the first two features, they keep their values.
  assert_eq(out.values[0], iris_values(0))
  assert_eq(out.values[1], iris_values(1))
  assert_eq(
    reshape(bins_of(out.values[2]), 15),
    petal_length_multi_ground_truth(),
  )
  assert_eq(
    reshape(bins_of(out.values[3]), 15),
    petal_width_multi_ground_truth(),
  )
}

test "the transform of a sample of the iris data" {
  let (sepal, target) = @dtree.iris_sample_50()
  let column = [sepal]
  let target_double = Array(capacity=0)
  for v in target {
    target_double.push(v.to_double())
  }
  let d = @discretiser.DecisionTreeSupervisedDiscretiserMethod::new(
    mode="single",
    split_unselected_feat=false,
    tree_params=classifier_params(2, None),
  ).unwrap()
  let fitted = d
    .fit(["sepal length (cm)"], column, target_double, false)
    .unwrap()
  let out = fitted.transform(["sepal length (cm)"], column)
  assert_eq(reshape(bins_of(out.values[0]), 5), shuffled_ground_truth())
}
