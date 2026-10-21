///| The port of `tests/discretiser/test_mdlp.py`.

///| The expected discretisation of the iris feature `sepal length (cm)`.
///
/// The array is the ground truth of the Python test, row major. The causalnex
/// discretiser bins the values with `numpy.digitize`, so a value that is
/// exactly a cut point belongs to the lower bin.
fn mdlp_ground_truth() -> Array[Array[Int]] {
  [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 2, 2, 2, 1, 2, 1, 2, 0, 2, 0],
    [0, 2, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 2, 2, 2],
    [2, 2, 2, 2, 1, 1, 1, 1, 2, 0, 2, 2, 2, 1, 1],
    [1, 2, 1, 0, 1, 1, 1, 2, 0, 1, 2, 1, 2, 2, 2],
    [2, 0, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2],
    [2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2],
  ]
}

///| The iris feature `sepal length (cm)` as one column.
fn mdlp_iris_sepal_length() -> Array[Double] {
  let matrix = @dtree.iris_matrix()
  let out = Array(capacity=matrix.length())
  for row in matrix {
    out.push(row[0])
  }
  out
}

///| The iris target as doubles.
fn mdlp_iris_target() -> Array[Double] {
  let out = Array(capacity=0)
  for v in @dtree.iris_target() {
    out.push(v.to_double())
  }
  out
}

///| The bins of one transformed column.
fn mdlp_bins_of(values : Array[Double]) -> Array[Int] {
  let out = Array(capacity=values.length())
  for v in values {
    out.push(v.to_int())
  }
  out
}

///| The bins, grouped in rows of `width` values.
fn mdlp_reshape(values : Array[Int], width : Int) -> Array[Array[Int]] {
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

///| The arguments of the MDLP discretiser of the Python tests.
fn mdlp_args() -> @discretiser.MDLPArgs {
  @discretiser.MDLPArgs::new(
    0,
    1.0e-3,
    @mdlp.MDLPDtype::Int,
    Some(2020),
  )
}

test "the MDLP discretiser reproduces the ground truth of the iris data" {
  let d = @discretiser.MDLPSupervisedDiscretiserMethod::new(mdlp_args())
  let fitted = d
    .fit(
      ["sepal length (cm)"],
      [mdlp_iris_sepal_length()],
      mdlp_iris_target(),
      false,
    )
    .unwrap()
  let out = fitted.transform(
    ["sepal length (cm)"],
    [mdlp_iris_sepal_length()],
  )
  assert_eq(mdlp_reshape(mdlp_bins_of(out.values[0]), 15), mdlp_ground_truth())
}

test "the MDLP discretiser learns the cut points of the feature" {
  let d = @discretiser.MDLPSupervisedDiscretiserMethod::new(mdlp_args())
  let fitted = d
    .fit(
      ["sepal length (cm)"],
      [mdlp_iris_sepal_length()],
      mdlp_iris_target(),
      false,
    )
    .unwrap()
  let thresholds = fitted.map_thresholds()
  let points = match thresholds.get("sepal length (cm)") {
    Some(p) => p
    None => []
  }
  assert_eq(points.length(), 2)
  assert_eq(fitted.feat_names(), ["sepal length (cm)"])
}

test "the MDLP discretiser rejects a continuous target" {
  let d = @discretiser.MDLPSupervisedDiscretiserMethod::new(mdlp_args())
  match
    d.fit(
      ["sepal length (cm)"],
      [mdlp_iris_sepal_length()],
      mdlp_iris_target(),
      true,
    ) {
    Err(message) => assert_true(
      message.contains(
        "Target variable should not be continuous when using MDLP.",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "the default arguments of the MDLP discretiser" {
  let d = @discretiser.MDLPSupervisedDiscretiserMethod::new(
    @discretiser.MDLPArgs::default(),
  )
  let args = d.mdlp_args()
  assert_eq(args.min_depth(), 0)
  assert_eq(args.min_split(), 1.0e-3)
  assert_eq(args.dtype().name(), "int")
}
