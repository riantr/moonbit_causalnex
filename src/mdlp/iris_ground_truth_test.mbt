///| The ground truth of the `mdlp-discretization` package, checked against the
///| iris dataset of scikit-learn.
///
/// The array is the output of `mdlp.discretization.MDLP.transform` for the
/// iris feature `sepal length (cm)`, row major. The `mdlp` package bins a
/// value with the number of cut points that are *strictly* smaller than it,
/// which differs from the `numpy.digitize` of the causalnex discretiser for
/// the values that are exactly a cut point.
fn iris_sepal_length_ground_truth() -> Array[Array[Int]] {
  [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 2, 2, 2, 0, 2, 1, 2, 0, 2, 0],
    [0, 2, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 2, 2, 2],
    [2, 2, 2, 2, 1, 0, 0, 1, 2, 0, 2, 2, 2, 1, 0],
    [0, 2, 1, 0, 1, 1, 1, 2, 0, 1, 2, 1, 2, 2, 2],
    [2, 0, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2],
    [2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2],
  ]
}

///| The iris feature `sepal length (cm)` as a single column matrix.
fn iris_sepal_length() -> Array[Array[Double]] {
  let matrix = @dtree.iris_matrix()
  let out = Array(capacity=matrix.length())
  for row in matrix {
    out.push([row[0]])
  }
  out
}

///| The bins of the values, grouped in rows of `width` values.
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

test "MDLP reproduces the reference cut points of the iris data" {
  let x = iris_sepal_length()
  let mdlp = @mdlp.MDLP::new(0, 1.0e-3, @mdlp.MDLPDtype::Int).fit(
    x,
    @dtree.iris_target(),
  )
  let cuts = mdlp.cut_points()
  assert_eq(cuts.length(), 1)
  assert_eq(cuts[0].length(), 2)
  assert_close(cuts[0][0], 5.5, 1.0e-12)
  assert_close(cuts[0][1], 5.800000190734863, 1.0e-12)
  assert_eq(mdlp.mins(), [4.3])
  assert_eq(mdlp.maxs(), [7.9])
}

test "MDLP reproduces the reference bins of the iris data" {
  let x = iris_sepal_length()
  let mdlp = @mdlp.MDLP::new(0, 1.0e-3, @mdlp.MDLPDtype::Int).fit(
    x,
    @dtree.iris_target(),
  )
  let bins = mdlp.transform(x)
  let flat = Array(capacity=bins.length())
  for row in bins {
    for b in row {
      flat.push(b)
    }
  }
  assert_eq(reshape(flat, 15), iris_sepal_length_ground_truth())
}
