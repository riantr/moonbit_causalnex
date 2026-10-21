///| The MDLP algorithm, checked against the reference implementation of the
///| `mdlp-discretization` package.

test "MDLP splits a well separated feature" {
  let x = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
  let y = [0, 0, 1, 1, 2, 2]
  let mdlp = @mdlp.MDLP::new(0, 1.0e-3, @mdlp.MDLPDtype::Int).fit(x, y)
  let cuts = mdlp.cut_points()
  assert_eq(cuts.length(), 1)
  assert_eq(cuts[0].length(), 2)
  assert_close(cuts[0][0], 2.5, 1.0e-12)
  assert_close(cuts[0][1], 4.5, 1.0e-12)
  let bins = mdlp.transform(x)
  assert_eq(bins[0], [0])
  assert_eq(bins[1], [0])
  assert_eq(bins[2], [1])
  assert_eq(bins[3], [1])
  assert_eq(bins[4], [2])
  assert_eq(bins[5], [2])
}

test "MDLP finds no cut point when the classes are interleaved" {
  let x = [[1.0], [1.0], [2.0], [2.0], [3.0], [3.0]]
  let y = [0, 1, 0, 1, 0, 1]
  let mdlp = @mdlp.MDLP::new(0, 1.0e-3, @mdlp.MDLPDtype::Int).fit(x, y)
  let cuts = mdlp.cut_points()
  assert_eq(cuts.length(), 1)
  assert_eq(cuts[0].length(), 0)
  let bins = mdlp.transform(x)
  assert_eq(bins[0], [0])
  assert_eq(bins[5], [0])
}

test "MDLP keeps the minimum and maximum of every feature" {
  let x = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
  let y = [0, 1, 1]
  let mdlp = @mdlp.MDLP::new(0, 1.0e-3, @mdlp.MDLPDtype::Int).fit(x, y)
  assert_eq(mdlp.mins(), [1.0, 10.0])
  assert_eq(mdlp.maxs(), [3.0, 30.0])
}

test "MDLP can return floating point bins" {
  let x = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
  let y = [0, 0, 1, 1, 2, 2]
  let mdlp = @mdlp.MDLP::new(0, 1.0e-3, @mdlp.MDLPDtype::Float).fit(x, y)
  let bins = mdlp.transform_float(x)
  assert_eq(bins[0], [0.0])
  assert_eq(bins[2], [1.0])
  assert_eq(bins[4], [2.0])
  assert_eq(@mdlp.MDLPDtype::name(@mdlp.MDLPDtype::Int), "int")
  assert_eq(@mdlp.MDLPDtype::name(@mdlp.MDLPDtype::Float), "float")
}

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}
