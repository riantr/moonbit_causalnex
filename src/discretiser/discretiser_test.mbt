///| The port of `tests/test_preprocessing.py`.
///
/// The Python tests draw their data with the global numpy random state,
/// which cannot be reproduced. The port uses the same values where the order
/// of the data does not matter and a deterministic sample of the normal
/// distribution where the Python test relies on a random draw.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| The values `0, 1, ..., n - 1`.
fn integers(n : Int) -> Array[Double] {
  let out = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    out.push(i.to_double())
  }
  out
}

///| A value repeated `n` times.
fn repeated(value : Double, n : Int) -> Array[Double] {
  let out = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    out.push(value)
  }
  out
}

///| The number of values of every bin.
fn bin_counts(bins : Array[Int]) -> Array[Int] {
  let counts = Array(capacity=0)
  for b in bins {
    while counts.length() <= b {
      counts.push(0)
    }
    counts[b] = counts[b] + 1
  }
  counts
}

///| A discretiser of the uniform method.
fn uniform(buckets : Int) -> @discretiser.Discretiser {
  @discretiser.Discretiser::new("uniform", Some(buckets), None, None, None).unwrap()
}

///| A discretiser of the quantile method.
fn quantile(buckets : Int) -> @discretiser.Discretiser {
  @discretiser.Discretiser::new("quantile", Some(buckets), None, None, None)
  .unwrap()
}

///| A discretiser of the outlier method.
fn outlier(percentile : Double) -> @discretiser.Discretiser {
  @discretiser.Discretiser::new("outlier", None, Some(percentile), None, None)
  .unwrap()
}

///| A discretiser of the percentiles method.
fn percentiles(points : Array[Double]) -> @discretiser.Discretiser {
  @discretiser.Discretiser::new("percentiles", None, None, None, Some(points))
  .unwrap()
}

test "uniform fit creates exactly uniform splits when possible" {
  let fitted = uniform(5).fit(integers(21)).unwrap()
  let points = fitted.numeric_split_points()
  assert_eq(points.length(), 4)
  for n = 0; n < 2; n = n + 1 {
    assert_close(
      points[n + 1] - points[n],
      points[n + 2] - points[n + 1],
      1.0e-12,
    )
  }
}

test "uniform fit does not attempt to deal with identical split points" {
  let fitted = uniform(4).fit(repeated(1.0, 20)).unwrap()
  let points = fitted.numeric_split_points()
  assert_eq(points.length(), 3)
  for n = 0; n < 3; n = n + 1 {
    assert_close(points[n], 1.0, 1.0e-12)
  }
}

test "transform of a value larger than the fit range goes into the last bucket" {
  let fitted = uniform(4).fit(integers(10)).unwrap()
  assert_eq(fitted.transform([101.0]), [3])
}

test "transform of a value smaller than the fit range goes into the first bucket" {
  let fitted = uniform(4).fit(integers(10)).unwrap()
  assert_eq(fitted.transform([-101.0]), [0])
}

test "uniform fit transform gives the same result as fit and transform" {
  let data = integers(10)
  let fitted = uniform(4).fit(data).unwrap()
  let separated = fitted.transform(data)
  let together = uniform(4).fit_transform(data).unwrap()
  assert_eq(separated, together)
}

test "quantile fit of uniform data produces uniform splits" {
  let fitted = quantile(4).fit(integers(100001)).unwrap()
  let points = fitted.numeric_split_points()
  assert_eq(points.length(), 3)
  assert_close(points[0], 25000.0, 1.0e-9)
  assert_close(points[1], 50000.0, 1.0e-9)
  assert_close(points[2], 75000.0, 1.0e-9)
}

test "quantile fit of normal data produces the standard percentile splits" {
  let fitted = quantile(4).fit(@dtree.normal_sample(100001, 42)).unwrap()
  let points = fitted.numeric_split_points()
  assert_close(points[0], -0.675, 0.025)
  assert_close(points[1], 0.0, 0.025)
  assert_close(points[2], 0.675, 0.025)
}

test "quantile transform of normal data fills every bucket" {
  let data = @dtree.normal_sample(100001, 42)
  let fitted = quantile(4).fit(data).unwrap()
  let counts = bin_counts(fitted.transform(data))
  assert_eq(counts.length(), 4)
  assert_eq(counts[0], 25000)
  assert_eq(counts[1], 25000)
  assert_eq(counts[2], 25000)
  assert_eq(counts[3], 25001)
}

test "quantile fit transform gives the same result as fit and transform" {
  let data = integers(10)
  let fitted = quantile(4).fit(data).unwrap()
  let separated = fitted.transform(data)
  let together = quantile(4).fit_transform(data).unwrap()
  assert_eq(separated, together)
}

test "the outlier percentile accepts the lower boundary" {
  assert_true(
    @discretiser.Discretiser::new("outlier", None, Some(0.0), None, None)
    is Ok(_),
  )
  assert_true(
    @discretiser.Discretiser::new("outlier", None, Some(-0.0), None, None)
    is Ok(_),
  )
  match
    @discretiser.Discretiser::new("outlier", None, Some(-0.1), None, None) {
    Err(_) => assert_true(true)
    Ok(_) => assert_true(false)
  }
}

test "the outlier percentile accepts the upper boundary" {
  assert_true(
    @discretiser.Discretiser::new("outlier", None, Some(0.49), None, None)
    is Ok(_),
  )
  match
    @discretiser.Discretiser::new("outlier", None, Some(0.5), None, None) {
    Err(_) => assert_true(true)
    Ok(_) => assert_true(false)
  }
}

test "the lower outlier split point is at the given percentile" {
  let fitted = outlier(0.2).fit(integers(100001)).unwrap()
  let points = fitted.numeric_split_points()
  assert_eq(points.length(), 2)
  assert_close(points[0], 20000.0, 1.0e-9)
}

test "the upper outlier split point is at the range minus the given percentile" {
  let fitted = outlier(0.2).fit(integers(100001)).unwrap()
  let points = fitted.numeric_split_points()
  assert_eq(points.length(), 2)
  assert_close(points[1], 80000.0, 1.0e-9)
}

test "outlier transform puts the expected amount of data in every bucket" {
  let data = integers(100001)
  let fitted = outlier(0.2).fit(data).unwrap()
  let counts = bin_counts(fitted.transform(data))
  assert_eq(counts.length(), 3)
  assert_true(counts[0] - counts[2] <= 1)
  assert_true(counts[2] - counts[0] <= 1)
}

test "outlier fit transform gives the same result as fit and transform" {
  let data = integers(10)
  let fitted = outlier(0.2).fit(data).unwrap()
  let separated = fitted.transform(data)
  let together = outlier(0.2).fit_transform(data).unwrap()
  assert_eq(separated, together)
}

test "fit of the fixed method is an error" {
  let d = @discretiser.Discretiser::new("fixed", None, None, Some([1.0]), None)
  .unwrap()
  match d.fit([1.0]) {
    Err(message) => assert_true(
      message.contains("cannot call fit using method=fixed"),
    )
    Ok(_) => assert_true(false)
  }
}

test "fit transform of the fixed method is an error" {
  let d = @discretiser.Discretiser::new("fixed", None, None, Some([1.0]), None)
  .unwrap()
  match d.fit_transform([1.0]) {
    Err(message) => assert_true(
      message.contains("cannot call fit using method=fixed"),
    )
    Ok(_) => assert_true(false)
  }
}

test "transform splits using the defined split points" {
  let d = @discretiser.Discretiser::new(
    "fixed",
    None,
    None,
    Some([10.0, 20.0, 30.0]),
    None,
  ).unwrap()
  let transformed = d.transform([9.0, 10.0, 11.0, 19.0, 20.0, 21.0, 29.0, 30.0, 31.0])
  assert_eq(transformed, [0, 1, 1, 1, 2, 2, 2, 3, 3])
}

test "an invalid method is rejected" {
  match @discretiser.Discretiser::new("INVALID", None, None, None, None) {
    Err(message) => assert_true(
      message.contains(
        "INVALID is not a recognised method. Use one of: uniform quantile outlier fixed percentiles",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "the uniform method expects num_buckets" {
  match @discretiser.Discretiser::new("uniform", None, None, None, None) {
    Err(message) => assert_true(message.contains("uniform method expects num_buckets"))
    Ok(_) => assert_true(false)
  }
}

test "the quantile method expects num_buckets" {
  match @discretiser.Discretiser::new("quantile", None, None, None, None) {
    Err(message) => assert_true(message.contains("quantile method expects num_buckets"))
    Ok(_) => assert_true(false)
  }
}

test "the outlier method expects outlier_percentile" {
  match @discretiser.Discretiser::new("outlier", None, None, None, None) {
    Err(message) => assert_true(
      message.contains("outlier method expects outlier_percentile"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the outlier percentile has to be at least zero" {
  assert_true(
    @discretiser.Discretiser::new("outlier", None, Some(0.0), None, None)
    is Ok(_),
  )
  assert_true(
    @discretiser.Discretiser::new("outlier", None, Some(-0.0), None, None)
    is Ok(_),
  )
  assert_true(
    @discretiser.Discretiser::new("outlier", None, Some(0.1), None, None)
    is Ok(_),
  )
  match
    @discretiser.Discretiser::new(
      "outlier",
      None,
      Some(-0.0000001),
      None,
      None,
    ) {
    Err(message) => assert_true(
      message.contains("outlier_percentile must be between 0 and 0.5"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the outlier percentile has to be less than a half" {
  assert_true(
    @discretiser.Discretiser::new("outlier", None, Some(0.49), None, None)
    is Ok(_),
  )
  match @discretiser.Discretiser::new("outlier", None, Some(0.5), None, None) {
    Err(message) => assert_true(
      message.contains("outlier_percentile must be between 0 and 0.5"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the fixed method expects numeric split points" {
  match @discretiser.Discretiser::new("fixed", None, None, None, None) {
    Err(message) => assert_true(
      message.contains("fixed method expects numeric_split_points"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the numeric split points have to increase monotonically" {
  assert_true(
    @discretiser.Discretiser::new(
      "fixed",
      None,
      None,
      Some([-1.0, -0.0, 0.0, 1.0]),
      None,
    ) is Ok(_),
  )
  match
    @discretiser.Discretiser::new("fixed", None, None, Some([1.0, -1.0]), None) {
    Err(message) => assert_true(
      message.contains("numeric_split_points must be monotonically increasing"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the percentiles method expects percentile split points" {
  match @discretiser.Discretiser::new("percentiles", None, None, None, None) {
    Err(message) => assert_true(
      message.contains("percentiles method expects percentile_split_points"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the percentile split points have to be at least zero" {
  assert_true(
    @discretiser.Discretiser::new(
      "percentiles",
      None,
      None,
      None,
      Some([-0.0, 0.0, 0.0001]),
    ) is Ok(_),
  )
  match
    @discretiser.Discretiser::new(
      "percentiles",
      None,
      None,
      None,
      Some([-0.0000001, 0.0001]),
    ) {
    Err(message) => assert_true(
      message.contains("percentile_split_points must be between 0 and 1"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the percentile split points have to be at most one" {
  assert_true(
    @discretiser.Discretiser::new(
      "percentiles",
      None,
      None,
      None,
      Some([0.0001, 1.0]),
    ) is Ok(_),
  )
  match
    @discretiser.Discretiser::new(
      "percentiles",
      None,
      None,
      None,
      Some([0.0001, 1.0000001]),
    ) {
    Err(message) => assert_true(
      message.contains("percentile_split_points must be between 0 and 1"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the percentile split points have to increase monotonically" {
  assert_true(
    @discretiser.Discretiser::new(
      "percentiles",
      None,
      None,
      None,
      Some([0.0, -0.0, 0.1, 1.0]),
    ) is Ok(_),
  )
  match
    @discretiser.Discretiser::new(
      "percentiles",
      None,
      None,
      None,
      Some([1.0, 0.1]),
    ) {
    Err(message) => assert_true(
      message.contains("percentile_split_points must be monotonically increasing"),
    )
    Ok(_) => assert_true(false)
  }
}

test "percentile fit of uniform data produces the expected splits" {
  let fitted = percentiles([0.1, 0.4, 0.85]).fit(integers(100001)).unwrap()
  let points = fitted.numeric_split_points()
  assert_eq(points.length(), 3)
  assert_close(points[0], 10000.0, 1.0e-9)
  assert_close(points[1], 40000.0, 1.0e-9)
  assert_close(points[2], 85000.0, 1.0e-9)
}

test "percentile fit of normal data produces the standard percentile splits" {
  let fitted = percentiles([0.1, 0.4, 0.85])
    .fit(@dtree.normal_sample(100001, 42))
    .unwrap()
  let points = fitted.numeric_split_points()
  assert_close(points[0], -1.2815, 0.025)
  assert_close(points[1], -0.253, 0.025)
  assert_close(points[2], 1.036, 0.025)
}

test "percentile transform of uniform data fills every bucket" {
  let data = integers(100001)
  let fitted = percentiles([0.1, 0.4, 0.85]).fit(data).unwrap()
  let counts = bin_counts(fitted.transform(data))
  assert_eq(counts.length(), 4)
  assert_eq(counts[0], 10000)
  assert_eq(counts[1], 30000)
  assert_eq(counts[2], 45000)
  assert_eq(counts[3], 15001)
}

test "percentile fit transform gives the same result as fit and transform" {
  let data = integers(10)
  let fitted = percentiles([0.1, 0.4, 0.85]).fit(data).unwrap()
  let separated = fitted.transform(data)
  let together = percentiles([0.1, 0.4, 0.85]).fit_transform(data).unwrap()
  assert_eq(separated, together)
}
