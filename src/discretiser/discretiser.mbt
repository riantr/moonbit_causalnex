///| Tools to discretise numeric data, the port of
///| `causalnex/discretiser/discretiser.py`.
///
/// The discretiser learns split points from the data and turns values into
/// the bin they belong to. The five methods of the Python class are
/// supported:
///
/// * `uniform`: the buckets have the same width;
/// * `quantile`: the buckets hold the same number of values;
/// * `outlier`: the data is split into low outliers, normal values and high
///   outliers;
/// * `fixed`: the split points are given;
/// * `percentiles`: the buckets are delimited by percentiles.
///
/// The split points are numpy quantiles, so they are computed with the linear
/// interpolation of `numpy.quantile`, and the bins are numpy digitised
/// values.

///| The discretisation methods a `Discretiser` supports.
pub(all) enum DiscretiserMethod {
  Uniform
  Quantile
  Outlier
  Fixed
  Percentiles
}

///| The name of a method, the way the Python class spells it.
pub fn DiscretiserMethod::name(self : DiscretiserMethod) -> String {
  match self {
    Uniform => "uniform"
    Quantile => "quantile"
    Outlier => "outlier"
    Fixed => "fixed"
    Percentiles => "percentiles"
  }
}

///| The names of the supported methods, in the order the error message of the
///| Python implementation lists them.
pub fn DiscretiserMethod::allowed_names() -> Array[String] {
  ["uniform", "quantile", "outlier", "fixed", "percentiles"]
}

///| The method of a method name, or `None` when the name is unknown.
pub fn DiscretiserMethod::from_string(name : String) -> DiscretiserMethod? {
  if name == "uniform" {
    Some(DiscretiserMethod::Uniform)
  } else if name == "quantile" {
    Some(DiscretiserMethod::Quantile)
  } else if name == "outlier" {
    Some(DiscretiserMethod::Outlier)
  } else if name == "fixed" {
    Some(DiscretiserMethod::Fixed)
  } else if name == "percentiles" {
    Some(DiscretiserMethod::Percentiles)
  } else {
    None
  }
}

///| True when the two methods are the same.
fn same_method(a : DiscretiserMethod, b : DiscretiserMethod) -> Bool {
  match (a, b) {
    (Uniform, Uniform) => true
    (Quantile, Quantile) => true
    (Outlier, Outlier) => true
    (Fixed, Fixed) => true
    (Percentiles, Percentiles) => true
    _ => false
  }
}

///| A discretiser of numeric data.
pub struct Discretiser {
  method_kind : DiscretiserMethod
  num_buckets : Int?
  outlier_percentile : Double?
  numeric_split_points : Array[Double]
  percentile_split_points : Array[Double]?
}

///| True when the values are in non decreasing order.
fn is_sorted(values : Array[Double]) -> Bool {
  for i = 1; i < values.length(); i = i + 1 {
    if values[i] < values[i - 1] {
      return false
    }
  }
  true
}

///| Create a discretiser, the port of the constructor of the Python class.
///
/// The checks of the Python constructor are reproduced and the errors carry
/// the same messages. The method is given by its name, so that an unknown
/// method is rejected the way Python rejects it.
pub fn Discretiser::new(
  method_name : String,
  num_buckets : Int?,
  outlier_percentile : Double?,
  numeric_split_points : Array[Double]?,
  percentile_split_points : Array[Double]?,
) -> Result[Discretiser, String] {
  let parsed = DiscretiserMethod::from_string(method_name)
  let m = match parsed {
    Some(value) => value
    None =>
      return Err(
        method_name +
        " is not a recognised method. Use one of: " +
        DiscretiserMethod::allowed_names().join(" "),
      )
  }
  if (same_method(m, DiscretiserMethod::Uniform) ||
      same_method(m, DiscretiserMethod::Quantile)) &&
     num_buckets is None {
    return Err(m.name() + " method expects num_buckets")
  }
  if same_method(m, DiscretiserMethod::Outlier) && outlier_percentile is None {
    return Err(m.name() + " method expects outlier_percentile")
  }
  if outlier_percentile is Some(p) && !(p >= 0.0 && p < 0.5) {
    return Err("outlier_percentile must be between 0 and 0.5")
  }
  if same_method(m, DiscretiserMethod::Fixed) && numeric_split_points is None {
    return Err(m.name() + " method expects numeric_split_points")
  }
  if numeric_split_points is Some(points) && !is_sorted(points) {
    return Err("numeric_split_points must be monotonically increasing")
  }
  if same_method(m, DiscretiserMethod::Percentiles) &&
     percentile_split_points is None {
    return Err(m.name() + " method expects percentile_split_points")
  }
  if percentile_split_points is Some(points) {
    for p in points {
      if !(p >= 0.0 && p <= 1.0) {
        return Err("percentile_split_points must be between 0 and 1")
      }
    }
    if !is_sorted(points) {
      return Err("percentile_split_points must be monotonically increasing")
    }
  }
  let split_points = if same_method(m, DiscretiserMethod::Fixed) {
    match numeric_split_points {
      Some(points) => points
      None => []
    }
  } else {
    []
  }
  let created = {
    method_kind: m,
    num_buckets,
    outlier_percentile,
    numeric_split_points: split_points,
    percentile_split_points,
  }
  Ok(created)
}

///| The method of the discretiser.
pub fn Discretiser::method_kind(self : Discretiser) -> DiscretiserMethod {
  self.method_kind
}

///| The split points the discretiser uses.
pub fn Discretiser::numeric_split_points(self : Discretiser) -> Array[Double] {
  self.numeric_split_points.copy()
}

///| The number of buckets of the `uniform` and `quantile` methods.
pub fn Discretiser::num_buckets(self : Discretiser) -> Int? {
  self.num_buckets
}

///| The percentile that delimits the outliers.
pub fn Discretiser::outlier_percentile(self : Discretiser) -> Double? {
  self.outlier_percentile
}

///| Learn the split points from the data, the port of `Discretiser.fit`.
///
/// The data is sorted first, exactly like the Python implementation does.
pub fn Discretiser::fit(
  self : Discretiser,
  data : Array[Double],
) -> Result[Discretiser, String] {
  if data.length() == 0 {
    return Err("cannot fit a discretiser on an empty array")
  }
  let x = data.copy()
  x.sort_by(fn(a, b) -> Int { if a < b { -1 } else if a > b { 1 } else { 0 } })
  let lo = x[0]
  let hi = x[x.length() - 1]
  let split_points = match self.method_kind {
    Uniform => {
      let buckets = match self.num_buckets {
        Some(b) => b
        None => 1
      }
      let width = (hi - lo) / buckets.to_double()
      let points = Array(capacity=0)
      for n = 0; n < buckets - 1; n = n + 1 {
        points.push(lo + width * (n + 1).to_double())
      }
      points
    }
    Quantile => {
      let buckets = match self.num_buckets {
        Some(b) => b
        None => 1
      }
      let width = 1.0 / buckets.to_double()
      let points = Array(capacity=0)
      for n = 0; n < buckets - 1; n = n + 1 {
        points.push(quantile(x, width * (n + 1).to_double()))
      }
      points
    }
    Outlier => {
      let p = match self.outlier_percentile {
        Some(v) => v
        None => 0.0
      }
      [quantile(x, p), quantile(x, 1.0 - p)]
    }
    Percentiles => {
      let requested = match self.percentile_split_points {
        Some(values) => values
        None => []
      }
      let points = Array(capacity=0)
      for p in requested {
        points.push(percentile(x, p * 100.0))
      }
      points
    }
    Fixed => return Err("cannot call fit using method=fixed")
  }
  let fitted = {
    method_kind: self.method_kind,
    num_buckets: self.num_buckets,
    outlier_percentile: self.outlier_percentile,
    numeric_split_points: split_points,
    percentile_split_points: self.percentile_split_points,
  }
  Ok(fitted)
}

///| Discretise the values into bins, the port of `Discretiser.transform`.
pub fn Discretiser::transform(
  self : Discretiser,
  data : Array[Double],
) -> Array[Int] {
  digitize(data, self.numeric_split_points)
}

///| Learn the split points and discretise the data in one step.
pub fn Discretiser::fit_transform(
  self : Discretiser,
  data : Array[Double],
) -> Result[Array[Int], String] {
  match self.fit(data) {
    Ok(fitted) => Ok(fitted.transform(data))
    Err(message) => Err(message)
  }
}
