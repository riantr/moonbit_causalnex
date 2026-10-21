///| The numpy functions the discretiser relies on.
///
/// The port reproduces them exactly, because the split points of causalnex
/// are numpy quantiles and the bins are numpy digitised values.

///| The `q`-th quantile of a sorted array, as `numpy.quantile` computes it.
///
/// numpy uses the linear interpolation: the virtual index is `(n - 1) * q`,
/// the two neighbouring order statistics are interpolated with the fractional
/// part of the virtual index, and numpy switches to the other end of the
/// interval when the weight is at least one half.
pub fn quantile(sorted : Array[Double], q : Double) -> Double {
  let n = sorted.length()
  if n == 0 {
    return 0.0
  }
  let last = (n - 1).to_double()
  let virtual_index = last * q
  if virtual_index <= 0.0 {
    return sorted[0]
  }
  if virtual_index >= last {
    return sorted[n - 1]
  }
  let lower = virtual_index.floor()
  let i = lower.to_int()
  let gamma = virtual_index - lower
  let a = sorted[i]
  let b = sorted[i + 1]
  let diff = b - a
  if gamma >= 0.5 {
    b - diff * (1.0 - gamma)
  } else {
    a + diff * gamma
  }
}

///| The `p`-th percentile of a sorted array, as `numpy.percentile` computes it.
///
/// numpy divides the percentile by a hundred and uses the linear
/// interpolation of `numpy.quantile`.
pub fn percentile(sorted : Array[Double], p : Double) -> Double {
  quantile(sorted, p / 100.0)
}

///| The bin of every value, as `numpy.digitize(values, split_points)` computes
///| it.
///
/// The bin of a value is the number of split points that are not larger than
/// the value, so that the intervals are `(split_points[i-1], split_points[i]]`.
/// The split points have to be sorted in increasing order.
pub fn digitize(values : Array[Double], split_points : Array[Double]) -> Array[Int] {
  let out = Array(capacity=values.length())
  for v in values {
    let mut bin = 0
    for s in split_points {
      if s <= v {
        bin = bin + 1
      } else {
        break
      }
    }
    out.push(bin)
  }
  out
}

///| The bin of every value as a double, the format the discretised columns
///| use.
pub fn digitize_double(
  values : Array[Double],
  split_points : Array[Double],
) -> Array[Double] {
  let bins = digitize(values, split_points)
  let out = Array(capacity=bins.length())
  for b in bins {
    out.push(b.to_double())
  }
  out
}
