///| The MDLP discretisation of Fayyad et al., a port of the
///| `mdlp-discretization` package (version 0.3.3).
///
/// The algorithm is the one of the compiled kernel `mdlp/_mdlp.pyx`:
///
/// * the samples of a feature are sorted by their value and split
///   recursively;
/// * a candidate split is any position where the class label changes; the
///   candidate with the smallest partition entropy wins;
/// * a split is rejected when the MDLP gain criterion
///   `gain <= 1/N * (log(N - 1) + delta)` does not hold;
/// * the cut points of a leaf are the midpoints between two consecutive
///   distinct feature values, truncated to 32 bit floats exactly like the C
///   `float get_cut` of the reference implementation.
///
/// The reference implementation shuffles the samples with `random_state`
/// before sorting them, which only matters when a feature value occurs with
/// several class labels. The port keeps the samples in their original order
/// (a stable sort by feature value), which makes the result deterministic and
/// reproduces the reference ground truth of `tests/discretiser/test_mdlp.py`.

///| The output type of `MDLP::transform`.
pub(all) enum MDLPDtype {
  Int
  Float
}

///| The name of the output type, the way the Python class spells it.
pub fn MDLPDtype::name(self : MDLPDtype) -> String {
  match self {
    Int => "int"
    Float => "float"
  }
}

///| The number of classes of the target, used to size the class counters.
const MDLP_MAX_CLASSES : Int = 1024

///| A fitted MDLP discretiser.
pub struct MDLP {
  min_depth : Int
  min_split : Double
  dtype : MDLPDtype
  cut_points_ : Array[Array[Double]]
  mins_ : Array[Double]
  maxs_ : Array[Double]
}

///| Create an MDLP discretiser.
///
/// `min_depth` is the minimum depth of the interval splitting, `min_split` the
/// minimum size of a bin and `dtype` the type `transform` returns.
pub fn MDLP::new(
  min_depth : Int,
  min_split : Double,
  dtype : MDLPDtype,
) -> MDLP {
  {
    min_depth,
    min_split,
    dtype,
    cut_points_: [],
    mins_: [],
    maxs_: [],
  }
}

///| The cut points of every feature, as `MDLP.cut_points_`.
pub fn MDLP::cut_points(self : MDLP) -> Array[Array[Double]] {
  self.cut_points_.copy()
}

///| The smallest value of every feature, as `MDLP.mins_`.
pub fn MDLP::mins(self : MDLP) -> Array[Double] {
  self.mins_.copy()
}

///| The largest value of every feature, as `MDLP.maxs_`.
pub fn MDLP::maxs(self : MDLP) -> Array[Double] {
  self.maxs_.copy()
}

///| The entropy of a slice of class labels and the number of classes in it.
///
/// The entropy is the natural logarithm based Shannon entropy, the one
/// `scipy.stats.entropy` returns.
fn slice_entropy(
  y : Array[Int],
  start : Int,
  end : Int,
  class_counts : Array[Int],
) -> (Double, Int) {
  for i = 0; i < class_counts.length(); i = i + 1 {
    class_counts[i] = 0
  }
  for i = start; i < end; i = i + 1 {
    class_counts[y[i]] = class_counts[y[i]] + 1
  }
  let n = (end - start).to_double()
  let mut entropy = 0.0
  let mut classes = 0
  for i = 0; i < class_counts.length(); i = i + 1 {
    let count = class_counts[i]
    if count > 0 {
      classes = classes + 1
      let p = count.to_double() / n
      entropy = entropy - p * @math.ln(p)
    }
  }
  (entropy, classes)
}

///| The MDLP gain criterion of `reject_split`.
///
/// Returns true when the split has to be rejected.
fn reject_split(
  y : Array[Int],
  start : Int,
  end : Int,
  k : Int,
  class_counts : Array[Int],
) -> Bool {
  let n = Float::from_double((end - start).to_double())
  let (entropy1, k1) = slice_entropy(y, start, k, class_counts)
  let (entropy2, k2) = slice_entropy(y, k, end, class_counts)
  let (whole_entropy, k0) = slice_entropy(y, start, end, class_counts)
  let part1 = Float::from_double(
    1.0 / n.to_double() *
    ((k - start).to_double() * entropy1 + (end - k).to_double() * entropy2),
  )
  let gain = Float::from_double(whole_entropy - part1.to_double())
  let entropy_diff = Float::from_double(
    k0.to_double() * whole_entropy - k1.to_double() * entropy1 -
    k2.to_double() * entropy2,
  )
  let delta = Float::from_double(
    @math.ln(@math.pow(3.0, k0.to_double()) - 2.0) - entropy_diff.to_double(),
  )
  let threshold = 1.0 / n.to_double() *
    (@math.ln(n.to_double() - 1.0) + delta.to_double())
  gain.to_double() <= threshold
}

///| The index of the best cut of the interval `[start, end)`, or `-1`.
///
/// A cut is only a candidate where the class label changes, exactly like the
/// `if y[ind - 1] == y[ind]: continue` of the reference implementation.
fn find_cut(
  y : Array[Int],
  start : Int,
  end : Int,
  class_counts : Array[Int],
) -> Int {
  let length = end - start
  let mut prev_entropy = Float::from_double(1.0 / 0.0)
  let mut k = -1
  for ind = start + 1; ind < end; ind = ind + 1 {
    if y[ind - 1] == y[ind] {
      continue
    }
    let (left_entropy, _) = slice_entropy(y, start, ind, class_counts)
    let (right_entropy, _) = slice_entropy(y, ind, end, class_counts)
    let first_half = Float::from_double(
      (ind - start).to_double() / length.to_double() * left_entropy,
    )
    let second_half = Float::from_double(
      (end - ind).to_double() / length.to_double() * right_entropy,
    )
    let curr_entropy = Float::from_double(first_half.to_double() + second_half.to_double())
    if prev_entropy > curr_entropy {
      prev_entropy = curr_entropy
      k = ind
    }
  }
  k
}

///| The midpoint between two consecutive feature values, truncated to 32 bit.
fn get_cut(values : Array[Double], ind : Int) -> Float {
  Float::from_double((values[ind - 1] + values[ind]) / 2.0)
}

///| The order of the samples of a feature, sorted by value.
///
/// The sort is stable, so samples with the same value keep their original
/// order.
fn sorted_order(values : Array[Double]) -> Array[Int] {
  let order = Array(capacity=values.length())
  for i = 0; i < values.length(); i = i + 1 {
    order.push(i)
  }
  order.sort_by(fn(a, b) -> Int {
    let va = values[a]
    let vb = values[b]
    if va < vb {
      -1
    } else if va > vb {
      1
    } else if a < b {
      -1
    } else if a > b {
      1
    } else {
      0
    }
  })
  order
}

///| The cut points of a single feature.
fn discretize_column(
  values : Array[Double],
  y : Array[Int],
  min_depth : Int,
  min_split : Double,
) -> Array[Double] {
  let n = values.length()
  let order = sorted_order(values)
  let sorted_values = Array(capacity=n)
  let sorted_labels = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    sorted_values.push(values[order[i]])
    sorted_labels.push(y[order[i]])
  }
  let class_counts = Array(capacity=MDLP_MAX_CLASSES)
  for i = 0; i < MDLP_MAX_CLASSES; i = i + 1 {
    class_counts.push(0)
  }
  let cut_points = Array(capacity=0)
  // The reference implementation uses a stack: the right child is processed
  // before the left one.
  let stack = Array(capacity=0)
  stack.push((0, n, 0))
  while stack.length() > 0 {
    let (start, end, depth) = stack[stack.length() - 1]
    let _ = stack.pop()
    if (end - start).to_double() <= min_split {
      break
    }
    let k = find_cut(sorted_labels, start, end, class_counts)
    if k == -1 ||
      (depth >= min_depth &&
       reject_split(sorted_labels, start, end, k, class_counts)) {
      let front = if start == 0 {
        None
      } else {
        Some(get_cut(sorted_values, start))
      }
      let back = if end == n {
        None
      } else {
        Some(get_cut(sorted_values, end))
      }
      if front == back {
        continue
      }
      match front {
        Some(v) => push_cut_point(cut_points, v)
        None => ()
      }
      match back {
        Some(v) => push_cut_point(cut_points, v)
        None => ()
      }
      continue
    }
    stack.push((start, k, depth + 1))
    stack.push((k, end, depth + 1))
  }
  cut_points.sort_by(fn(a, b) -> Int { if a < b { -1 } else if a > b { 1 } else { 0 } })
  cut_points
}

///| Insert a cut point, keeping the list free of duplicates.
fn push_cut_point(cut_points : Array[Double], value : Float) -> Unit {
  let v = value.to_double()
  for c in cut_points {
    if c == v {
      return
    }
  }
  cut_points.push(v)
}

///| Fit the discretiser to the feature matrix `x` and the class labels `y`.
pub fn MDLP::fit(self : MDLP, x : Array[Array[Double]], y : Array[Int]) -> MDLP {
  let n_features = if x.length() == 0 { 0 } else { x[0].length() }
  let cut_points = Array(capacity=n_features)
  let mins = Array(capacity=n_features)
  let maxs = Array(capacity=n_features)
  for j = 0; j < n_features; j = j + 1 {
    let column = Array(capacity=x.length())
    let mut lo = 0.0
    let mut hi = 0.0
    for i = 0; i < x.length(); i = i + 1 {
      let v = x[i][j]
      column.push(v)
      if i == 0 {
        lo = v
        hi = v
      } else {
        if v < lo {
          lo = v
        }
        if v > hi {
          hi = v
        }
      }
    }
    mins.push(lo)
    maxs.push(hi)
    cut_points.push(discretize_column(column, y, self.min_depth, self.min_split))
  }
  {
    min_depth: self.min_depth,
    min_split: self.min_split,
    dtype: self.dtype,
    cut_points_: cut_points,
    mins_: mins,
    maxs_: maxs,
  }
}

///| The bin of every value of a feature, as `numpy.searchsorted` computes it.
///
/// The bin of a value is the number of cut points that are strictly smaller
/// than the value.
pub fn MDLP::bin_of(cut_points : Array[Double], value : Double) -> Int {
  let mut bin = 0
  for c in cut_points {
    if c < value {
      bin = bin + 1
    } else {
      break
    }
  }
  bin
}

///| Discretise the feature matrix `x` into bin indices.
pub fn MDLP::transform(self : MDLP, x : Array[Array[Double]]) -> Array[Array[Int]] {
  let out = Array(capacity=x.length())
  for i = 0; i < x.length(); i = i + 1 {
    let row = Array(capacity=x[i].length())
    for j = 0; j < x[i].length(); j = j + 1 {
      row.push(MDLP::bin_of(self.cut_points_[j], x[i][j]))
    }
    out.push(row)
  }
  out
}

///| Discretise the feature matrix `x` into bin indices as floating point.
pub fn MDLP::transform_float(
  self : MDLP,
  x : Array[Array[Double]],
) -> Array[Array[Double]] {
  let bins = self.transform(x)
  let out = Array(capacity=bins.length())
  for row in bins {
    let r = Array(capacity=row.length())
    for b in row {
      r.push(b.to_double())
    }
    out.push(r)
  }
  out
}
