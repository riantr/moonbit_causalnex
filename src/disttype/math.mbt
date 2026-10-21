// Small numeric helpers shared by the distribution types.

///| The natural logarithm of `1 + x`, accurate for small `x`.
pub fn log1p(x : Double) -> Double {
  if x.abs() < 1.0e-4 {
    // Taylor series, `ln(1 + x) = x - x^2/2 + x^3/3 - x^4/4 + ...`
    let x2 = x * x
    x - x2 / 2.0 + x2 * x / 3.0 - x2 * x2 / 4.0
  } else {
    @math.ln(1.0 + x)
  }
}

///| The logistic sigmoid.
pub fn sigmoid(x : Double) -> Double {
  if x >= 0.0 {
    1.0 / (1.0 + @math.exp(-x))
  } else {
    let e = @math.exp(x)
    e / (1.0 + e)
  }
}

///| `ln(exp(a) + exp(b))`, computed without overflow.
pub fn logaddexp(a : Double, b : Double) -> Double {
  if a > b {
    a + log1p(@math.exp(b - a))
  } else {
    b + log1p(@math.exp(a - b))
  }
}

///| The log of the sum of the exponentials of a row.
pub fn logsumexp(xs : Array[Double]) -> Double {
  if xs.is_empty() {
    return @math.ln(0.0)
  }
  let mut m = xs[0]
  for x in xs {
    if x > m {
      m = x
    }
  }
  let mut acc = 0.0
  for x in xs {
    acc = acc + @math.exp(x - m)
  }
  m + @math.ln(acc)
}

///| The log gamma function, `ln(Gamma(z))` for `z > 0`.
///
/// Integer arguments use the exact factorial, everything else uses the
/// Lanczos approximation.
pub fn lgamma(z : Double) -> Double {
  if z <= 0.0 {
    return 0.0
  }
  if z == z.floor() && z <= 170.0 {
    // `lgamma(n) == ln((n - 1)!)`
    let mut acc = 0.0
    let mut i = 2.0
    while i < z {
      acc = acc + @math.ln(i)
      i = i + 1.0
    }
    return acc
  }
  lanczos_lgamma(z)
}

///| The Lanczos approximation of the log gamma function.
fn lanczos_lgamma(z : Double) -> Double {
  let coeffs = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ]
  let zz = z - 1.0
  let mut x = coeffs[0]
  for i in 1..<9 {
    x = x + coeffs[i] / (zz + i.to_double())
  }
  let t = zz + 7.5
  0.9189385332046727 + (zz + 0.5) * @math.ln(t) - t + @math.ln(x)
}

///| The index of the largest element of a row, first one wins on a tie.
pub fn argmax(xs : Array[Double]) -> Int {
  let mut best = 0
  for i in 1..<xs.length() {
    if xs[i] > xs[best] {
      best = i
    }
  }
  best
}

///| The softmax of a row.
pub fn softmax(xs : Array[Double]) -> Array[Double] {
  let lse = logsumexp(xs)
  let out = Array(capacity=xs.length())
  for x in xs {
    out.push(@math.exp(x - lse))
  }
  out
}

///| The sorted distinct values of a column, as in `numpy.unique`.
pub fn unique_sorted(column : Array[Double]) -> Array[Double] {
  let out = column.copy()
  out.sort_by(fn(a : Double, b : Double) -> Int {
    if a < b {
      -1
    } else if a > b {
      1
    } else {
      0
    }
  })
  let dedup = Array(capacity=out.length())
  for x in out {
    if dedup.is_empty() || dedup[dedup.length() - 1] != x {
      dedup.push(x)
    }
  }
  dedup
}
