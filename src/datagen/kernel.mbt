// The Gaussian process used by the non-linear data generator.
//
// Port of the `_gp_index` machinery of
// `causalnex/structure/data_generators/core.py`, together with the small
// linear algebra it needs.

///| A Gaussian process kernel.
///
/// An `Rbf` kernel uses the squared exponential, a `DotProduct` kernel is
/// equivalent to a linear function (without mean).
pub enum Kernel {
  Rbf(Double)
  DotProduct
}

///| The squared exponential kernel with the given length scale.
pub fn Kernel::rbf(length_scale : Double) -> Kernel {
  Kernel::Rbf(length_scale)
}

///| The dot product kernel, equivalent to a linear function without a mean.
pub fn Kernel::dot_product() -> Kernel {
  Kernel::DotProduct
}

///| The kernel matrix of the points `x` and `y`.
fn kernel_matrix(
  kernel : Kernel,
  x : Array[Array[Double]],
  y : Array[Array[Double]],
) -> Array[Array[Double]] {
  let out = Array(capacity=x.length())
  for xi in x {
    let row = Array(capacity=y.length())
    for yj in y {
      row.push(kernel_value(kernel, xi, yj))
    }
    out.push(row)
  }
  out
}

///| The kernel value of two points.
fn kernel_value(
  kernel : Kernel,
  x : Array[Double],
  y : Array[Double],
) -> Double {
  match kernel {
    Rbf(length_scale) => {
      let mut squared = 0.0
      for i in 0..<x.length() {
        let d = x[i] - y[i]
        squared = squared + d * d
      }
      @math.exp(-squared / (2.0 * length_scale * length_scale))
    }
    DotProduct => {
      let mut dot = 0.0
      for i in 0..<x.length() {
        dot = dot + x[i] * y[i]
      }
      dot + 1.0
    }
  }
}

///| The Cholesky factor of a symmetric positive definite matrix.
fn cholesky(a : Array[Array[Double]]) -> Array[Array[Double]]? {
  let n = a.length()
  let l = Array(capacity=n)
  for _ in 0..<n {
    l.push(@util.zeros(n))
  }
  for i in 0..<n {
    for j in 0..<(i + 1) {
      let mut sum = a[i][j]
      for k in 0..<j {
        sum = sum - l[i][k] * l[j][k]
      }
      if i == j {
        if sum <= 0.0 {
          return None
        }
        l[i][j] = sum.sqrt()
      } else {
        l[i][j] = sum / l[j][j]
      }
    }
  }
  Some(l)
}

///| A sample of a multivariate normal distribution.
fn multivariate_normal(
  rng : Rng,
  mean : Array[Double],
  cov : Array[Array[Double]],
) -> Array[Double] {
  let n = mean.length()
  let out = Array(capacity=n)
  let factor = cholesky_with_jitter(cov)
  for i in 0..<n {
    let mut acc = mean[i]
    for j in 0..<n {
      acc = acc + factor[i][j] * rng.normal(0.0, 1.0)
    }
    out.push(acc)
  }
  out
}

///| The Cholesky factor, with a small ridge added when the matrix is not
///| positive definite.
///
/// The reference implementation uses `numpy.random.multivariate_normal`,
/// which factors the covariance matrix with an eigenvalue decomposition and
/// therefore copes with singular matrices. A Cholesky factor is tried first
/// and a growing ridge is added until the factorisation succeeds; the
/// eigenvalue factor is the last resort.
fn cholesky_with_jitter(cov : Array[Array[Double]]) -> Array[Array[Double]] {
  let n = cov.length()
  match cholesky(cov) {
    Some(l) => l
    None => {
      let mut jitter = 1.0e-10
      let mut factor = None
      while jitter <= 1.0e-2 && factor == None {
        let jittered = Array(capacity=n)
        for i in 0..<n {
          let row = cov[i].copy()
          row[i] = row[i] + jitter
          jittered.push(row)
        }
        factor = cholesky(jittered)
        jitter = jitter * 100.0
      }
      match factor {
        Some(l) => l
        None => eigen_factor(cov)
      }
    }
  }
}

///| The eigenvalues and eigenvectors of a symmetric matrix, computed with the
///| cyclic Jacobi method.
fn symmetric_eigen(
  a : Array[Array[Double]],
) -> (Array[Double], Array[Array[Double]]) {
  let n = a.length()
  let m = Array(capacity=n)
  for row in a {
    m.push(row.copy())
  }
  let v = Array(capacity=n)
  for i in 0..<n {
    let row = @util.zeros(n)
    row[i] = 1.0
    v.push(row)
  }
  let mut sweep = 0
  while sweep < 30 {
    let mut off = 0.0
    for p in 0..<n {
      for q in (p + 1)..<n {
        let apq = m[p][q]
        off = off + apq * apq
        if apq.abs() < 1.0e-18 {
          continue
        }
        let theta = (m[q][q] - m[p][p]) / (2.0 * apq)
        let t = if theta >= 0.0 {
          1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
          -1.0 / (-theta + (1.0 + theta * theta).sqrt())
        }
        let c = 1.0 / (1.0 + t * t).sqrt()
        let s = t * c
        for k in 0..<n {
          let mkp = m[k][p]
          let mkq = m[k][q]
          m[k][p] = c * mkp - s * mkq
          m[k][q] = s * mkp + c * mkq
        }
        for k in 0..<n {
          let mpk = m[p][k]
          let mqk = m[q][k]
          m[p][k] = c * mpk - s * mqk
          m[q][k] = s * mpk + c * mqk
        }
        for k in 0..<n {
          let vkp = v[k][p]
          let vkq = v[k][q]
          v[k][p] = c * vkp - s * vkq
          v[k][q] = s * vkp + c * vkq
        }
      }
    }
    sweep = sweep + 1
    if off < 1.0e-24 {
      break
    }
  }
  let eig = Array(capacity=n)
  for i in 0..<n {
    eig.push(m[i][i])
  }
  (eig, v)
}

///| A factor `F` with `F @ F.T` equal to the covariance matrix.
///
/// Negative eigenvalues are clipped to zero, the way
/// `numpy.random.multivariate_normal` does it.
fn eigen_factor(cov : Array[Array[Double]]) -> Array[Array[Double]] {
  let n = cov.length()
  let (eig, v) = symmetric_eigen(cov)
  let root = Array(capacity=n)
  for i in 0..<n {
    root.push(if eig[i] > 0.0 { eig[i].sqrt() } else { 0.0 })
  }
  let out = Array(capacity=n)
  for i in 0..<n {
    let row = Array(capacity=n)
    for j in 0..<n {
      row.push(v[i][j] * root[j])
    }
    out.push(row)
  }
  out
}

///| The LU decomposition of a matrix, with partial pivoting.
fn lu_decompose(
  a : Array[Array[Double]],
) -> (Array[Array[Double]], Array[Int]) {
  let n = a.length()
  let lu = Array(capacity=n)
  for row in a {
    lu.push(row.copy())
  }
  let piv = @util.iota(n)
  for k in 0..<n {
    let mut p = k
    let mut max_value = lu[k][k].abs()
    for i in (k + 1)..<n {
      if lu[i][k].abs() > max_value {
        max_value = lu[i][k].abs()
        p = i
      }
    }
    if p != k {
      let tmp = lu[p]
      lu[p] = lu[k]
      lu[k] = tmp
      let tmp_piv = piv[p]
      piv[p] = piv[k]
      piv[k] = tmp_piv
    }
    if lu[k][k] == 0.0 {
      continue
    }
    for i in (k + 1)..<n {
      let factor = lu[i][k] / lu[k][k]
      lu[i][k] = factor
      for j in (k + 1)..<n {
        lu[i][j] = lu[i][j] - factor * lu[k][j]
      }
    }
  }
  (lu, piv)
}

///| Solve `a @ x = b` for a matrix `b` with several right hand sides.
fn lu_solve(
  a : Array[Array[Double]],
  b : Array[Array[Double]],
) -> Array[Array[Double]]? {
  let n = a.length()
  if b.is_empty() {
    return Some([])
  }
  let m = b[0].length()
  let (lu, piv) = lu_decompose(a)
  let x = Array(capacity=n)
  for i in 0..<n {
    let row = Array(capacity=m)
    for j in 0..<m {
      row.push(b[piv[i]][j])
    }
    x.push(row)
  }
  // Forward substitution.
  for i in 0..<n {
    for k in 0..<i {
      for j in 0..<m {
        x[i][j] = x[i][j] - lu[i][k] * x[k][j]
      }
    }
  }
  // Back substitution.
  let mut i = n - 1
  while i >= 0 {
    if lu[i][i] == 0.0 {
      return None
    }
    for j in 0..<m {
      let mut acc = x[i][j]
      for k in (i + 1)..<n {
        acc = acc - lu[i][k] * x[k][j]
      }
      x[i][j] = acc / lu[i][i]
    }
    i = i - 1
  }
  Some(x)
}

///| The transpose of a matrix.
fn transpose(a : Array[Array[Double]]) -> Array[Array[Double]] {
  let n = a.length()
  let m = if n == 0 { 0 } else { a[0].length() }
  let out = Array(capacity=m)
  for j in 0..<m {
    let row = Array(capacity=n)
    for i in 0..<n {
      row.push(a[i][j])
    }
    out.push(row)
  }
  out
}

///| A sample of a Gaussian process using the input data.
///
/// `f(x) ~ GP(0, K)`. If the number of samples is larger than
/// `max_chunk_size`, the sampling is split in sorted batches and sampled
/// using a conditional multivariate normal. A non-positive `max_chunk_size`
/// is treated as no chunking (one unconditional sample).
pub fn gp_index(
  rng : Rng,
  kernel : Kernel,
  x : Array[Array[Double]],
  max_chunk_size? : Int = 100,
) -> Array[Double] {
  let n = x.length()
  if n == 0 {
    return []
  }
  // Without a parent the input has no columns.
  if x[0].is_empty() {
    return @util.zeros(n)
  }
  if max_chunk_size <= 0 || n <= max_chunk_size {
    let (y, _) = unconditional_sample(rng, kernel, x)
    return scale_y(y)
  }
  // If we need batches, we sort according to the first dimension.
  let ix_sort = argsort_first_column(x)
  let reverse_ix = inverse_permutation(ix_sort)
  let sorted = select_rows(x, ix_sort)
  let n_splits = n / max_chunk_size + 1
  let splits = array_split(sorted, n_splits)
  let outputs = Array(capacity=0)
  let (y, cov_mat) = unconditional_sample(rng, kernel, splits[0])
  outputs.push(y)
  let mut x_old = splits[0]
  for i in 1..<splits.length() {
    let (y_new, _) = conditional_sample(
      rng,
      kernel,
      splits[i],
      x_old,
      outputs[outputs.length() - 1],
      cov_mat,
      1.0e-5,
    )
    outputs.push(y_new)
    x_old = splits[i]
  }
  let all = scale_y(concat_rows(outputs))
  let out = @util.zeros(n)
  for i in 0..<n {
    out[i] = all[reverse_ix[i]]
  }
  out
}

///| An unconditional sample of a Gaussian process.
fn unconditional_sample(
  rng : Rng,
  kernel : Kernel,
  x : Array[Array[Double]],
) -> (Array[Double], Array[Array[Double]]) {
  let cov_mat = kernel_matrix(kernel, x, x)
  let mean = @util.zeros(x.length())
  let y = multivariate_normal(rng, mean, cov_mat)
  (y, cov_mat)
}

///| A conditional sample of a Gaussian process.
fn conditional_sample(
  rng : Rng,
  kernel : Kernel,
  x_new : Array[Array[Double]],
  x_old : Array[Array[Double]],
  f_old : Array[Double],
  cov_mat_old : Array[Array[Double]],
  epsilon : Double,
) -> (Array[Double], Array[Array[Double]]) {
  let cov_mat_new = kernel_matrix(kernel, x_new, x_new)
  let cross_cov = kernel_matrix(kernel, x_old, x_new)
  // `X_no.T @ inv(X_oo)`
  let regularised = Array(capacity=cov_mat_old.length())
  for i in 0..<cov_mat_old.length() {
    let row = cov_mat_old[i].copy()
    row[i] = row[i] + epsilon
    regularised.push(row)
  }
  let solved = match lu_solve(regularised, cross_cov) {
    Some(s) => s
    None => {
      let fallback = Array(capacity=cross_cov.length())
      for _ in 0..<cross_cov.length() {
        fallback.push(@util.zeros(cross_cov[0].length()))
      }
      fallback
    }
  }
  let reg_coef = transpose(solved)
  // Calculate the conditional mean and covariance.
  let cond_cov = Array(capacity=cov_mat_new.length())
  for i in 0..<cov_mat_new.length() {
    let row = Array(capacity=cov_mat_new.length())
    for j in 0..<cov_mat_new.length() {
      let mut acc = 0.0
      for k in 0..<reg_coef[0].length() {
        acc = acc + reg_coef[i][k] * cross_cov[k][j]
      }
      row.push(cov_mat_new[i][j] - acc)
    }
    row[i] = row[i] + epsilon
    cond_cov.push(row)
  }
  let cond_mean = Array(capacity=reg_coef.length())
  for i in 0..<reg_coef.length() {
    let mut acc = 0.0
    for k in 0..<reg_coef[i].length() {
      acc = acc + reg_coef[i][k] * f_old[k]
    }
    cond_mean.push(acc)
  }
  let y_new = multivariate_normal(rng, cond_mean, cond_cov)
  (y_new, cov_mat_new)
}

///| Normalize the variance of a sample to one.
fn scale_y(y : Array[Double]) -> Array[Double] {
  let n = y.length()
  if n == 0 {
    return y
  }
  let mut total = 0.0
  for v in y {
    total = total + v
  }
  let mean = total / n.to_double()
  let mut variance = 0.0
  for v in y {
    variance = variance + (v - mean) * (v - mean)
  }
  let std = (variance / n.to_double()).sqrt()
  let out = Array(capacity=n)
  for v in y {
    out.push(if std > 0.0 { v / std } else { 0.0 })
  }
  out
}

///| The indices that sort the rows by their first column.
fn argsort_first_column(x : Array[Array[Double]]) -> Array[Int] {
  let idx = @util.iota(x.length())
  idx.sort_by(fn(a : Int, b : Int) -> Int {
    let xa = x[a][0]
    let xb = x[b][0]
    if xa < xb {
      -1
    } else if xa > xb {
      1
    } else {
      0
    }
  })
  idx
}

///| The inverse of a permutation.
fn inverse_permutation(perm : Array[Int]) -> Array[Int] {
  let out = @util.zeros_int(perm.length())
  for i in 0..<perm.length() {
    out[perm[i]] = i
  }
  out
}

///| The rows of a matrix, in the given order.
fn select_rows(
  data : Array[Array[Double]],
  indices : Array[Int],
) -> Array[Array[Double]] {
  let out = Array(capacity=indices.length())
  for i in indices {
    out.push(data[i].copy())
  }
  out
}

///| Split a matrix into `n_splits` sections, as `numpy.array_split` does.
fn array_split(
  data : Array[Array[Double]],
  n_splits : Int,
) -> Array[Array[Array[Double]]] {
  let n = data.length()
  let base = n / n_splits
  let extra = n % n_splits
  let out = Array(capacity=n_splits)
  let mut start = 0
  for i in 0..<n_splits {
    let size = base + (if i < extra { 1 } else { 0 })
    let chunk = Array(capacity=size)
    for j in start..<(start + size) {
      chunk.push(data[j])
    }
    out.push(chunk)
    start = start + size
  }
  out
}

///| The concatenation of a list of vectors.
fn concat_rows(rows : Array[Array[Double]]) -> Array[Double] {
  let out = Array(capacity=0)
  for row in rows {
    for v in row {
      out.push(v)
    }
  }
  out
}

///| The columns of a matrix at the given indices.
fn select_columns(
  data : Array[Array[Double]],
  indices : Array[Int],
) -> Array[Array[Double]] {
  let out = Array(capacity=data.length())
  for row in data {
    let selected = Array(capacity=indices.length())
    for ix in indices {
      selected.push(if ix >= 0 && ix < row.length() { row[ix] } else { 0.0 })
    }
    out.push(selected)
  }
  out
}
