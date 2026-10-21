///| The matrix exponential, computed with scaling and squaring.
///|
///| NOTEARS needs `trace(expm(W * W))`, and the DAG-ness constraint is only
///| meaningful to a high precision, so the implementation converges the
///| truncated Taylor series until the increment is negligible and then
///| squares the result.
pub fn matrix_exp(a : Matrix) -> Matrix {
  let n = a.n_rows()
  if n == 0 {
    return Matrix::zeros(0, 0)
  }
  // Scale so that ||A/2^s||_inf <= 0.5, which keeps the Taylor series short.
  let mut s = 0
  let mut norm = a.inf_norm()
  while norm > 0.5 && s < 1024 {
    norm = norm / 2.0
    s = s + 1
  }
  let scaled = a.scale(1.0 / @math.pow(2.0, s.to_double()))
  // term_k = A^k / k!
  let mut term = Matrix::identity(n)
  let mut acc = Matrix::identity(n)
  let mut converged = false
  let mut k = 1
  while k < 200 && !converged {
    term = term.matmul(scaled).scale(1.0 / k.to_double())
    acc = acc.add(term)
    if term.frobenius_norm() <= 1.0e-18 * acc.frobenius_norm() {
      converged = true
    }
    k = k + 1
  }
  let mut result = acc
  for _ in 0..<s {
    result = result.matmul(result)
  }
  result
}

///| Inverse of a square matrix via Gauss-Jordan elimination with partial
///| pivoting. Returns `None` when the matrix is singular.
pub fn matrix_inverse(a : Matrix) -> Matrix? {
  let n = a.n_rows()
  if n != a.n_cols() {
    return None
  }
  let work = a.copy()
  let inv = Matrix::identity(n)
  for col = 0; col < n; col = col + 1 {
    // Pivot search
    let mut piv = col
    let mut best = work.get(col, col).abs()
    for r = col + 1; r < n; r = r + 1 {
      let v = work.get(r, col).abs()
      if v > best {
        best = v
        piv = r
      }
    }
    if best < 1.0e-300 {
      return None
    }
    if piv != col {
      for j = 0; j < n; j = j + 1 {
        let t = work.get(col, j)
        work.set(col, j, work.get(piv, j))
        work.set(piv, j, t)
        let ti = inv.get(col, j)
        inv.set(col, j, inv.get(piv, j))
        inv.set(piv, j, ti)
      }
    }
    let d = work.get(col, col)
    for j = 0; j < n; j = j + 1 {
      work.set(col, j, work.get(col, j) / d)
      inv.set(col, j, inv.get(col, j) / d)
    }
    for r = 0; r < n; r = r + 1 {
      if r == col {
        continue
      }
      let f = work.get(r, col)
      if f == 0.0 {
        continue
      }
      for j = 0; j < n; j = j + 1 {
        work.set(r, j, work.get(r, j) - f * work.get(col, j))
        inv.set(r, j, inv.get(r, j) - f * inv.get(col, j))
      }
    }
  }
  Some(inv)
}

///| Solve `A x = b` for a square `A` using LU decomposition with partial
///| pivoting. Returns `None` when `A` is singular.
pub fn matrix_solve(a : Matrix, b : Array[Double]) -> Array[Double]? {
  let n = a.n_rows()
  if n != a.n_cols() || b.length() != n {
    return None
  }
  let lu = a.copy()
  let rhs = b.copy()
  let perm = @util.iota(n)
  for col = 0; col < n; col = col + 1 {
    let mut piv = col
    let mut best = lu.get(col, col).abs()
    for r = col + 1; r < n; r = r + 1 {
      let v = lu.get(r, col).abs()
      if v > best {
        best = v
        piv = r
      }
    }
    if best < 1.0e-300 {
      return None
    }
    if piv != col {
      for j = 0; j < n; j = j + 1 {
        let t = lu.get(col, j)
        lu.set(col, j, lu.get(piv, j))
        lu.set(piv, j, t)
      }
      let t = rhs[col]
      rhs[col] = rhs[piv]
      rhs[piv] = t
      let tp = perm[col]
      perm[col] = perm[piv]
      perm[piv] = tp
    }
    for r = col + 1; r < n; r = r + 1 {
      let f = lu.get(r, col) / lu.get(col, col)
      lu.set(r, col, f)
      for j = col + 1; j < n; j = j + 1 {
        lu.set(r, j, lu.get(r, j) - f * lu.get(col, j))
      }
      rhs[r] = rhs[r] - f * rhs[col]
    }
  }
  // Back substitution
  let x = @util.filled(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let mut s = rhs[i]
    for j = i + 1; j < n; j = j + 1 {
      s = s - lu.get(i, j) * x[j]
    }
    x[i] = s / lu.get(i, i)
  }
  Some(x)
}

///| Least squares solution of `A x = b` via the normal equations.
///|
///| A tiny ridge term keeps the system solvable when `A^T A` is singular.
pub fn least_squares(a : Matrix, b : Array[Double]) -> Array[Double] {
  let at = a.transpose()
  let ata = at.matmul(a)
  let n = ata.n_rows()
  let ridge = 1.0e-12
  let reg = Matrix::identity(n).scale(ridge)
  let atb = @util.filled(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut s = 0.0
    // `at` has one row per column of `a`, so the sum runs over the *columns*
    // of `at`, i.e. over the rows of `a`.
    for j = 0; j < at.n_cols(); j = j + 1 {
      s = s + at.get(i, j) * b[j]
    }
    atb[i] = s
  }
  match matrix_solve(ata.add(reg), atb) {
    Some(x) => x
    None => @util.filled(n, 0.0)
  }
}

///| The eigenvalues and eigenvectors of a symmetric matrix, computed with the
///| cyclic Jacobi method. Returns `(eigenvalues, eigenvectors)` where column
///| `i` of `eigenvectors` belongs to `eigenvalues[i]`.
pub fn symmetric_eigen(a : Matrix) -> (Array[Double], Matrix) {
  let n = a.n_rows()
  let m = a.copy()
  let v = Matrix::identity(n)
  for _ in 0..<100 {
    // Find the largest off-diagonal element
    let mut p = 0
    let mut q = 1
    let mut max_off = 0.0
    for i = 0; i < n; i = i + 1 {
      for j = i + 1; j < n; j = j + 1 {
        let x = m.get(i, j).abs()
        if x > max_off {
          max_off = x
          p = i
          q = j
        }
      }
    }
    if max_off < 1.0e-15 {
      break
    }
    let app = m.get(p, p)
    let aqq = m.get(q, q)
    let apq = m.get(p, q)
    let theta = (aqq - app) / (2.0 * apq)
    let t = if theta >= 0.0 {
      1.0 / (theta + (1.0 + theta * theta).sqrt())
    } else {
      -1.0 / (-theta + (1.0 + theta * theta).sqrt())
    }
    let c = 1.0 / (1.0 + t * t).sqrt()
    let s = t * c
    for k = 0; k < n; k = k + 1 {
      let mkp = m.get(k, p)
      let mkq = m.get(k, q)
      m.set(k, p, c * mkp - s * mkq)
      m.set(k, q, s * mkp + c * mkq)
    }
    for k = 0; k < n; k = k + 1 {
      let mpk = m.get(p, k)
      let mqk = m.get(q, k)
      m.set(p, k, c * mpk - s * mqk)
      m.set(q, k, s * mpk + c * mqk)
    }
    for k = 0; k < n; k = k + 1 {
      let vkp = v.get(k, p)
      let vkq = v.get(k, q)
      v.set(k, p, c * vkp - s * vkq)
      v.set(k, q, s * vkp + c * vkq)
    }
  }
  let eig = @util.filled(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    eig[i] = m.get(i, i)
  }
  (eig, v)
}
