// Dense linear algebra: Matrix plus the routines causalnex needs.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

test "Matrix basics: shape, indexing and copy" {
  let m = @linalg.Matrix::from_rows([[1.0, 2.0], [3.0, 4.0]])
  assert_eq(m.n_rows(), 2)
  assert_eq(m.n_cols(), 2)
  assert_close(m.get(0, 1), 2.0, 1.0e-12)
  assert_close(m.get(1, 0), 3.0, 1.0e-12)
  let c = m.copy()
  c.set(0, 0, 9.0)
  assert_close(m.get(0, 0), 1.0, 1.0e-12)
  assert_close(c.get(0, 0), 9.0, 1.0e-12)
  assert_eq(@linalg.Matrix::zeros(2, 3).n_rows(), 2)
  assert_eq(@linalg.Matrix::zeros(2, 3).n_cols(), 3)
  let flat = @linalg.Matrix::from_flat(2, 2, [1.0, 2.0, 3.0, 4.0])
  assert_eq(flat.to_rows(), [[1.0, 2.0], [3.0, 4.0]])
}

test "Matrix arithmetic matches numpy" {
  let a = @linalg.Matrix::from_rows([[1.0, 2.0], [3.0, 4.0]])
  let b = @linalg.Matrix::from_rows([[5.0, 6.0], [7.0, 8.0]])
  assert_eq(
    a.add(b).to_rows(),
    [[6.0, 8.0], [10.0, 12.0]],
  )
  assert_eq(
    b.sub(a).to_rows(),
    [[4.0, 4.0], [4.0, 4.0]],
  )
  assert_eq(
    a.matmul(b).to_rows(),
    [[19.0, 22.0], [43.0, 50.0]],
  )
  assert_eq(
    a.hadamard(b).to_rows(),
    [[5.0, 12.0], [21.0, 32.0]],
  )
  assert_eq(
    a.scale(2.0).to_rows(),
    [[2.0, 4.0], [6.0, 8.0]],
  )
  assert_eq(a.transpose().to_rows(), [[1.0, 3.0], [2.0, 4.0]])
  assert_close(a.trace(), 5.0, 1.0e-12)
  assert_close(a.frobenius_norm(), (1.0 + 4.0 + 9.0 + 16.0).sqrt(), 1.0e-12)
  assert_close(a.inf_norm(), 7.0, 1.0e-12)
}

test "identity_minus builds the complement of the identity" {
  let a = @linalg.Matrix::from_rows([[1.0, 2.0], [3.0, 4.0]])
  // `numpy.eye(2) - a` is `[[0, -2], [-3, -3]]`.
  assert_eq(
    a.identity_minus().to_rows(),
    [[0.0, -2.0], [-3.0, -3.0]],
  )
  assert_eq(
    @linalg.Matrix::identity(2).identity_minus().to_rows(),
    [[0.0, 0.0], [0.0, 0.0]],
  )
}

test "a matrix stacked with itself gives exactly twice the product" {
  // The `DYNOTEARS` objective is invariant when the data is duplicated,
  // because the loss carries a factor `1/n`. The Python implementation keeps
  // that invariance down to the last bit, so that learning from a list of two
  // data frames gives exactly the same structure as learning from one. The
  // summation order decides whether the invariance holds to the last bit, so
  // it is pinned down here.
  let x = @linalg.Matrix::from_rows([
    [0.3, -1.7, 2.4],
    [-0.9, 0.55, 1.1],
    [2.2, 0.05, -1.3],
    [1.4, 0.75, 0.6],
  ])
  let m = @linalg.Matrix::from_rows([
    [-0.4, 1.1, 0.25],
    [0.9, -0.6, 1.8],
    [1.2, 0.4, -0.35],
    [-0.15, 0.95, 0.5],
  ])
  let x2 = @linalg.Matrix::from_rows(
    x.to_rows() + x.to_rows(),
  )
  let m2 = @linalg.Matrix::from_rows(
    m.to_rows() + m.to_rows(),
  )
  let single = x.transpose().matmul(m)
  let doubled = x2.transpose().matmul(m2)
  for i = 0; i < single.n_rows(); i = i + 1 {
    for j = 0; j < single.n_cols(); j = j + 1 {
      assert_eq(doubled.get(i, j), 2.0 * single.get(i, j))
    }
  }
  // The same holds for the sum of the squares of the residual. The *norm* of
  // the stacked residual is only `sqrt(2)` times the norm of the single one to
  // within a rounding error, because `sqrt(2)` is not representable.
  let r = x.transpose().matmul(m)
  let r2 = @linalg.Matrix::from_rows(r.to_rows() + r.to_rows())
  assert_close(r2.frobenius_norm(), r.frobenius_norm() * 2.0.sqrt(), 1.0e-13)
}

test "matrix_exp agrees with the closed form on a diagonal matrix" {
  let d = @linalg.Matrix::from_rows([[0.0, 0.0], [0.0, 1.0]])
  let e = @linalg.matrix_exp(d)
  assert_close(e.get(0, 0), 1.0, 1.0e-12)
  assert_close(e.get(0, 1), 0.0, 1.0e-12)
  assert_close(e.get(1, 0), 0.0, 1.0e-12)
  assert_close(e.get(1, 1), 2.718281828459045, 1.0e-9)
}

test "matrix_exp of the identity is the exponential of one" {
  let e = @linalg.matrix_exp(@linalg.Matrix::identity(2))
  let k = 2.718281828459045
  assert_close(e.get(0, 0), k, 1.0e-9)
  assert_close(e.get(0, 1), 0.0, 1.0e-9)
  assert_close(e.get(1, 1), k, 1.0e-9)
}

test "matrix_inverse inverts a diagonal matrix" {
  let a = @linalg.Matrix::from_rows([[2.0, 0.0], [0.0, 4.0]])
  let inv = @linalg.matrix_inverse(a).unwrap()
  assert_close(inv.get(0, 0), 0.5, 1.0e-12)
  assert_close(inv.get(1, 1), 0.25, 1.0e-12)
  assert_close(inv.get(0, 1), 0.0, 1.0e-12)
}

test "matrix_inverse returns None for a singular matrix" {
  let a = @linalg.Matrix::from_rows([[1.0, 2.0], [2.0, 4.0]])
  assert_true(@linalg.matrix_inverse(a) is None)
}

test "matrix_solve solves a linear system" {
  let a = @linalg.Matrix::from_rows([[2.0, 0.0], [0.0, 4.0]])
  let x = @linalg.matrix_solve(a, [2.0, 8.0]).unwrap()
  assert_close(x[0], 1.0, 1.0e-12)
  assert_close(x[1], 2.0, 1.0e-12)
  let b = @linalg.Matrix::from_rows([[1.0, 2.0], [2.0, 4.0]])
  assert_true(@linalg.matrix_solve(b, [1.0, 2.0]) is None)
}

test "least_squares fits a line" {
  let a = @linalg.Matrix::from_rows([[1.0], [1.0], [1.0]])
  let x = @linalg.least_squares(a, [1.0, 3.0, 5.0])
  assert_close(x[0], 3.0, 1.0e-6)
}

test "symmetric_eigen returns the spectrum of a symmetric matrix" {
  let a = @linalg.Matrix::from_rows([[2.0, 0.0], [0.0, 3.0]])
  let (eig, _vecs) = @linalg.symmetric_eigen(a)
  assert_eq(eig.length(), 2)
  let sorted = eig.copy()
  sorted.sort_by(fn(x, y) -> Int {
    if x < y { -1 } else if x > y { 1 } else { 0 }
  })
  assert_close(sorted[0], 2.0, 1.0e-9)
  assert_close(sorted[1], 3.0, 1.0e-9)
}

test "symmetric_eigen of a rank one matrix has a zero eigenvalue" {
  let a = @linalg.Matrix::from_rows([[2.0, 2.0], [2.0, 2.0]])
  let (eig, _vecs) = @linalg.symmetric_eigen(a)
  let sorted = eig.copy()
  sorted.sort_by(fn(x, y) -> Int {
    if x < y { -1 } else if x > y { 1 } else { 0 }
  })
  assert_close(sorted[0], 0.0, 1.0e-8)
  assert_close(sorted[1], 4.0, 1.0e-8)
}
