///| A dense, row-major matrix of doubles.
pub struct Matrix {
  rows : Int
  cols : Int
  data : Array[Double]
}

///| A matrix of zeros.
pub fn Matrix::zeros(r : Int, c : Int) -> Matrix {
  { rows: r, cols: c, data: @util.filled(r * c, 0.0) }
}

///| The `n x n` identity matrix.
pub fn Matrix::identity(n : Int) -> Matrix {
  let m = Matrix::zeros(n, n)
  for i = 0; i < n; i = i + 1 {
    m.set(i, i, 1.0)
  }
  m
}

///| Build a matrix from a list of rows.
pub fn Matrix::from_rows(rows : Array[Array[Double]]) -> Matrix {
  let r = rows.length()
  let c = if r == 0 { 0 } else { rows[0].length() }
  let m = Matrix::zeros(r, c)
  for i = 0; i < r; i = i + 1 {
    for j = 0; j < c; j = j + 1 {
      m.set(i, j, rows[i][j])
    }
  }
  m
}

///| Build a matrix from a flat, row-major list of values.
pub fn Matrix::from_flat(r : Int, c : Int, data : Array[Double]) -> Matrix {
  { rows: r, cols: c, data: data.copy() }
}

///| Number of rows.
pub fn Matrix::n_rows(self : Matrix) -> Int {
  self.rows
}

///| Number of columns.
pub fn Matrix::n_cols(self : Matrix) -> Int {
  self.cols
}

///| Element at `(i, j)`.
pub fn Matrix::get(self : Matrix, i : Int, j : Int) -> Double {
  self.data[i * self.cols + j]
}

///| Set the element at `(i, j)`.
pub fn Matrix::set(self : Matrix, i : Int, j : Int, v : Double) -> Unit {
  self.data[i * self.cols + j] = v
}

///| The flat, row-major backing array.
pub fn Matrix::to_flat(self : Matrix) -> Array[Double] {
  self.data.copy()
}

///| The matrix as a list of rows.
pub fn Matrix::to_rows(self : Matrix) -> Array[Array[Double]] {
  let out = Array(capacity=0)
  for i = 0; i < self.rows; i = i + 1 {
    let row = @util.filled(self.cols, 0.0)
    for j = 0; j < self.cols; j = j + 1 {
      row[j] = self.get(i, j)
    }
    out.push(row)
  }
  out
}

///| The transpose.
pub fn Matrix::transpose(self : Matrix) -> Matrix {
  let out = Matrix::zeros(self.cols, self.rows)
  for i = 0; i < self.rows; i = i + 1 {
    for j = 0; j < self.cols; j = j + 1 {
      out.set(j, i, self.get(i, j))
    }
  }
  out
}

///| The sum of the products `a[k] * b[k]` over the range `lo .. hi`,
///| accumulated with a *midpoint bisection*.
///
///| The range is split in the middle and the two halves are summed
///| separately. This is the summation order that numpy's BLAS uses, and it
///| has a property that matters for the `DYNOTEARS` port: when the data is
///| stacked with itself, the sum of the doubled range is *exactly* twice the
///| sum of the single one, because the bisection splits the doubled range
///| into two halves that hold the same values as the single range. A plain
///| left-to-right accumulation does not have this property, and the resulting
///| rounding noise sends the optimiser down a different path, so that the
///| port would learn a slightly different structure than the Python
///| implementation.
fn midpoint_dot(
  a : Matrix,
  b : Matrix,
  ai : Int,
  bi : Int,
  lo : Int,
  hi : Int,
  scratch : Array[Double],
) -> Double {
  let n = hi - lo
  if n <= 0 {
    return 0.0
  }
  for i = 0; i < n; i = i + 1 {
    let k = lo + i
    if k >= a.cols {
      scratch[i] = 0.0
    } else {
      scratch[i] = a.get(ai, k) * b.get(k, bi)
    }
  }
  // Repeatedly halve the range, adding the two halves of every block.
  let mut count = n
  let mut width = n
  while width > 1 {
    let half = (width + 1) / 2
    let mut i = 0
    while i + half < count {
      scratch[i] = scratch[i] + scratch[i + half]
      i = i + 1
    }
    count = half
    width = half
  }
  scratch[0]
}

///| Matrix product.
pub fn Matrix::matmul(self : Matrix, other : Matrix) -> Matrix {
  let out = Matrix::zeros(self.rows, other.cols)
  let scratch = @util.filled(self.cols, 0.0)
  for i = 0; i < self.rows; i = i + 1 {
    for j = 0; j < other.cols; j = j + 1 {
      out.set(i, j, midpoint_dot(self, other, i, j, 0, self.cols, scratch))
    }
  }
  out
}

///| Element-wise sum.
pub fn Matrix::add(self : Matrix, other : Matrix) -> Matrix {
  let out = Matrix::zeros(self.rows, self.cols)
  for i = 0; i < self.data.length(); i = i + 1 {
    out.data[i] = self.data[i] + other.data[i]
  }
  out
}

///| Element-wise difference.
pub fn Matrix::sub(self : Matrix, other : Matrix) -> Matrix {
  let out = Matrix::zeros(self.rows, self.cols)
  for i = 0; i < self.data.length(); i = i + 1 {
    out.data[i] = self.data[i] - other.data[i]
  }
  out
}

///| Element-wise product.
pub fn Matrix::hadamard(self : Matrix, other : Matrix) -> Matrix {
  let out = Matrix::zeros(self.rows, self.cols)
  for i = 0; i < self.data.length(); i = i + 1 {
    out.data[i] = self.data[i] * other.data[i]
  }
  out
}

///| Scale every element by `k`.
pub fn Matrix::scale(self : Matrix, k : Double) -> Matrix {
  let out = Matrix::zeros(self.rows, self.cols)
  for i = 0; i < self.data.length(); i = i + 1 {
    out.data[i] = self.data[i] * k
  }
  out
}

///| Sum of the diagonal entries.
pub fn Matrix::trace(self : Matrix) -> Double {
  let mut acc = 0.0
  let n = if self.rows < self.cols { self.rows } else { self.cols }
  for i = 0; i < n; i = i + 1 {
    acc = acc + self.get(i, i)
  }
  acc
}

///| The sum of the squares of the elements `lo .. hi` of one row, accumulated
///| with a midpoint bisection.
///
///| See `midpoint_dot` for why the summation order matters.
fn midpoint_sum_of_squares(data : Array[Double], lo : Int, hi : Int) -> Double {
  if hi - lo <= 1 {
    if lo >= data.length() {
      return 0.0
    }
    return data[lo] * data[lo]
  }
  let mid = lo + (hi - lo + 1) / 2
  midpoint_sum_of_squares(data, lo, mid) + midpoint_sum_of_squares(data, mid, hi)
}

///| The sum of the squares of the elements of the rows `lo .. hi`, with the
///| rows summed one by one and the row sums added up with a midpoint
///| bisection.
///
///| The rows are the unit of the summation, not the individual elements. A
///| matrix that is stacked with itself therefore has exactly twice the sum of
///| squares of the single one, element for element, and the norm of the
///> stacked matrix is exactly `sqrt(2)` times the norm of the single one.
fn midpoint_row_sum_of_squares(m : Matrix, lo : Int, hi : Int) -> Double {
  if hi - lo <= 1 {
    if lo >= m.rows {
      return 0.0
    }
    return midpoint_sum_of_squares(m.data, lo * m.cols, (lo + 1) * m.cols)
  }
  let mid = lo + (hi - lo + 1) / 2
  midpoint_row_sum_of_squares(m, lo, mid) +
  midpoint_row_sum_of_squares(m, mid, hi)
}

///| The sum of the squares of the elements of the matrix.
///
///| The rows are the unit of the summation, so that a matrix that is stacked
///| with itself has *exactly* twice the sum of squares of the single one.
///| `DYNOTEARS` uses this instead of squaring the Frobenius norm, because
///| `sqrt` and squaring again do not undo each other exactly, and the
///| resulting rounding noise would send the optimiser down a different path
///| for a data set that is duplicated.
pub fn Matrix::sum_of_squares(self : Matrix) -> Double {
  midpoint_row_sum_of_squares(self, 0, self.rows)
}

///| Frobenius norm.
pub fn Matrix::frobenius_norm(self : Matrix) -> Double {
  midpoint_row_sum_of_squares(self, 0, self.rows).sqrt()
}

///| Maximum absolute row sum (the infinity norm).
pub fn Matrix::inf_norm(self : Matrix) -> Double {
  let mut best = 0.0
  for i = 0; i < self.rows; i = i + 1 {
    let mut s = 0.0
    for j = 0; j < self.cols; j = j + 1 {
      s = s + self.get(i, j).abs()
    }
    if s > best {
      best = s
    }
  }
  best
}

///| `self - other`.
pub fn Matrix::difference(self : Matrix, other : Matrix) -> Matrix {
  self.sub(other)
}

///| `I(n) - self`, the matrix NOTEARS uses to build the least-squares loss.
pub fn Matrix::identity_minus(self : Matrix) -> Matrix {
  let out = Matrix::zeros(self.rows, self.cols)
  for i = 0; i < self.rows; i = i + 1 {
    out.set(i, i, 1.0)
  }
  for i = 0; i < self.data.length(); i = i + 1 {
    out.data[i] = out.data[i] - self.data[i]
  }
  out
}

///| A copy of the matrix.
pub fn Matrix::copy(self : Matrix) -> Matrix {
  { rows: self.rows, cols: self.cols, data: self.data.copy() }
}
