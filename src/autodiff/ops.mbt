///| The differentiable operations of the autodiff engine.
///
/// Every operation records its inputs and the local derivative of the
/// operation on the tape, so that `Tensor::backward` can reconstruct the
/// gradient of the loss with respect to the leaves.

///| Element-wise sum.
pub fn Tensor::add(self : Tensor, other : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = self.data[i] + other.data[i]
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] { og })
  link(out, other, fn(og : Array[Double]) -> Array[Double] { og })
  out
}

///| Element-wise difference.
pub fn Tensor::sub(self : Tensor, other : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = self.data[i] - other.data[i]
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] { og })
  link(out, other, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = -og[i]
    }
    g
  })
  out
}

///| Scale every element by the scalar `k`.
pub fn Tensor::scale(self : Tensor, k : Double) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = self.data[i] * k
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] * k
    }
    g
  })
  out
}

///| Element-wise product.
pub fn Tensor::hadamard(self : Tensor, other : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = self.data[i] * other.data[i]
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let b = other.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] * b[i]
    }
    g
  })
  let a = self.data
  link(out, other, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] * a[i]
    }
    g
  })
  out
}

///| Matrix product.
pub fn Tensor::matmul(self : Tensor, other : Tensor) -> Tensor {
  let m = self.rows
  let k = self.cols
  let n = other.cols
  let data = @util.filled(m * n, 0.0)
  for i in 0..<m {
    for p in 0..<k {
      let a = self.data[i * k + p]
      if a != 0.0 {
        for j in 0..<n {
          data[i * n + j] = data[i * n + j] + a * other.data[p * n + j]
        }
      }
    }
  }
  let out = self.graph.leaf(m, n, data)
  let b = other.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(m * k, 0.0)
    for i in 0..<m {
      for j in 0..<n {
        let v = og[i * n + j]
        if v != 0.0 {
          for p in 0..<k {
            g[i * k + p] = g[i * k + p] + v * b[p * n + j]
          }
        }
      }
    }
    g
  })
  let a = self.data
  link(out, other, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(k * n, 0.0)
    for i in 0..<m {
      for j in 0..<n {
        let v = og[i * n + j]
        if v != 0.0 {
          for p in 0..<k {
            g[p * n + j] = g[p * n + j] + a[i * k + p] * v
          }
        }
      }
    }
    g
  })
  out
}

///| The transpose.
pub fn Tensor::transpose(self : Tensor) -> Tensor {
  let m = self.rows
  let n = self.cols
  let data = @util.filled(m * n, 0.0)
  for i in 0..<m {
    for j in 0..<n {
      data[j * m + i] = self.data[i * n + j]
    }
  }
  let out = self.graph.leaf(n, m, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(m * n, 0.0)
    for i in 0..<m {
      for j in 0..<n {
        g[i * n + j] = og[j * m + i]
      }
    }
    g
  })
  out
}

///| The element-wise hyperbolic tangent.
pub fn Tensor::tanh(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    let x = self.data[i]
    let e = @math.exp(2.0 * x)
    data[i] = (e - 1.0) / (e + 1.0)
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let s = data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] * (1.0 - s[i] * s[i])
    }
    g
  })
  out
}

///| The element-wise logistic sigmoid.
pub fn Tensor::sigmoid(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    let x = self.data[i]
    data[i] = if x >= 0.0 {
      1.0 / (1.0 + @math.exp(-x))
    } else {
      let e = @math.exp(x)
      e / (1.0 + e)
    }
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let s = data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] * s[i] * (1.0 - s[i])
    }
    g
  })
  out
}

///| The element-wise absolute value.
pub fn Tensor::abs(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = self.data[i].abs()
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let a = self.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = if a[i] > 0.0 {
        og[i]
      } else if a[i] < 0.0 {
        -og[i]
      } else {
        0.0
      }
    }
    g
  })
  out
}

///| The element-wise square.
pub fn Tensor::square(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = self.data[i] * self.data[i]
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let a = self.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] * 2.0 * a[i]
    }
    g
  })
  out
}

///| The sum of all elements, as a `1 x 1` tensor.
pub fn Tensor::sum(self : Tensor) -> Tensor {
  let mut acc = 0.0
  for x in self.data {
    acc = acc + x
  }
  let out = self.graph.leaf(1, 1, [acc])
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    @util.filled(self.rows * self.cols, og[0])
  })
  out
}

///| The mean of all elements, as a `1 x 1` tensor.
pub fn Tensor::mean(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let mut acc = 0.0
  for x in self.data {
    acc = acc + x
  }
  let out = self.graph.leaf(1, 1, [if n == 0 { 0.0 } else { acc / n.to_double() }])
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    @util.filled(n, og[0] / n.to_double())
  })
  out
}

///| The sum of the squares of all elements, as a `1 x 1` tensor.
pub fn Tensor::sum_squares(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let mut acc = 0.0
  for x in self.data {
    acc = acc + x * x
  }
  let out = self.graph.leaf(1, 1, [acc])
  let a = self.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(n, 0.0)
    for i in 0..<n {
      g[i] = og[0] * 2.0 * a[i]
    }
    g
  })
  out
}

///| Add the row vector `bias` to every row of the tensor.
pub fn Tensor::add_row(self : Tensor, bias : Tensor) -> Tensor {
  let m = self.rows
  let n = self.cols
  let data = @util.filled(m * n, 0.0)
  for i in 0..<m {
    for j in 0..<n {
      data[i * n + j] = self.data[i * n + j] + bias.data[j]
    }
  }
  let out = self.graph.leaf(m, n, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] { og })
  link(out, bias, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(n, 0.0)
    for i in 0..<m {
      for j in 0..<n {
        g[j] = g[j] + og[i * n + j]
      }
    }
    g
  })
  out
}

///| The sub-matrix with rows `[r0, r1)` and columns `[c0, c1)`.
pub fn Tensor::slice(
  self : Tensor,
  r0 : Int,
  r1 : Int,
  c0 : Int,
  c1 : Int,
) -> Tensor {
  let rows = r1 - r0
  let cols = c1 - c0
  let data = @util.filled(rows * cols, 0.0)
  for i in 0..<rows {
    for j in 0..<cols {
      data[i * cols + j] = self.data[(r0 + i) * self.cols + (c0 + j)]
    }
  }
  let out = self.graph.leaf(rows, cols, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(self.rows * self.cols, 0.0)
    for i in 0..<rows {
      for j in 0..<cols {
        g[(r0 + i) * self.cols + (c0 + j)] = og[i * cols + j]
      }
    }
    g
  })
  out
}

///| The single element at `(i, j)`, as a `1 x 1` tensor.
pub fn Tensor::element(self : Tensor, i : Int, j : Int) -> Tensor {
  let out = self.graph.leaf(1, 1, [self.data[i * self.cols + j]])
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(self.rows * self.cols, 0.0)
    g[i * self.cols + j] = og[0]
    g
  })
  out
}

///| Concatenate the tensors along the column axis.
pub fn concat_cols(parts : Array[Tensor]) -> Tensor {
  if parts.is_empty() {
    return Graph::new().zeros(0, 0)
  }
  let graph = parts[0].graph
  let rows = parts[0].rows
  let mut cols = 0
  for p in parts {
    cols = cols + p.cols
  }
  let data = @util.filled(rows * cols, 0.0)
  let mut offset = 0
  for p in parts {
    for i in 0..<rows {
      for j in 0..<p.cols {
        data[i * cols + offset + j] = p.data[i * p.cols + j]
      }
    }
    offset = offset + p.cols
  }
  let out = graph.leaf(rows, cols, data)
  let mut offset = 0
  for p in parts {
    let pc = p.cols
    let off = offset
    link(out, p, fn(og : Array[Double]) -> Array[Double] {
      let g = @util.filled(rows * pc, 0.0)
      for i in 0..<rows {
        for j in 0..<pc {
          g[i * pc + j] = og[i * cols + off + j]
        }
      }
      g
    })
    offset = offset + pc
  }
  out
}

///| Concatenate the tensors along the row axis.
pub fn concat_rows(parts : Array[Tensor]) -> Tensor {
  if parts.is_empty() {
    return Graph::new().zeros(0, 0)
  }
  let graph = parts[0].graph
  let cols = parts[0].cols
  let mut rows = 0
  for p in parts {
    rows = rows + p.rows
  }
  let data = @util.filled(rows * cols, 0.0)
  let mut offset = 0
  for p in parts {
    for i in 0..<p.rows {
      for j in 0..<cols {
        data[(offset + i) * cols + j] = p.data[i * p.cols + j]
      }
    }
    offset = offset + p.rows
  }
  let out = graph.leaf(rows, cols, data)
  let mut offset = 0
  for p in parts {
    let pr = p.rows
    let off = offset
    link(out, p, fn(og : Array[Double]) -> Array[Double] {
      let g = @util.filled(pr * cols, 0.0)
      for i in 0..<pr {
        for j in 0..<cols {
          g[i * cols + j] = og[(off + i) * cols + j]
        }
      }
      g
    })
    offset = offset + pr
  }
  out
}

///| The natural logarithm of `1 + x`, accurate for small `x`.
pub fn log1p(x : Double) -> Double {
  if x.abs() < 1.0e-4 {
    let x2 = x * x
    x - x2 / 2.0 + x2 * x / 3.0 - x2 * x2 / 4.0
  } else {
    @math.ln(1.0 + x)
  }
}

///| The element-wise exponential.
pub fn Tensor::exp(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = @math.exp(self.data[i])
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let e = data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] * e[i]
    }
    g
  })
  out
}

///| The element-wise natural logarithm.
pub fn Tensor::log(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = @math.ln(self.data[i])
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let a = self.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      g[i] = og[i] / a[i]
    }
    g
  })
  out
}

///| The element-wise softplus, `log(1 + exp(x))`.
///
/// The value is computed in the numerically stable form, so that large
/// arguments do not overflow.
pub fn Tensor::softplus(self : Tensor) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    let x = self.data[i]
    data[i] = if x > 0.0 {
      x + log1p(@math.exp(-x))
    } else {
      log1p(@math.exp(x))
    }
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  let a = self.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(og.length(), 0.0)
    for i in 0..<og.length() {
      let s = if a[i] >= 0.0 {
        1.0 / (1.0 + @math.exp(-a[i]))
      } else {
        let e = @math.exp(a[i])
        e / (1.0 + e)
      }
      g[i] = og[i] * s
    }
    g
  })
  out
}

///| Add the scalar `k` to every element.
pub fn Tensor::add_scalar(self : Tensor, k : Double) -> Tensor {
  let n = self.rows * self.cols
  let data = @util.filled(n, 0.0)
  for i in 0..<n {
    data[i] = self.data[i] + k
  }
  let out = self.graph.leaf(self.rows, self.cols, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] { og })
  out
}

///| The sum of the last dimension of every row, as a `rows x 1` tensor.
pub fn Tensor::sum_last(self : Tensor) -> Tensor {
  let m = self.rows
  let n = self.cols
  let data = @util.filled(m, 0.0)
  for i in 0..<m {
    let mut acc = 0.0
    for j in 0..<n {
      acc = acc + self.data[i * n + j]
    }
    data[i] = acc
  }
  let out = self.graph.leaf(m, 1, data)
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(m * n, 0.0)
    for i in 0..<m {
      for j in 0..<n {
        g[i * n + j] = og[i]
      }
    }
    g
  })
  out
}

///| Reshape the tensor, keeping the flat, row-major order of the values.
pub fn Tensor::reshape(self : Tensor, rows : Int, cols : Int) -> Tensor {
  let out = self.graph.leaf(rows, cols, self.data.copy())
  link(out, self, fn(og : Array[Double]) -> Array[Double] { og })
  out
}

///| Normalise every row over its last dimension.
///
/// This is `torch.nn.LayerNorm` without the affine parameters: the mean and
/// the (biased) variance are computed over the last dimension of each row.
pub fn Tensor::layernorm_last(self : Tensor, eps : Double) -> Tensor {
  let m = self.rows
  let n = self.cols
  let data = @util.filled(m * n, 0.0)
  for i in 0..<m {
    let mut mean = 0.0
    for j in 0..<n {
      mean = mean + self.data[i * n + j]
    }
    mean = mean / n.to_double()
    let mut variance = 0.0
    for j in 0..<n {
      let d = self.data[i * n + j] - mean
      variance = variance + d * d
    }
    variance = variance / n.to_double()
    let rstd = 1.0 / (variance + eps).sqrt()
    for j in 0..<n {
      data[i * n + j] = (self.data[i * n + j] - mean) * rstd
    }
  }
  let out = self.graph.leaf(m, n, data)
  let a = self.data
  link(out, self, fn(og : Array[Double]) -> Array[Double] {
    let g = @util.filled(m * n, 0.0)
    for i in 0..<m {
      let mut mean = 0.0
      for j in 0..<n {
        mean = mean + a[i * n + j]
      }
      mean = mean / n.to_double()
      let mut variance = 0.0
      for j in 0..<n {
        let d = a[i * n + j] - mean
        variance = variance + d * d
      }
      variance = variance / n.to_double()
      let rstd = 1.0 / (variance + eps).sqrt()
      let mut mean_d = 0.0
      let mut mean_dx = 0.0
      for j in 0..<n {
        mean_d = mean_d + og[i * n + j]
        mean_dx = mean_dx + og[i * n + j] *
          (a[i * n + j] - mean) * rstd
      }
      mean_d = mean_d / n.to_double()
      mean_dx = mean_dx / n.to_double()
      for j in 0..<n {
        let xhat = (a[i * n + j] - mean) * rstd
        g[i * n + j] = rstd * (og[i * n + j] - mean_d - xhat * mean_dx)
      }
    }
    g
  })
  out
}
