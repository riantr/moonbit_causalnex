///| Assert that two doubles are within `tol` of each other.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| The value of the objective at `x`, for the finite difference check.
fn objective(graph : @autodiff.Graph, x : Array[Double]) -> Double {
  let a = graph.leaf(2, 2, x.copy())
  let b = graph.leaf(2, 2, [1.0, 2.0, 3.0, 4.0])
  let c = a.matmul(b)
  let d = c.tanh().sum()
  d.value()
}

///| The analytic gradient of the objective at `x`.
fn objective_grad(graph : @autodiff.Graph, x : Array[Double]) -> Array[Double] {
  let a = graph.leaf(2, 2, x.copy())
  let b = graph.leaf(2, 2, [1.0, 2.0, 3.0, 4.0])
  let c = a.matmul(b)
  let d = c.tanh().sum()
  d.backward_ones()
  a.grad_flat()
}

test "sum of squares has the gradient 2x" {
  let graph = @autodiff.Graph::new()
  let x = graph.leaf(2, 2, [1.0, 2.0, 3.0, 4.0])
  let loss = x.sum_squares()
  loss.backward_ones()
  let g = x.grad_flat()
  assert_close(g[0], 2.0, 1.0e-12)
  assert_close(g[1], 4.0, 1.0e-12)
  assert_close(g[2], 6.0, 1.0e-12)
  assert_close(g[3], 8.0, 1.0e-12)
  assert_close(loss.value(), 30.0, 1.0e-12)
}

test "matmul gradient matches finite differences" {
  let x = [0.3, -0.7, 1.1, 0.2]
  let eps = 1.0e-6
  let analytic = objective_grad(@autodiff.Graph::new(), x)
  for i in 0..<4 {
    let up = x.copy()
    up[i] = up[i] + eps
    let down = x.copy()
    down[i] = down[i] - eps
    let num = (objective(@autodiff.Graph::new(), up) -
      objective(@autodiff.Graph::new(), down)) / (2.0 * eps)
    assert_close(analytic[i], num, 1.0e-6)
  }
}

///| The value of the sigmoid objective at `x`, for the finite difference check.
fn sigmoid_objective(graph : @autodiff.Graph, x : Array[Double]) -> Double {
  let a = graph.leaf(2, 2, x.copy())
  a.sigmoid().sum().value()
}

test "sigmoid gradient matches finite differences" {
  let x = [0.3, -0.7, 1.1, 0.2]
  let eps = 1.0e-6
  let graph = @autodiff.Graph::new()
  let a = graph.leaf(2, 2, x.copy())
  let s = a.sigmoid().sum()
  s.backward_ones()
  let analytic = a.grad_flat()
  for i in 0..<4 {
    let up = x.copy()
    up[i] = up[i] + eps
    let down = x.copy()
    down[i] = down[i] - eps
    let num = (sigmoid_objective(@autodiff.Graph::new(), up) -
      sigmoid_objective(@autodiff.Graph::new(), down)) / (2.0 * eps)
    assert_close(analytic[i], num, 1.0e-6)
  }
}

test "layernorm gradient matches finite differences" {
  let f = fn(x : Array[Double]) -> Double {
    let graph = @autodiff.Graph::new()
    let a = graph.leaf(2, 3, x.copy())
    a.layernorm_last(1.0e-2).sum().value()
  }
  let x = [0.3, -0.7, 1.1, 0.2, 3.3, -2.1]
  let eps = 1.0e-6
  let graph = @autodiff.Graph::new()
  let a = graph.leaf(2, 3, x.copy())
  a.layernorm_last(1.0e-2).sum().backward_ones()
  let analytic = a.grad_flat()
  for i in 0..<6 {
    let up = x.copy()
    up[i] = up[i] + eps
    let down = x.copy()
    down[i] = down[i] - eps
    let num = (f(up) - f(down)) / (2.0 * eps)
    assert_close(analytic[i], num, 1.0e-5)
  }
}

test "slice and concat gradients match finite differences" {
  let f = fn(x : Array[Double]) -> Double {
    let graph = @autodiff.Graph::new()
    let a = graph.leaf(2, 4, x.copy())
    let left = a.slice(0, 2, 0, 2)
    let right = a.slice(0, 2, 2, 4)
    let joined = @autodiff.concat_cols([left, right])
    joined.hadamard(joined).sum().value()
  }
  let x = [0.3, -0.7, 1.1, 0.2, 3.3, -2.1, 0.5, 0.9]
  let eps = 1.0e-6
  let graph = @autodiff.Graph::new()
  let a = graph.leaf(2, 4, x.copy())
  let left = a.slice(0, 2, 0, 2)
  let right = a.slice(0, 2, 2, 4)
  let joined = @autodiff.concat_cols([left, right])
  joined.hadamard(joined).sum().backward_ones()
  let analytic = a.grad_flat()
  for i in 0..<8 {
    let up = x.copy()
    up[i] = up[i] + eps
    let down = x.copy()
    down[i] = down[i] - eps
    let num = (f(up) - f(down)) / (2.0 * eps)
    assert_close(analytic[i], num, 1.0e-6)
  }
}

test "element and transpose gradients are correct" {
  let graph = @autodiff.Graph::new()
  let a = graph.leaf(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let t = a.transpose()
  let e = t.element(1, 0)
  e.backward_ones()
  let g = a.grad_flat()
  // `t[1, 0] == a[0, 1]`
  assert_close(g[1], 1.0, 1.0e-12)
  assert_close(g[0], 0.0, 1.0e-12)
  assert_close(g[5], 0.0, 1.0e-12)
}

test "add_row broadcasts the bias gradient" {
  let graph = @autodiff.Graph::new()
  let a = graph.leaf(3, 2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let b = graph.leaf(1, 2, [0.5, -0.5])
  a.add_row(b).sum().backward_ones()
  let gb = b.grad_flat()
  assert_close(gb[0], 3.0, 1.0e-12)
  assert_close(gb[1], 3.0, 1.0e-12)
}

test "the gradient of a chain of operations accumulates" {
  let graph = @autodiff.Graph::new()
  let w = graph.leaf(2, 2, [1.0, 2.0, 3.0, 4.0])
  let x = graph.leaf(2, 2, [1.0, 0.0, 0.0, 1.0])
  let y = w.matmul(x)
  y.sum_squares().backward_ones()
  let g = w.grad_flat()
  // d/dW sum((W X)^2) = 2 W X X^T = 2 W for X = I
  assert_close(g[0], 2.0, 1.0e-12)
  assert_close(g[1], 4.0, 1.0e-12)
  assert_close(g[2], 6.0, 1.0e-12)
  assert_close(g[3], 8.0, 1.0e-12)
}
