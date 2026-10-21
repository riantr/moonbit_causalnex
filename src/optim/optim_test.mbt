// The box constrained L-BFGS-B optimiser that NOTEARS relies on.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

test "lbfgsb minimises an unconstrained quadratic" {
  // f(x) = (x0 - 1)^2 + (x1 + 2)^2, optimum at (1, -2).
  let f = fn(x : Array[Double]) -> Double {
    let d0 = x[0] - 1.0
    let d1 = x[1] + 2.0
    d0 * d0 + d1 * d1
  }
  let g = fn(x : Array[Double]) -> Array[Double] {
    [2.0 * (x[0] - 1.0), 2.0 * (x[1] + 2.0)]
  }
  let r = @optim.lbfgsb([0.0, 0.0], [@optim.Bound::free(), @optim.Bound::free()], f, g, 200, 1.0e-12, 1.0e-10)
  assert_true(r.success())
  assert_close(r.x()[0], 1.0, 1.0e-6)
  assert_close(r.x()[1], -2.0, 1.0e-6)
  assert_close(r.fun(), 0.0, 1.0e-10)
}

test "lbfgsb honours a box constraint" {
  // The unconstrained optimum of f(x) = (x - 2)^2 is x = 2, but the box
  // [0, 1] keeps the solution on the upper boundary, like scipy's L-BFGS-B.
  let f = fn(x : Array[Double]) -> Double {
    let d = x[0] - 2.0
    d * d
  }
  let g = fn(x : Array[Double]) -> Array[Double] { [2.0 * (x[0] - 2.0)] }
  let r = @optim.lbfgsb([0.0], [@optim.Bound::range(0.0, 1.0)], f, g, 200, 1.0e-12, 1.0e-10)
  assert_close(r.x()[0], 1.0, 1.0e-6)
  assert_close(r.fun(), 1.0, 1.0e-8)
}

test "lbfgsb keeps fixed variables at their value" {
  let f = fn(x : Array[Double]) -> Double {
    (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 2.0) * (x[1] - 2.0)
  }
  let g = fn(x : Array[Double]) -> Array[Double] {
    [2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0)]
  }
  let r = @optim.lbfgsb(
    [0.0, 0.0],
    [@optim.Bound::free(), @optim.Bound::fixed(0.0)],
    f,
    g,
    200,
    1.0e-12,
    1.0e-10,
  )
  assert_true(r.success())
  assert_close(r.x()[0], 1.0, 1.0e-6)
  assert_close(r.x()[1], 0.0, 1.0e-12)
}

test "lbfgsb projects the starting point into the box" {
  let f = fn(x : Array[Double]) -> Double { x[0] * x[0] }
  let g = fn(x : Array[Double]) -> Array[Double] { [2.0 * x[0]] }
  let r = @optim.lbfgsb(
    [5.0],
    [@optim.Bound::range(0.0, 1.0)],
    f,
    g,
    200,
    1.0e-12,
    1.0e-10,
  )
  assert_true(r.x()[0] <= 1.0 + 1.0e-12)
  assert_true(r.x()[0] >= 0.0 - 1.0e-12)
}

test "lbfgsb never accepts a step that increases the objective" {
  // A function whose gradient is flat enough for the L-BFGS recursion to
  // produce a non-descent direction, so that the optimiser falls back to
  // steepest descent. The fallback has to recompute the directional
  // derivative: with the stale value the Armijo condition would accept a step
  // that increases the objective.
  //
  // f(x) = (x0 - 1)^2 + 100 * (x1)^2, the Hessian is far from the identity,
  // so the two loop recursion can return an ascent direction.
  let f = fn(x : Array[Double]) -> Double {
    let d0 = x[0] - 1.0
    d0 * d0 + 100.0 * x[1] * x[1]
  }
  let g = fn(x : Array[Double]) -> Array[Double] {
    [2.0 * (x[0] - 1.0), 200.0 * x[1]]
  }
  let r = @optim.lbfgsb(
    [0.0, 0.0],
    [@optim.Bound::free(), @optim.Bound::free()],
    f,
    g,
    200,
    1.0e-12,
    1.0e-10,
  )
  // The optimum is (1, 0) with f = 0.
  assert_close(r.x()[0], 1.0, 1.0e-5)
  assert_close(r.x()[1], 0.0, 1.0e-5)
  assert_close(r.fun(), 0.0, 1.0e-8)
  // The objective must be monotonically non-increasing along the run, so the
  // reported value can never be larger than the value at the start.
  assert_true(r.fun() <= f([0.0, 0.0]) + 1.0e-12)
}

test "Bound helpers describe the constraint" {
  let free = @optim.Bound::free()
  assert_false(free.is_fixed())
  assert_close(free.clamp(17.0), 17.0, 1.0e-12)
  let fixed = @optim.Bound::fixed(0.0)
  assert_true(fixed.is_fixed())
  assert_close(fixed.clamp(5.0), 0.0, 1.0e-12)
  let ranged = @optim.Bound::range(-1.0, 1.0)
  assert_false(ranged.is_fixed())
  assert_close(ranged.clamp(3.0), 1.0, 1.0e-12)
  assert_close(ranged.clamp(-3.0), -1.0, 1.0e-12)
}

test "vector helpers compute the usual quantities" {
  assert_close(@optim.dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), 32.0, 1.0e-12)
  assert_eq(@optim.scale_vec([1.0, 2.0], 3.0), [3.0, 6.0])
  assert_eq(@optim.axpy([1.0, 2.0], [3.0, 4.0], 2.0), [7.0, 10.0])
}

test "is_finite rejects infinity and NaN" {
  assert_true(@optim.is_finite(1.0))
  assert_true(@optim.is_finite(0.0))
  assert_false(@optim.is_finite(1.0 / 0.0))
  assert_false(@optim.is_finite(0.0 / 0.0))
}
