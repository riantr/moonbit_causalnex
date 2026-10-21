///| Box constraints for a single variable.
pub struct Bound {
  lower : Double?
  upper : Double?
}

///| An unbounded variable.
pub fn Bound::free() -> Bound {
  { lower: None, upper: None }
}

///| A variable fixed at `value`.
pub fn Bound::fixed(value : Double) -> Bound {
  { lower: Some(value), upper: Some(value) }
}

///| A variable constrained to `[lower, upper]`.
pub fn Bound::range(lower : Double, upper : Double) -> Bound {
  { lower: Some(lower), upper: Some(upper) }
}

///| True when the variable is pinned to a single value.
pub fn Bound::is_fixed(self : Bound) -> Bool {
  match (self.lower, self.upper) {
    (Some(a), Some(b)) => a == b
    _ => false
  }
}

///| Clamp a value into the bound.
pub fn Bound::clamp(self : Bound, v : Double) -> Double {
  let mut out = v
  match self.lower {
    Some(lo) => if out < lo { out = lo }
    None => ()
  }
  match self.upper {
    Some(hi) => if out > hi { out = hi }
    None => ()
  }
  out
}

///| The result of an optimisation run.
pub struct OptResult {
  x : Array[Double]
  fun : Double
  nit : Int
  success : Bool
}

///| The vector of optimal variables.
pub fn OptResult::x(self : OptResult) -> Array[Double] {
  self.x
}

///| The value of the objective at the optimum.
pub fn OptResult::fun(self : OptResult) -> Double {
  self.fun
}

///| The number of iterations performed.
pub fn OptResult::nit(self : OptResult) -> Int {
  self.nit
}

///| True when the optimiser met its convergence criteria.
pub fn OptResult::success(self : OptResult) -> Bool {
  self.success
}

///| Limited-memory BFGS with box constraints.
///|
///| Variables whose bound pins them to a single value are held fixed and
///| excluded from the update; the remaining variables are projected onto
///| their box after every step. This reproduces the behaviour that
///| `scipy.optimize.minimize(method="L-BFGS-B")` gives causalnex's NOTEARS
///| implementation, whose bounds are either fully free or pinned to zero.
pub fn lbfgsb(
  x0 : Array[Double],
  bounds : Array[Bound],
  f : (Array[Double]) -> Double,
  grad : (Array[Double]) -> Array[Double],
  max_iter : Int,
  ftol : Double,
  gtol : Double,
) -> OptResult {
  let n = x0.length()
  let mut x = x0.copy()
  // Project the starting point into the box.
  for i = 0; i < n; i = i + 1 {
    x[i] = bounds[i].clamp(x[i])
  }
  let mut fx = f(x)
  let mut g = grad(x)
  let memory = 10
  let s_hist = Array(capacity=0)
  let y_hist = Array(capacity=0)
  let rho = Array(capacity=0)
  let mut nit = 0
  let mut success = false
  while nit < max_iter {
    nit = nit + 1
    // Convergence on the projected gradient.
    let mut gmax = 0.0
    for i = 0; i < n; i = i + 1 {
      if bounds[i].is_fixed() {
        continue
      }
      let gi = g[i].abs()
      if gi > gmax {
        gmax = gi
      }
    }
    if gmax <= gtol {
      success = true
      break
    }
    // Two loop recursion.
    let mut q = g.copy()
    let m = s_hist.length()
    let alpha = @util.filled(m, 0.0)
    let mut k = m - 1
    while k >= 0 {
      alpha[k] = rho[k] * dot(s_hist[k], q)
      q = axpy(q, y_hist[k], -alpha[k])
      k = k - 1
    }
    if m > 0 {
      let yy = dot(y_hist[m - 1], y_hist[m - 1])
      if yy > 0.0 {
        let gamma = dot(s_hist[m - 1], y_hist[m - 1]) / yy
        q = scale_vec(q, gamma)
      }
    }
    let mut r = q
    k = 0
    while k < m {
      let beta = rho[k] * dot(y_hist[k], r)
      r = axpy(r, s_hist[k], alpha[k] - beta)
      k = k + 1
    }
    let mut dir = scale_vec(r, -1.0)
    // Project the direction so that it is zero on fixed variables.
    for i = 0; i < n; i = i + 1 {
      if bounds[i].is_fixed() {
        dir[i] = 0.0
      }
    }
    let mut dg = dot(dir, g)
    if dg >= 0.0 {
      // Not a descent direction: fall back to steepest descent.
      dir = scale_vec(g, -1.0)
      for i = 0; i < n; i = i + 1 {
        if bounds[i].is_fixed() {
          dir[i] = 0.0
        }
      }
      // The directional derivative has to be recomputed for the new
      // direction. Leaving the old value in place would make the Armijo
      // condition accept steps that *increase* the objective.
      dg = dot(dir, g)
    }
    // Backtracking line search with the Armijo condition.
    let mut step = 1.0
    let mut x_new = x.copy()
    let mut f_new = fx
    let mut ok = false
    let mut tries = 0
    while tries < 40 {
      tries = tries + 1
      x_new = x.copy()
      for i = 0; i < n; i = i + 1 {
        x_new[i] = bounds[i].clamp(x[i] + step * dir[i])
      }
      f_new = f(x_new)
      if is_finite(f_new) && f_new <= fx + 1.0e-4 * step * dg {
        ok = true
        break
      }
      step = step * 0.5
    }
    if !ok {
      break
    }
    let g_new = grad(x_new)
    let s = axpy(x_new, x, -1.0)
    let y = axpy(g_new, g, -1.0)
    let sy = dot(s, y)
    if sy > 1.0e-12 {
      if s_hist.length() >= memory {
        let _ = s_hist.remove(0)
        let _ = y_hist.remove(0)
        let _ = rho.remove(0)
      }
      s_hist.push(s)
      y_hist.push(y)
      rho.push(1.0 / sy)
    }
    let f_change = (fx - f_new).abs()
    x = x_new
    fx = f_new
    g = g_new
    if f_change <= ftol * (fx.abs() + ftol) {
      success = true
      break
    }
  }
  { x, fun: fx, nit, success }
}

///| True when the value is neither infinite nor NaN.
pub fn is_finite(x : Double) -> Bool {
  x == x && x.abs() != 1.0 / 0.0
}

///| Scale a vector by a constant.
pub fn scale_vec(a : Array[Double], k : Double) -> Array[Double] {
  let out = a.copy()
  for i = 0; i < out.length(); i = i + 1 {
    out[i] = out[i] * k
  }
  out
}

///| Dot product of two vectors.
pub fn dot(a : Array[Double], b : Array[Double]) -> Double {
  let mut acc = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    acc = acc + a[i] * b[i]
  }
  acc
}

///| `a + alpha * b`.
pub fn axpy(a : Array[Double], b : Array[Double], alpha : Double) -> Array[Double] {
  let out = a.copy()
  for i = 0; i < out.length(); i = i + 1 {
    out[i] = out[i] + alpha * b[i]
  }
  out
}
