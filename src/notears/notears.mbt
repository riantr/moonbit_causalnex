///| NOTEARS structure learning.
///
///| Port of `causalnex/structure/notears.py`. The algorithm minimises the
///| score function
///
///| ```text
///|   f(W) = 0.5 / n * || X (I - W) ||_F^2
///|          + 0.5 * rho * h(W)^2 + alpha * h(W)
///|   h(W) = trace(expm(W * W)) - d
///| ```
///
///| over the weighted adjacency matrix `W`, subject to `h(W) == 0`, which
///| characterises an acyclic graph. `rho` and `alpha` are the Lagrange
///| multipliers of the dual ascent loop.
///
///| The Python implementation identifies the columns of the data with the
///| integers `0 .. d-1`; the MoonBit `StructureModel` names its nodes with
///| strings, so the nodes of a matrix learned structure are named
///| `"0" .. "d-1"`.

///| A stand-in for `numpy.inf`, used as the initial value of the dual ascent
///| loop's constraint value.
const INF : Double = 1.0e308

///| Maximum number of iterations of the inner L-BFGS-B solve. This matches
///| scipy's default `maxiter`.
const OPT_MAX_ITER : Int = 15000

///| Relative function reduction tolerance of the inner L-BFGS-B solve. This
///| is scipy's default (`factr * eps`), which is what
///| `scipy.optimize.minimize(method="L-BFGS-B")` uses when the Python
///| implementation calls it without any `options`.
const OPT_FTOL : Double = 2.220446049250313e-09

///| Projected gradient tolerance of the inner L-BFGS-B solve. This is
///| scipy's default `pgtol`.
const OPT_GTOL : Double = 1.0e-5

///| Tolerance of the projected gradient, i.e. of the KKT residual of the box
///| constrained problem. A variable that rests on a bound and whose gradient
///| points outwards is already optimal, so its gradient does not count.
const PG_TOL : Double = 1.0e-6

///| The maximum number of times the inner solve is restarted to reach the
///| KKT conditions.
const MAX_RESTARTS : Int = 8

///| The upper bound of the lasso variables. The Python implementation uses
///| `(0, None)`, i.e. no upper bound; the MoonBit optimiser only offers
///| `Bound::range`, so a large finite bound is used instead.
const LASSO_UPPER : Double = 1.0e30

///| The `unknown` edge origin. The constructors of `@graph.EdgeOrigin` are
///| private, so the origin is obtained through the public `parse` helper.
fn origin_unknown() -> @graph.EdgeOrigin {
  @graph.EdgeOrigin::parse("unknown")
}

///| The `learned` edge origin.
fn origin_learned() -> @graph.EdgeOrigin {
  @graph.EdgeOrigin::parse("learned")
}

///| Throw an error when the data contains NaN or infinity.
///
///| Based on the sklearn method to handle NaN and infinity.
fn assert_all_finite(x : Array[Array[Double]]) -> Result[Unit, String] {
  for row in x {
    for v in row {
      if !@optim.is_finite(v) {
        return Err(
          "Input contains NaN, infinity or a value too large for float64.",
        )
      }
    }
  }
  Ok(())
}

///| The box constraints of the optimisation.
///
///| The diagonal is always fixed to zero. Tabu edges, tabu parent nodes and
///| tabu child nodes are fixed to zero as well; every other variable is free
///| (or bounded below by zero for the lasso variant).
///
///| Returns the bounds and the mask of the variables that are pinned.
fn build_bounds(
  d : Int,
  tabu_edges : Array[(Int, Int)],
  tabu_parent_nodes : Array[Int],
  tabu_child_nodes : Array[Int],
  lasso : Bool,
) -> (Array[@optim.Bound], Array[Bool]) {
  let bnds = Array(capacity=d * d)
  let fixed = Array(capacity=d * d)
  for i = 0; i < d; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      let mut pinned = i == j
      if !pinned {
        pinned = tabu_edges.contains((i, j))
      }
      if !pinned {
        pinned = tabu_parent_nodes.contains(i)
      }
      if !pinned {
        pinned = tabu_child_nodes.contains(j)
      }
      if pinned {
        bnds.push(@optim.Bound::fixed(0.0))
        fixed.push(true)
      } else if lasso {
        bnds.push(@optim.Bound::range(0.0, LASSO_UPPER))
        fixed.push(false)
      } else {
        bnds.push(@optim.Bound::free())
        fixed.push(false)
      }
    }
  }
  (bnds, fixed)
}

///| A cache of the matrix exponential of the squared adjacency matrix.
///
///| The optimiser evaluates the objective and the gradient at the same point,
///| so both share the exponential of `W * W`.
priv struct ExpCache {
  mut w : Array[Double]
  mut e : @linalg.Matrix
  mut valid : Bool
}

///| True when the two vectors hold the same values.
fn same_vector(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i = 0; i < a.length(); i = i + 1 {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///| The matrix exponential of the element-wise square of `w`, cached.
fn cached_exp(cache : ExpCache, w : Array[Double], d : Int) -> @linalg.Matrix {
  if cache.valid && same_vector(cache.w, w) {
    return cache.e
  }
  let wm = @linalg.Matrix::from_flat(d, d, w)
  let sq = wm.hadamard(wm)
  let e = @linalg.matrix_exp(sq)
  cache.w = w.copy()
  cache.e = e
  cache.valid = true
  e
}

///| The DAG-ness of an adjacency matrix: `0` means acyclic, `> 0` cyclic.
fn dagness(wm : @linalg.Matrix, d : Int) -> Double {
  @linalg.matrix_exp(wm.hadamard(wm)).trace() - d.to_double()
}

///| The DAG-ness of a flattened adjacency matrix.
fn dagness_flat(w : Array[Double], d : Int) -> Double {
  dagness(@linalg.Matrix::from_flat(d, d, w), d)
}

///| The objective function that the NOTEARS algorithm tries to minimise.
///
///| The loss is `0.5 / n * || X (I - W) ||_F^2`. It is evaluated as
///| `0.5 / n * trace((I - W)^T (X^T X) (I - W))`, which is the same number
///| but only needs the `d x d` matrix `X^T X` instead of the `n x d` product.
fn objective(
  xtx : @linalg.Matrix,
  n : Int,
  d : Int,
  w : Array[Double],
  rho : Double,
  alpha : Double,
  cache : ExpCache,
) -> Double {
  let wm = @linalg.Matrix::from_flat(d, d, w)
  let m = wm.identity_minus()
  let s = xtx.matmul(m)
  let mut trace = 0.0
  for i = 0; i < d; i = i + 1 {
    for k = 0; k < d; k = k + 1 {
      trace = trace + m.get(k, i) * s.get(k, i)
    }
  }
  let loss = 0.5 / n.to_double() * trace
  let h = cached_exp(cache, w, d).trace() - d.to_double()
  loss + 0.5 * rho * h * h + alpha * h
}

///| The gradient used to compute the next step of the NOTEARS algorithm.
fn gradient(
  xtx : @linalg.Matrix,
  n : Int,
  d : Int,
  w : Array[Double],
  rho : Double,
  alpha : Double,
  cache : ExpCache,
) -> Array[Double] {
  let wm = @linalg.Matrix::from_flat(d, d, w)
  let loss_grad = xtx.matmul(wm.identity_minus()).scale(-1.0 / n.to_double())
  let e = cached_exp(cache, w, d)
  let coef = rho * (e.trace() - d.to_double()) + alpha
  // `E.T * W` is an element-wise product: `W * W` is the element-wise square
  // of the adjacency matrix, so the derivative of `trace(expm(W * W))` is
  // `2 * (E.T o W)`.
  let term = e.transpose().scale(coef).hadamard(wm).scale(2.0)
  loss_grad.add(term).to_flat()
}

///| The objective of the lasso variant, minimised over the positive and the
///| negative part of the adjacency matrix.
fn lasso_objective(
  xtx : @linalg.Matrix,
  n : Int,
  d : Int,
  w_vec : Array[Double],
  rho : Double,
  alpha : Double,
  beta : Double,
  cache : ExpCache,
) -> Double {
  let wm = lasso_matrix(w_vec, d)
  let m = wm.identity_minus()
  let s = xtx.matmul(m)
  let mut trace = 0.0
  for i = 0; i < d; i = i + 1 {
    for k = 0; k < d; k = k + 1 {
      trace = trace + m.get(k, i) * s.get(k, i)
    }
  }
  let loss = 0.5 / n.to_double() * trace
  let h = cached_exp(cache, wm.to_flat(), d).trace() - d.to_double()
  let mut total = 0.0
  for v in w_vec {
    total = total + v
  }
  loss + 0.5 * rho * h * h + alpha * h + beta * total
}

///| The gradient of the lasso objective.
fn lasso_gradient(
  xtx : @linalg.Matrix,
  n : Int,
  d : Int,
  w_vec : Array[Double],
  rho : Double,
  alpha : Double,
  beta : Double,
  cache : ExpCache,
) -> Array[Double] {
  let d2 = d * d
  let wm = lasso_matrix(w_vec, d)
  let loss_grad = xtx.matmul(wm.identity_minus()).scale(-1.0 / n.to_double())
  let e = cached_exp(cache, wm.to_flat(), d)
  let coef = rho * (e.trace() - d.to_double()) + alpha
  let term = e.transpose().scale(coef).hadamard(wm).scale(2.0)
  let obj_grad = loss_grad.add(term).to_flat()
  let out = @util.filled(2 * d2, 0.0)
  for i = 0; i < d2; i = i + 1 {
    out[i] = obj_grad[i] + beta
    out[d2 + i] = -obj_grad[i] + beta
  }
  out
}

///| The adjacency matrix of the lasso parameterisation: the positive part
///| minus the negative part.
fn lasso_matrix(w_vec : Array[Double], d : Int) -> @linalg.Matrix {
  let d2 = d * d
  let out = @linalg.Matrix::zeros(d, d)
  for i = 0; i < d2; i = i + 1 {
    out.set(i / d, i % d, w_vec[i] - w_vec[d2 + i])
  }
  out
}

///| The norm of the projected gradient, i.e. of the KKT residual of the box
///| constrained problem.
///
///| A variable that rests on its lower bound and whose gradient points
///| outwards cannot be improved, so its gradient does not count. The lasso
///| variables are bounded below by zero, the other variables are free.
fn projected_gradient_norm(
  x : Array[Double],
  grad : Array[Double],
  fixed : Array[Bool],
  lasso : Bool,
) -> Double {
  let mut best = 0.0
  for i = 0; i < x.length(); i = i + 1 {
    if fixed[i] {
      continue
    }
    let mut gi = grad[i]
    if lasso && x[i] <= 0.0 && gi > 0.0 {
      gi = 0.0
    }
    let a = gi.abs()
    if a > best {
      best = a
    }
  }
  best
}

///| Solve the box constrained optimisation.
///
///| The foundation's L-BFGS-B stops on the *raw* gradient, which never
///| vanishes for a variable that rests on a bound — the lasso variables all
///| rest on their lower bound. This wrapper restarts the solve until the
///| projected gradient, the KKT residual of the box constrained problem, is
///| small enough. That is the condition scipy's L-BFGS-B uses.
fn solve(
  x0 : Array[Double],
  bnds : Array[@optim.Bound],
  fixed : Array[Bool],
  lasso : Bool,
  f : (Array[Double]) -> Double,
  g : (Array[Double]) -> Array[Double],
) -> Array[Double] {
  let mut x = x0.copy()
  let mut best_x = x0.copy()
  let mut best_f = f(x0)
  let mut restarts = 0
  while restarts < MAX_RESTARTS {
    let sol = @optim.lbfgsb(x, bnds, f, g, OPT_MAX_ITER, OPT_FTOL, OPT_GTOL)
    let xs = sol.x()
    let fs = sol.fun()
    if fs < best_f {
      best_f = fs
      best_x = xs.copy()
    }
    if projected_gradient_norm(xs, g(xs), fixed, lasso) <= PG_TOL {
      return xs
    }
    if fs >= f(x) {
      // The line search failed: the solve cannot make any more progress.
      break
    }
    x = xs
    restarts = restarts + 1
  }
  best_x
}

///| Learn the weighted adjacency matrix with the NOTEARS algorithm.
///
///| Returns the flattened matrix and whether the dual ascent loop converged.
fn learn_weights(
  x : Array[Array[Double]],
  bnds : Array[@optim.Bound],
  fixed : Array[Bool],
  max_iter : Int,
  h_tol : Double,
) -> (Array[Double], Bool) {
  let n = x.length()
  let d = if n == 0 { 0 } else { x[0].length() }
  let d2 = d * d
  let xmat = @linalg.Matrix::from_rows(x)
  let xtx = xmat.transpose().matmul(xmat)
  let mut w_est = @util.filled(d2, 0.0)
  let mut w_new = @util.filled(d2, 0.0)
  let mut rho = 1.0
  let mut alpha = 0.0
  let mut h = INF
  let mut h_new = INF
  let mut converged = false
  let mut n_iter = 0
  while n_iter < max_iter {
    while rho < 1.0e20 && (h_new > 0.25 * h || h_new >= INF) {
      let rho_c = rho
      let alpha_c = alpha
      let cache = { w: [], e: @linalg.Matrix::zeros(0, 0), valid: false }
      let f = fn(w : Array[Double]) -> Double {
        objective(xtx, n, d, w, rho_c, alpha_c, cache)
      }
      let g = fn(w : Array[Double]) -> Array[Double] {
        gradient(xtx, n, d, w, rho_c, alpha_c, cache)
      }
      w_new = solve(w_est, bnds, fixed, false, f, g)
      h_new = dagness_flat(w_new, d)
      if h_new > 0.25 * h {
        rho = rho * 10.0
      }
    }
    w_est = w_new
    h = h_new
    alpha = alpha + rho * h
    if h <= h_tol {
      converged = true
      break
    }
    n_iter = n_iter + 1
  }
  (w_est, converged)
}

///| Learn the weighted adjacency matrix with the NOTEARS algorithm and lasso
///| regularisation.
///
///| The optimisation runs over the `2 * d * d` parameters of the positive and
///| the negative part of the adjacency matrix.
fn learn_weights_lasso(
  x : Array[Array[Double]],
  beta : Double,
  bnds : Array[@optim.Bound],
  fixed : Array[Bool],
  max_iter : Int,
  h_tol : Double,
) -> (Array[Double], Bool) {
  let n = x.length()
  let d = if n == 0 { 0 } else { x[0].length() }
  let d2 = d * d
  let xmat = @linalg.Matrix::from_rows(x)
  let xtx = xmat.transpose().matmul(xmat)
  let mut w_est = @util.filled(2 * d2, 0.0)
  let mut w_new = @util.filled(2 * d2, 0.0)
  let mut rho = 1.0
  let mut alpha = 0.0
  let mut h = INF
  let mut h_new = INF
  let mut converged = false
  let mut n_iter = 0
  while n_iter < max_iter {
    while rho < 1.0e20 && (h_new > 0.25 * h || h_new >= INF) {
      let rho_c = rho
      let alpha_c = alpha
      let cache = { w: [], e: @linalg.Matrix::zeros(0, 0), valid: false }
      let f = fn(w : Array[Double]) -> Double {
        lasso_objective(xtx, n, d, w, rho_c, alpha_c, beta, cache)
      }
      let g = fn(w : Array[Double]) -> Array[Double] {
        lasso_gradient(xtx, n, d, w, rho_c, alpha_c, beta, cache)
      }
      w_new = solve(w_est, bnds, fixed, true, f, g)
      h_new = dagness_flat(lasso_matrix(w_new, d).to_flat(), d)
      if h_new > 0.25 * h {
        rho = rho * 10.0
      }
    }
    w_est = w_new
    h = h_new
    alpha = alpha + rho * h
    if h <= h_tol {
      converged = true
      break
    }
    n_iter = n_iter + 1
  }
  (lasso_matrix(w_est, d).to_flat(), converged)
}

///| Zero the weights whose absolute value is at most `w_threshold`.
fn apply_threshold(w : Array[Double], w_threshold : Double) -> Array[Double] {
  let out = w.copy()
  for i = 0; i < out.length(); i = i + 1 {
    if out[i].abs() <= w_threshold {
      out[i] = 0.0
    }
  }
  out
}

///| Build a structure model from a flattened adjacency matrix. The nodes are
///| named `"0" .. "d-1"`.
fn structure_from_weights(
  w : Array[Double],
  d : Int,
  origin : @graph.EdgeOrigin,
) -> @graph.StructureModel {
  let g = @graph.StructureModel::new()
  for i = 0; i < d; i = i + 1 {
    g.add_node(i.to_string())
  }
  for i = 0; i < d; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      let v = w[i * d + j]
      if v != 0.0 {
        g.add_weighted_edge(i.to_string(), j.to_string(), v, origin)
      }
    }
  }
  g
}

///| Build a structure model whose nodes are the column names of the data.
fn structure_from_columns(
  columns : Array[String],
  w : Array[Double],
  d : Int,
) -> @graph.StructureModel {
  let g = @graph.StructureModel::new()
  g.add_nodes_from(columns)
  for i = 0; i < d; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      let v = w[i * d + j]
      if v != 0.0 {
        g.add_weighted_edge(columns[i], columns[j], v, origin_learned())
      }
    }
  }
  g
}

///| Learn the `StructureModel` describing the conditional dependencies
///| between the variables of `x`, a row oriented matrix of numbers.
///
///| The nodes of the learned structure are named `"0" .. "d-1"`.
pub fn from_numpy(
  x : Array[Array[Double]],
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
) -> Result[@graph.StructureModel, String] {
  match from_numpy_with_status(
    x,
    max_iter=max_iter,
    h_tol=h_tol,
    w_threshold=w_threshold,
    tabu_edges=tabu_edges,
    tabu_parent_nodes=tabu_parent_nodes,
    tabu_child_nodes=tabu_child_nodes,
  ) {
    Ok((g, _)) => Ok(g)
    Err(e) => Err(e)
  }
}

///| Learn the `StructureModel` of `x` and report whether the optimisation
///| converged. The Python implementation warns when it fails to converge.
pub fn from_numpy_with_status(
  x : Array[Array[Double]],
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
) -> Result[(@graph.StructureModel, Bool), String] {
  let n = x.length()
  let d = if n == 0 { 0 } else { x[0].length() }
  match assert_all_finite(x) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  if n == 0 || d == 0 {
    return Err("Input data X is empty, cannot learn any structure")
  }
  let (bnds, fixed) = build_bounds(
    d,
    tabu_edges,
    tabu_parent_nodes,
    tabu_child_nodes,
    false,
  )
  let (w, converged) = learn_weights(x, bnds, fixed, max_iter, h_tol)
  if !converged {
    eprintln("Failed to converge. Consider increasing max_iter.")
  }
  let w = apply_threshold(w, w_threshold)
  Ok((structure_from_weights(w, d, origin_unknown()), converged))
}

///| Learn the `StructureModel` with lasso regularisation, from a row
///| oriented matrix of numbers.
pub fn from_numpy_lasso(
  x : Array[Array[Double]],
  beta : Double,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
) -> Result[@graph.StructureModel, String] {
  match from_numpy_lasso_with_status(
    x,
    beta,
    max_iter=max_iter,
    h_tol=h_tol,
    w_threshold=w_threshold,
    tabu_edges=tabu_edges,
    tabu_parent_nodes=tabu_parent_nodes,
    tabu_child_nodes=tabu_child_nodes,
  ) {
    Ok((g, _)) => Ok(g)
    Err(e) => Err(e)
  }
}

///| Learn the `StructureModel` with lasso regularisation and report whether
///| the optimisation converged.
pub fn from_numpy_lasso_with_status(
  x : Array[Array[Double]],
  beta : Double,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
) -> Result[(@graph.StructureModel, Bool), String] {
  let n = x.length()
  let d = if n == 0 { 0 } else { x[0].length() }
  match assert_all_finite(x) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  if n == 0 || d == 0 {
    return Err("Input data X is empty, cannot learn any structure")
  }
  let (bnds, fixed) = build_bounds(
    d,
    tabu_edges,
    tabu_parent_nodes,
    tabu_child_nodes,
    true,
  )
  // The lasso bounds are repeated for the positive and the negative part of
  // the adjacency matrix.
  let all_bnds = Array(capacity=2 * d * d)
  let all_fixed = Array(capacity=2 * d * d)
  for b in bnds {
    all_bnds.push(b)
  }
  for b in bnds {
    all_bnds.push(b)
  }
  for b in fixed {
    all_fixed.push(b)
  }
  for b in fixed {
    all_fixed.push(b)
  }
  let (w, converged) = learn_weights_lasso(
    x,
    beta,
    all_bnds,
    all_fixed,
    max_iter,
    h_tol,
  )
  if !converged {
    eprintln("Failed to converge. Consider increasing max_iter.")
  }
  let w = apply_threshold(w, w_threshold)
  Ok((structure_from_weights(w, d, origin_unknown()), converged))
}

///| The index of a column, or an error when the column is unknown.
fn column_index(columns : Array[String], name : String) -> Result[Int, String] {
  for i = 0; i < columns.length(); i = i + 1 {
    if columns[i] == name {
      return Ok(i)
    }
  }
  Err("Unknown column: " + name)
}

///| The index of a tabu edge, or an error when one of its ends is unknown.
fn tabu_edge_index(
  columns : Array[String],
  edge : (String, String),
) -> Result[(Int, Int), String] {
  match column_index(columns, edge.0) {
    Ok(i) =>
      match column_index(columns, edge.1) {
        Ok(j) => Ok((i, j))
        Err(e) => Err(e)
      }
    Err(e) => Err(e)
  }
}

///| Map the tabu column names onto the column indices.
fn tabu_indices(
  columns : Array[String],
  tabu_edges : Array[(String, String)],
  tabu_parent_nodes : Array[String],
  tabu_child_nodes : Array[String],
) -> Result[(Array[(Int, Int)], Array[Int], Array[Int]), String] {
  let edges = Array(capacity=tabu_edges.length())
  for e in tabu_edges {
    match tabu_edge_index(columns, e) {
      Ok(v) => edges.push(v)
      Err(e) => return Err(e)
    }
  }
  let parents = Array(capacity=tabu_parent_nodes.length())
  for name in tabu_parent_nodes {
    match column_index(columns, name) {
      Ok(i) => parents.push(i)
      Err(e) => return Err(e)
    }
  }
  let children = Array(capacity=tabu_child_nodes.length())
  for name in tabu_child_nodes {
    match column_index(columns, name) {
      Ok(i) => children.push(i)
      Err(e) => return Err(e)
    }
  }
  Ok((edges, parents, children))
}

///| Learn the `StructureModel` describing the conditional dependencies
///| between the columns of the data frame `x`.
pub fn from_pandas(
  x : @data.DataFrame,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(String, String)] = [],
  tabu_parent_nodes? : Array[String] = [],
  tabu_child_nodes? : Array[String] = [],
) -> Result[@graph.StructureModel, String] {
  let columns = x.columns()
  let non_numeric = x.non_numeric_columns()
  if non_numeric.length() > 0 {
    return Err(
      "All columns must have numeric data. Consider mapping the following columns to int " +
      format_columns(non_numeric),
    )
  }
  let tabus = match tabu_indices(
    columns,
    tabu_edges,
    tabu_parent_nodes,
    tabu_child_nodes,
  ) {
    Ok(t) => t
    Err(e) => return Err(e)
  }
  let values = x.to_matrix()
  if values.length() == 0 || columns.length() == 0 {
    return Err("Input data X is empty, cannot learn any structure")
  }
  let d = columns.length()
  let (bnds, fixed) = build_bounds(d, tabus.0, tabus.1, tabus.2, false)
  let (w, converged) = learn_weights(values, bnds, fixed, max_iter, h_tol)
  if !converged {
    eprintln("Failed to converge. Consider increasing max_iter.")
  }
  let w = apply_threshold(w, w_threshold)
  Ok(structure_from_columns(columns, w, d))
}

///| Learn the `StructureModel` with lasso regularisation, from the data frame
///| `x`.
pub fn from_pandas_lasso(
  x : @data.DataFrame,
  beta : Double,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(String, String)] = [],
  tabu_parent_nodes? : Array[String] = [],
  tabu_child_nodes? : Array[String] = [],
) -> Result[@graph.StructureModel, String] {
  let columns = x.columns()
  let non_numeric = x.non_numeric_columns()
  if non_numeric.length() > 0 {
    return Err(
      "All columns must have numeric data. Consider mapping the following columns to int " +
      format_columns(non_numeric),
    )
  }
  let tabus = match tabu_indices(
    columns,
    tabu_edges,
    tabu_parent_nodes,
    tabu_child_nodes,
  ) {
    Ok(t) => t
    Err(e) => return Err(e)
  }
  let values = x.to_matrix()
  if values.length() == 0 || columns.length() == 0 {
    return Err("Input data X is empty, cannot learn any structure")
  }
  let d = columns.length()
  let (bnds, fixed) = build_bounds(d, tabus.0, tabus.1, tabus.2, true)
  let all_bnds = Array(capacity=2 * d * d)
  let all_fixed = Array(capacity=2 * d * d)
  for b in bnds {
    all_bnds.push(b)
  }
  for b in bnds {
    all_bnds.push(b)
  }
  for b in fixed {
    all_fixed.push(b)
  }
  for b in fixed {
    all_fixed.push(b)
  }
  let (w, converged) = learn_weights_lasso(
    values,
    beta,
    all_bnds,
    all_fixed,
    max_iter,
    h_tol,
  )
  if !converged {
    eprintln("Failed to converge. Consider increasing max_iter.")
  }
  let w = apply_threshold(w, w_threshold)
  Ok(structure_from_columns(columns, w, d))
}

///| Python's `repr` of a list of column names.
fn format_columns(columns : Array[String]) -> String {
  let parts = Array(capacity=columns.length())
  for c in columns {
    parts.push("'" + c + "'")
  }
  "[" + join(parts, ", ") + "]"
}

///| Join the parts with the separator.
fn join(parts : Array[String], sep : String) -> String {
  let mut out = ""
  for i = 0; i < parts.length(); i = i + 1 {
    if i > 0 {
      out = out + sep
    }
    out = out + parts[i]
  }
  out
}
