///| DYNOTEARS: learn the structure of a dynamic Bayesian network from a time
///| series.
///|
///| Port of `causalnex/structure/dynotears.py`.
///|
///| The algorithm minimises the score function
///|
///| ```text
///|   f(W, A) = 0.5 / n * || X (I - W) - Xlags A ||_F^2
///|             + 0.5 * rho * h(W)^2 + alpha * h(W)
///|             + lambda_w * l1(W) + lambda_a * l1(A)
///|   h(W) = trace(expm(W o W)) - d
///| ```
///|
///| over the contemporaneous (intra-slice) weighted adjacency matrix `W` and
///| the lagged (inter-slice) weighted adjacency matrix `A`, subject to the
///| constraint `h(W) == 0`, which characterises an acyclic graph. `rho` and
///| `alpha` are the Lagrange multipliers of the dual ascent loop.
///
///| The parameters of the optimisation are the positive and the negative part
///| of every weight, so that the l1 penalty of the Python implementation is
///| reproduced exactly. The layout of the parameter vector is the one of
///| `causalnex.structure.dynotears._reshape_wa`:
///
///| ```text
///|   [ W+ | W- | A+(lag 1) | A-(lag 1) | A+(lag 2) | A-(lag 2) | ... ]
///| ```
///|
///| where `W+` and `W-` hold `d * d` entries each and every `A` block holds
///| the `d * d` entries of one lag order, the source variable running slowest.

///| A stand-in for `numpy.inf`, used as the initial value of the dual ascent
///| loop's constraint value.
const INF : Double = 1.0e308

///| Maximum number of iterations of the inner L-BFGS-B solve. This matches
///| scipy's default `maxiter`.
const OPT_MAX_ITER : Int = 15000

///| Relative function reduction tolerance of the inner L-BFGS-B solve.
///
///| The Python implementation calls `scipy.optimize.minimize` without any
///| option, so the solve uses scipy's `L-BFGS-B` default `factr * eps` with
///| `factr = 1e7`.
const OPT_FTOL : Double = 0.0

///| Projected gradient tolerance of the inner L-BFGS-B solve.
///
///| The Python implementation calls `scipy.optimize.minimize` without any
///| option, so the solve uses scipy's `L-BFGS-B` default `pgtol`.
const OPT_GTOL : Double = 1.0e-08

///| The upper bound of the l1 variables. The Python implementation uses
///| `(0, None)`, i.e. no upper bound; the MoonBit optimiser only offers
///| `Bound::range`, so a large finite bound is used instead.
const LASSO_UPPER : Double = 1.0e30

///| The `unknown` edge origin.
fn origin_unknown() -> @graph.EdgeOrigin {
  @graph.EdgeOrigin::parse("unknown")
}

///| The `learned` edge origin.
fn origin_learned() -> @graph.EdgeOrigin {
  @graph.EdgeOrigin::parse("learned")
}

///| The data of the optimisation: the current states `X` and the lagged
///| states `Xlags`, together with their transposes.
priv struct DynotearsData {
  n : Int
  d : Int
  p : Int
  xm : @linalg.Matrix
  xt : @linalg.Matrix
  xlagsm : @linalg.Matrix
  xlagst : @linalg.Matrix
}

///| A cache of the matrix exponential of the squared adjacency matrix.
///
///| The optimiser evaluates the objective and the gradient at the same point,
///| so both share the exponential of `W o W`.
priv struct ExpCache {
  mut wa : Array[Double]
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

///| The matrix exponential of the element-wise square of the intra-slice
///| adjacency matrix, cached.
fn cached_exp(
  cache : ExpCache,
  wa : Array[Double],
  d : Int,
) -> @linalg.Matrix {
  if cache.valid && same_vector(cache.wa, wa) {
    return cache.e
  }
  let wm = intra_matrix(wa, d)
  let e = @linalg.matrix_exp(wm.hadamard(wm))
  cache.wa = wa.copy()
  cache.e = e
  cache.valid = true
  e
}

///| The intra-slice adjacency matrix: the positive part minus the negative
///| part of the parameters.
fn intra_matrix(wa : Array[Double], d : Int) -> @linalg.Matrix {
  let d2 = d * d
  let w = @linalg.Matrix::zeros(d, d)
  for r = 0; r < d; r = r + 1 {
    for c = 0; c < d; c = c + 1 {
      w.set(r, c, wa[r * d + c] - wa[d2 + r * d + c])
    }
  }
  w
}

///| Split the parameter vector into the intra-slice adjacency matrix `W` and
///| the inter-slice adjacency matrix `A`, the port of the Python helper
///| `_reshape_wa`.
///
///| `A` holds `d * p` rows: the rows of lag order `k` come first, then the
///| rows of lag order `k + 1`.
fn reshape_wa(
  wa : Array[Double],
  d : Int,
  p : Int,
) -> (@linalg.Matrix, @linalg.Matrix) {
  let d2 = d * d
  let w = intra_matrix(wa, d)
  let a = @linalg.Matrix::zeros(d * p, d)
  for k = 0; k < p; k = k + 1 {
    let plus = 2 * d2 + 2 * k * d2
    let minus = plus + d2
    for r = 0; r < d; r = r + 1 {
      for c = 0; c < d; c = c + 1 {
        a.set(
          k * d + r,
          c,
          wa[plus + r * d + c] - wa[minus + r * d + c],
        )
      }
    }
  }
  (w, a)
}

///| The DAG-ness of the intra-slice adjacency matrix: `0` means acyclic,
///| `> 0` cyclic. This is the port of the Python helper `_h`.
fn dagness(data : DynotearsData, wa : Array[Double], cache : ExpCache) -> Double {
  cached_exp(cache, wa, data.d).trace() - data.d.to_double()
}

///| The residual of the least squares loss, `X (I - W) - Xlags A`.
fn residual(
  data : DynotearsData,
  wa : Array[Double],
) -> @linalg.Matrix {
  let (w, a) = reshape_wa(wa, data.d, data.p)
  data.xm.matmul(w.identity_minus()).sub(data.xlagsm.matmul(a))
}

///| The objective function that the DYNOTEARS algorithm tries to minimise.
///
///| The port of the Python closure `_func`.
fn objective(
  data : DynotearsData,
  wa : Array[Double],
  rho : Double,
  alpha : Double,
  lambda_w : Double,
  lambda_a : Double,
  cache : ExpCache,
) -> Double {
  let m = residual(data, wa)
  // The Python implementation computes `np.square(np.linalg.norm(residual))`.
  // The port uses the sum of squares directly, because a square root and a
  // square do not undo each other exactly, and the rounding noise would make
  // the objective of a duplicated data set differ from the objective of the
  // single one. The upstream test `test_list_of_dfs_as_input` requires the two
  // to agree exactly.
  let loss = 0.5 / data.n.to_double() * m.sum_of_squares()
  let h = dagness(data, wa, cache)
  let d2 = data.d * data.d
  let mut l1_w = 0.0
  for i = 0; i < 2 * d2; i = i + 1 {
    l1_w = l1_w + wa[i]
  }
  let mut l1_a = 0.0
  for i = 2 * d2; i < wa.length(); i = i + 1 {
    l1_a = l1_a + wa[i]
  }
  loss + 0.5 * rho * h * h + alpha * h + lambda_w * l1_w + lambda_a * l1_a
}

///| The gradient used to compute the next step of the DYNOTEARS algorithm.
///
///| The port of the Python closure `_grad`.
fn gradient(
  data : DynotearsData,
  wa : Array[Double],
  rho : Double,
  alpha : Double,
  lambda_w : Double,
  lambda_a : Double,
  cache : ExpCache,
) -> Array[Double] {
  let d = data.d
  let d2 = d * d
  let (w, _) = reshape_wa(wa, d, data.p)
  let m = residual(data, wa)
  let loss_grad_w = data.xt.matmul(m).scale(-1.0 / data.n.to_double())
  let loss_grad_a = data.xlagst.matmul(m).scale(-1.0 / data.n.to_double())
  let e = cached_exp(cache, wa, d)
  let coef = rho * (e.trace() - d.to_double()) + alpha
  // `e.T * W` is an element-wise product: `W * W` is the element-wise square
  // of the adjacency matrix, so the derivative of `trace(expm(W o W))` is
  // `2 * (E.T o W)`.
  let term = e.transpose().scale(coef).hadamard(w).scale(2.0)
  let obj_grad_w = loss_grad_w.add(term)
  let g = @util.filled(2 * (data.p + 1) * d2, 0.0)
  for r = 0; r < d; r = r + 1 {
    for c = 0; c < d; c = c + 1 {
      let v = obj_grad_w.get(r, c)
      g[r * d + c] = v + lambda_w
      g[d2 + r * d + c] = -v + lambda_w
    }
  }
  for k = 0; k < data.p; k = k + 1 {
    let plus = 2 * d2 + 2 * k * d2
    for r = 0; r < d; r = r + 1 {
      for c = 0; c < d; c = c + 1 {
        let v = loss_grad_a.get(k * d + r, c)
        g[plus + r * d + c] = v + lambda_a
        g[plus + d2 + r * d + c] = -v + lambda_a
      }
    }
  }
  g
}

///| Solve the box constrained optimisation.
///
///| The foundation's L-BFGS-B zeroes the direction of the variables that are
///| pinned, but it leaves the direction of the variables that merely rest on
///| a bound untouched. Its Armijo condition then uses the directional
///| derivative of the step that the projection cancels, so the line search
///| fails as soon as a variable rests on its lower bound — which is the case
///| of every l1 variable.
///
///| The gradient is therefore projected onto the box before it is handed to
///| the optimiser: the component of a variable that rests on its lower bound
///| and whose gradient points outwards is zero. That is the criterion
///| scipy's L-BFGS-B uses, and it makes the Armijo condition of the
///| foundation's optimiser the directional derivative of the projected step.
fn solve(
  x0 : Array[Double],
  bnds : Array[@optim.Bound],
  fixed : Array[Bool],
  f : (Array[Double]) -> Double,
  g_raw : (Array[Double]) -> Array[Double],
) -> Array[Double] {
  let n = x0.length()
  let g = fn(wa : Array[Double]) -> Array[Double] {
    let gs = g_raw(wa)
    for i = 0; i < n; i = i + 1 {
      if fixed[i] {
        continue
      }
      if wa[i] <= 0.0 && gs[i] > 0.0 {
        gs[i] = 0.0
      }
    }
    gs
  }
  let sol = @optim.lbfgsb(x0, bnds, f, g, OPT_MAX_ITER, OPT_FTOL, OPT_GTOL)
  sol.x()
}

///| Build the box constraints of the optimisation and the mask of the
///| variables that are pinned to zero.
///
///| The layout of the constraints is the one of the parameter vector: the
///| intra-slice weights come first, the positive and the negative part of
///| every lag order after them.
fn build_bounds(
  d : Int,
  p : Int,
  tabu_edges : Array[(Int, Int, Int)],
  tabu_parent_nodes : Array[Int],
  tabu_child_nodes : Array[Int],
) -> (Array[@optim.Bound], Array[Bool]) {
  let bnds = Array(capacity=2 * (p + 1) * d * d)
  let fixed = Array(capacity=2 * (p + 1) * d * d)
  // The intra-slice weights: the diagonal is always forbidden, the tabu
  // relations pin the weights they name.
  for _ in 0..<2 {
    for i = 0; i < d; i = i + 1 {
      for j = 0; j < d; j = j + 1 {
        let pinned = i == j ||
          tabu_edges.contains((0, i, j)) ||
          tabu_parent_nodes.contains(i) ||
          tabu_child_nodes.contains(j)
        push_bound(bnds, fixed, pinned)
      }
    }
  }
  // The inter-slice weights, one block of `d * d` entries per lag order and
  // per sign.
  for k = 1; k <= p; k = k + 1 {
    for _ in 0..<2 {
      for i = 0; i < d; i = i + 1 {
        for j = 0; j < d; j = j + 1 {
          let pinned = tabu_edges.contains((k, i, j)) ||
            tabu_parent_nodes.contains(i) ||
            tabu_child_nodes.contains(j)
          push_bound(bnds, fixed, pinned)
        }
      }
    }
  }
  (bnds, fixed)
}

///| Add the bound of a variable to the constraints.
fn push_bound(
  bnds : Array[@optim.Bound],
  fixed_mask : Array[Bool],
  pinned : Bool,
) -> Unit {
  if pinned {
    bnds.push(@optim.Bound::fixed(0.0))
    fixed_mask.push(true)
  } else {
    bnds.push(@optim.Bound::range(0.0, LASSO_UPPER))
    fixed_mask.push(false)
  }
}

///| The acyclic variant of a parameter vector.
///
///| The intra-slice weights are restricted to the lower triangle of the
///| adjacency matrix, which cannot hold a cycle. The inner solve is a local
///| optimisation: started from a cyclic structure it may stay in the basin
///| of a cyclic solution even when the acyclic one is much better. This
///| gives the solve a second, acyclic, starting point.
fn acyclic_start(wa : Array[Double], d : Int) -> Array[Double] {
  let out = wa.copy()
  let d2 = d * d
  for r = 0; r < d; r = r + 1 {
    for c = r + 1; c < d; c = c + 1 {
      // The positive and the negative part of the weight.
      out[r * d + c] = 0.0
      out[d2 + r * d + c] = 0.0
    }
  }
  out
}

///| Learn the weighted adjacency matrices with the DYNOTEARS algorithm.
///
///| The port of the Python helper `_learn_dynamic_structure`. Returns the
///| parameter vector and whether the dual ascent loop converged.
fn learn_dynamic_structure(
  data : DynotearsData,
  bnds : Array[@optim.Bound],
  fixed : Array[Bool],
  lambda_w : Double,
  lambda_a : Double,
  max_iter : Int,
  h_tol : Double,
) -> (Array[Double], Bool) {
  let size = 2 * (data.p + 1) * data.d * data.d
  let mut wa_est = @util.filled(size, 0.0)
  let mut wa_new = @util.filled(size, 0.0)
  let mut rho = 1.0
  let mut alpha = 0.0
  let mut h_value = INF
  let mut h_new = INF
  let mut converged = false
  let mut n_iter = 0
  while n_iter < max_iter {
    while rho < 1.0e20 && (h_new > 0.25 * h_value || h_new >= INF) {
      let rho_c = rho
      let alpha_c = alpha
      let cache = { wa: [], e: @linalg.Matrix::zeros(0, 0), valid: false }
      let f = fn(wa : Array[Double]) -> Double {
        objective(data, wa, rho_c, alpha_c, lambda_w, lambda_a, cache)
      }
      let g = fn(wa : Array[Double]) -> Array[Double] {
        gradient(data, wa, rho_c, alpha_c, lambda_w, lambda_a, cache)
      }
      wa_new = solve(wa_est, bnds, fixed, f, g)
      h_new = dagness(data, wa_new, cache)
      if h_new > 0.25 * h_value {
        // The solve ended on a cyclic structure. Try again from an acyclic
        // starting point and keep the better of the two solutions.
        let alt = solve(acyclic_start(wa_est, data.d), bnds, fixed, f, g)
        if f(alt) < f(wa_new) {
          wa_new = alt
          h_new = dagness(data, wa_new, cache)
        }
        if h_new > 0.25 * h_value {
          rho = rho * 10.0
        }
      }
    }
    wa_est = wa_new
    h_value = h_new
    alpha = alpha + rho * h_value
    if h_value <= h_tol {
      converged = true
      break
    }
    n_iter = n_iter + 1
  }
  (wa_est, converged)
}

///| Build the structure model of the learned matrices.
///
///| The port of the Python helper `_matrices_to_structure_model`. The nodes
///| are named `{var}_lag{l}`, the lag running slowest.
fn matrices_to_structure_model(
  w_est : @linalg.Matrix,
  a_est : @linalg.Matrix,
) -> @graph.StructureModel {
  let d = w_est.n_cols()
  let p = a_est.n_rows() / d
  let sm = @graph.StructureModel::new()
  let lag_cols = Array(capacity=0)
  for l_val = 0; l_val <= p; l_val = l_val + 1 {
    for v = 0; v < d; v = v + 1 {
      lag_cols.push(v.to_string() + "_lag" + l_val.to_string())
    }
  }
  sm.add_nodes_from(lag_cols)
  for i = 0; i < w_est.n_rows(); i = i + 1 {
    for j = 0; j < w_est.n_cols(); j = j + 1 {
      let w = w_est.get(i, j)
      if w != 0.0 {
        sm.add_weighted_edge(lag_cols[i], lag_cols[j], w, origin_unknown())
      }
    }
  }
  for i = 0; i < a_est.n_rows(); i = i + 1 {
    for j = 0; j < a_est.n_cols(); j = j + 1 {
      let a = a_est.get(i, j)
      if a != 0.0 {
        sm.add_weighted_edge(
          lag_cols[i + w_est.n_rows()],
          lag_cols[j],
          a,
          origin_unknown(),
        )
      }
    }
  }
  sm
}

///| Build the structure model of the learned matrices, with the nodes named
///| after the columns of the data.
///
///| The Python implementation builds the structure of the `from_numpy_dynamic`
///| result and renames its nodes; the edges and their order are the same as
///| the ones built here.
fn matrices_to_pandas_structure_model(
  w_est : @linalg.Matrix,
  a_est : @linalg.Matrix,
  columns : Array[String],
) -> @graph.StructureModel {
  let d = w_est.n_cols()
  let p = a_est.n_rows() / d
  let sm = @graph.StructureModel::new()
  let nodes = Array(capacity=0)
  for name in columns {
    for l_val = 0; l_val <= p; l_val = l_val + 1 {
      nodes.push(name + "_lag" + l_val.to_string())
    }
  }
  sm.add_nodes_from(nodes)
  for i = 0; i < w_est.n_rows(); i = i + 1 {
    for j = 0; j < w_est.n_cols(); j = j + 1 {
      let w = w_est.get(i, j)
      if w != 0.0 {
        sm.add_weighted_edge(
          columns[i] + "_lag0",
          columns[j] + "_lag0",
          w,
          origin_learned(),
        )
      }
    }
  }
  for i = 0; i < a_est.n_rows(); i = i + 1 {
    for j = 0; j < a_est.n_cols(); j = j + 1 {
      let a = a_est.get(i, j)
      if a != 0.0 {
        sm.add_weighted_edge(
          columns[i % d] + "_lag" + (1 + i / d).to_string(),
          columns[j] + "_lag0",
          a,
          origin_learned(),
        )
      }
    }
  }
  sm
}

///| Zero the weights whose absolute value is below the threshold.
fn apply_threshold(m : @linalg.Matrix, w_threshold : Double) -> @linalg.Matrix {
  let out = m.copy()
  for i = 0; i < out.n_rows(); i = i + 1 {
    for j = 0; j < out.n_cols(); j = j + 1 {
      let v = out.get(i, j)
      if v.abs() < w_threshold {
        out.set(i, j, 0.0)
      }
    }
  }
  out
}

///| Check the shape of the input data and build the data of the optimisation.
fn prepare_data(
  x : Array[Array[Double]],
  xlags : Array[Array[Double]],
) -> Result[DynotearsData, String] {
  if x.length() == 0 {
    return Err("Input data X is empty, cannot learn any structure")
  }
  if xlags.length() == 0 {
    return Err("Input data Xlags is empty, cannot learn any structure")
  }
  if x.length() != xlags.length() {
    return Err("Input data X and Xlags must have the same number of rows")
  }
  let d = x[0].length()
  let lag_cols = xlags[0].length()
  if d == 0 || lag_cols % d != 0 {
    return Err(
      "Number of columns of Xlags must be a multiple of number of columns of X",
    )
  }
  let p = lag_cols / d
  let xm = @linalg.Matrix::from_rows(x)
  let xlagsm = @linalg.Matrix::from_rows(xlags)
  Ok({
    n: x.length(),
    d,
    p,
    xm,
    xt: xm.transpose(),
    xlagsm,
    xlagst: xlagsm.transpose(),
  })
}

///| Learn the weighted adjacency matrices of the dynamic Bayesian network.
///
///| Returns the intra-slice matrix `W`, the inter-slice matrix `A` and
///| whether the dual ascent loop converged.
fn learn_weights(
  data : DynotearsData,
  bnds : Array[@optim.Bound],
  fixed : Array[Bool],
  lambda_w : Double,
  lambda_a : Double,
  max_iter : Int,
  h_tol : Double,
  w_threshold : Double,
) -> (@linalg.Matrix, @linalg.Matrix, Bool) {
  let (wa, converged) = learn_dynamic_structure(
    data,
    bnds,
    fixed,
    lambda_w,
    lambda_a,
    max_iter,
    h_tol,
  )
  let (w_est, a_est) = reshape_wa(wa, data.d, data.p)
  (
    apply_threshold(w_est, w_threshold),
    apply_threshold(a_est, w_threshold),
    converged,
  )
}

///| Learn the `StructureModel` describing the conditional dependencies
///| between the variables of `x` and of its lagged states `xlags`.
///
///| `x` holds the current state of every variable, `xlags` the concatenated
///| lagged states `[X(t-1) | X(t-2) | ... | X(t-p)]`. Both are row oriented
///| matrices of numbers.
///
///| The nodes of the learned structure are named `"{var}_lag{l}"`, where
///| `{var}` is the index of the variable and `l` its lag order.
///
///| Returns an error when the data is empty or when the shapes of `x` and
///| `xlags` do not conform.
pub fn from_numpy_dynamic(
  x : Array[Array[Double]],
  xlags : Array[Array[Double]],
  lambda_w? : Double = 0.1,
  lambda_a? : Double = 0.1,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
) -> Result[@graph.StructureModel, String] {
  match from_numpy_dynamic_with_status(
    x,
    xlags,
    lambda_w=lambda_w,
    lambda_a=lambda_a,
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

///| Learn the `StructureModel` of `x` and `xlags` and report whether the
///| optimisation converged. The Python implementation warns when it fails to
///| converge.
pub fn from_numpy_dynamic_with_status(
  x : Array[Array[Double]],
  xlags : Array[Array[Double]],
  lambda_w? : Double = 0.1,
  lambda_a? : Double = 0.1,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
) -> Result[(@graph.StructureModel, Bool), String] {
  let data = match prepare_data(x, xlags) {
    Ok(d) => d
    Err(e) => return Err(e)
  }
  let (bnds, fixed) = build_bounds(
    data.d,
    data.p,
    tabu_edges,
    tabu_parent_nodes,
    tabu_child_nodes,
  )
  let (w_est, a_est, converged) = learn_weights(
    data,
    bnds,
    fixed,
    lambda_w,
    lambda_a,
    max_iter,
    h_tol,
    w_threshold,
  )
  if !converged {
    eprintln("Failed to converge. Consider increasing max_iter.")
  }
  Ok((matrices_to_structure_model(w_est, a_est), converged))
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

///| Map the tabu column names onto the column indices.
fn tabu_indices(
  columns : Array[String],
  tabu_edges : Array[(Int, String, String)],
  tabu_parent_nodes : Array[String],
  tabu_child_nodes : Array[String],
) -> Result[(Array[(Int, Int, Int)], Array[Int], Array[Int]), String] {
  let edges = Array(capacity=tabu_edges.length())
  for e in tabu_edges {
    let i = match column_index(columns, e.1) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    let j = match column_index(columns, e.2) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    edges.push((e.0, i, j))
  }
  let parents = Array(capacity=tabu_parent_nodes.length())
  for name in tabu_parent_nodes {
    let i = match column_index(columns, name) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    parents.push(i)
  }
  let children = Array(capacity=tabu_child_nodes.length())
  for name in tabu_child_nodes {
    let i = match column_index(columns, name) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    children.push(i)
  }
  Ok((edges, parents, children))
}

///| Learn the `StructureModel` describing the conditional dependencies
///| between the variables of a time series.
///
///| The time series are the realisations of the same process; every one of
///| them holds the values of the variables at every time stamp, together
///| with the time index of the observations.
///
///| `p` is the number of past interactions the model may create: the state
///| of a variable at time `t` is affected by the variables at the time stamp
///| and by the variables at `t-1`, `t-2`, ... `t-p`.
///
///| The nodes of the learned structure are named `"{var}_lag{l}"`, where
///| `{var}` is the name of the column of the time series.
pub fn from_pandas_dynamic(
  time_series : Array[@transformers.TimeSeries],
  p : Int,
  lambda_w? : Double = 0.1,
  lambda_a? : Double = 0.1,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, String, String)] = [],
  tabu_parent_nodes? : Array[String] = [],
  tabu_child_nodes? : Array[String] = [],
) -> Result[@graph.StructureModel, String] {
  match from_pandas_dynamic_with_status(
    time_series,
    p,
    lambda_w=lambda_w,
    lambda_a=lambda_a,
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

///| Learn the `StructureModel` of a time series and report whether the
///| optimisation converged.
pub fn from_pandas_dynamic_with_status(
  time_series : Array[@transformers.TimeSeries],
  p : Int,
  lambda_w? : Double = 0.1,
  lambda_a? : Double = 0.1,
  max_iter? : Int = 100,
  h_tol? : Double = 1.0e-8,
  w_threshold? : Double = 0.0,
  tabu_edges? : Array[(Int, String, String)] = [],
  tabu_parent_nodes? : Array[String] = [],
  tabu_child_nodes? : Array[String] = [],
) -> Result[(@graph.StructureModel, Bool), String] {
  let columns = if time_series.length() > 0 {
    time_series[0].columns
  } else {
    []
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
  let output = match @transformers.DynamicDataTransformer::new(p).fit_transform(
    time_series,
    return_df=false,
  ) {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  let (x, xlags) = match output {
    @transformers.DynamicDataOutput::Arrays(x, xlags) => (x, xlags)
    @transformers.DynamicDataOutput::Frame(_) => {
      return Err("Internal error: the transformer did not return the arrays")
    }
  }
  let data = match prepare_data(x, xlags) {
    Ok(d) => d
    Err(e) => return Err(e)
  }
  let (bnds, fixed) = build_bounds(
    data.d,
    data.p,
    tabus.0,
    tabus.1,
    tabus.2,
  )
  let (w_est, a_est, converged) = learn_weights(
    data,
    bnds,
    fixed,
    lambda_w,
    lambda_a,
    max_iter,
    h_tol,
    w_threshold,
  )
  if !converged {
    eprintln("Failed to converge. Consider increasing max_iter.")
  }
  Ok((
    matrices_to_pandas_structure_model(w_est, a_est, columns),
    converged,
  ))
}

///| TEMPORARY PROBE -- remove before delivery.
pub fn probe_edges(
  x : Array[Array[Double]],
  xlags : Array[Array[Double]],
) -> Array[(String, String, Double)] {
  let data = match prepare_data(x, xlags) {
    Ok(d) => d
    Err(_) => return []
  }
  let (bnds, fixed) = build_bounds(data.d, data.p, [], [], [])
  let (wa, _) = learn_dynamic_structure(
    data,
    bnds,
    fixed,
    0.1,
    0.1,
    100,
    1.0e-8,
  )
  let (w_est, a_est) = reshape_wa(wa, data.d, data.p)
  let out = Array(capacity=0)
  for i = 0; i < w_est.n_rows(); i = i + 1 {
    for j = 0; j < w_est.n_cols(); j = j + 1 {
      let w = w_est.get(i, j)
      if w != 0.0 {
        out.push((i.to_string() + "_lag0", j.to_string() + "_lag0", w))
      }
    }
  }
  for i = 0; i < a_est.n_rows(); i = i + 1 {
    for j = 0; j < a_est.n_cols(); j = j + 1 {
      let a = a_est.get(i, j)
      if a != 0.0 {
        let src = (i % data.d).to_string() + "_lag" +
          (1 + i / data.d).to_string()
        out.push((src, j.to_string() + "_lag0", a))
      }
    }
  }
  out
}
