///| Tools to learn a `StructureModel` which describes the conditional
///| dependencies between variables in a dataset.
///
/// Port of `causalnex/structure/pytorch/notears.py`, `nonlinear.py` and
/// `core.py`.

///| A stand-in for `numpy.inf`, used as the initial value of the dual ascent
///| loop's constraint value.
const INF : Double = 1.0e308

///| Maximum number of iterations of the inner L-BFGS-B solve.
const OPT_MAX_ITER : Int = 15000

///| Relative function reduction tolerance of the inner L-BFGS-B solve.
///
/// This is the `factr * eps` of `scipy.optimize.minimize(method="L-BFGS-B")`
/// with the default `factr = 1e7`.
const OPT_FTOL : Double = 2.22e-9

///| Projected gradient tolerance of the inner L-BFGS-B solve.
///
/// This is the `pgtol` of `scipy.optimize.minimize(method="L-BFGS-B")`.
const OPT_GTOL : Double = 1.0e-5

///| The structure learned by the NOTEARS algorithm.
///
/// The MoonBit `StructureModel` cannot hold the `mean_effect` edge attribute
/// of the Python implementation, so it is kept beside the graph. The fitted
/// parameters are kept as well, so that the data can be reconstructed, which
/// is what the `predict` method of the sklearn wrappers does.
pub struct FitOutcome {
  graph : @graph.StructureModel
  mean_effect : Map[(String, String), Double]
  bias : Map[String, Double?]
  dist_types : Array[DistSpec]
  converged : Bool
  model : NotearsMLP
  flat : Array[Double]
  categories : Map[Int, Array[Double]]
}

///| The signed mean effect of an edge.
pub fn FitOutcome::mean_effect_of(
  self : FitOutcome,
  u : String,
  v : String,
) -> Double {
  self.mean_effect.get((u, v)).unwrap_or(0.0)
}

///| The bias of a node.
pub fn FitOutcome::bias_of(self : FitOutcome, node : String) -> Double? {
  self.bias.get(node).bind(fn(b) { b })
}

///| The learned structure.
pub fn FitOutcome::structure(self : FitOutcome) -> @graph.StructureModel {
  self.graph
}

///| The distribution types of the columns.
pub fn FitOutcome::dist_types(self : FitOutcome) -> Array[DistSpec] {
  self.dist_types
}

///| True when the dual ascent reached its convergence criterion.
pub fn FitOutcome::converged(self : FitOutcome) -> Bool {
  self.converged
}

///| The categories of the categorical and the ordinal columns.
pub fn FitOutcome::categories(self : FitOutcome) -> Map[Int, Array[Double]] {
  self.categories
}

///| An empty outcome, used before a model is fitted.
pub fn FitOutcome::empty() -> FitOutcome {
  {
    graph: @graph.StructureModel::new(),
    mean_effect: Map([], capacity=0),
    bias: Map([], capacity=0),
    dist_types: [],
    converged: false,
    model: NotearsMLP::new(0, [], false, [0], 0.0, 0.0, 1.0e-2, 42),
    flat: [],
    categories: Map([], capacity=0),
  }
}

///| The `learned` edge origin.
fn origin_learned() -> @graph.EdgeOrigin {
  @graph.EdgeOrigin::Learned
}

///| Throw an error when the data contains NaN or infinity.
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

///| A cache of the last objective evaluation.
priv struct EvalCache {
  mut x : Array[Double]
  mut f : Double
  mut g : Array[Double]
  mut valid : Bool
}

///| True when the two vectors hold the same values.
fn same_vector(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///| The objective and its gradient, cached between the two calls that the
///| optimiser makes at the same point.
fn cached_eval(
  model : NotearsMLP,
  flat : Array[Double],
  x : Array[Array[Double]],
  rho : Double,
  alpha : Double,
  cache : EvalCache,
) -> (Double, Array[Double]) {
  if cache.valid && same_vector(cache.x, flat) {
    return (cache.f, cache.g)
  }
  let (f, g) = objective(model, flat, x, rho, alpha)
  cache.x = flat.copy()
  cache.f = f
  cache.g = g
  cache.valid = true
  (f, g)
}

///| Solve the box constrained optimisation.
///
/// The Python implementation calls scipy's L-BFGS-B once per dual ascent
/// step; the port does the same, so that the two implementations follow the
/// same optimisation path.
fn solve(
  x0 : Array[Double],
  bnds : Array[@optim.Bound],
  f : (Array[Double]) -> Double,
  g : (Array[Double]) -> Array[Double],
) -> Array[Double] {
  let sol = @optim.lbfgsb(x0, bnds, f, g, OPT_MAX_ITER, OPT_FTOL, OPT_GTOL)
  sol.x()
}

///| The box constraints of the optimisation.
///
/// The diagonal of the `dag_layer` weight is always fixed to zero. Tabu
/// edges, tabu parent nodes and tabu child nodes are fixed to zero as well;
/// every other variable is free.
fn build_bounds(
  model : NotearsMLP,
  d : Int,
  hidden_layer_bnds : Int,
  tabu_edges : Array[(Int, Int)],
  tabu_parent_nodes : Array[Int],
  tabu_child_nodes : Array[Int],
) -> Array[@optim.Bound] {
  let bnds = Array(capacity=model.num_parameters())
  for j in 0..<d {
    for _ in 0..<hidden_layer_bnds {
      for i in 0..<d {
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
        } else {
          bnds.push(@optim.Bound::free())
        }
      }
    }
  }
  let free = model.num_parameters() - d * hidden_layer_bnds * d
  for _ in 0..<free {
    bnds.push(@optim.Bound::free())
  }
  bnds
}

///| The adjacency matrix of the fitted model.
///
/// For the linear case this is the `dag_layer` weight; for the nonlinear case
/// the relationship is approximated by the gradient of the reconstruction
/// with respect to the data.
fn calculate_adj(
  model : NotearsMLP,
  flat : Array[Double],
  x : Array[Array[Double]],
  mean_effect : Bool,
) -> Array[Array[Double]] {
  let d = model.n_features
  if model.dims.length() <= 2 {
    let out = Array(capacity=d)
    for i in 0..<d {
      let row = Array(capacity=d)
      for j in 0..<d {
        let v = flat[j * d + i]
        row.push(if mean_effect { v } else { v.abs() })
      }
      out.push(row)
    }
    return out
  }
  let n = x.length()
  let graph = @autodiff.Graph::new()
  let params = build_params(model, flat, graph)
  let x_tensor = graph.from_rows(x)
  let recon = forward(model, params, x_tensor)
  let adj = Array(capacity=d)
  for b in 0..<d {
    graph.zero_grads()
    let seed = @util.filled(n * d, 0.0)
    for i in 0..<n {
      seed[i * d + b] = 1.0
    }
    recon.backward(seed)
    let g = x_tensor.grad_flat()
    let row = Array(capacity=d)
    for a in 0..<d {
      let mut acc = 0.0
      for i in 0..<n {
        let v = g[i * d + a]
        acc = acc + (if mean_effect { v } else { v.abs() })
      }
      row.push(acc / n.to_double())
    }
    adj.push(row)
  }
  // The adjacency matrix is transposed: `adj[j][i]` is the effect of the
  // column `i` on the column `j`.
  let out = Array(capacity=d)
  for i in 0..<d {
    let row = Array(capacity=d)
    for j in 0..<d {
      row.push(adj[j][i])
    }
    out.push(row)
  }
  out
}

///| The DAG-ness of the adjacency matrix at the given parameters.
fn h_value(model : NotearsMLP, flat : Array[Double]) -> Double {
  let graph = @autodiff.Graph::new()
  let d = model.n_features
  let m1 = model.dims[1]
  let n_dag = d * m1 * d
  let dag_weight = graph.leaf(d * m1, d, slice_copy(flat, 0, n_dag))
  h_func(model, dag_weight, graph).value()
}

///| Fit the NOTEARS MLP model with the dual ascent of the augmented
///| Lagrangian.
fn fit(
  model : NotearsMLP,
  x : Array[Array[Double]],
  bnds : Array[@optim.Bound],
  max_iter : Int,
  h_tol : Double,
  rho_max : Double,
) -> (Array[Double], Bool) {
  let mut rho = 1.0
  let mut alpha = 0.0
  let mut h = INF
  let mut h_new = INF
  let mut flat = model.initial_params()
  let mut converged = false
  let mut n_iter = 0
  while n_iter < max_iter {
    while rho < rho_max && (h_new > 0.25 * h || h_new >= INF) {
      let rho_c = rho
      let alpha_c = alpha
      let cache = { x: [], f: 0.0, g: [], valid: false }
      let f = fn(p : Array[Double]) -> Double {
        let (fv, _) = cached_eval(model, p, x, rho_c, alpha_c, cache)
        fv
      }
      let g = fn(p : Array[Double]) -> Array[Double] {
        let (_, gv) = cached_eval(model, p, x, rho_c, alpha_c, cache)
        gv
      }
      flat = solve(flat, bnds, f, g)
      h_new = h_value(model, flat)
      if h_new > 0.25 * h {
        rho = rho * 10.0
      }
    }
    h = h_new
    alpha = alpha + rho * h
    if h <= h_tol || rho >= rho_max {
      converged = true
      break
    }
    n_iter = n_iter + 1
  }
  (flat, converged)
}

///| Build the distribution types of the columns from the schema.
///
/// The schema maps the positional index of a column to the kind of its
/// distribution type. An empty schema assumes that all the columns are
/// continuous.
fn build_dist_types(
  schema : Map[Int, String],
  d : Int,
) -> Array[DistSpec] {
  let out = Array(capacity=d)
  for i in 0..<d {
    let kind = schema.get(i).unwrap_or("cont")
    let dist = if kind == "bin" {
      @disttype.DistType::binary(i)
    } else if kind == "poiss" {
      @disttype.DistType::poisson(i)
    } else if kind == "cat" {
      @disttype.DistType::categorical(i)
    } else if kind == "ord" {
      @disttype.DistType::ordinal(i)
    } else {
      @disttype.DistType::continuous(i)
    }
    out.push({ kind, dist })
  }
  out
}

///| The result of the structure learning.
fn learn(
  x : Array[Array[Double]],
  dist_type_schema : Map[Int, String],
  lasso_beta : Double,
  ridge_beta : Double,
  use_bias : Bool,
  hidden_layer_units : Array[Int],
  w_threshold : Double,
  max_iter : Int,
  tabu_edges : Array[(Int, Int)],
  tabu_parent_nodes : Array[Int],
  tabu_child_nodes : Array[Int],
  seed : Int,
) -> Result[FitOutcome, String] {
  let n = x.length()
  if n == 0 || x[0].length() == 0 {
    return Err("Input data X is empty, cannot learn any structure")
  }
  match assert_all_finite(x) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let d_orig = x[0].length()
  // The distribution type pre-processing may expand the columns.
  let dist_types = build_dist_types(dist_type_schema, d_orig)
  let mut data = x
  let mut tabu_e = tabu_edges
  let mut tabu_p = tabu_parent_nodes
  let mut tabu_c = tabu_child_nodes
  // The categories of the categorical and the ordinal columns, as they were
  // seen during the fit. They are needed to transform new data.
  let categories = Map([], capacity=0)
  for spec in dist_types {
    if spec.kind == "cat" || spec.kind == "ord" {
      let column = Array(capacity=data.length())
      for row in data {
        column.push(row[spec.dist.idx()])
      }
      categories.set(spec.dist.idx(), @disttype.unique_sorted(column))
    }
    match spec.dist.preprocess_x(data) {
      Ok(v) => data = v
      Err(e) => return Err(e)
    }
    tabu_e = spec.dist.preprocess_tabu_edges(tabu_e)
    tabu_p = spec.dist.preprocess_tabu_nodes(tabu_p)
    tabu_c = spec.dist.preprocess_tabu_nodes(tabu_c)
  }
  let d = data[0].length()
  let hlu = if hidden_layer_units.is_empty() {
    [0]
  } else {
    hidden_layer_units
  }
  let hidden_layer_bnds = if hlu[0] == 0 { 1 } else { hlu[0] }
  let model = NotearsMLP::new(
    d,
    dist_types,
    use_bias,
    hlu,
    lasso_beta,
    ridge_beta,
    1.0e-2,
    seed,
  )
  let bnds = build_bounds(
    model,
    d,
    hidden_layer_bnds,
    tabu_e,
    tabu_p,
    tabu_c,
  )
  let (flat, converged) = fit(model, data, bnds, max_iter, 1.0e-8, 1.0e16)
  if !converged {
    eprintln("Failed to converge. Consider increasing max_iter.")
  }
  let adj = calculate_adj(model, flat, data, false)
  let adj_mean_effect = calculate_adj(model, flat, data, true)
  // Build the structure model.
  let g = @graph.StructureModel::new()
  for i in 0..<d {
    g.add_node(i.to_string())
  }
  for i in 0..<d {
    for j in 0..<d {
      if adj[i][j] != 0.0 {
        g.add_weighted_edge(i.to_string(), j.to_string(), adj[i][j], origin_learned())
      }
    }
  }
  if w_threshold > 0.0 {
    g.remove_edges_below_threshold(w_threshold)
  }
  // The signed mean effect of every edge.
  let mean_effect = Map([], capacity=0)
  for i in 0..<d {
    for j in 0..<d {
      if adj[i][j] != 0.0 {
        mean_effect.set((i.to_string(), j.to_string()), adj_mean_effect[i][j])
      }
    }
  }
  // The bias of every node.
  let bias = Map([], capacity=0)
  for i in 0..<d {
    if use_bias {
      bias.set(i.to_string(), Some(flat[d * model.dims[1] * d + i]))
    } else {
      bias.set(i.to_string(), None)
    }
  }
  Ok({
    graph: g,
    mean_effect,
    bias,
    dist_types,
    converged,
    model,
    flat,
    categories,
  })
}

///| Learn the `StructureModel` describing the conditional dependencies
///| between the variables of `x`, a row oriented matrix of numbers.
///
/// The nodes of the learned structure are named `"0" .. "d-1"`.
pub fn from_numpy(
  x : Array[Array[Double]],
  dist_type_schema? : Map[Int, String] = Map([], capacity=0),
  lasso_beta? : Double = 0.0,
  ridge_beta? : Double = 0.0,
  use_bias? : Bool = false,
  hidden_layer_units? : Array[Int] = [],
  w_threshold? : Double = 0.0,
  max_iter? : Int = 100,
  tabu_edges? : Array[(Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
  seed? : Int = 42,
) -> Result[@graph.StructureModel, String] {
  match from_numpy_detailed(
    x,
    dist_type_schema=dist_type_schema,
    lasso_beta=lasso_beta,
    ridge_beta=ridge_beta,
    use_bias=use_bias,
    hidden_layer_units=hidden_layer_units,
    w_threshold=w_threshold,
    max_iter=max_iter,
    tabu_edges=tabu_edges,
    tabu_parent_nodes=tabu_parent_nodes,
    tabu_child_nodes=tabu_child_nodes,
    seed=seed,
  ) {
    Ok(outcome) => Ok(outcome.graph)
    Err(e) => Err(e)
  }
}

///| Learn the `StructureModel` of `x` and report the mean effect of every
///| edge and the bias of every node.
pub fn from_numpy_detailed(
  x : Array[Array[Double]],
  dist_type_schema? : Map[Int, String] = Map([], capacity=0),
  lasso_beta? : Double = 0.0,
  ridge_beta? : Double = 0.0,
  use_bias? : Bool = false,
  hidden_layer_units? : Array[Int] = [],
  w_threshold? : Double = 0.0,
  max_iter? : Int = 100,
  tabu_edges? : Array[(Int, Int)] = [],
  tabu_parent_nodes? : Array[Int] = [],
  tabu_child_nodes? : Array[Int] = [],
  seed? : Int = 42,
) -> Result[FitOutcome, String] {
  learn(
    x,
    dist_type_schema,
    lasso_beta,
    ridge_beta,
    use_bias,
    hidden_layer_units,
    w_threshold,
    max_iter,
    tabu_edges,
    tabu_parent_nodes,
    tabu_child_nodes,
    seed,
  )
}

///| The index of a column, or an error when the column is unknown.
fn column_index(columns : Array[String], name : String) -> Result[Int, String] {
  for i in 0..<columns.length() {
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

///| The index of a node name, or `-1` when the node is unknown.
fn node_index(nodes : Array[String], name : String) -> Int {
  for i in 0..<nodes.length() {
    if nodes[i] == name {
      return i
    }
  }
  -1
}

///| The mapping from the expanded column index to the column name.
fn expanded_idx_col(
  columns : Array[String],
  dist_types : Array[DistSpec],
) -> Map[Int, String] {
  let mut idx_col = Map([], capacity=0)
  for i in 0..<columns.length() {
    idx_col.set(i, columns[i])
  }
  for spec in dist_types {
    idx_col = spec.dist.update_idx_col(idx_col)
  }
  idx_col
}

///| Learn the `StructureModel` describing the conditional dependencies
///| between the columns of the data frame `x`.
///
/// The nodes of the learned structure are the column names of the data.
pub fn from_pandas(
  x : @data.DataFrame,
  dist_type_schema? : Map[String, String] = Map([], capacity=0),
  lasso_beta? : Double = 0.0,
  ridge_beta? : Double = 0.0,
  use_bias? : Bool = false,
  hidden_layer_units? : Array[Int] = [],
  w_threshold? : Double = 0.0,
  max_iter? : Int = 100,
  tabu_edges? : Array[(String, String)] = [],
  tabu_parent_nodes? : Array[String] = [],
  tabu_child_nodes? : Array[String] = [],
  seed? : Int = 42,
) -> Result[@graph.StructureModel, String] {
  match from_pandas_detailed(
    x,
    dist_type_schema=dist_type_schema,
    lasso_beta=lasso_beta,
    ridge_beta=ridge_beta,
    use_bias=use_bias,
    hidden_layer_units=hidden_layer_units,
    w_threshold=w_threshold,
    max_iter=max_iter,
    tabu_edges=tabu_edges,
    tabu_parent_nodes=tabu_parent_nodes,
    tabu_child_nodes=tabu_child_nodes,
    seed=seed,
  ) {
    Ok(outcome) => Ok(outcome.graph)
    Err(e) => Err(e)
  }
}

///| Learn the `StructureModel` of the data frame `x` and report the mean
///| effect of every edge and the bias of every node.
pub fn from_pandas_detailed(
  x : @data.DataFrame,
  dist_type_schema? : Map[String, String] = Map([], capacity=0),
  lasso_beta? : Double = 0.0,
  ridge_beta? : Double = 0.0,
  use_bias? : Bool = false,
  hidden_layer_units? : Array[Int] = [],
  w_threshold? : Double = 0.0,
  max_iter? : Int = 100,
  tabu_edges? : Array[(String, String)] = [],
  tabu_parent_nodes? : Array[String] = [],
  tabu_child_nodes? : Array[String] = [],
  seed? : Int = 42,
) -> Result[FitOutcome, String] {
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
  // The schema of the distribution types is keyed by the column index.
  let schema = Map([], capacity=0)
  for (name, kind) in dist_type_schema {
    match column_index(columns, name) {
      Ok(i) => schema.set(i, kind)
      Err(e) => return Err(e)
    }
  }
  let outcome = match learn(
    x.to_matrix(),
    schema,
    lasso_beta,
    ridge_beta,
    use_bias,
    hidden_layer_units,
    w_threshold,
    max_iter,
    tabus.0,
    tabus.1,
    tabus.2,
    seed,
  ) {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  // Rename the nodes of the learned structure to the column names.
  let idx_col = expanded_idx_col(columns, outcome.dist_types)
  let g = @graph.StructureModel::new()
  for kv in idx_col {
    g.add_node(kv.1)
  }
  let mean_effect = Map([], capacity=0)
  let nodes = outcome.graph.nodes()
  for e in outcome.graph.weighted_edges() {
    let u = node_index(nodes, e.0)
    let v = node_index(nodes, e.1)
    let name_u = idx_col.get(u).unwrap_or(e.0)
    let name_v = idx_col.get(v).unwrap_or(e.1)
    g.add_weighted_edge(name_u, name_v, e.2, origin_learned())
    match outcome.mean_effect.get((e.0, e.1)) {
      Some(me) => mean_effect.set((name_u, name_v), me)
      None => ()
    }
  }
  let bias = Map([], capacity=0)
  for kv in idx_col {
    match outcome.bias.get(kv.0.to_string()) {
      Some(b) => bias.set(kv.1, b)
      None => bias.set(kv.1, None)
    }
  }
  Ok({
    graph: g,
    mean_effect,
    bias,
    dist_types: outcome.dist_types,
    converged: outcome.converged,
    model: outcome.model,
    flat: outcome.flat,
    categories: outcome.categories,
  })
}

///| A deep copy of a data matrix.
fn copy_rows(data : Array[Array[Double]]) -> Array[Array[Double]] {
  let out = Array(capacity=data.length())
  for row in data {
    out.push(row.copy())
  }
  out
}

///| One hot encode a column with the categories of the fit.
///
/// The first one hot column replaces the original column, the remaining ones
/// are appended, exactly like `DistTypeCategorical::preprocess_x`.
fn expand_categorical(
  data : Array[Array[Double]],
  idx : Int,
  categories : Array[Double],
) -> Array[Array[Double]] {
  let out = copy_rows(data)
  let n_cat = categories.length()
  if n_cat == 0 {
    return out
  }
  let old_width = out[0].length()
  for row in out {
    for _ in 1..<n_cat {
      row.push(0.0)
    }
  }
  for i in 0..<out.length() {
    let v = out[i][idx]
    out[i][idx] = if categories[0] == v { 1.0 } else { 0.0 }
    for j in 1..<n_cat {
      out[i][old_width + j - 1] = if categories[j] == v { 1.0 } else { 0.0 }
    }
  }
  out
}

///| Label encode a column with the categories of the fit.
fn label_encode(
  data : Array[Array[Double]],
  idx : Int,
  categories : Array[Double],
) -> Array[Array[Double]] {
  let out = copy_rows(data)
  for i in 0..<out.length() {
    let v = out[i][idx]
    let mut encoded = 0.0
    for c in categories {
      if c == v {
        break
      }
      encoded = encoded + 1.0
    }
    out[i][idx] = encoded
  }
  out
}

///| Transform new data with the distribution types of the fit.
///
/// This is the port of the `fit_transform = False` mode of the Python
/// implementation: the categorical and the ordinal columns are encoded with
/// the categories that were seen during the fit.
fn transform_x(
  outcome : FitOutcome,
  x : Array[Array[Double]],
) -> Array[Array[Double]] {
  let mut data = x
  for spec in outcome.dist_types {
    let idx = spec.dist.idx()
    match outcome.categories.get(idx) {
      Some(categories) => {
        if spec.kind == "cat" {
          data = expand_categorical(data, idx, categories)
        } else if spec.kind == "ord" {
          data = label_encode(data, idx, categories)
        }
      }
      None => ()
    }
  }
  data
}

///| Reconstruct the data with the fitted model.
///
/// This is the port of `NotearsMLP.reconstruct_data`: the data is transformed
/// with the fitted distribution types, passed through the model and projected
/// back onto the distribution type space.
pub fn reconstruct_data(
  outcome : FitOutcome,
  x : Array[Array[Double]],
) -> Array[Array[Double]] {
  let data = transform_x(outcome, x)
  let mut out = reconstruct(outcome.model, outcome.flat, data)
  for spec in outcome.dist_types {
    out = spec.dist.inverse_link_function(out)
  }
  out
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
  for i in 0..<parts.length() {
    if i > 0 {
      out = out + sep
    }
    out = out + parts[i]
  }
  out
}
