// The wrappers of the data generators.
//
// Port of `causalnex/structure/data_generators/wrappers.py`.

///| The values of the given nodes, in row order.
fn node_matrix(
  df : Table,
  nodes : Array[String],
) -> Array[Array[Double]] {
  let out = Array(capacity=df.n_rows())
  for i in 0..<df.n_rows() {
    let row = Array(capacity=nodes.length())
    let values = df.row(i)
    for node in nodes {
      let ix = df.column_index(node)
      row.push(
        if ix >= 0 && ix < values.length() { values[ix] } else { 0.0 },
      )
    }
    out.push(row)
  }
  out
}

///| The distributions of a continuous variable.
fn continuous_dist(
  distribution : String,
) -> Distributions {
  Distributions::of(
    distribution,
    "logit",
    "logit",
    "uniform",
    "uniform",
    0.05,
  )
}

///| The distributions of a binary variable.
fn binary_dist(distribution : String) -> Distributions {
  Distributions::of(
    "gaussian",
    distribution,
    "logit",
    "uniform",
    "uniform",
    0.05,
  )
}

///| The distributions of a categorical variable.
fn categorical_dist(distribution : String) -> Distributions {
  Distributions::of(
    "gaussian",
    "logit",
    distribution,
    "uniform",
    "uniform",
    0.05,
  )
}

///| Simulate samples from a SEM with a continuous noise distribution.
///
/// The order of the columns of the returned array is the one provided by
/// `sm.nodes()`.
pub fn generate_continuous_data(
  sm : @graph.StructureModel,
  n_samples : Int,
  distribution? : String = "gaussian",
  noise_scale? : Double = 1.0,
  intercept? : Bool = false,
  seed? : Int = 0,
  kernel? : Kernel? = None,
) -> Result[Array[Array[Double]], String] {
  let df = match kernel {
    None =>
      match sem_generator(
        sm,
        [],
        "continuous",
        noise_scale,
        n_samples,
        continuous_dist(distribution),
        intercept,
        seed,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
    Some(k) =>
      match nonlinear_sem_generator(
        sm,
        k,
        [],
        "continuous",
        noise_scale,
        n_samples,
        continuous_dist(distribution),
        seed,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
  }
  Ok(node_matrix(df, sm.nodes()))
}

///| Simulate samples from a SEM with a binary noise distribution.
///
/// The order of the columns of the returned array is the one provided by
/// `sm.nodes()`.
pub fn generate_binary_data(
  sm : @graph.StructureModel,
  n_samples : Int,
  distribution? : String = "logit",
  noise_scale? : Double = 1.0,
  intercept? : Bool = false,
  seed? : Int = 0,
  kernel? : Kernel? = None,
) -> Result[Array[Array[Double]], String] {
  let df = match kernel {
    None =>
      match sem_generator(
        sm,
        [],
        "binary",
        noise_scale,
        n_samples,
        binary_dist(distribution),
        intercept,
        seed,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
    Some(k) =>
      match nonlinear_sem_generator(
        sm,
        k,
        [],
        "binary",
        noise_scale,
        n_samples,
        binary_dist(distribution),
        seed,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
  }
  Ok(node_matrix(df, sm.nodes()))
}

///| Generate a table with samples from a SEM with a continuous noise
///| distribution.
pub fn generate_continuous_dataframe(
  sm : @graph.StructureModel,
  n_samples : Int,
  distribution? : String = "gaussian",
  noise_scale? : Double = 1.0,
  intercept? : Bool = false,
  seed? : Int = 0,
  kernel? : Kernel? = None,
) -> Result[Table, String] {
  match kernel {
    None =>
      sem_generator(
        sm,
        [],
        "continuous",
        noise_scale,
        n_samples,
        continuous_dist(distribution),
        intercept,
        seed,
      )
    Some(k) =>
      nonlinear_sem_generator(
        sm,
        k,
        [],
        "continuous",
        noise_scale,
        n_samples,
        continuous_dist(distribution),
        seed,
      )
  }
}

///| Generate a table with samples from a SEM with a binary noise
///| distribution.
pub fn generate_binary_dataframe(
  sm : @graph.StructureModel,
  n_samples : Int,
  distribution? : String = "logit",
  noise_scale? : Double = 1.0,
  intercept? : Bool = false,
  seed? : Int = 0,
  kernel? : Kernel? = None,
) -> Result[Table, String] {
  match kernel {
    None =>
      sem_generator(
        sm,
        [],
        "binary",
        noise_scale,
        n_samples,
        binary_dist(distribution),
        intercept,
        seed,
      )
    Some(k) =>
      nonlinear_sem_generator(
        sm,
        k,
        [],
        "binary",
        noise_scale,
        n_samples,
        binary_dist(distribution),
        seed,
      )
  }
}

///| Generate a table with samples from a SEM with count data.
pub fn generate_count_dataframe(
  sm : @graph.StructureModel,
  n_samples : Int,
  zero_inflation_factor? : Double = 0.1,
  intercept? : Bool = false,
  seed? : Int = 0,
  kernel? : Kernel? = None,
) -> Result[Table, String] {
  let dists = Distributions::of(
    "gaussian",
    "logit",
    "logit",
    "uniform",
    "uniform",
    zero_inflation_factor,
  )
  match kernel {
    None =>
      sem_generator(
        sm,
        [],
        "count",
        1.0,
        n_samples,
        dists,
        intercept,
        seed,
      )
    Some(k) =>
      nonlinear_sem_generator(
        sm,
        k,
        [],
        "count",
        1.0,
        n_samples,
        dists,
        seed,
      )
  }
}

///| Generate a table with samples from a SEM with categorical data.
pub fn generate_categorical_dataframe(
  sm : @graph.StructureModel,
  n_samples : Int,
  distribution? : String = "logit",
  n_categories? : Int = 3,
  noise_scale? : Double = 1.0,
  intercept? : Bool = false,
  seed? : Int = 0,
  kernel? : Kernel? = None,
) -> Result[Table, String] {
  let default_type = "categorical:" + n_categories.to_string()
  match kernel {
    None =>
      sem_generator(
        sm,
        [],
        default_type,
        noise_scale,
        n_samples,
        categorical_dist(distribution),
        intercept,
        seed,
      )
    Some(k) =>
      nonlinear_sem_generator(
        sm,
        k,
        [],
        default_type,
        noise_scale,
        n_samples,
        categorical_dist(distribution),
        seed,
      )
  }
}

///| The bipartite DAG of the inter-slice connections.
///
/// The port of `_generate_inter_structure` of the Python implementation.
pub fn generate_inter_structure(
  num_nodes : Int,
  p : Int,
  degree : Double,
  graph_type : String,
  w_min : Double,
  w_max : Double,
  w_decay : Double,
  neg : Double,
  seed : Int,
) -> Result[@graph.StructureModel, String] {
  generate_inter_structure_with_rng(
    num_nodes,
    p,
    degree,
    graph_type,
    w_min,
    w_max,
    w_decay,
    neg,
    Rng::new(seed),
  )
}

///| The bipartite DAG of the inter-slice connections, with an explicit random
///| number generator.
fn generate_inter_structure_with_rng(
  num_nodes : Int,
  p : Int,
  degree : Double,
  graph_type : String,
  w_min : Double,
  w_max : Double,
  w_decay : Double,
  neg : Double,
  rng : Rng,
) -> Result[@graph.StructureModel, String] {
  if w_min > w_max {
    return Err(
      "Absolute minimum weight must be less than or equal to maximum weight: " +
      w_min.to_string() +
      " > " +
      w_max.to_string(),
    )
  }
  if graph_type != "erdos-renyi" && graph_type != "full" {
    return Err(
      "Unknown inter-slice graph type `" +
      graph_type +
      "`. Valid types are 'erdos-renyi' and 'full'",
    )
  }
  let n_rows = p * num_nodes
  let flags = Array(capacity=n_rows)
  for _ in 0..<n_rows {
    let row = Array(capacity=num_nodes)
    for _ in 0..<num_nodes {
      row.push(if graph_type == "full" {
        1.0
      } else {
        let prob = degree / num_nodes.to_double()
        if rng.uniform(0.0, 1.0) < prob {
          1.0
        } else {
          0.0
        }
      })
    }
    flags.push(row)
  }
  // The weights of the lagged slices, the further away the slice the smaller
  // the weight.
  let weights = Array(capacity=n_rows)
  for i in 0..<n_rows {
    let lag = i / num_nodes
    let scale = @math.pow(w_decay, lag.to_double())
    let row = Array(capacity=num_nodes)
    for _ in 0..<num_nodes {
      row.push(rng.uniform(w_min, w_max) / scale)
    }
    weights.push(row)
  }
  let signs = Array(capacity=n_rows)
  for _ in 0..<n_rows {
    let row = Array(capacity=num_nodes)
    for _ in 0..<num_nodes {
      row.push(rng.uniform(0.0, 1.0) < neg)
    }
    signs.push(row)
  }
  let out = @graph.StructureModel::new()
  // The lagged nodes are the source of the inter-slice edges.
  for lag in 1..<(p + 1) {
    for v in 0..<num_nodes {
      out.add_node(v.to_string() + "_lag" + lag.to_string())
    }
  }
  for v in 0..<num_nodes {
    out.add_node(v.to_string() + "_lag0")
  }
  for i in 0..<n_rows {
    let lag = i / num_nodes + 1
    let v = i % num_nodes
    for j in 0..<num_nodes {
      if flags[i][j] != 0.0 {
        let w = if signs[i][j] { -weights[i][j] } else { weights[i][j] }
        if w != 0.0 {
          out.add_weighted_edge(
            v.to_string() + "_lag" + lag.to_string(),
            j.to_string() + "_lag0",
            w,
            @graph.EdgeOrigin::Unknown,
          )
        }
      }
    }
  }
  Ok(out)
}

///| Generate a dynamic DAG at random.
pub fn generate_structure_dynamic(
  num_nodes : Int,
  p : Int,
  degree_intra : Double,
  degree_inter : Double,
  graph_type_intra? : String = "erdos-renyi",
  graph_type_inter? : String = "erdos-renyi",
  w_min_intra? : Double = 0.5,
  w_max_intra? : Double = 0.5,
  w_min_inter? : Double = 0.5,
  w_max_inter? : Double = 0.5,
  w_decay? : Double = 1.0,
  seed? : Int = 0,
) -> Result[@graph.StructureModel, String] {
  let sm_intra = match generate_structure(
    num_nodes,
    degree_intra,
    graph_type=graph_type_intra,
    w_min=w_min_intra,
    w_max=w_max_intra,
    seed=seed,
  ) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let sm_inter = match generate_inter_structure_with_rng(
    num_nodes,
    p,
    degree_inter,
    graph_type_inter,
    w_min_inter,
    w_max_inter,
    w_decay,
    0.5,
    Rng::new(seed + 1),
  ) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let res = @graph.StructureModel::new()
  res.add_nodes_from(sm_inter.nodes())
  let intra_nodes = Array(capacity=0)
  for node in sm_intra.nodes() {
    intra_nodes.push(node + "_lag0")
  }
  res.add_nodes_from(intra_nodes)
  for e in sm_inter.weighted_edges() {
    res.add_weighted_edge(e.0, e.1, e.2, @graph.EdgeOrigin::Unknown)
  }
  for e in sm_intra.weighted_edges() {
    res.add_weighted_edge(
      e.0 + "_lag0",
      e.1 + "_lag0",
      e.2,
      @graph.EdgeOrigin::Unknown,
    )
  }
  Ok(res)
}

///| The names of the nodes of a dynamic structure, sorted.
fn lag_node_names(g : @graph.StructureModel) -> Array[String] {
  let intra = Array(capacity=0)
  let inter = Array(capacity=0)
  for node in g.nodes() {
    if node.contains("_lag0") {
      intra.push(node)
    } else {
      inter.push(node)
    }
  }
  // Python sorts the node names lexicographically; MoonBit's `<` on strings
  // is shortlex, so the explicit comparison is used here.
  intra.sort_by(fn(a : String, b : String) -> Int { a.lexical_compare(b) })
  inter.sort_by(fn(a : String, b : String) -> Int { a.lexical_compare(b) })
  let out = intra + inter
  out
}

///| The intra-slice and the inter-slice nodes of a dynamic structure.
fn split_lag_nodes(g : @graph.StructureModel) -> (Array[String], Array[String]) {
  let intra = Array(capacity=0)
  let inter = Array(capacity=0)
  for name in lag_node_names(g) {
    if name.contains("_lag0") {
      intra.push(name)
    } else {
      inter.push(name)
    }
  }
  (intra, inter)
}

///| Simulate samples from a dynamic SEM with the specified type of noise.
pub fn generate_dataframe_dynamic(
  g : @graph.StructureModel,
  n_samples? : Int = 1000,
  burn_in? : Int = 100,
  sem_type? : String = "linear-gauss",
  noise_scale? : Double = 1.0,
  drift? : Array[Double]? = None,
  seed? : Int = 0,
) -> Result[Table, String] {
  let s_types = ["linear-gauss", "linear-exp", "linear-gumbel"]
  if !s_types.contains(sem_type) {
    return Err(
      "unknown sem type " +
      sem_type +
      ". Available types are: ('linear-gauss', 'linear-exp', 'linear-gumbel')",
    )
  }
  let rng = Rng::new(seed)
  let (intra_nodes, inter_nodes) = split_lag_nodes(g)
  let d = intra_nodes.length()
  let p = if d == 0 { 0 } else { inter_nodes.length() / d }
  let total_length = n_samples + burn_in

  // The intra-slice weight matrix.
  let w_mat = zeros_matrix(d, d)
  for j in 0..<d {
    for i in 0..<d {
      w_mat[i][j] = match g.edge_weight(intra_nodes[i], intra_nodes[j]) {
        Some(w) => w
        None => 0.0
      }
    }
  }
  // The inter-slice weight matrix, the rows are the lagged nodes.
  let a_mat = zeros_matrix(p * d, d)
  for i in 0..<(p * d) {
    for j in 0..<d {
      a_mat[i][j] = match g.edge_weight(inter_nodes[i], intra_nodes[j]) {
        Some(w) => w
        None => 0.0
      }
    }
  }
  // The parents of every intra-slice node.
  let intra_parents = Array(capacity=d)
  for j in 0..<d {
    let parents = Array(capacity=0)
    for i in 0..<d {
      if w_mat[i][j] != 0.0 {
        parents.push(i)
      }
    }
    intra_parents.push(parents)
  }
  // The parents of every intra-slice node in the lagged slices.
  let inter_parents = Array(capacity=d)
  for j in 0..<d {
    let parents = Array(capacity=0)
    for i in 0..<(p * d) {
      if a_mat[i][j] != 0.0 {
        parents.push(i)
      }
    }
    inter_parents.push(parents)
  }
  // The order in which the nodes are updated, no parents first.
  let order = intra_topological_order(intra_parents)

  let drift_values = match drift {
    Some(values) => values
    None => @util.zeros(d)
  }
  let x = zeros_matrix(total_length, d)
  let x_lags = zeros_matrix(total_length, p * d)
  for t in 0..<total_length {
    for j in order {
      let mut value = if j < drift_values.length() {
        drift_values[j]
      } else {
        0.0
      }
      for parent in intra_parents[j] {
        value = value + x[t][parent] * w_mat[parent][j]
      }
      for parent in inter_parents[j] {
        value = value + x_lags[t][parent] * a_mat[parent][j]
      }
      let noise = match sem_type {
        "linear-gauss" => rng.normal(0.0, noise_scale)
        "linear-exp" => rng.exponential(noise_scale)
        _ => rng.gumbel(0.0, noise_scale)
      }
      x[t][j] = value + noise
    }
    if (t + 1) < total_length && (p * d) > 0 {
      // The lags are shifted by one time step.
      for i in 0..<d {
        x_lags[t + 1][i] = x[t][i]
      }
      for i in d..<(p * d) {
        x_lags[t + 1][i] = x_lags[t][i - d]
      }
    }
  }
  // The last `n_samples` rows are returned.
  let columns = intra_nodes + inter_nodes
  let rows = Array(capacity=n_samples)
  for i in 0..<n_samples {
    let row = Array(capacity=columns.length())
    for j in 0..<d {
      row.push(x[burn_in + i][j])
    }
    for j in 0..<(p * d) {
      row.push(x_lags[burn_in + i][j])
    }
    rows.push(row)
  }
  Ok(Table::new(columns, rows))
}

///| A topological order of the intra-slice structure.
fn intra_topological_order(parents : Array[Array[Int]]) -> Array[Int] {
  let d = parents.length()
  let indeg = @util.zeros_int(d)
  for j in 0..<d {
    for _parent in parents[j] {
      indeg[j] = indeg[j] + 1
    }
  }
  let ready = Array(capacity=0)
  for j in 0..<d {
    if indeg[j] == 0 {
      ready.push(j)
    }
  }
  let out = Array(capacity=0)
  while ready.length() > 0 {
    let current = ready.remove(0)
    out.push(current)
    for j in 0..<d {
      if parents[j].contains(current) {
        indeg[j] = indeg[j] - 1
        if indeg[j] == 0 {
          ready.push(j)
        }
      }
    }
  }
  if out.length() != d {
    // The structure has a cycle, fall back to the natural order.
    return @util.iota(d)
  }
  out
}

///| True when the table holds a value that is not finite.
fn has_non_finite(df : Table) -> Bool {
  for row in df.to_matrix() {
    for v in row {
      if !@optim.is_finite(v) {
        return true
      }
    }
  }
  false
}

///| The largest absolute value of the table.
fn max_abs(df : Table) -> Double {
  let mut acc = 0.0
  for row in df.to_matrix() {
    for v in row {
      let a = v.abs()
      if a > acc {
        acc = a
      }
    }
  }
  acc
}

///| A table of ones, used when no stationary structure could be found.
fn constant_table(n_rows : Int, columns : Array[String]) -> Table {
  let rows = Array(capacity=n_rows)
  for _ in 0..<n_rows {
    rows.push(@util.filled(columns.length(), 1.0))
  }
  Table::new(columns, rows)
}

///| Generate a dynamic structure model and a time series realisation of it.
pub fn gen_stationary_dyn_net_and_df(
  num_nodes? : Int = 10,
  n_samples? : Int = 100,
  p? : Int = 1,
  degree_intra? : Double = 3.0,
  degree_inter? : Double = 3.0,
  graph_type_intra? : String = "erdos-renyi",
  graph_type_inter? : String = "erdos-renyi",
  w_min_intra? : Double = 0.5,
  w_max_intra? : Double = 0.5,
  w_min_inter? : Double = 0.5,
  w_max_inter? : Double = 0.5,
  w_decay? : Double = 1.0,
  sem_type? : String = "linear-gauss",
  noise_scale? : Double = 1.0,
  max_data_gen_trials? : Int = 1000,
  seed? : Int = 0,
) -> Result[
  (@graph.StructureModel, Table, Array[String], Array[String]),
  String,
] {
  if w_min_inter > w_max_inter {
    return Err(
      "Absolute minimum weight must be less than or equal to maximum weight: " +
      w_min_inter.to_string() +
      " > " +
      w_max_inter.to_string(),
    )
  }
  let burn_in = if n_samples / 10 > 50 { n_samples / 10 } else { 50 }
  let mut trials = max_data_gen_trials
  let mut g = @graph.StructureModel::new()
  let mut intra_nodes = Array(capacity=0)
  let mut inter_nodes = Array(capacity=0)
  let mut df = Table::new([], [])
  let mut simulate = true
  while simulate {
    trials = trials - 1
    if trials <= 0 {
      simulate = false
    }
    // The reference implementation retries until the structure has both an
    // intra- and an inter-slice edge. The number of retries is bounded here
    // so that the generator always terminates.
    let mut candidate_found = false
    let mut attempts = 0
    while !candidate_found && attempts < 100 {
      attempts = attempts + 1
      let candidate = match generate_structure_dynamic(
        num_nodes,
        p,
        degree_intra,
        degree_inter,
        graph_type_intra=graph_type_intra,
        graph_type_inter=graph_type_inter,
        w_min_intra=w_min_intra,
        w_max_intra=w_max_intra,
        w_min_inter=w_min_inter,
        w_max_inter=w_max_inter,
        w_decay=w_decay,
        seed=seed + trials,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      let (cand_intra, cand_inter) = split_lag_nodes(candidate)
      // Exclude empty graphs from consideration unless the input degree is 0.
      let mut has_intra_edge = false
      let mut has_inter_edge = false
      for e in candidate.edges() {
        if cand_intra.contains(e.0) {
          has_intra_edge = true
        }
        if cand_inter.contains(e.0) {
          has_inter_edge = true
        }
      }
      if (has_intra_edge && has_inter_edge) ||
         degree_intra == 0.0 ||
         degree_inter == 0.0 {
        g = candidate
        intra_nodes = cand_intra
        inter_nodes = cand_inter
        candidate_found = true
      }
    }
    if !candidate_found {
      break
    }
    let generated = match generate_dataframe_dynamic(
      g,
      n_samples=n_samples + burn_in,
      burn_in=100,
      sem_type=sem_type,
      noise_scale=noise_scale,
      drift=None,
      // The reference implementation draws the structure and the data from
      // one continuous random stream, so the two are independent. The port
      // uses a separate stream for the data.
      seed=seed + trials + 1,
    ) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    // The burn in samples are discarded.
    df = generated.slice_rows(burn_in, generated.n_rows())
    if has_non_finite(df) {
      continue
    }
    if max_abs(df) < 1.0e3 || trials <= 0 {
      simulate = false
    }
  }
  if trials <= 0 {
    // The simulator could not obtain a stationary structure, a constant
    // table is returned.
    df = constant_table(n_samples, intra_nodes + inter_nodes)
  }
  Ok((g, df, intra_nodes, inter_nodes))
}
