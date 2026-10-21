// The causal discovery data generating process.
//
// Port of `causalnex/structure/data_generators/core.py`.
//
// The Python implementation draws from the global numpy random state. The
// MoonBit port takes an explicit seed, so every generator is reproducible.

///| The distribution settings of the data generator.
///
/// The fields mirror the keys of the Python `distributions` dictionary. The
/// `count` field is the zero-inflation probability of the count distribution.
pub struct Distributions {
  continuous : String
  binary : String
  categorical : String
  weight : String
  intercept : String
  count : Double
}

///| The default distributions of the data generator.
pub fn Distributions::new() -> Distributions {
  {
    continuous: "gaussian",
    binary: "logit",
    categorical: "logit",
    weight: "uniform",
    intercept: "uniform",
    count: 0.05,
  }
}

///| The distributions with every setting given explicitly.
///
/// This is the counterpart of the Python `distributions` dictionary: the
/// values that are not given fall back to the defaults of
/// `Distributions::new`.
pub fn Distributions::of(
  continuous : String,
  binary : String,
  categorical : String,
  weight : String,
  intercept : String,
  count : Double,
) -> Distributions {
  {
    continuous,
    binary,
    categorical,
    weight,
    intercept,
    count,
  }
}

///| The valid noise distributions of a continuous variable.
pub fn continuous_distributions() -> Array[String] {
  ["gaussian", "normal", "student-t", "exponential", "gumbel"]
}

///| The valid noise distributions of a binary variable.
pub fn binary_distributions() -> Array[String] {
  ["logit", "probit", "normal"]
}

///| The valid noise distributions of a categorical variable.
pub fn categorical_distributions() -> Array[String] {
  ["logit", "gumbel", "probit", "normal"]
}

///| The valid weight distributions.
pub fn weight_distributions() -> Array[String] {
  ["uniform", "gaussian", "normal"]
}

const ZIF_ERROR : String = "Unsupported zero-inflation factor, distribution['count'] needs to be a float in [0, 1]"

///| Python's `round`, which rounds halves to even.
fn python_round(x : Double) -> Double {
  let floor_x = x.floor()
  let diff = x - floor_x
  if diff > 0.5 {
    floor_x + 1.0
  } else if diff < 0.5 {
    floor_x
  } else if floor_x % 2.0 == 0.0 {
    floor_x
  } else {
    floor_x + 1.0
  }
}

///| A matrix of `rows` x `cols` zeros.
fn zeros_matrix(rows : Int, cols : Int) -> Array[Array[Double]] {
  let out = Array(capacity=rows)
  for _ in 0..<rows {
    out.push(@util.zeros(cols))
  }
  out
}

///| The quantile of a sample, using the linear interpolation of `numpy`.
fn quantile(values : Array[Double], q : Double) -> Double {
  let n = values.length()
  if n == 0 {
    return 0.0
  }
  let sorted = values.copy()
  sorted.sort_by(fn(a : Double, b : Double) -> Int {
    if a < b {
      -1
    } else if a > b {
      1
    } else {
      0
    }
  })
  let pos = q * (n - 1).to_double()
  let lo = pos.floor().to_int()
  let hi = pos.ceil().to_int()
  if lo == hi {
    return sorted[lo]
  }
  let frac = pos - lo.to_double()
  sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

///| `numpy.logaddexp`.
fn logaddexp(a : Double, b : Double) -> Double {
  if a > b {
    a + @math.ln(1.0 + @math.exp(b - a))
  } else {
    b + @math.ln(1.0 + @math.exp(a - b))
  }
}

///| One noise sample of the requested distribution.
///
/// The scale of the noise is forced to one for the root nodes, so that
/// increasing the noise only scales the data and not the spread.
fn sample_noise(
  distribution : String,
  scale : Double,
  rng : Rng,
  name : String,
  allowed : Array[String],
) -> Result[Double, String] {
  if !allowed.contains(distribution) {
    return Err(unknown_distribution_error(name, distribution, allowed))
  }
  match distribution {
    "gaussian" | "normal" | "probit" => Ok(rng.normal(0.0, scale))
    "student-t" => Ok(rng.standard_t(5.0) * scale)
    "gumbel" => Ok(rng.gumbel(0.0, scale))
    "exponential" => Ok(rng.exponential(scale))
    "logit" => Ok(rng.logistic(0.0, scale))
    _ => Err(unknown_distribution_error(name, distribution, allowed))
  }
}

///| The error message of the Python `_raise_dist_error` helper.
fn unknown_distribution_error(
  name : String,
  distribution : String,
  allowed : Array[String],
) -> String {
  "Unknown " +
  name +
  " distribution " +
  distribution +
  ", valid distributions are " +
  allowed.join(", ")
}

///| The lower triangular edge flags of an Erdos-Renyi graph.
fn erdos_renyi_flags(
  num_nodes : Int,
  degree : Double,
  rng : Rng,
) -> Array[Array[Double]] {
  let p_threshold = degree / (num_nodes - 1).to_double()
  let flags = Array(capacity=num_nodes)
  for i in 0..<num_nodes {
    let row = Array(capacity=num_nodes)
    for j in 0..<num_nodes {
      let edge = if rng.uniform(0.0, 1.0) < p_threshold { 1.0 } else { 0.0 }
      row.push(if i > j { edge } else { 0.0 })
    }
    flags.push(row)
  }
  flags
}

///| The lower triangular edge flags of a Barabasi-Albert graph.
fn barabasi_albert_flags(
  num_nodes : Int,
  degree : Double,
  rng : Rng,
) -> Array[Array[Double]] {
  let m = python_round(degree / 2.0).to_int()
  let flags = Array(capacity=num_nodes)
  for _ in 0..<num_nodes {
    flags.push(@util.zeros(num_nodes))
  }
  let bag = Array(capacity=0)
  bag.push(0)
  for i in 1..<num_nodes {
    let dest = Array(capacity=0)
    for _ in 0..<m {
      dest.push(bag[rng.rand_int(bag.length())])
    }
    for j in dest {
      flags[i][j] = 1.0
    }
    bag.push(i)
    for j in dest {
      bag.push(j)
    }
  }
  flags
}

///| The lower triangular edge flags of a fully connected graph.
fn full_flags(num_nodes : Int) -> Array[Array[Double]] {
  let flags = Array(capacity=num_nodes)
  for i in 0..<num_nodes {
    let row = Array(capacity=num_nodes)
    for j in 0..<num_nodes {
      row.push(if i > j { 1.0 } else { 0.0 })
    }
    flags.push(row)
  }
  flags
}

///| Simulate a random DAG with some expected degree.
///
/// Notes:
/// - graph_type:
///   - erdos-renyi: constructs a graph such that the probability of any given
///     edge is degree / (num_nodes - 1)
///   - barabasi-albert: constructs a scale-free graph from an initial
///     connected graph of (degree / 2) nodes
///   - full: constructs a fully-connected graph - degree has no effect
pub fn generate_structure(
  num_nodes : Int,
  degree : Double,
  graph_type? : String = "erdos-renyi",
  w_min? : Double = 0.5,
  w_max? : Double = 0.5,
  seed? : Int = 0,
) -> Result[@graph.StructureModel, String] {
  if num_nodes < 2 {
    return Err("DAG must have at least 2 nodes")
  }
  let min_weight = w_min.abs()
  let max_weight = w_max.abs()
  if min_weight > max_weight {
    return Err(
      "Absolute minimum weight must be less than or equal to maximum weight: " +
      min_weight.to_string() +
      " > " +
      max_weight.to_string(),
    )
  }
  let rng = Rng::new(seed)

  let flags = match graph_type {
    "erdos-renyi" => erdos_renyi_flags(num_nodes, degree, rng)
    "barabasi-albert" => barabasi_albert_flags(num_nodes, degree, rng)
    "full" => full_flags(num_nodes)
    _ =>
      return Err(
        "Unknown graph type " +
        graph_type +
        ". Available types are ['erdos-renyi', 'barabasi-albert', 'full']",
      )
  }

  // Randomly permute the edges - required because the flags were limited to
  // the lower diagonal previously.
  let perm = rng.permutation(num_nodes)
  let permuted = Array(capacity=num_nodes)
  for i in 0..<num_nodes {
    let row = Array(capacity=num_nodes)
    for j in 0..<num_nodes {
      row.push(flags[perm[i]][perm[j]])
    }
    permuted.push(row)
  }

  // Random edge weights between w_min and w_max, with a random sign.
  let weights = Array(capacity=num_nodes)
  let signs = Array(capacity=num_nodes)
  for _ in 0..<num_nodes {
    let wrow = Array(capacity=num_nodes)
    let srow = Array(capacity=num_nodes)
    for _ in 0..<num_nodes {
      wrow.push(rng.uniform(min_weight, max_weight))
      srow.push(rng.uniform(0.0, 1.0))
    }
    weights.push(wrow)
    signs.push(srow)
  }

  let out = @graph.StructureModel::new()
  for i in 0..<num_nodes {
    out.add_node(i.to_string())
  }
  for i in 0..<num_nodes {
    for j in 0..<num_nodes {
      if permuted[i][j] != 0.0 {
        let w = if signs[i][j] < 0.5 {
          -weights[i][j]
        } else {
          weights[i][j]
        }
        out.add_weighted_edge(
          i.to_string(),
          j.to_string(),
          w,
          @graph.EdgeOrigin::Unknown,
        )
      }
    }
  }
  Ok(out)
}

///| The edges of a graph, with the weight of the edge when it has one.
fn collect_edges(
  graph : @graph.StructureModel,
) -> Array[(String, String, Double?)] {
  let out = Array(capacity=0)
  for e in graph.edges() {
    let weight = graph.get_edge(e.0, e.1).map(fn(x) { x.get_weight() })
      .bind(fn(x) { x })
    out.push((e.0, e.1, weight))
  }
  out
}

///| The weight matrix of a linear SEM model, built from the edges of a graph.
fn create_weight_matrix(
  edges : Array[(String, String, Double?)],
  var_indices : Map[String, Array[Int]],
  weight_distribution : String,
  intercept_distribution : String,
  intercept : Bool,
  rng : Rng,
) -> Result[Array[Array[Double]], String] {
  let mut n_columns = 0
  for (_, indices) in var_indices {
    n_columns = n_columns + indices.length()
  }
  let n_rows = if intercept { n_columns + 1 } else { n_columns }
  let w_mat = zeros_matrix(n_rows, n_columns)
  let half_range = 12.0.sqrt() / 2.0
  for e in edges {
    let ix_from = var_indices.get(e.0).unwrap_or([])
    let ix_to = var_indices.get(e.1).unwrap_or([])
    let n_weights = ix_from.length() * ix_to.length()
    match e.2 {
      None => {
        if weight_distribution == "uniform" {
          for a in ix_from {
            for b in ix_to {
              w_mat[a][b] = rng.uniform(-half_range, half_range)
            }
          }
        } else if weight_distribution == "gaussian" ||
                  weight_distribution == "normal" {
          for a in ix_from {
            for b in ix_to {
              w_mat[a][b] = rng.normal(0.0, 1.0)
            }
          }
        } else {
          // The reference implementation reports the *intercept*
          // distribution in the "weight" error message, this quirk is kept
          // so that the ported error strings stay identical.
          return Err(
            unknown_distribution_error(
              "weight",
              intercept_distribution,
              weight_distributions(),
            ),
          )
        }
      }
      Some(weight) => {
        if n_weights == 1 {
          for a in ix_from {
            for b in ix_to {
              w_mat[a][b] = weight
            }
          }
        } else if n_weights > 1 {
          // The same weight cannot be assigned to each category, it is
          // assigned to one of them at random.
          let mask = Array(capacity=n_weights)
          let mut min_mask = 1.0
          for _ in 0..<n_weights {
            let u = rng.uniform(0.0, 1.0)
            if u < min_mask {
              min_mask = u
            }
            mask.push(u)
          }
          for ka in 0..<ix_from.length() {
            let a = ix_from[ka]
            for kb in 0..<ix_to.length() {
              let b = ix_to[kb]
              w_mat[a][b] = if mask[ka * ix_to.length() + kb] == min_mask {
                weight
              } else {
                0.0
              }
            }
          }
        }
      }
    }
  }
  if intercept {
    if intercept_distribution == "uniform" {
      for j in 0..<n_columns {
        w_mat[n_columns][j] = rng.uniform(-half_range, half_range)
      }
    } else if intercept_distribution == "gaussian" ||
              intercept_distribution == "normal" {
      for j in 0..<n_columns {
        w_mat[n_columns][j] = rng.normal(0.0, 1.0)
      }
    } else {
      return Err(
        unknown_distribution_error(
          "intercept",
          intercept_distribution,
          weight_distributions(),
        ),
      )
    }
  }
  Ok(w_mat)
}

///| The zero inflation probability of the count distribution.
fn validate_zero_inflation(value : Double) -> Result[Double, String] {
  if value < 0.0 || value > 1.0 {
    return Err(ZIF_ERROR)
  }
  Ok(value)
}

///| Samples from a Poisson distribution, using each element of
///| `expected_count` as the Poisson parameter.
pub fn sample_poisson(
  rng : Rng,
  expected_count : Array[Double],
  max_count? : Int = 5000,
) -> Array[Int] {
  let n = expected_count.length()
  let log_cond_intensity = Array(capacity=n)
  let log_intensity_budget = Array(capacity=n)
  for i in 0..<n {
    let v = -expected_count[i]
    log_cond_intensity.push(v)
    log_intensity_budget.push(v)
  }
  let count = @util.zeros_int(n)
  let log_uni = Array(capacity=n)
  for _ in 0..<n {
    let u = rng.uniform(0.0, 1.0)
    log_uni.push(if u > 0.0 { @math.ln(u) } else { -1.0e300 })
  }
  while true {
    let mut masked = false
    for i in 0..<n {
      if log_uni[i] >= log_intensity_budget[i] {
        masked = true
        break
      }
    }
    if !masked {
      break
    }
    let mut max_seen = 0
    for c in count {
      if c > max_seen {
        max_seen = c
      }
    }
    if max_seen >= max_count {
      break
    }
    for i in 0..<n {
      if log_uni[i] >= log_intensity_budget[i] {
        count[i] = count[i] + 1
        let rate = expected_count[i]
        log_cond_intensity[i] = log_cond_intensity[i] +
          @math.ln(rate / count[i].to_double())
        log_intensity_budget[i] = logaddexp(
          log_intensity_budget[i],
          log_cond_intensity[i],
        )
      }
    }
  }
  count
}

///| Samples a binary variable from its latent variable.
///
/// An alternative threshold is used when the labelling would lead to a heavy
/// imbalance, so that both classes are always populated.
pub fn sample_binary_from_latent(
  rng : Rng,
  latent_mean : Array[Double],
  distribution : String,
  noise_std : Double,
  root_node : Bool,
  max_imbalance? : Double = 0.05,
) -> Result[Array[Int], String] {
  let n = latent_mean.length()
  let scale = if root_node { 1.0 } else { noise_std }
  let values = Array(capacity=n)
  for i in 0..<n {
    let noise = match sample_noise(
      distribution,
      scale,
      rng,
      "binary",
      binary_distributions(),
    ) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    values.push(latent_mean[i] + noise)
  }
  let mut n_positive = 0
  for v in values {
    if v > 0.0 {
      n_positive = n_positive + 1
    }
  }
  let share_positive = n_positive.to_double() / n.to_double()
  let threshold = if share_positive < max_imbalance {
    Some(quantile(values, max_imbalance))
  } else if share_positive > (1.0 - max_imbalance) {
    Some(quantile(values, 1.0 - max_imbalance))
  } else {
    None
  }
  let labels = Array(capacity=n)
  for v in values {
    let label = match threshold {
      Some(t) => if v > t { 1 } else { 0 }
      None => if v > 0.0 { 1 } else { 0 }
    }
    labels.push(label)
  }
  Ok(labels)
}

///| Samples a zero-inflated Poisson distribution.
pub fn sample_count_from_latent(
  rng : Rng,
  eta : Array[Double],
  root_node : Bool,
  zero_inflation_pct : Double,
) -> Result[Array[Int], String] {
  let zif = match validate_zero_inflation(zero_inflation_pct) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let n = eta.length()
  let rates = Array(capacity=n)
  for i in 0..<n {
    let base = if root_node {
      eta[i] + rng.uniform(0.0, 1.0)
    } else {
      eta[i]
    }
    rates.push(if base < 0.0 { @math.exp(base) } else { base })
  }
  let inflate = Array(capacity=n)
  for _ in 0..<n {
    inflate.push(rng.uniform(0.0, 1.0) < zif)
  }
  let count = sample_poisson(rng, rates)
  for i in 0..<n {
    if inflate[i] {
      count[i] = 0
    }
  }
  Ok(count)
}

///| Samples a categorical variable from its latent variables.
pub fn sample_categories_from_latent(
  rng : Rng,
  latent_mean : Array[Array[Double]],
  distribution : String,
  noise_std : Double,
  root_node : Bool,
) -> Result[Array[Array[Double]], String] {
  let n_samples = latent_mean.length()
  let n_cardinality = if n_samples == 0 { 0 } else { latent_mean[0].length() }
  let scale = if root_node { 1.0 } else { noise_std }
  let out = Array(capacity=n_samples)
  for i in 0..<n_samples {
    let row = Array(capacity=n_cardinality)
    for j in 0..<n_cardinality {
      let noise = match sample_noise(
        distribution,
        scale,
        rng,
        "categorical",
        categorical_distributions(),
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      row.push(latent_mean[i][j] + noise)
    }
    let mut best = 0
    for j in 1..<n_cardinality {
      if row[j] > row[best] {
        best = j
      }
    }
    let one_hot = Array(capacity=n_cardinality)
    for j in 0..<n_cardinality {
      one_hot.push(if j == best { 1.0 } else { 0.0 })
    }
    out.push(one_hot)
  }
  Ok(out)
}

///| The table of a generated feature matrix.
fn to_table(
  data : Array[Array[Double]],
  columns : Array[String],
) -> Table {
  let rows = Array(capacity=data.length())
  for row in data {
    let values = Array(capacity=columns.length())
    for c in 0..<columns.length() {
      values.push(if c < row.length() { row[c] } else { 0.0 })
    }
    rows.push(values)
  }
  Table::new(columns.copy(), rows)
}

///| Generator for tabular data with mixed variable types from a DAG.
///
/// NOTE: the root nodes of the DAG are sampled from a distribution with
/// noise_std=1.0 always. This is so that increases in the noise_std are in
/// relation to a fixed spread, and therefore actually have an impact on the
/// fit.
pub fn sem_generator(
  graph : @graph.StructureModel,
  schema : @cvm.Schema,
  default_type : String,
  noise_std : Double,
  n_samples : Int,
  distributions : Distributions,
  intercept : Bool,
  seed : Int,
) -> Result[Table, String] {
  let rng = Rng::new(seed)
  if !graph.is_directed_acyclic_graph() {
    return Err("Provided graph is not a DAG.")
  }
  let validated = match @cvm.validate_schema(graph.nodes(), default_type, schema) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let mapper = match @cvm.VariableFeatureMapper::new(validated) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let n_columns = mapper.n_features()
  let data = zeros_matrix(n_samples, n_columns)

  let w_mat = match create_weight_matrix(
    collect_edges(graph),
    mapper.var_indices_dict(),
    distributions.weight,
    distributions.intercept,
    intercept,
    rng,
  ) {
    Ok(v) => v
    Err(e) => return Err(e)
  }

  // If the intercept is used, the root nodes have a single parent: the
  // intercept column.
  let root_node_len = if intercept { 1 } else { 0 }
  let order = match graph.topological_sort() {
    Some(nodes) => nodes
    None => return Err("Provided graph is not a DAG.")
  }
  for j_node in order {
    let j_idx_list = match mapper.get_indices(j_node) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let parents_idx = match mapper.get_indices_list(
      graph.predecessors(j_node),
    ) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let root_node = parents_idx.length() + root_node_len <= root_node_len
    let is_continuous = match mapper.is_var_of_type(j_node, "continuous") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let is_binary = match mapper.is_var_of_type(j_node, "binary") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let is_count = match mapper.is_var_of_type(j_node, "count") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let is_categorical = match mapper.is_var_of_type(j_node, "categorical") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    if is_continuous {
      let scale = if root_node { 1.0 } else { noise_std }
      for i in 0..<n_samples {
        let mut mean = 0.0
        for p in parents_idx {
          mean = mean + data[i][p] * w_mat[p][j_idx_list[0]]
        }
        if intercept {
          mean = mean + w_mat[n_columns][j_idx_list[0]]
        }
        let noise = match sample_noise(
          distributions.continuous,
          scale,
          rng,
          "continuous",
          continuous_distributions(),
        ) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        data[i][j_idx_list[0]] = mean + noise
      }
    } else if is_binary {
      let latent = Array(capacity=n_samples)
      for i in 0..<n_samples {
        let mut mean = 0.0
        for p in parents_idx {
          mean = mean + data[i][p] * w_mat[p][j_idx_list[0]]
        }
        if intercept {
          mean = mean + w_mat[n_columns][j_idx_list[0]]
        }
        latent.push(mean)
      }
      let labels = match sample_binary_from_latent(
        rng,
        latent,
        distributions.binary,
        noise_std,
        root_node,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for i in 0..<n_samples {
        data[i][j_idx_list[0]] = labels[i].to_double()
      }
    } else if is_count {
      let latent = Array(capacity=n_samples)
      for i in 0..<n_samples {
        let mut mean = 0.0
        for p in parents_idx {
          mean = mean + data[i][p] * w_mat[p][j_idx_list[0]]
        }
        if intercept {
          mean = mean + w_mat[n_columns][j_idx_list[0]]
        }
        latent.push(mean)
      }
      let counts = match sample_count_from_latent(
        rng,
        latent,
        root_node,
        distributions.count,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for i in 0..<n_samples {
        data[i][j_idx_list[0]] = counts[i].to_double()
      }
    } else if is_categorical {
      let latent = Array(capacity=n_samples)
      for i in 0..<n_samples {
        let row = Array(capacity=j_idx_list.length())
        for c in j_idx_list {
          let mut mean = 0.0
          for p in parents_idx {
            mean = mean + data[i][p] * w_mat[p][c]
          }
          if intercept {
            mean = mean + w_mat[n_columns][c]
          }
          row.push(mean)
        }
        latent.push(row)
      }
      let one_hot = match sample_categories_from_latent(
        rng,
        latent,
        distributions.categorical,
        noise_std,
        root_node,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for i in 0..<n_samples {
        for k in 0..<j_idx_list.length() {
          data[i][j_idx_list[k]] = one_hot[i][k]
        }
      }
    }
  }
  Ok(to_table(data, mapper.feature_list()))
}

///| Generator for non-linear tabular data with mixed variable types from a DAG.
///
/// The nonlinearity is controlled via the `kernel`.
pub fn nonlinear_sem_generator(
  graph : @graph.StructureModel,
  kernel : Kernel,
  schema : @cvm.Schema,
  default_type : String,
  noise_std : Double,
  n_samples : Int,
  distributions : Distributions,
  seed : Int,
) -> Result[Table, String] {
  let rng = Rng::new(seed)
  if !graph.is_directed_acyclic_graph() {
    return Err("Provided graph is not a DAG.")
  }
  let validated = match @cvm.validate_schema(graph.nodes(), default_type, schema) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let mapper = match @cvm.VariableFeatureMapper::new(validated) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let n_columns = mapper.n_features()
  let data = zeros_matrix(n_samples, n_columns)

  let order = match graph.topological_sort() {
    Some(nodes) => nodes
    None => return Err("Provided graph is not a DAG.")
  }
  for j_node in order {
    let j_idx_list = match mapper.get_indices(j_node) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let parents_idx = match mapper.get_indices_list(graph.predecessors(j_node)) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let root_node = parents_idx.length() <= 0
    // The latent variable of the node is a Gaussian process over the parents.
    let parent_data = select_columns(data, parents_idx)
    let latent = gp_index(rng, kernel, parent_data)
    let is_continuous = match mapper.is_var_of_type(j_node, "continuous") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let is_binary = match mapper.is_var_of_type(j_node, "binary") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let is_count = match mapper.is_var_of_type(j_node, "count") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    let is_categorical = match mapper.is_var_of_type(j_node, "categorical") {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    if is_continuous {
      let scale = if root_node { 1.0 } else { noise_std }
      for i in 0..<n_samples {
        let noise = match sample_noise(
          distributions.continuous,
          scale,
          rng,
          "continuous",
          continuous_distributions(),
        ) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        data[i][j_idx_list[0]] = latent[i] + noise
      }
    } else if is_binary {
      let labels = match sample_binary_from_latent(
        rng,
        latent,
        distributions.binary,
        noise_std,
        root_node,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for i in 0..<n_samples {
        data[i][j_idx_list[0]] = labels[i].to_double()
      }
    } else if is_count {
      let counts = match sample_count_from_latent(
        rng,
        latent,
        root_node,
        distributions.count,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for i in 0..<n_samples {
        data[i][j_idx_list[0]] = counts[i].to_double()
      }
    } else if is_categorical {
      // The reference implementation draws a Gaussian process sample for
      // every category of the variable, so that the categories compete with
      // independent noise.
      let per_category = Array(capacity=j_idx_list.length())
      for _ in j_idx_list {
        per_category.push(gp_index(rng, kernel, parent_data))
      }
      let latent_cat = Array(capacity=n_samples)
      for i in 0..<n_samples {
        let row = Array(capacity=per_category.length())
        for k in 0..<per_category.length() {
          row.push(per_category[k][i])
        }
        latent_cat.push(row)
      }
      let one_hot = match sample_categories_from_latent(
        rng,
        latent_cat,
        distributions.categorical,
        noise_std,
        root_node,
      ) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      for i in 0..<n_samples {
        for k in 0..<j_idx_list.length() {
          data[i][j_idx_list[k]] = one_hot[i][k]
        }
      }
    }
  }
  Ok(to_table(data, mapper.feature_list()))
}
