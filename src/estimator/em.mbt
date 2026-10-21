// Expectation-Maximisation for a single latent variable in a Bayesian network.
//
// Port of `causalnex/estimator/em.py`.
//
// The class learns the conditional probability distributions of a latent
// variable and of its children, alternating an expectation step (the expected
// sufficient statistics of the latent variable) with a maximisation step (the
// normalised sufficient statistics).

///| How the parameters of the EM are initialised.
pub(all) enum InitialParams {
  Random
  Fixed(Map[String, Cpd])
}

///| Box constraints on the CPD values, mirroring the Python `(min, max)` pair.
pub struct BoxConstraints {
  min : Map[String, Cpd]
  max : Map[String, Cpd]
}

///| Box constraints built from a lower and an upper bound per node.
pub fn BoxConstraints::new(
  min : Map[String, Cpd],
  max : Map[String, Cpd],
) -> BoxConstraints {
  BoxConstraints::{ min, max }
}

///| Box constraints that leave every parameter free.
pub fn BoxConstraints::empty() -> BoxConstraints {
  BoxConstraints::{ min: Map([], capacity=0), max: Map([], capacity=0) }
}

///| True when the box constraints do not constrain anything.
pub fn BoxConstraints::is_empty(self : BoxConstraints) -> Bool {
  self.min.length() == 0 && self.max.length() == 0
}

///| Expectation-Maximisation for a single latent variable.
pub struct EMSingleLatentVariable {
  sm : @graph.StructureModel
  lv_name : String
  node_states : Map[String, Array[@data.Value]]
  valid_nodes : Array[String]
  cpds : Map[String, Cpd]
  old_cpds : Map[String, Cpd]
  sufficient_stats : Map[String, Cpd]
  box_constraints : BoxConstraints
  priors : Map[String, Cpd]
  non_missing_data_factor : Int
  n_jobs : Int
  seed : Int
  mb_data : Table
  mb_partitions : Map[String, Table]
}

///| Sort a list of names.
pub fn sorted_names(names : Array[String]) -> Array[String] {
  let out = names.copy()
  out.sort_by(fn(a, b) -> Int { if a < b { -1 } else if a > b { 1 } else { 0 } })
  out
}

///| The CPD of a node, with the shape implied by the structure and the states.
///
/// The parents are sorted, exactly like `EMSingleLatentVariable._initialise_node_cpd`.
pub fn initialise_node_cpd(
  node : String,
  node_states : Map[String, Array[@data.Value]],
  sm : @graph.StructureModel,
) -> Cpd {
  let parents = sorted_names(sm.predecessors(node))
  let var_states = sorted_values(node_states.get(node).unwrap_or([]))
  let evidence_states = Array(capacity=parents.length())
  let mut n_cols = 1
  for p in parents {
    let states = sorted_values(node_states.get(p).unwrap_or([]))
    n_cols = n_cols * states.length()
    evidence_states.push(states)
  }
  let values = @util.filled(var_states.length() * n_cols, 0.0)
  Cpd::new(node, var_states, parents, evidence_states, values)
}

///| The CPDs of the latent variable and of its children.
fn initialise_network_cpds(
  sm : @graph.StructureModel,
  node_states : Map[String, Array[@data.Value]],
  valid_nodes : Array[String],
  initial_params : InitialParams,
  seed : Int,
) -> Result[Map[String, Cpd], String] {
  match initial_params {
    Fixed(given) => {
      match check_initial_params(valid_nodes, given, node_states, sm) {
        Ok(_) => Ok(given)
        Err(e) => Err(e)
      }
    }
    Random => {
      let state = mt19937_init(seed.to_int64())
      let cpds = Map([], capacity=valid_nodes.length())
      for node in sm.nodes() {
        if valid_nodes.contains(node) {
          let cpd = initialise_node_cpd(node, node_states, sm)
          let n = cpd.n_rows() * cpd.n_cols()
          let values = Array(capacity=n)
          for _ in 0..<n {
            values.push(mt19937_uniform01(state))
          }
          let random_cpd = Cpd::new(
            cpd.node,
            cpd.var_states,
            cpd.evidence,
            cpd.evidence_states,
            values,
          )
          cpds.set(node, random_cpd.normalise())
        }
      }
      Ok(cpds)
    }
  }
}

///| Check that the supplied CPDs cover exactly the valid nodes and have the
///| expected shape.
fn check_initial_params(
  valid_nodes : Array[String],
  given : Map[String, Cpd],
  node_states : Map[String, Array[@data.Value]],
  sm : @graph.StructureModel,
) -> Result[Unit, String] {
  let mismatch = "If `initial_params` is a dictionary, it has to map `valid nodes` to corresponding CPTs. A valid node is : L.V. or Successors(L.V.)"
  let bad_shape = "CPTs provided in `initial_params` do not correspond to the expected format"
  if given.length() != valid_nodes.length() {
    return Err(mismatch)
  }
  for node in valid_nodes {
    let cpd = match given.get(node) {
      Some(c) => c
      None => return Err(mismatch)
    }
    let expected_states = sorted_values(node_states.get(node).unwrap_or([]))
    let expected_parents = sorted_names(sm.predecessors(node))
    if cpd.var_states.length() != expected_states.length() {
      return Err(bad_shape)
    }
    for i = 0; i < expected_states.length(); i = i + 1 {
      if cpd.var_states[i].compare(expected_states[i]) != 0 {
        return Err(bad_shape)
      }
    }
    if cpd.evidence.length() != expected_parents.length() {
      return Err(bad_shape)
    }
    for i = 0; i < expected_parents.length(); i = i + 1 {
      if cpd.evidence[i] != expected_parents[i] {
        return Err(bad_shape)
      }
    }
  }
  Ok(())
}

///| Group the rows of a table and count how often each row occurs.
///
/// Mirrors `causalnex.utils.data_utils.count_unique_rows`: the `count` column
/// is added when it is missing and the rows are grouped by every column.
pub fn count_unique_rows(df : Table) -> Table {
  let cols = df.columns()
  if !df.has_column("count") {
    df.assign("count", @util.filled(df.n_rows(), @data.Value::Int(1)))
  }
  df.group_by_sum(cols)
}

///| The product of the CPDs of the valid nodes.
fn product_of_cpds(
  cpds : Map[String, Cpd],
  valid_nodes : Array[String],
) -> Factor {
  let factors = Array(capacity=valid_nodes.length())
  for node in valid_nodes {
    factors.push(cpd_to_factor(cpds.get(node).unwrap()))
  }
  factor_product_all(factors)
}

///| Aggregate the data of the Markov blanket and partition it per node.
fn get_markov_blanket_data(
  sm : @graph.StructureModel,
  data : Table,
  lv_name : String,
  valid_nodes : Array[String],
  mb_names : Array[String],
  non_missing_data_factor : Int,
) -> (Table, Map[String, Table]) {
  // Add a column for the latent variable when it is not part of the data.
  let frame = data.copy()
  if !frame.has_column(lv_name) {
    frame.assign(lv_name, @util.filled(frame.n_rows(), @data.Value::Null))
  }
  // The columns of the Markov blanket of the latent variable.
  let mb_cols = Array(capacity=0)
  for node in valid_nodes {
    if !mb_cols.contains(node) {
      mb_cols.push(node)
    }
    for p in sm.predecessors(node) {
      if !mb_cols.contains(p) {
        mb_cols.push(p)
      }
    }
  }
  let mb_data = count_unique_rows(frame.select(mb_cols))
  // The rows without missing data are weighted by `non_missing_data_factor`.
  let n_rows = mb_data.n_rows()
  let missing = @util.filled(n_rows, false)
  for c in mb_data.columns() {
    if c == "count" {
      continue
    }
    let mask = mb_data.is_null(c)
    for i = 0; i < n_rows; i = i + 1 {
      if mask[i] {
        missing[i] = true
      }
    }
  }
  let counts = mb_data.column("count")
  let weighted = Array(capacity=n_rows)
  for i = 0; i < n_rows; i = i + 1 {
    let count = counts[i].as_int()
    weighted.push(
      if missing[i] {
        @data.Value::Int(count)
      } else {
        @data.Value::Int(count * non_missing_data_factor)
      },
    )
  }
  mb_data.assign("count", weighted)
  // Partition the data for every valid node.
  let partitions = Map([], capacity=valid_nodes.length())
  for node in valid_nodes {
    let cols = Array(capacity=0)
    cols.push(node)
    cols.push("count")
    for p in sm.predecessors(node) {
      if !cols.contains(p) {
        cols.push(p)
      }
    }
    for m in mb_names {
      if !cols.contains(m) {
        cols.push(m)
      }
    }
    partitions.set(node, count_unique_rows(mb_data.select(cols)))
  }
  (mb_data, partitions)
}

///| The maximum likelihood CPDs of a complete data set.
///
/// Mirrors `pgmpy`'s `MaximumLikelihoodEstimator`, the estimator that
/// `BayesianNetwork.fit_cpds` uses: the counts of every state of the node are
/// divided by the counts of the parent configuration, and a parent
/// configuration that never occurs becomes uniform.
pub fn maximum_likelihood_cpds(
  sm : @graph.StructureModel,
  data : Table,
  node_states : Map[String, Array[@data.Value]],
) -> Map[String, Cpd] {
  let out = Map([], capacity=sm.nodes().length())
  for node in sm.nodes() {
    let parents = sorted_names(sm.predecessors(node))
    let var_states = sorted_values(node_states.get(node).unwrap_or([]))
    let evidence_states = Array(capacity=parents.length())
    let mut n_cols = 1
    for p in parents {
      let states = sorted_values(node_states.get(p).unwrap_or([]))
      n_cols = n_cols * states.length()
      evidence_states.push(states)
    }
    let counts = @util.filled(var_states.length() * n_cols, 0.0)
    let node_values = data.column(node)
    let parent_values = Array(capacity=parents.length())
    for p in parents {
      parent_values.push(data.column(p))
    }
    for i in 0..<data.n_rows() {
      let row = value_index(var_states, node_values[i])
      if row >= 0 {
        let mut col = 0
        for k in 0..<parents.length() {
          let states = evidence_states[k]
          let pos = value_index(states, parent_values[k][i])
          col = col * states.length() + (if pos < 0 { 0 } else { pos })
        }
        counts[row * n_cols + col] = counts[row * n_cols + col] + 1.0
      }
    }
    // A parent configuration that never occurs becomes uniform.
    for col in 0..<n_cols {
      let mut total = 0.0
      for row in 0..<var_states.length() {
        total = total + counts[row * n_cols + col]
      }
      if total == 0.0 {
        for row in 0..<var_states.length() {
          counts[row * n_cols + col] = 1.0
        }
      }
    }
    out.set(
      node,
      Cpd::new(node, var_states, parents, evidence_states, counts).normalise(),
    )
  }
  out
}

///| The zero Dirichlet priors of the valid nodes.
pub fn get_default_priors(
  sm : @graph.StructureModel,
  node_states : Map[String, Array[@data.Value]],
  lv_name : String,
) -> Map[String, Cpd] {
  let valid_nodes = valid_nodes_of(sm, lv_name)
  let priors = Map([], capacity=valid_nodes.length())
  for node in sm.nodes() {
    if valid_nodes.contains(node) {
      priors.set(node, initialise_node_cpd(node, node_states, sm))
    }
  }
  priors
}

///| The default box constraints, `0` and `1` for every parameter.
pub fn get_default_box(
  sm : @graph.StructureModel,
  node_states : Map[String, Array[@data.Value]],
  lv_name : String,
) -> BoxConstraints {
  let valid_nodes = valid_nodes_of(sm, lv_name)
  let min = Map([], capacity=valid_nodes.length())
  let max = Map([], capacity=valid_nodes.length())
  for node in sm.nodes() {
    if valid_nodes.contains(node) {
      let cpd = initialise_node_cpd(node, node_states, sm)
      let upper = Cpd::new(
        cpd.node,
        cpd.var_states,
        cpd.evidence,
        cpd.evidence_states,
        @util.filled(cpd.values.length(), 1.0),
      )
      min.set(node, cpd)
      max.set(node, upper)
    }
  }
  BoxConstraints::{ min, max }
}

///| The latent variable and its children, the nodes whose CPDs are learnt.
pub fn valid_nodes_of(sm : @graph.StructureModel, lv_name : String) -> Array[String] {
  let out = Array(capacity=sm.successors(lv_name).length() + 1)
  out.push(lv_name)
  for s in sm.successors(lv_name) {
    out.push(s)
  }
  out
}

///| Create an EM estimator for a single latent variable.
///
/// The structure must contain all the edges of the Markov blanket of the
/// latent variable, and the data must contain every variable of that blanket.
pub fn EMSingleLatentVariable::new(
  sm : @graph.StructureModel,
  data : Table,
  lv_name : String,
  node_states : Map[String, Array[@data.Value]],
  initial_params? : InitialParams = InitialParams::Random,
  seed? : Int = 22,
  box_constraints? : BoxConstraints = BoxConstraints::empty(),
  priors? : Map[String, Cpd] = Map([], capacity=0),
  non_missing_data_factor? : Int = 1,
  n_jobs? : Int = 1,
) -> Result[EMSingleLatentVariable, String] {
  let valid_nodes = valid_nodes_of(sm, lv_name)
  let cpds = match initialise_network_cpds(
    sm,
    node_states,
    valid_nodes,
    initial_params,
    seed,
  ) {
    Ok(c) => c
    Err(e) => return Err(e)
  }
  let product = product_of_cpds(cpds, valid_nodes)
  let mb_names = Array(capacity=product.variables.length() - 1)
  for i = 1; i < product.variables.length(); i = i + 1 {
    mb_names.push(product.variables[i])
  }
  let (mb_data, mb_partitions) = get_markov_blanket_data(
    sm,
    data,
    lv_name,
    valid_nodes,
    mb_names,
    non_missing_data_factor,
  )
  let old_cpds = Map([], capacity=valid_nodes.length())
  for node in valid_nodes {
    old_cpds.set(node, cpds.get(node).unwrap())
  }
  Ok(EMSingleLatentVariable::{
    sm,
    lv_name,
    node_states,
    valid_nodes,
    cpds,
    old_cpds,
    sufficient_stats: Map([], capacity=valid_nodes.length()),
    box_constraints,
    priors,
    non_missing_data_factor,
    n_jobs,
    seed,
    mb_data,
    mb_partitions,
  })
}

///| The learned CPDs.
pub fn EMSingleLatentVariable::cpds(self : EMSingleLatentVariable) -> Map[String, Cpd] {
  self.cpds
}

///| The learned CPD of a single node.
pub fn EMSingleLatentVariable::get_cpd(
  self : EMSingleLatentVariable,
  node : String,
) -> Cpd? {
  self.cpds.get(node)
}

///| The expected sufficient statistics of every valid node.
pub fn EMSingleLatentVariable::sufficient_statistics(
  self : EMSingleLatentVariable,
) -> Map[String, Cpd] {
  self.sufficient_stats
}

///| The likelihood table of a node, initialised with the priors or with zeros.
fn initialize_sufficient_stats(em : EMSingleLatentVariable, node : String) -> Cpd {
  let cpd = em.cpds.get(node).unwrap()
  match em.priors.get(node) {
    Some(prior) => {
      let values = Array(capacity=cpd.values.length())
      for i in 0..<cpd.values.length() {
        values.push(prior.values[i])
      }
      Cpd::new(cpd.node, cpd.var_states, cpd.evidence, cpd.evidence_states, values)
    }
    None => Cpd::new(
      cpd.node,
      cpd.var_states,
      cpd.evidence,
      cpd.evidence_states,
      @util.filled(cpd.values.length(), 0.0),
    )
  }
}

///| The row and the column of the sufficient statistics that a record updates.
fn observed_cell(
  cpd : Cpd,
  node_value : @data.Value,
  evidence_values : Array[Array[@data.Value]],
  row_index : Int,
) -> (Int, Int) {
  if cpd.evidence.length() == 0 {
    return (cpd.row_index(node_value), 0)
  }
  let states = Array(capacity=evidence_values.length())
  for k = 0; k < evidence_values.length(); k = k + 1 {
    states.push(evidence_values[k][row_index])
  }
  (cpd.row_index(node_value), cpd.column_index(states))
}

///| The row and the column of the sufficient statistics that a record updates
///| when the latent variable is missing.
fn missing_cell(
  cpd : Cpd,
  node : String,
  lv_name : String,
  lv_states : Array[@data.Value],
  lv_index : Int,
  node_value : @data.Value,
  evidence_values : Array[Array[@data.Value]],
  row_index : Int,
) -> (Int, Int) {
  if cpd.evidence.length() == 0 {
    let row = if node == lv_name {
      cpd.row_index(lv_states[lv_index])
    } else {
      cpd.row_index(node_value)
    }
    return (row, 0)
  }
  let states = Array(capacity=evidence_values.length())
  for k = 0; k < evidence_values.length(); k = k + 1 {
    states.push(evidence_values[k][row_index])
  }
  if node == lv_name {
    return (cpd.row_index(lv_states[lv_index]), cpd.column_index(states))
  }
  // The latent variable is one of the parents of the node.
  for k = 0; k < cpd.evidence.length(); k = k + 1 {
    if cpd.evidence[k] == lv_name {
      states[k] = lv_states[lv_index]
    }
  }
  (cpd.row_index(node_value), cpd.column_index(states))
}

///| Perform the expectation step.
///
/// Computes the expected sufficient statistics `M[X, U]` of every valid node
/// `X`, where `U` are the parents of `X`.
pub fn EMSingleLatentVariable::e_step(
  self : EMSingleLatentVariable,
) -> Map[String, Cpd] {
  let product = factor_normalize(product_of_cpds(self.cpds, self.valid_nodes))
  let mb_names = Array(capacity=product.variables.length() - 1)
  for i = 1; i < product.variables.length(); i = i + 1 {
    mb_names.push(product.variables[i])
  }
  let lv_states = self.node_states.get(self.lv_name).unwrap_or([])
  for node in self.valid_nodes {
    let ess = initialize_sufficient_stats(self, node)
    let n_cols = ess.n_cols()
    let partition = self.mb_partitions.get(node).unwrap()
    let n_rows = partition.n_rows()
    let counts = partition.column("count")
    let node_values = partition.column(node)
    let lv_values = partition.column(self.lv_name)
    let cpd = self.cpds.get(node).unwrap()
    let evidence_values = Array(capacity=cpd.evidence.length())
    for e in cpd.evidence {
      evidence_values.push(partition.column(e))
    }
    let mb_values = Array(capacity=mb_names.length())
    for m in mb_names {
      mb_values.push(partition.column(m))
    }
    for i = 0; i < n_rows; i = i + 1 {
      let count = counts[i].as_float()
      if !lv_values[i].is_null() {
        // The latent variable is observed: the record is counted as it is.
        let (row, col) = observed_cell(cpd, node_values[i], evidence_values, i)
        ess.values[row * n_cols + col] = ess.values[row * n_cols + col] + count
      } else {
        // The latent variable is missing: every possible state is weighted by
        // the probability of the latent variable given the Markov blanket.
        let mb_state = Array(capacity=mb_names.length())
        for k = 0; k < mb_names.length(); k = k + 1 {
          mb_state.push(mb_values[k][i])
        }
        let probs = factor_first_axis(product, factor_evidence_index(product, mb_state))
        for k = 0; k < lv_states.length(); k = k + 1 {
          let (row, col) = missing_cell(
            cpd,
            node,
            self.lv_name,
            lv_states,
            k,
            node_values[i],
            evidence_values,
            i,
          )
          ess.values[row * n_cols + col] =
            ess.values[row * n_cols + col] + count * probs[k]
        }
      }
    }
    self.sufficient_stats.set(node, ess)
  }
  self.sufficient_stats
}

///| Perform the maximisation step.
///
/// Normalises the sufficient statistics into new CPDs.
pub fn EMSingleLatentVariable::m_step(self : EMSingleLatentVariable) -> Map[String, Cpd] {
  for node in self.valid_nodes {
    self.old_cpds.set(node, self.cpds.get(node).unwrap())
  }
  for node in self.valid_nodes {
    let ess = self.sufficient_stats.get(node).unwrap()
    self.cpds.set(node, ess.normalise())
  }
  self.cpds
}

///| Bring the CPDs back inside the box constraints.
pub fn EMSingleLatentVariable::apply_box_constraints(self : EMSingleLatentVariable) -> Unit {
  if self.box_constraints.is_empty() {
    return
  }
  for node in self.valid_nodes {
    let cpd = self.cpds.get(node).unwrap()
    let clipped = cpd.clip(
      self.box_constraints.min.get(node),
      self.box_constraints.max.get(node),
    )
    self.cpds.set(node, clipped.normalise())
  }
}

///| The maximum change of the parameters between two iterations.
pub fn EMSingleLatentVariable::stopping_criteria(self : EMSingleLatentVariable) -> Double {
  let mut delta = -1.0
  for node in self.valid_nodes {
    let old = self.old_cpds.get(node).unwrap()
    let new = self.cpds.get(node).unwrap()
    for i = 0; i < new.values.length(); i = i + 1 {
      let diff = old.values[i] - new.values[i]
      let abs = if diff < 0.0 { -diff } else { diff }
      if abs > delta {
        delta = abs
      }
    }
  }
  delta
}

///| The log likelihood of the whole dataset for the current parameters.
pub fn EMSingleLatentVariable::compute_total_likelihood(
  self : EMSingleLatentVariable,
) -> Double {
  let product = product_of_cpds(self.cpds, self.valid_nodes)
  let marginals = factor_sum_over_first(product)
  let mb_names = Array(capacity=product.variables.length() - 1)
  for i = 1; i < product.variables.length(); i = i + 1 {
    mb_names.push(product.variables[i])
  }
  let n_rows = self.mb_data.n_rows()
  let counts = self.mb_data.column("count")
  let lv_values = self.mb_data.column(self.lv_name)
  let mb_values = Array(capacity=mb_names.length())
  for m in mb_names {
    mb_values.push(self.mb_data.column(m))
  }
  let lv_states = self.node_states.get(self.lv_name).unwrap_or([])
  let s0 = factor_evidence_count(product)
  let mut total = 0.0
  for i = 0; i < n_rows; i = i + 1 {
    let mb_state = Array(capacity=mb_names.length())
    for k = 0; k < mb_names.length(); k = k + 1 {
      mb_state.push(mb_values[k][i])
    }
    let index = factor_evidence_index(product, mb_state)
    let likelihood = if lv_values[i].is_null() {
      marginals[index]
    } else {
      let state = value_index(lv_states, lv_values[i])
      let state = if state < 0 { 0 } else { state }
      product.values[state * s0 + index]
    }
    total = total + @math.ln(likelihood) * counts[i].as_float()
  }
  total
}

///| Alternate the expectation and the maximisation step until convergence.
pub fn EMSingleLatentVariable::run(
  self : EMSingleLatentVariable,
  n_runs : Int,
  stopping_delta? : Double = 0.0,
  verbose? : Int = 0,
) -> Unit {
  if verbose > 0 {
    println(
      "* Iteration 0: likelihood = " +
      self.compute_total_likelihood().to_string(),
    )
  }
  for i = 0; i < n_runs; i = i + 1 {
    let _ = self.e_step()
    let _ = self.m_step()
    self.apply_box_constraints()
    let delta = self.stopping_criteria()
    if verbose > 0 {
      println(
        "* Iteration " +
        (i + 1).to_string() +
        ": likelihood = " +
        self.compute_total_likelihood().to_string() +
        " | max(|theta - theta_old|) = " +
        delta.to_string(),
      )
    }
    if delta < stopping_delta {
      break
    }
  }
}
