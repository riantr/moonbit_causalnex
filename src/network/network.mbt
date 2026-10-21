///| The implementation of ``BayesianNetwork``.
///
///| ``BayesianNetwork`` is a class that represents a probabilistic, weighted,
///| directed acyclic graph (DAG) describing causal relationships between
///| variables and their distribution in a factorised way.
///
///| The Python original raises exceptions; the MoonBit port returns a
///| `Result` with a `BayesianNetworkError`.

///| The errors of the Bayesian network.
pub(all) enum BayesianNetworkError {
  ///| The structure has more than one connected component.
  DisconnectedStructure(Int)
  ///| The structure has a cycle.
  CyclicStructure(Array[String])
  ///| The data does not cover all the nodes of the network.
  MissingFeature(Array[String])
  ///| A node of the data has a missing state.
  NullState(String)
  ///| The method_name of the estimator is not known.
  InvalidMethod(String)
  ///| The prior of the Bayesian estimator is not known.
  InvalidBayesPrior(String)
  ///| The node is not part of the network.
  NonExistingNode(String)
  ///| The table does not match the states of the network.
  WrongIndexValues(String)
  ///| The table is not a valid probability distribution.
  InvalidCpd(String)
  ///| The node of a query is not part of the network.
  UnknownNode(String)
}

///| A human readable message for the error.
pub fn BayesianNetworkError::message(self : BayesianNetworkError) -> String {
  match self {
    DisconnectedStructure(n) =>
      "The given structure has " + n.to_string() +
      " separated graph components. Please make sure it has only one."
    CyclicStructure(cycle) =>
      "The given structure is not acyclic. Please review the following cycle: " +
      join_strings(cycle)
    MissingFeature(features) =>
      "The data does not cover all the features found in the Bayesian Network. " +
      "Please check the following features: " + join_strings(features)
    NullState(node) => "node '" + node + "' contains None state"
    InvalidMethod(method_name) =>
      "unrecognised method_name, please use one of " +
      "['MaximumLikelihoodEstimator', 'BayesianEstimator']" + ": " + method_name
    InvalidBayesPrior(prior) =>
      "unrecognised bayes_prior, please use one of ['BDeu', 'K2']: " + prior
    NonExistingNode(node) => "Non-existing node \"" + node + "\""
    WrongIndexValues(detail) => "Wrong index values. Please check your indices: " + detail
    InvalidCpd(message) => message
    UnknownNode(node) => "Unknown node \"" + node + "\""
  }
}

///| Compare two values the way Python does.
///
///| MoonBit compares strings in shortlex order, Python compares them
///| lexicographically.
pub fn compare_values(a : @data.Value, b : @data.Value) -> Int {
  match (a, b) {
    (Str(x), Str(y)) => x.lexical_compare(y)
    _ => a.compare(b)
  }
}

///| A Bayesian network: a DAG of variables with their states and their
///| conditional probability distributions.
pub struct BayesianNetwork {
  structure : @graph.StructureModel
  ///| The states of every node, sorted.
  node_states : Map[String, Array[@data.Value]]
  ///| The conditional probability distribution of every node.
  cpds : Map[String, @cpd.TabularCPD]
}

///| Create a Bayesian network with a DAG defined by a `StructureModel`.
///
///| The structure must be a single connected component and must be acyclic.
pub fn BayesianNetwork::new(
  structure : @graph.StructureModel,
) -> Result[BayesianNetwork, BayesianNetworkError] {
  let n_components = structure.number_weakly_connected_components()
  if n_components > 1 {
    return Err(DisconnectedStructure(n_components))
  }
  if !structure.is_directed_acyclic_graph() {
    let cycle = structure.find_cycle().unwrap_or([])
    return Err(CyclicStructure(cycle))
  }
  Ok({
    structure,
    node_states: Map([], capacity=0),
    cpds: Map([], capacity=0),
  })
}

///| The structure defining the DAG of the Bayesian network.
pub fn BayesianNetwork::structure(self : BayesianNetwork) -> @graph.StructureModel {
  self.structure
}

///| The names of all the nodes of the network.
pub fn BayesianNetwork::nodes(self : BayesianNetwork) -> Array[String] {
  self.structure.nodes()
}

///| The states of every node of the network.
pub fn BayesianNetwork::node_states(
  self : BayesianNetwork,
) -> Map[String, Array[@data.Value]] {
  self.node_states
}

///| The states of a node of the network.
pub fn BayesianNetwork::states_of(
  self : BayesianNetwork,
  node : String,
) -> Array[@data.Value] {
  self.node_states.get(node).unwrap_or([])
}

///| All the edges of the network.
pub fn BayesianNetwork::edges(self : BayesianNetwork) -> Array[(String, String)] {
  self.structure.edges()
}

///| The parents of a node of the network.
pub fn BayesianNetwork::parents(
  self : BayesianNetwork,
  node : String,
) -> Array[String] {
  let parents = self.structure.parents(node)
  parents.sort_by(fn(a, b) -> Int { compare_strings(a, b) })
  parents
}

///| The conditional probability distributions of the network.
pub fn BayesianNetwork::cpds(
  self : BayesianNetwork,
) -> Map[String, @cpd.TabularCPD] {
  self.cpds
}

///| The conditional probability distributions as tables.
///
///| The rows of a table are the states of the node and its columns the
///| Cartesian product of the states of its parents, exactly like the
///| `cpds` property of the Python original.
pub fn BayesianNetwork::cpd_tables(
  self : BayesianNetwork,
) -> Map[String, @cpd.CpdTable] {
  let out = Map([], capacity=0)
  for node in self.structure.nodes() {
    match self.cpds.get(node) {
      Some(cpd) => {
        let states = self.states_of(node)
        let labels = Array(capacity=0)
        for state in states {
          labels.push(state_label(state))
        }
        let parents = self.parents(node)
        let parent_states = Array(capacity=0)
        for parent in parents {
          let parent_labels = Array(capacity=0)
          for state in self.states_of(parent) {
            parent_labels.push(state_label(state))
          }
          parent_states.push(parent_labels)
        }
        out.set(
          node,
          @cpd.CpdTable::new(
            node,
            labels,
            parents,
            parent_states,
            cpd.values(),
          ),
        )
      }
      None => ()
    }
  }
  out
}

///| The label of a state.
pub fn state_label(state : @data.Value) -> String {
  match state {
    @data.Value::Str(s) => s
    @data.Value::Int(i) => i.to_string()
    @data.Value::Int64(i) => i.to_string()
    @data.Value::Float(f) => {
      if f == f.floor() && f.abs() < 1.0e16 {
        f.to_string() + ".0"
      } else {
        f.to_string()
      }
    }
    @data.Value::Bool(b) => if b { "True" } else { "False" }
    @data.Value::Null => "None"
  }
}

///| Compare two strings the way Python does.
pub fn compare_strings(a : String, b : String) -> Int {
  a.lexical_compare(b)
}

///| Join the strings with a comma.
pub fn join_strings(values : Array[String]) -> String {
  let buf = StringBuilder()
  for i = 0; i < values.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(values[i])
  }
  buf.to_string()
}

///| Learn all the states of the nodes that can appear in the data.
///
///| The dataframe should contain every possible state of every column.
pub fn BayesianNetwork::fit_node_states(
  self : BayesianNetwork,
  df : @data.DataFrame,
) -> Result[BayesianNetwork, BayesianNetworkError] {
  let missing = Array(capacity=0)
  for node in self.structure.nodes() {
    if !df.has_column(node) {
      missing.push(node)
    }
  }
  if missing.length() > 0 {
    return Err(MissingFeature(missing))
  }
  let states = Map([], capacity=0)
  for column in df.columns() {
    let values = df.get_column(column).unique()
    for value in values {
      if value.is_null() {
        return Err(NullState(column))
      }
    }
    let sorted = values.copy()
    sorted.sort_by(fn(a, b) -> Int { compare_values(a, b) })
    states.set(column, sorted)
  }
  Ok({ structure: self.structure, node_states: states, cpds: self.cpds })
}

///| The index of the state of a node, the way the Python original maps the
///| states of the data to integers.
fn state_index(
  states : Array[@data.Value],
  value : @data.Value,
) -> Int {
  for i = 0; i < states.length(); i = i + 1 {
    if states[i].equal(value) {
      return i
    }
  }
  -1
}

///| Transform the data into the integer indices of the states.
pub fn BayesianNetwork::state_to_index(
  self : BayesianNetwork,
  df : @data.DataFrame,
) -> @data.DataFrame {
  let columns = self.structure.nodes()
  let records = Array(capacity=0)
  for r = 0; r < df.n_rows(); r = r + 1 {
    let row = Array(capacity=0)
    for node in columns {
      let states = self.states_of(node)
      let value = df.get_column(node).get(r)
      row.push(@data.Value::Int(state_index(states, value)))
    }
    records.push(row)
  }
  @data.DataFrame::from_records(records, columns)
}

///| Learn the conditional probability distributions of the network.
///
///| The method_name is either `MaximumLikelihoodEstimator` or
///| `BayesianEstimator`; the prior of the Bayesian estimator is either
///| `BDeu` or `K2`.
pub fn BayesianNetwork::fit_cpds(
  self : BayesianNetwork,
  data : @data.DataFrame,
  method_name : String,
  bayes_prior : String,
  equivalent_sample_size : Double,
) -> Result[BayesianNetwork, BayesianNetworkError] {
  if method_name != "MaximumLikelihoodEstimator" && method_name != "BayesianEstimator" {
    return Err(InvalidMethod(method_name))
  }
  if method_name == "BayesianEstimator" &&
     bayes_prior != "BDeu" &&
     bayes_prior != "K2" {
    return Err(InvalidBayesPrior(bayes_prior))
  }
  // the labels of the states are the index of the state
  let state_names = Map([], capacity=0)
  for node in self.structure.nodes() {
    let states = self.states_of(node)
    let labels = Array(capacity=0)
    for i = 0; i < states.length(); i = i + 1 {
      labels.push(i.to_string())
    }
    state_names.set(node, labels)
  }
  let transformed = self.state_to_index(data)
  let cpds = Map([], capacity=0)
  for node in self.structure.nodes() {
    let parents = self.parents(node)
    let cpd = if method_name == "MaximumLikelihoodEstimator" {
      @cpd.estimate_cpd_mle(node, parents, transformed, state_names)
    } else {
      @cpd.estimate_cpd_bayesian(
        node,
        parents,
        transformed,
        state_names,
        bayes_prior,
        equivalent_sample_size,
      )
    }
    cpds.set(node, cpd)
  }
  Ok({ structure: self.structure, node_states: self.node_states, cpds })
}

///| Learn the states of the nodes and their conditional probability
///| distributions.
pub fn BayesianNetwork::fit_node_states_and_cpds(
  self : BayesianNetwork,
  data : @data.DataFrame,
  method_name : String,
  bayes_prior : String,
  equivalent_sample_size : Double,
) -> Result[BayesianNetwork, BayesianNetworkError] {
  let fitted = match self.fit_node_states(data) {
    Ok(bn) => bn
    Err(e) => return Err(e)
  }
  fitted.fit_cpds(data, method_name, bayes_prior, equivalent_sample_size)
}

///| Provide a self defined conditional probability distribution to the
///| network.
pub fn BayesianNetwork::set_cpd(
  self : BayesianNetwork,
  node : String,
  table : @cpd.CpdTable,
) -> Result[BayesianNetwork, BayesianNetworkError] {
  if !self.structure.has_node(node) {
    return Err(NonExistingNode(node))
  }
  let states = self.states_of(node)
  let labels = Array(capacity=0)
  for state in states {
    labels.push(state_label(state))
  }
  if table.variable() != node || !same_labels(table.states(), labels) {
    return Err(WrongIndexValues("the states of the table do not match"))
  }
  let parents = self.parents(node)
  if table.parents().length() != parents.length() {
    return Err(WrongIndexValues("the parents of the table do not match"))
  }
  for i = 0; i < parents.length(); i = i + 1 {
    if table.parents()[i] != parents[i] {
      return Err(WrongIndexValues("the parents of the table do not match"))
    }
    let parent_labels = Array(capacity=0)
    for state in self.states_of(parents[i]) {
      parent_labels.push(state_label(state))
    }
    if !same_labels(table.parent_states()[i], parent_labels) {
      return Err(WrongIndexValues("the states of the parents do not match"))
    }
  }
  // the columns of the table are sorted like the columns of a pandas frame
  let sorted = sort_table_columns(table)
  let cpd = @cpd.pd_to_tabular_cpd(sorted)
  if !cpd.is_normalized() {
    return Err(
      InvalidCpd(
        "Sum or integral of conditional probabilites for node " + node +
        " is not equal to 1.",
      ),
    )
  }
  let cpds = Map([], capacity=0)
  for name in self.structure.nodes() {
    match self.cpds.get(name) {
      Some(c) => cpds.set(name, c)
      None => ()
    }
  }
  cpds.set(node, cpd)
  Ok({ structure: self.structure, node_states: self.node_states, cpds })
}

///| True when two lists of labels hold the same labels.
fn same_labels(a : Array[String], b : Array[String]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for label in a {
    if !b.contains(label) {
      return false
    }
  }
  true
}

///| Sort the columns of a table like the columns of a pandas frame.
fn sort_table_columns(table : @cpd.CpdTable) -> @cpd.CpdTable {
  let parents = table.parents()
  let parent_states = table.parent_states()
  let configs = table.column_configs()
  // the order of the columns: the product of the states of the sorted parents
  let order = Array(capacity=0)
  let indices = Array(capacity=0)
  for c in 0..<configs.length() {
    indices.push(c)
  }
  indices.sort_by(fn(a, b) -> Int {
    compare_configs(parents, configs[a], configs[b])
  })
  for c in indices {
    order.push(c)
  }
  let values = Array(capacity=0)
  for s in 0..<table.states().length() {
    for c in order {
      values.push(table.get(s, c))
    }
  }
  @cpd.CpdTable::new(
    table.variable(),
    table.states(),
    parents,
    parent_states,
    values,
  )
}

///| Compare two parent configurations.
fn compare_configs(
  parents : Array[String],
  a : Array[String],
  b : Array[String],
) -> Int {
  for i = 0; i < parents.length(); i = i + 1 {
    let d = compare_strings(a[i], b[i])
    if d != 0 {
      return d
    }
  }
  0
}

///| Add a latent variable to the structure of the network.
pub fn BayesianNetwork::add_node(
  self : BayesianNetwork,
  node : String,
  edges_to_add : Array[(String, String)],
  edges_to_remove : Array[(String, String)],
) -> Result[BayesianNetwork, BayesianNetworkError] {
  for edge in edges_to_add {
    if edge.0 != node && edge.1 != node {
      return Err(
        WrongIndexValues("Should only add edges containing node '" + node + "'"),
      )
    }
  }
  for edge in edges_to_remove {
    if edge.0 == node || edge.1 == node {
      return Err(
        WrongIndexValues(
          "Should only remove edges NOT containing node '" + node + "'",
        ),
      )
    }
  }
  let structure = self.structure.copy()
  structure.add_edges_from(edges_to_add, @graph.EdgeOrigin::Unknown)
  structure.remove_edges_from(edges_to_remove)
  Ok({ structure, node_states: self.node_states, cpds: self.cpds })
}
