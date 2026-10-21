// The Bayesian network interface used by the evaluation metrics.
//
// The metrics talk to any value that implements `BayesianNetworkLike`, and
// `MiniBayesianNetwork` is a small local implementation of that interface.

///| A table of named columns.
///
/// The table lives in the `@estimator` package because the shared `@data`
/// package cannot hold rows yet; see `@estimator.Table`.
pub type Table = @estimator.Table

///| The interface a Bayesian network exposes to the evaluation metrics.
///
/// The three methods mirror `causalnex.network.BayesianNetwork`: the states of
/// the nodes, the most likely state of a node and the probability of every
/// state of a node.
pub trait BayesianNetworkLike {
  fn node_states(Self) -> Map[String, Array[@data.Value]]
  fn predict(Self, Table, String) -> Table
  fn predict_probability(Self, Table, String) -> Table
}

///| A minimal Bayesian network.
///
/// It learns the states of the nodes and the conditional probability
/// distributions of the network by maximum likelihood, and predicts the
/// states of a node from its parents. It mirrors the parts of
/// `causalnex.network.BayesianNetwork` that the evaluation metrics use.
pub struct MiniBayesianNetwork {
  structure : @graph.StructureModel
  states : Map[String, Array[@data.Value]]
  cpds : Map[String, @estimator.Cpd]
}

///| A Bayesian network over the given structure.
pub fn MiniBayesianNetwork::new(
  structure : @graph.StructureModel,
) -> MiniBayesianNetwork {
  MiniBayesianNetwork::{
    structure,
    states: Map([], capacity=0),
    cpds: Map([], capacity=0),
  }
}

///| The structure of the network.
pub fn MiniBayesianNetwork::structure(
  self : MiniBayesianNetwork,
) -> @graph.StructureModel {
  self.structure
}

///| The learned conditional probability distributions.
pub fn MiniBayesianNetwork::cpds(
  self : MiniBayesianNetwork,
) -> Map[String, @estimator.Cpd] {
  self.cpds
}

///| Learn the states of the nodes from the data.
///
/// The states of a node are the distinct values of its column, sorted.
pub fn MiniBayesianNetwork::fit_node_states(
  self : MiniBayesianNetwork,
  data : Table,
) -> MiniBayesianNetwork {
  for c in data.columns() {
    let values = data.column(c)
    let keys = Array(capacity=values.length())
    let unique = Array(capacity=values.length())
    for v in values {
      let k = v.key()
      if !keys.contains(k) {
        keys.push(k)
        unique.push(v)
      }
    }
    unique.sort_by(fn(a, b) -> Int { a.compare(b) })
    self.states.set(c, unique)
  }
  self
}

///| Learn the conditional probability distributions of the network.
pub fn MiniBayesianNetwork::fit_cpds(
  self : MiniBayesianNetwork,
  data : Table,
) -> MiniBayesianNetwork {
  let cpds = @estimator.maximum_likelihood_cpds(self.structure, data, self.states)
  for node in cpds.keys() {
    self.cpds.set(node, cpds.get(node).unwrap())
  }
  self
}

///| The index of the parent configuration of a row.
fn parent_column(
  cpd : @estimator.Cpd,
  parent_values : Array[Array[@data.Value]],
  row : Int,
) -> Int {
  let mut index = 0
  for k in 0..<cpd.evidence_states.length() {
    let states = cpd.evidence_states[k]
    let pos = @estimator.value_index(states, parent_values[k][row])
    index = index * states.length() + (if pos < 0 { 0 } else { pos })
  }
  index
}

///| The probability of every state of a node, for every row of the data.
///
/// The columns are named `{node}_{state}`, like the ones of the Python
/// implementation.
fn mini_predict_probability(
  bn : MiniBayesianNetwork,
  data : Table,
  node : String,
) -> Table {
  let states = bn.states.get(node).unwrap_or([])
  let parents = @estimator.sorted_names(bn.structure.predecessors(node))
  let parent_values = Array(capacity=parents.length())
  for p in parents {
    parent_values.push(data.column(p))
  }
  let cpd = bn.cpds.get(node)
  let n_rows = data.n_rows()
  let out = Table::new()
  for j in 0..<states.length() {
    let column = @util.filled(n_rows, @data.Value::Null)
    for i in 0..<n_rows {
      let col = match cpd {
        Some(c) => parent_column(c, parent_values, i)
        None => 0
      }
      let value = match cpd {
        Some(c) => c.get(j, col)
        None => 0.0
      }
      column[i] = @data.Value::Float(value)
    }
    out.assign(node + "_" + states[j].to_repr(), column)
  }
  out
}

///| The most likely state of a node, for every row of the data.
///
/// Ties are broken by the order of the states, so the first state with the
/// largest probability wins, exactly like `DataFrame.idxmax`.
fn mini_predict(bn : MiniBayesianNetwork, data : Table, node : String) -> Table {
  let states = bn.states.get(node).unwrap_or([])
  let probabilities = mini_predict_probability(bn, data, node)
  let values = @util.filled(data.n_rows(), @data.Value::Null)
  for i in 0..<data.n_rows() {
    let mut best = 0
    let mut best_value = -1.0
    for j in 0..<states.length() {
      let v = probabilities.column(node + "_" + states[j].to_repr())[i].as_float()
      if v > best_value {
        best_value = v
        best = j
      }
    }
    values[i] = states[best]
  }
  let out = Table::new()
  out.assign(node + "_prediction", values)
  out
}

///| The states of every node of the network.
pub impl BayesianNetworkLike for MiniBayesianNetwork with fn node_states(self) {
  self.states
}

///| The most likely state of a node.
pub impl BayesianNetworkLike for MiniBayesianNetwork with fn predict(self, data, node) {
  mini_predict(self, data, node)
}

///| The probability of every state of a node.
pub impl BayesianNetworkLike for MiniBayesianNetwork with fn predict_probability(self, data, node) {
  mini_predict_probability(self, data, node)
}

///| The prediction methods of the minimal Bayesian network.
pub extend MiniBayesianNetwork with BayesianNetworkLike::{node_states, predict, predict_probability}
