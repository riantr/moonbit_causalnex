///| The inference engine of the causalnex library.
///
///| The port of `causalnex/inference/inference.py`. The Python original
///| mutates the engine in place; the MoonBit port is functional, so
///| `do_intervention` and `reset_do` return the updated engine.
///
///| The marginals are keyed by the label of the state, the string
///| representation used by the tables of the port: `True`, `False`, `0`,
///| `x`, ...

///| The errors of the inference engine.
pub(all) enum InferenceError {
  ///| A variable name does not match `^[0-9a-zA-Z_]+$`.
  InvalidVariableName(Array[String])
  ///| The Bayesian network does not contain any conditional probability
  ///| distribution.
  NoCpds
  ///| A node of the network has no conditional probability distribution.
  NoCpdForNode(String)
  ///| The states of a conditional probability distribution do not match the
  ///| states of the node.
  CpdStatesMismatch(String)
  ///| The conditional probability distribution of an intervention does not sum
  ///| to one.
  CpdDoesNotSumToOne
  ///| The conditional probability distribution of an intervention has a value
  ///| outside of the interval `[0, 1]`.
  CpdOutOfRange
  ///| The intervention would result in an isolated node.
  Isolate(String)
  ///| The observation refers to a node that is not part of the network.
  UnknownNode(String)
  ///| The error of the underlying Bayesian network.
  Bbn(@ebaybbn.BbnError)
}

///| A human readable message for the error.
pub fn InferenceError::message(self : InferenceError) -> String {
  match self {
    InvalidVariableName(nodes) =>
      "Variable names must match ^[0-9a-zA-Z_]+$ - please fix the following nodes: " +
      join_names(nodes.iter())
    NoCpds =>
      "Bayesian Network does not contain any CPDs. You should fit CPDs before " +
      "doing inference (see `BayesianNetwork.fit_cpds`)."
    NoCpdForNode(node) =>
      "The node " + node + " does not have a conditional probability distribution"
    CpdStatesMismatch(detail) =>
      "The cpd states do not match expected states: " + detail
    CpdDoesNotSumToOne =>
      "The cpd for the provided observation must sum to 1"
    CpdOutOfRange =>
      "The cpd for the provided observation must be between 0 and 1"
    Isolate(node) =>
      "Do calculus cannot be applied because it would result in an isolate: " + node
    UnknownNode(node) => "Unknown node \"" + node + "\""
    Bbn(e) => e.message()
  }
}

///| Join the names with a comma.
fn join_names(names : Iter[String]) -> String {
  let buf = StringBuilder()
  let mut first = true
  for name in names {
    if !first {
      buf.write_string(", ")
    }
    first = false
    buf.write_string(name)
  }
  buf.to_string()
}

///| The marginal probabilities of the network: the probability of every state
///| of every node.
pub type Marginals = Map[String, Map[String, Double]]

///| The conditional probability distribution of a node of the network.
///
///| The values are row major: `values[state * n_cols + config]`, the
///| configurations of the parents being enumerated with the last parent
///| varying fastest, exactly like the numpy layout of pgmpy.
pub struct NodeCpd {
  variable : String
  ///| The labels of the states of the node.
  states : Array[String]
  ///| The names of the parents, sorted.
  parents : Array[String]
  ///| The cardinality of every parent.
  parent_cards : Array[Int]
  ///| The values, row major.
  values : Array[Double]
}

///| Create a conditional probability distribution.
pub fn NodeCpd::new(
  variable : String,
  states : Array[String],
  parents : Array[String],
  parent_cards : Array[Int],
  values : Array[Double],
) -> NodeCpd {
  {
    variable,
    states: states.copy(),
    parents: parents.copy(),
    parent_cards: parent_cards.copy(),
    values: values.copy(),
  }
}

///| The name of the node.
pub fn NodeCpd::variable(self : NodeCpd) -> String {
  self.variable
}

///| The labels of the states of the node.
pub fn NodeCpd::states(self : NodeCpd) -> Array[String] {
  self.states.copy()
}

///| The names of the parents.
pub fn NodeCpd::parents(self : NodeCpd) -> Array[String] {
  self.parents.copy()
}

///| The number of configurations of the parents.
pub fn NodeCpd::n_cols(self : NodeCpd) -> Int {
  let mut total = 1
  for c in self.parent_cards {
    total = total * c
  }
  total
}

///| The probability of a state for a configuration of the parents.
pub fn NodeCpd::get(self : NodeCpd, state : Int, config : Int) -> Double {
  self.values[state * self.n_cols() + config]
}

///| The indices of the states of the parents for every configuration.
///
///| The configurations follow the order of the `MultiIndex` of the pandas
///| original: the Cartesian product of the states of the parents, the last
///| parent varying fastest.
pub fn NodeCpd::parent_indices(self : NodeCpd) -> Array[Array[Int]] {
  let out = Array(capacity=0)
  let n_cols = self.n_cols()
  let n_parents = self.parents.length()
  for c = 0; c < n_cols; c = c + 1 {
    let indices = @util.filled(n_parents, 0)
    let mut rest = c
    let mut k = n_parents - 1
    while k >= 0 {
      indices[k] = rest % self.parent_cards[k]
      rest = rest / self.parent_cards[k]
      k = k - 1
    }
    out.push(indices)
  }
  out
}

///| The conditional probability table of a node, in the format of the eBay
///| Bayesian network.
fn conditionals_of(
  cpd : NodeCpd,
  parent_labels : Map[String, Array[String]],
) -> @ebaybbn.Conditionals {
  let configs = cpd.parent_indices()
  let out = Array(capacity=0)
  for c = 0; c < configs.length(); c = c + 1 {
    let givens = Array(capacity=0)
    for p = 0; p < cpd.parents.length(); p = p + 1 {
      let parent = cpd.parents[p]
      let labels = parent_labels.get(parent).unwrap_or([])
      let index = configs[c][p]
      let label = if index < labels.length() {
        labels[index]
      } else {
        index.to_string()
      }
      givens.push((parent, @data.Value::Str(label)))
    }
    let conditionals = Array(capacity=0)
    for s = 0; s < cpd.states.length(); s = s + 1 {
      conditionals.push((cpd.states[s], cpd.get(s, c)))
    }
    out.push((givens, conditionals))
  }
  out
}

///| True when a variable name matches `^[0-9a-zA-Z_]+$`.
pub fn is_valid_variable_name(name : String) -> Bool {
  if name.length() == 0 {
    return false
  }
  for c in name.iter() {
    let code = c.to_int()
    let digit = code >= 48 && code <= 57
    let lower = code >= 97 && code <= 122
    let upper = code >= 65 && code <= 90
    if !(digit || lower || upper || code == 95) {
      return false
    }
  }
  true
}

///| An inference engine over a Bayesian network.
///
///| The engine queries the marginals of the network given some observations
///| and applies interventions (Do-calculus) to the network.
pub struct InferenceEngine {
  ///| The conditional probability distribution of every node.
  cpds : Map[String, NodeCpd]
  ///| The conditional probability distribution of every node before any
  ///| intervention.
  cpds_original : Map[String, NodeCpd]
  ///| The conditional probability distribution of the nodes that were
  ///| detached by an intervention.
  detached_cpds : Map[String, NodeCpd]
  ///| The marginals of the network before the first intervention.
  baseline_marginals : Marginals?
  ///| The Bayesian network built from the conditional probability
  ///| distributions.
  bbn : @ebaybbn.BBN
  ///| The labels of the states of every node.
  state_labels : Map[String, Array[String]]
  ///| The states of every node.
  state_values : Map[String, Array[@data.Value]]
  ///| The names of the nodes, in the order of the network.
  order : Array[String]
}

///| Create an inference engine from a Bayesian network.
///
///| The structure and the probability distribution must already be learned
///| for the network.
pub fn InferenceEngine::new(
  bn : @network.BayesianNetwork,
) -> Result[InferenceEngine, InferenceError] {
  let bad_nodes = Array(capacity=0)
  for node in bn.nodes() {
    if !is_valid_variable_name(node) {
      bad_nodes.push(node)
    }
  }
  if bad_nodes.length() > 0 {
    return Err(InvalidVariableName(bad_nodes))
  }
  if bn.cpds().keys().count() == 0 {
    return Err(NoCpds)
  }
  let cpds = Map([], capacity=0)
  let state_labels = Map([], capacity=0)
  let state_values = Map([], capacity=0)
  let order = Array(capacity=0)
  for node in bn.nodes() {
    if !bn.cpds().contains(node) {
      continue
    }
    let cpd = bn.cpds().get(node).unwrap()
    let states = bn.states_of(node)
    let labels = Array(capacity=0)
    for state in states {
      labels.push(@network.state_label(state))
    }
    let parents = cpd.evidence()
    let parent_cards = cpd.evidence_card()
    let n_cols = cpd.n_cols()
    let values = Array(capacity=0)
    for s in 0..<cpd.variable_card() {
      for c = 0; c < n_cols; c = c + 1 {
        values.push(cpd.get(s, c))
      }
    }
    cpds.set(node, NodeCpd::new(node, labels.copy(), parents, parent_cards, values))
    state_labels.set(node, labels)
    state_values.set(node, states)
    order.push(node)
  }
  let bbn = build_bbn_of(cpds, state_labels, order)
  Ok({
    cpds,
    cpds_original: copy_cpds(cpds),
    detached_cpds: Map([], capacity=0),
    baseline_marginals: None,
    bbn,
    state_labels,
    state_values,
    order,
  })
}

///| A deep copy of the conditional probability distributions.
fn copy_cpds(cpds : Map[String, NodeCpd]) -> Map[String, NodeCpd] {
  let out = Map([], capacity=0)
  for entry in cpds {
    out.set(entry.0, entry.1)
  }
  out
}

///| Build the Bayesian network of the conditional probability distributions.
fn build_bbn_of(
  cpds : Map[String, NodeCpd],
  state_labels : Map[String, Array[String]],
  order : Array[String],
) -> @ebaybbn.BBN {
  let conds = Array(capacity=0)
  for node in order {
    if !cpds.contains(node) {
      continue
    }
    let cpd = cpds.get(node).unwrap()
    conds.push((node, conditionals_of(cpd, state_labels)))
  }
  @ebaybbn.build_bbn_from_conditionals(conds)
}

///| The marginal probabilities of every node of the network.
pub fn InferenceEngine::marginals(
  self : InferenceEngine,
) -> Result[Marginals, InferenceError] {
  self.query(Map([], capacity=0))
}

///| Query the network for the marginals given some observations.
///
///| The observations map a node of the network to the observed state.
pub fn InferenceEngine::query(
  self : InferenceEngine,
  observations : Map[String, @data.Value],
) -> Result[Marginals, InferenceError] {
  let evidence = Map([], capacity=0)
  for entry in observations {
    if !self.cpds.contains(entry.0) {
      return Err(UnknownNode(entry.0))
    }
    evidence.set(entry.0, @data.Value::Str(@network.state_label(entry.1)))
  }
  let results = match self.bbn.query(evidence) {
    Ok(r) => r
    Err(e) => return Err(Bbn(e))
  }
  let out = Map([], capacity=0)
  for node in self.order {
    if !self.cpds.contains(node) {
      continue
    }
    let states = Map([], capacity=0)
    let labels = self.state_labels.get(node).unwrap_or([])
    let domain = self.bbn.domain_of(node)
    let marginals = match results.get(node) {
      Some(m) => m
      None => Map([], capacity=0)
    }
    for i = 0; i < domain.length(); i = i + 1 {
      match marginals.get(domain[i].key()) {
        Some(p) => {
          let label = if i < labels.length() {
            labels[i]
          } else {
            domain[i].as_str()
          }
          states.set(label, p)
        }
        None => ()
      }
    }
    out.set(node, states)
  }
  // the detached nodes keep the marginals of the network before the
  // intervention
  match self.baseline_marginals {
    Some(baseline) => {
      for node in self.detached_cpds.keys() {
        match baseline.get(node) {
          Some(marginals) => out.set(node, marginals)
          None => ()
        }
      }
    }
    None => ()
  }
  Ok(out)
}

///| Query the network for the marginals given several observations.
pub fn InferenceEngine::query_many(
  self : InferenceEngine,
  observations : Array[Map[String, @data.Value]],
) -> Result[Array[Marginals], InferenceError] {
  let out = Array(capacity=0)
  for observation in observations {
    let marginals = match self.query(observation) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    out.push(marginals)
  }
  Ok(out)
}

///| True when the node is a parent of another node of the network.
fn has_child(
  cpds : Map[String, NodeCpd],
  node : String,
) -> Bool {
  for entry in cpds {
    for parent in entry.1.parents() {
      if parent == node {
        return true
      }
    }
  }
  false
}

///| Make an intervention on the network.
///
///| The state of the node is set to one and the probability of every other
///| state is set to zero.
pub fn InferenceEngine::do_intervention(
  self : InferenceEngine,
  node : String,
  state : @data.Value,
) -> Result[InferenceEngine, InferenceError] {
  if !self.cpds.contains(node) {
    return Err(UnknownNode(node))
  }
  let distribution = Map([], capacity=0)
  match state {
    @data.Value::Int(_) | @data.Value::Int64(_) | @data.Value::Bool(_) => {
      let values = self.state_values.get(node).unwrap_or([])
      for value in values {
        distribution.set(@network.state_label(value), 0.0)
      }
      for value in values {
        if python_equals(value, state) {
          distribution.set(@network.state_label(value), 1.0)
        }
      }
    }
    _ => {
      distribution.set(@network.state_label(state), 1.0)
    }
  }
  self.do_intervention_with(node, distribution)
}

///| Compare two states the way Python compares them.
///
///| Python considers `True` equal to `1` and `False` equal to `0`.
fn python_equals(a : @data.Value, b : @data.Value) -> Bool {
  match (a, b) {
    (Bool(x), Bool(y)) => x == y
    (Bool(x), Int(y)) => (if x { y == 1 } else { y == 0 })
    (Int(x), Bool(y)) => (if y { x == 1 } else { x == 0 })
    _ => a.equal(b)
  }
}

///| Make an intervention on the network with a distribution over the states.
///
///| The distribution maps the label of a state to its probability.
pub fn InferenceEngine::do_intervention_with(
  self : InferenceEngine,
  node : String,
  distribution : Map[String, Double],
) -> Result[InferenceEngine, InferenceError] {
  if !self.cpds.contains(node) {
    return Err(UnknownNode(node))
  }
  if !has_child(self.cpds, node) {
    return Err(Isolate(node))
  }
  let mut total = 0.0
  for entry in distribution {
    total = total + entry.1
  }
  if (total - 1.0).abs() > 1.0e-9 {
    return Err(CpdDoesNotSumToOne)
  }
  for entry in distribution {
    if entry.1 > 1.0 || entry.1 < 0.0 {
      return Err(CpdOutOfRange)
    }
  }
  let original = self.cpds_original.get(node).unwrap()
  if distribution.keys().count() != original.states().length() {
    return Err(
      CpdStatesMismatch(
        "expected " +
        join_names(original.states().iter()) +
        ", found " +
        join_names(distribution.keys()),
      ),
    )
  }
  for label in original.states() {
    if !distribution.contains(label) {
      return Err(
        CpdStatesMismatch(
          "expected " +
          join_names(original.states().iter()) +
          ", found " +
          join_names(distribution.keys()),
        ),
      )
    }
  }
  // the baseline marginals are the marginals of the network before the first
  // intervention
  let baseline = match self.baseline_marginals {
    Some(b) => b
    None => {
      let marginals = match self.query(Map([], capacity=0)) {
        Ok(m) => m
        Err(e) => return Err(e)
      }
      marginals
    }
  }
  // the intervened node has no parents any more
  let values = Array(capacity=0)
  for label in original.states() {
    values.push(distribution.get(label).unwrap_or(0.0))
  }
  let cpds = Map([], capacity=0)
  for entry in self.cpds {
    cpds.set(entry.0, entry.1)
  }
  cpds.set(
    node,
    NodeCpd::new(node, original.states(), [], [], values),
  )
  // the nodes that are not connected to the intervened node are detached
  let detached = Map([], capacity=0)
  for entry in self.detached_cpds {
    detached.set(entry.0, entry.1)
  }
  let components = weakly_connected_components(cpds)
  for node in self.order {
    if !cpds.contains(node) {
      continue
    }
    let mut connected = false
    for component in components {
      if component.contains(node) {
        connected = true
      }
    }
    if !connected {
      detached.set(node, cpds.get(node).unwrap())
      cpds.remove(node)
    }
  }
  let bbn = build_bbn_of(cpds, self.state_labels, self.order)
  Ok({
    cpds,
    cpds_original: self.cpds_original,
    detached_cpds: detached,
    baseline_marginals: Some(baseline),
    bbn,
    state_labels: self.state_labels,
    state_values: self.state_values,
    order: self.order,
  })
}

///| Reset the interventions that were applied to a node.
pub fn InferenceEngine::reset_do(
  self : InferenceEngine,
  node : String,
) -> Result[InferenceEngine, InferenceError] {
  if !self.cpds_original.contains(node) {
    return Err(UnknownNode(node))
  }
  let cpds = Map([], capacity=0)
  for entry in self.cpds {
    cpds.set(entry.0, entry.1)
  }
  cpds.set(node, self.cpds_original.get(node).unwrap())
  for entry in self.detached_cpds {
    cpds.set(entry.0, entry.1)
  }
  let bbn = build_bbn_of(cpds, self.state_labels, self.order)
  Ok({
    cpds,
    cpds_original: self.cpds_original,
    detached_cpds: Map([], capacity=0),
    baseline_marginals: self.baseline_marginals,
    bbn,
    state_labels: self.state_labels,
    state_values: self.state_values,
    order: self.order,
  })
}

///| The weakly connected components of the graph of the conditional
///| probability distributions.
fn weakly_connected_components(
  cpds : Map[String, NodeCpd],
) -> Array[Array[String]] {
  let visited = Map([], capacity=0)
  let components = Array(capacity=0)
  for entry in cpds {
    let start = entry.0
    if visited.contains(start) {
      continue
    }
    let component = Array(capacity=0)
    let stack = Array(capacity=0)
    stack.push(start)
    visited.set(start, true)
    while stack.length() > 0 {
      let current = stack.pop().unwrap()
      component.push(current)
      let neighbours = Array(capacity=0)
      match cpds.get(current) {
        Some(cpd) => {
          for parent in cpd.parents() {
            neighbours.push(parent)
          }
        }
        None => ()
      }
      for entry in cpds {
        if entry.1.parents().contains(current) {
          neighbours.push(entry.0)
        }
      }
      for neighbour in neighbours {
        if !visited.contains(neighbour) {
          visited.set(neighbour, true)
          stack.push(neighbour)
        }
      }
    }
    components.push(component)
  }
  components
}
