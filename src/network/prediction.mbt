///| The predictions of the Bayesian network.
///
///| The port of `predict` and `predict_probability` of
///| `causalnex/network/network.py`. When every parent of the node is part of
///| the data the conditional probability distribution of the node is read
///| directly, otherwise the marginals of the network are computed with a
///| variable elimination.

///| A factor of the variable elimination: a table over a set of variables.
///
///| The values are stored with the first variable varying fastest.
priv struct VeFactor {
  variables : Array[String]
  cards : Array[Int]
  values : Array[Double]
}

///| The index of a name in a list.
fn index_of(names : Array[String], name : String) -> Int {
  for i = 0; i < names.length(); i = i + 1 {
    if names[i] == name {
      return i
    }
  }
  -1
}

///| The product of the cardinalities.
fn ve_size(cards : Array[Int]) -> Int {
  let mut total = 1
  for c in cards {
    total = total * c
  }
  total
}

///| The index of an assignment in a factor.
fn ve_index(cards : Array[Int], assignment : Array[Int]) -> Int {
  let mut index = 0
  let mut stride = 1
  for i = 0; i < cards.length(); i = i + 1 {
    index = index + assignment[i] * stride
    stride = stride * cards[i]
  }
  index
}

///| The assignment of the index of a factor.
fn ve_assignment(cards : Array[Int], index : Int) -> Array[Int] {
  let out = Array(capacity=0)
  let mut rest = index
  for c in cards {
    out.push(rest % c)
    rest = rest / c
  }
  out
}

///| The assignment of the variables of a subset.
fn ve_project(
  assignment : Array[Int],
  variables : Array[String],
  subset : Array[String],
) -> Array[Int] {
  let out = Array(capacity=0)
  for v in subset {
    out.push(assignment[index_of(variables, v)])
  }
  out
}

///| The product of two factors.
fn ve_multiply(a : VeFactor, b : VeFactor) -> VeFactor {
  let variables = a.variables.copy()
  let cards = a.cards.copy()
  for i = 0; i < b.variables.length(); i = i + 1 {
    if !variables.contains(b.variables[i]) {
      variables.push(b.variables[i])
      cards.push(b.cards[i])
    }
  }
  let total = ve_size(cards)
  let values = @util.filled(total, 0.0)
  for idx = 0; idx < total; idx = idx + 1 {
    let assignment = ve_assignment(cards, idx)
    let a_assignment = ve_project(assignment, variables, a.variables)
    let b_assignment = ve_project(assignment, variables, b.variables)
    values[idx] =
      a.values[ve_index(a.cards, a_assignment)] *
      b.values[ve_index(b.cards, b_assignment)]
  }
  { variables, cards, values }
}

///| The factor of a variable summed out.
fn ve_sum_out(f : VeFactor, variable : String) -> VeFactor {
  let pos = index_of(f.variables, variable)
  if pos < 0 {
    return f
  }
  let variables = Array(capacity=0)
  let cards = Array(capacity=0)
  for i = 0; i < f.variables.length(); i = i + 1 {
    if i != pos {
      variables.push(f.variables[i])
      cards.push(f.cards[i])
    }
  }
  let total = ve_size(cards)
  let values = @util.filled(total, 0.0)
  for idx = 0; idx < f.values.length(); idx = idx + 1 {
    let assignment = ve_assignment(f.cards, idx)
    let new_assignment = Array(capacity=0)
    for i = 0; i < assignment.length(); i = i + 1 {
      if i != pos {
        new_assignment.push(assignment[i])
      }
    }
    let new_index = ve_index(cards, new_assignment)
    values[new_index] = values[new_index] + f.values[idx]
  }
  { variables, cards, values }
}

///| The factor of a conditional probability distribution.
fn cpd_factor(cpd : @cpd.TabularCPD) -> VeFactor {
  let variables = Array(capacity=0)
  variables.push(cpd.variable())
  for p in cpd.evidence() {
    variables.push(p)
  }
  let cards = Array(capacity=0)
  cards.push(cpd.variable_card)
  for c in cpd.evidence_card() {
    cards.push(c)
  }
  let total = ve_size(cards)
  let values = @util.filled(total, 0.0)
  for idx = 0; idx < total; idx = idx + 1 {
    let assignment = ve_assignment(cards, idx)
    let parent_states = Array(capacity=0)
    for i = 1; i < assignment.length(); i = i + 1 {
      parent_states.push(assignment[i])
    }
    values[idx] = cpd.get(assignment[0], cpd.column_index(parent_states))
  }
  { variables, cards, values }
}

///| The factor of an observed variable.
fn evidence_factor(variable : String, card : Int, state : Int) -> VeFactor {
  let values = @util.filled(card, 0.0)
  values[state] = 1.0
  { variables: [variable], cards: [card], values }
}

///| True when every parent of a conditional probability distribution is
///| observed.
fn all_parents_observed(
  cpd : @cpd.TabularCPD,
  evidence : Map[String, Int],
) -> Bool {
  for parent in cpd.evidence() {
    if !evidence.contains(parent) {
      return false
    }
  }
  true
}

///| The marginal distribution of a node given the evidence.
///
///| The evidence maps a variable to the index of its observed state.
///
///| The conditioning follows the `VariableElimination` of pgmpy: the
///| conditional probability distribution of an observed node is replaced by
///| the slice of the observed state, and that slice is dropped when all the
///| parents of the node are observed as well. The slice is then a constant
///| which does not change the normalised distribution.
fn marginal_of_node(
  cpds : Map[String, @cpd.TabularCPD],
  node : String,
  evidence : Map[String, Int],
) -> Array[Double] {
  let mut product = VeFactor::{ variables: [], cards: [], values: [1.0] }
  for name in cpds.keys() {
    let cpd = cpds.get(name).unwrap()
    if evidence.contains(name) && all_parents_observed(cpd, evidence) {
      continue
    }
    product = ve_multiply(product, cpd_factor(cpd))
  }
  for entry in evidence {
    let cpd = match cpds.get(entry.0) {
      Some(c) => c
      None => continue
    }
    let card = if entry.0 == cpd.variable() {
      cpd.variable_card
    } else {
      cpd.evidence_card()[index_of(cpd.evidence(), entry.0)]
    }
    product = ve_multiply(
      product,
      evidence_factor(entry.0, card, entry.1),
    )
  }
  for v in product.variables.copy() {
    if v != node {
      product = ve_sum_out(product, v)
    }
  }
  let mut total = 0.0
  for v in product.values {
    total = total + v
  }
  let out = Array(capacity=product.values.length())
  for i = 0; i < product.values.length(); i = i + 1 {
    out.push(if total != 0.0 { product.values[i] / total } else { 0.0 })
  }
  out
}

///| The index of the state with the highest probability.
fn argmax(values : Array[Double]) -> Int {
  let mut best = 0
  for i = 1; i < values.length(); i = i + 1 {
    if values[i] > values[best] {
      best = i
    }
  }
  best
}

///| The index of the state of a node in the data.
fn state_index_of(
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

///| Predict the state of a node based on some input data.
pub fn BayesianNetwork::predict(
  self : BayesianNetwork,
  data : @data.DataFrame,
  node : String,
) -> Result[@data.DataFrame, BayesianNetworkError] {
  if !self.structure.has_node(node) {
    return Err(UnknownNode(node))
  }
  let states = self.states_of(node)
  let parents = self.parents(node)
  let mut complete = true
  for parent in parents {
    if !data.has_column(parent) {
      complete = false
    }
  }
  let predictions = Array(capacity=0)
  for r = 0; r < data.n_rows(); r = r + 1 {
    let probabilities = if complete {
      let cpd = match self.cpds.get(node) {
        Some(c) => c
        None => return Err(UnknownNode(node))
      }
      let parent_states = Array(capacity=0)
      for parent in parents {
        parent_states.push(
          state_index_of(
            self.states_of(parent),
            data.get_column(parent).get(r),
          ),
        )
      }
      let column = cpd.column_index(parent_states)
      let values = Array(capacity=0)
      for s = 0; s < cpd.variable_card; s = s + 1 {
        values.push(cpd.get(s, column))
      }
      values
    } else {
      let evidence = Map([], capacity=0)
      for column in data.columns() {
        if !self.structure.has_node(column) || column == node {
          continue
        }
        evidence.set(
          column,
          state_index_of(
            self.states_of(column),
            data.get_column(column).get(r),
          ),
        )
      }
      marginal_of_node(self.cpds, node, evidence)
    }
    predictions.push(states[argmax(probabilities)])
  }
  let column = Array(capacity=0)
  for p in predictions {
    column.push(p)
  }
  let columns = Map([], capacity=0)
  columns.set(node + "_prediction", column)
  Ok(@data.DataFrame::from_columns(columns))
}

///| Predict the probability of every state of a node based on some input
///| data.
pub fn BayesianNetwork::predict_probability(
  self : BayesianNetwork,
  data : @data.DataFrame,
  node : String,
) -> Result[@data.DataFrame, BayesianNetworkError] {
  if !self.structure.has_node(node) {
    return Err(UnknownNode(node))
  }
  let states = self.states_of(node)
  let parents = self.parents(node)
  let mut complete = true
  for parent in parents {
    if !data.has_column(parent) {
      complete = false
    }
  }
  let columns = Map([], capacity=0)
  for s = 0; s < states.length(); s = s + 1 {
    columns.set(node + "_" + state_label(states[s]), Array(capacity=0))
  }
  for r = 0; r < data.n_rows(); r = r + 1 {
    let probabilities = if complete {
      let cpd = match self.cpds.get(node) {
        Some(c) => c
        None => return Err(UnknownNode(node))
      }
      let parent_states = Array(capacity=0)
      for parent in parents {
        parent_states.push(
          state_index_of(
            self.states_of(parent),
            data.get_column(parent).get(r),
          ),
        )
      }
      let column = cpd.column_index(parent_states)
      let values = Array(capacity=0)
      for s = 0; s < cpd.variable_card; s = s + 1 {
        values.push(cpd.get(s, column))
      }
      values
    } else {
      let evidence = Map([], capacity=0)
      for column in data.columns() {
        if !self.structure.has_node(column) || column == node {
          continue
        }
        evidence.set(
          column,
          state_index_of(
            self.states_of(column),
            data.get_column(column).get(r),
          ),
        )
      }
      marginal_of_node(self.cpds, node, evidence)
    }
    for s = 0; s < states.length(); s = s + 1 {
      let name = node + "_" + state_label(states[s])
      let column = columns.get(name).unwrap()
      column.push(@data.Value::Float(probabilities[s]))
    }
  }
  Ok(@data.DataFrame::from_columns(columns))
}
