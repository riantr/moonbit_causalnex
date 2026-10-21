///| The parameter estimators of pgmpy.
///
///| The port of `pgmpy/estimators/MLE.py` and
///| `pgmpy/estimators/BayesianEstimator.py`. Both estimators count the states
///| of a node for every configuration of its parents and normalise the
///| resulting table; the Bayesian estimator adds pseudo counts first.

///| The index of a state in the list of the labels of a variable.
///
///| The labels of the states are the string representation of the index, so
///| the data of the estimators holds the index of the state of every cell.
pub fn index_of_label(labels : Array[String], value : @data.Value) -> Int {
  let text = match value {
    @data.Value::Int(i) => i.to_string()
    @data.Value::Int64(i) => i.to_string()
    @data.Value::Str(s) => s
    _ => value.to_repr()
  }
  for i = 0; i < labels.length(); i = i + 1 {
    if labels[i] == text {
      return i
    }
  }
  -1
}

///| The labels of the states of a variable.
fn labels_of(
  state_names : Map[String, Array[String]],
  variable : String,
) -> Array[String] {
  state_names.get(variable).unwrap_or([])
}

///| The counts of the states of a node for every configuration of its parents.
///
///| The counts are row major: `counts[state * n_cols + column]`.
fn state_counts(
  node : String,
  parents : Array[String],
  data : @data.DataFrame,
  state_names : Map[String, Array[String]],
) -> (Array[Double], Int, Array[Int]) {
  let node_labels = labels_of(state_names, node)
  let node_card = node_labels.length()
  let parent_cards = Array(capacity=0)
  for p in parents {
    parent_cards.push(labels_of(state_names, p).length())
  }
  let mut n_cols = 1
  for c in parent_cards {
    n_cols = n_cols * c
  }
  let counts = @util.filled(node_card * n_cols, 0.0)
  let node_column = data.get_column(node)
  let parent_columns = Array(capacity=0)
  for p in parents {
    parent_columns.push(data.get_column(p))
  }
  // the stride of every parent, the last parent varies fastest
  let strides = @util.filled(parents.length(), 0)
  let mut stride = 1
  let mut k = parents.length() - 1
  while k >= 0 {
    strides[k] = stride
    stride = stride * parent_cards[k]
    k = k - 1
  }
  for row = 0; row < data.n_rows(); row = row + 1 {
    let state = index_of_label(node_labels, node_column.get(row))
    if state < 0 {
      continue
    }
    let mut column = 0
    for k = 0; k < parents.length(); k = k + 1 {
      let parent_state = index_of_label(
        labels_of(state_names, parents[k]),
        parent_columns[k].get(row),
      )
      if parent_state < 0 {
        continue
      }
      column = column + parent_state * strides[k]
    }
    counts[state * n_cols + column] = counts[state * n_cols + column] + 1.0
  }
  (counts, node_card, parent_cards)
}

///| Estimate the CPD of a node with the maximum likelihood estimator.
///
///| A configuration of the parents that never occurs is filled with a uniform
///| distribution, exactly like pgmpy does.
pub fn estimate_cpd_mle(
  node : String,
  parents : Array[String],
  data : @data.DataFrame,
  state_names : Map[String, Array[String]],
) -> TabularCPD {
  let (counts, node_card, parent_cards) = state_counts(
    node,
    parents,
    data,
    state_names,
  )
  let n_cols = TabularCPD::new(
    node,
    node_card,
    counts,
    parents,
    parent_cards,
    state_names,
  ).n_cols()
  // a column without any observation is filled uniformly
  for c = 0; c < n_cols; c = c + 1 {
    let mut empty = true
    for s = 0; s < node_card; s = s + 1 {
      if counts[s * n_cols + c] != 0.0 {
        empty = false
      }
    }
    if empty {
      for s = 0; s < node_card; s = s + 1 {
        counts[s * n_cols + c] = 1.0
      }
    }
  }
  let cpd = TabularCPD::new(
    node,
    node_card,
    counts,
    parents,
    parent_cards,
    state_names,
  )
  cpd.normalize()
  cpd
}

///| Estimate the CPD of a node with the Bayesian parameter estimator.
///
///| The `BDeu` prior uses the pseudo count
///| `equivalent_sample_size / (node_cardinality * prod(parents_cardinalities))`
///| for every cell, the `K2` prior uses one.
pub fn estimate_cpd_bayesian(
  node : String,
  parents : Array[String],
  data : @data.DataFrame,
  state_names : Map[String, Array[String]],
  bayes_prior : String,
  equivalent_sample_size : Double,
) -> TabularCPD {
  let (counts, node_card, parent_cards) = state_counts(
    node,
    parents,
    data,
    state_names,
  )
  let mut pseudo = 1.0
  if bayes_prior == "BDeu" {
    let mut parent_product = 1.0
    for c in parent_cards {
      parent_product = parent_product * c.to_double()
    }
    pseudo = equivalent_sample_size / (node_card.to_double() * parent_product)
  }
  for i = 0; i < counts.length(); i = i + 1 {
    counts[i] = counts[i] + pseudo
  }
  let cpd = TabularCPD::new(
    node,
    node_card,
    counts,
    parents,
    parent_cards,
    state_names,
  )
  cpd.normalize()
  cpd
}
