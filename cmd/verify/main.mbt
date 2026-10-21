///| cmd/verify -- the MoonBit side of the cross-language verification harness.
///
///| Prints the same canonical `key=value` lines as verify/reference.py, so that
///| verify/compare.py can diff the two implementations directly.
///
///| Usage: `moon run --target native cmd/verify -- <case>`

///| The cases this executable knows about.
fn cases() -> Array[String] {
  [
    "structure_model",
    "notears_linear",
    "notears_lasso",
    "network_fit_cpds",
    "network_predict",
    "inference_query",
    "inference_intervention",
    "evaluation_roc_auc",
    "dynotears_dump",
  ]
}

///| The `train_model` fixture of the Python conftest.
fn train_model() -> @graph.StructureModel {
  @graph.StructureModel::from_edges(
    [
      ("b", "a"),
      ("b", "c"),
      ("d", "a"),
      ("d", "c"),
      ("d", "b"),
      ("e", "c"),
      ("e", "b"),
    ],
    @graph.EdgeOrigin::Unknown,
  )
}

///| The deterministic linear SCM used by the notears cases.
///
///| `a` is the exogenous variable, `b = 1.5 * a + noise` and
///| `c = -0.8 * b + noise`, with a periodic noise pattern so that both
///| implementations see bit-identical inputs.
fn numeric_frame() -> @data.DataFrame {
  let n = 60
  let a = Array(capacity=n)
  let b = Array(capacity=n)
  let c = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    let u1 = (i % 7).to_double() * 0.1 - 0.3
    let u2 = ((i % 5) - 2).to_double() * 0.1
    let u3 = ((i % 3) - 1).to_double() * 0.1
    let av = u1
    let bv = 1.5 * av + u2
    let cv = -0.8 * bv + u3
    a.push(@data.Value::Float(av))
    b.push(@data.Value::Float(bv))
    c.push(@data.Value::Float(cv))
  }
  let df = @data.DataFrame::new()
  df.assign("a", a)
  df.assign("b", b)
  df.assign("c", c)
  df
}

///| The weighted edges, sorted by source and then by target.
fn sorted_weighted_edges(
  sm : @graph.StructureModel,
) -> Array[(String, String, Double)] {
  let edges = sm.weighted_edges()
  edges.sort_by(fn(x, y) -> Int {
    if x.0 != y.0 {
      if x.0 < y.0 { -1 } else { 1 }
    } else if x.1 != y.1 {
      if x.1 < y.1 { -1 } else { 1 }
    } else {
      0
    }
  })
  edges
}

///| The network fitted on the training data, exactly as the Python reference
///| does: first the states of the nodes, then their conditional probability
///| distributions.
fn fitted_network() -> Result[@network.BayesianNetwork, String] {
  let bn = match @network.BayesianNetwork::new(@network.train_model()) {
    Ok(v) => v
    Err(e) => return Err(e.message())
  }
  let bn = match bn.fit_node_states(@network.train_data()) {
    Ok(v) => v
    Err(e) => return Err(e.message())
  }
  match bn.fit_cpds(
    @network.train_data(),
    "MaximumLikelihoodEstimator",
    "",
    0.0,
  ) {
    Ok(v) => Ok(v)
    Err(e) => Err(e.message())
  }
}

///| The inference engine of the fitted network.
fn fitted_engine() -> Result[@inference.InferenceEngine, String] {
  let bn = match fitted_network() {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  match @inference.InferenceEngine::new(bn) {
    Ok(v) => Ok(v)
    Err(e) => Err(e.message())
  }
}

///| Print the marginals of a query result, one key per node and state.
fn print_marginals(
  prefix : String,
  result : @inference.Marginals,
) -> Unit {
  for node in ["a", "b", "c", "d", "e"] {
    let marginal = match result.get(node) {
      Some(m) => m
      None => continue
    }
    let states = Array(capacity=marginal.length())
    for state in marginal.keys() {
      states.push(state)
    }
    states.sort_by(fn(a, b) -> Int { a.lexical_compare(b) })
    for state in states {
      let value = marginal.get(state).unwrap_or(0.0)
      println(
        prefix + "[" + node + "|" + state + "]=" + value.to_string(),
      )
    }
  }
}

fn case_structure_model() -> Unit {
  let sm = train_model()
  println("nodes=" + sm.nodes().join(","))
  println("n_edges=" + sm.edges().length().to_string())
  println("is_dag=" + sm.is_directed_acyclic_graph().to_string())
  println(
    "n_weak_components=" +
    sm.number_weakly_connected_components().to_string(),
  )
  println("n_parents_b=" + sm.predecessors("b").length().to_string())
  println("n_children_b=" + sm.successors("b").length().to_string())
  for e in sm.edges() {
    println("edge=" + e.0 + "->" + e.1)
  }
}

///| Print the weighted edges of a structure: the edges as exact strings and
///| the weights as numeric fields, so that the comparison can use a relaxed
///| tolerance for the weights.
fn print_weighted_edges(sm : @graph.StructureModel) -> Unit {
  let edges = sorted_weighted_edges(sm)
  println("n_edges=" + edges.length().to_string())
  for e in edges {
    println("edge=" + e.0 + "->" + e.1)
    println("weight[" + e.0 + "->" + e.1 + "]=" + e.2.to_string())
  }
}

fn case_notears_linear() -> Unit {
  let sm = match @notears.from_pandas(numeric_frame(), max_iter=50, w_threshold=0.3) {
    Ok(v) => v
    Err(e) => {
      println("error=" + e)
      return
    }
  }
  print_weighted_edges(sm)
}

fn case_notears_lasso() -> Unit {
  let sm = match @notears.from_pandas_lasso(
    numeric_frame(),
    0.1,
    max_iter=50,
    w_threshold=0.3,
  ) {
    Ok(v) => v
    Err(e) => {
      println("error=" + e)
      return
    }
  }
  print_weighted_edges(sm)
}

fn case_network_fit_cpds() -> Unit {
  let bn = match fitted_network() {
    Ok(v) => v
    Err(e) => {
      println("error=" + e)
      return
    }
  }
  let tables = bn.cpd_tables()
  for node in ["a", "b", "c", "d", "e"] {
    let table = match tables.get(node) {
      Some(t) => t
      None => {
        println("error=missing cpd for " + node)
        return
      }
    }
    let states = table.states()
    let labels = states.copy()
    labels.sort_by(fn(a, b) -> Int { a.lexical_compare(b) })
    println("node=" + node + " states=" + labels.join(","))
    for s = 0; s < states.length(); s = s + 1 {
      for c = 0; c < table.n_cols(); c = c + 1 {
        println(
          "cpd[" + node + "|" + states[s] + "|" + c.to_string() + "]=" +
          table.get(s, c).to_string(),
        )
      }
    }
  }
}

fn case_network_predict() -> Unit {
  let bn = match fitted_network() {
    Ok(v) => v
    Err(e) => {
      println("error=" + e)
      return
    }
  }
  let sample = @network.train_data().select(["b", "d", "e"]).head(10)
  let pred = match bn.predict(sample, "a") {
    Ok(v) => v
    Err(e) => {
      println("error=" + e.message())
      return
    }
  }
  let pred_columns = pred.columns()
  println("pred_columns=" + pred_columns.join(","))
  let predictions = pred.get_column(pred_columns[0]).to_values()
  for i = 0; i < predictions.length(); i = i + 1 {
    println("pred[" + i.to_string() + "]=" + predictions[i].as_str())
  }
  let prob = match bn.predict_probability(sample, "a") {
    Ok(v) => v
    Err(e) => {
      println("error=" + e.message())
      return
    }
  }
  let prob_columns = prob.columns()
  println("prob_columns=" + prob_columns.join(","))
  // The states are the labels of the node, so that the comparison does not
  // depend on the order of the columns.
  let states = bn.states_of("a")
  for i = 0; i < prob.n_rows(); i = i + 1 {
    for state in states {
      let label = @network.state_label(state)
      let value = prob.get_column("a_" + label).get(i).as_float()
      println(
        "prob[" + i.to_string() + "|" + label + "]=" + value.to_string(),
      )
    }
  }
}

fn case_inference_query() -> Unit {
  let engine = match fitted_engine() {
    Ok(v) => v
    Err(e) => {
      println("error=" + e)
      return
    }
  }
  let observations = Map([], capacity=1)
  observations.set("b", @data.Value::Str("x"))
  let result = match engine.query(observations) {
    Ok(v) => v
    Err(e) => {
      println("error=" + e.message())
      return
    }
  }
  print_marginals("marginal", result)
}

fn case_inference_intervention() -> Unit {
  let engine = match fitted_engine() {
    Ok(v) => v
    Err(e) => {
      println("error=" + e)
      return
    }
  }
  let observations = Map([], capacity=1)
  observations.set("b", @data.Value::Str("x"))
  let before = match engine.query(observations) {
    Ok(v) => v
    Err(e) => {
      println("error=" + e.message())
      return
    }
  }
  let intervened = match engine.do_intervention("d", @data.Value::Bool(true)) {
    Ok(v) => v
    Err(e) => {
      println("error=" + e.message())
      return
    }
  }
  let after = match intervened.query(observations) {
    Ok(v) => v
    Err(e) => {
      println("error=" + e.message())
      return
    }
  }
  print_marginals("before", before)
  print_marginals("after", after)
}

///| The data of the ROC case: `c` is more likely for the larger `a` and `b`.
fn roc_frame() -> @estimator.Table {
  let a_values = Array(capacity=0)
  let b_values = Array(capacity=0)
  let c_values = Array(capacity=0)
  for a in 0..<3 {
    for b in 0..<3 {
      a_values.push(a)
      b_values.push(b)
      c_values.push(0)
      for _ in 0..<(a + b + 1) {
        a_values.push(a)
        b_values.push(b)
        c_values.push(1)
      }
    }
  }
  let a_column = Array(capacity=a_values.length())
  let b_column = Array(capacity=b_values.length())
  let c_column = Array(capacity=c_values.length())
  for i in 0..<a_values.length() {
    a_column.push(@data.Value::Int(a_values[i]))
    b_column.push(@data.Value::Int(b_values[i]))
    c_column.push(@data.Value::Int(c_values[i]))
  }
  let table = @estimator.Table::new()
  table.assign("a", a_column)
  table.assign("b", b_column)
  table.assign("c", c_column)
  table
}

fn case_evaluation_roc_auc() -> Unit {
  let frame = roc_frame()
  let structure = @graph.StructureModel::from_weighted_edges(
    [("a", "c", 1.0), ("b", "c", 1.0)],
    @graph.EdgeOrigin::Unknown,
  )
  let bn = @evaluation.MiniBayesianNetwork::new(structure)
    .fit_node_states(frame)
    .fit_cpds(frame)
  let (roc, auc) = @evaluation.roc_auc(bn, frame, "c")
  println("auc=" + auc.to_string())
  for i = 0; i < roc.length(); i = i + 1 {
    println("roc_fpr[" + i.to_string() + "]=" + roc[i].0.to_string())
    println("roc_tpr[" + i.to_string() + "]=" + roc[i].1.to_string())
  }
}

///| Print the learned weights of the three `DYNOTEARS` fixtures of the
///| upstream test suite, one line per edge.
///
///| The format is `MB <fixture> <source>><target>:<weight>`, which is what
///| `verify/dynotears_fidelity.py` reads to compare the port with the Python
///| implementation.
fn case_dynotears_dump() -> Unit {
  let fixtures = [
    ("p1", @dynotears.fixture_p1_x(), @dynotears.fixture_p1_y()),
    ("p2", @dynotears.fixture_p2_x(), @dynotears.fixture_p2_y()),
    ("p3", @dynotears.fixture_p3_x(), @dynotears.fixture_p3_y()),
  ]
  for (name, x, y) in fixtures {
    let sm = match @dynotears.from_numpy_dynamic(x, y) {
      Ok(v) => v
      Err(e) => {
        println("error=" + e)
        return
      }
    }
    let edges = sm.weighted_edges()
    edges.sort_by(fn(a, b) -> Int {
      if a.0 != b.0 {
        a.0.lexical_compare(b.0)
      } else if a.1 != b.1 {
        a.1.lexical_compare(b.1)
      } else {
        0
      }
    })
    for e in edges {
      println("MB " + name + " " + e.0 + ">" + e.1 + ":" + e.2.to_string())
    }
  }
}

fn main {
  let args = @env.args()
  // On the native target `args[0]` is the executable path, so the user
  // arguments start at index 1.
  if args.length() < 2 {
    println("usage: verify <case>")
    return
  }
  let name = args[1]
  if name == "--list-cases" {
    for c in cases() {
      println(c)
    }
    return
  }
  match name {
    "structure_model" => case_structure_model()
    "notears_linear" => case_notears_linear()
    "notears_lasso" => case_notears_lasso()
    "network_fit_cpds" => case_network_fit_cpds()
    "network_predict" => case_network_predict()
    "inference_query" => case_inference_query()
    "inference_intervention" => case_inference_intervention()
    "evaluation_roc_auc" => case_evaluation_roc_auc()
    "dynotears_dump" => case_dynotears_dump()
    _ => {
      println("unknown case: " + name)
    }
  }
}
