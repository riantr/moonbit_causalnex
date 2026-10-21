///| The port of `tests/test_inference.py`.
///
///| The observations of the Python original are a dictionary, a list of
///| dictionaries or `None`; the MoonBit port has a separate function for the
///| list of observations (`query_many`) and the type system rejects the
///| values that are neither.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit {
  let d = if a > b { a - b } else { b - a }
  if d > tol {
    abort(
      "actual=" + a.to_string() + " expected=" + b.to_string() + " diff=" +
      d.to_string() + " tol=" + tol.to_string(),
    )
  }
}

///| The network of the training data with the states and the conditional
///| probability distributions of the integer index data.
fn idx_bn() -> @network.BayesianNetwork {
  let bn = @network.BayesianNetwork::new(@network.train_model()).unwrap()
  let bn = bn.fit_node_states(@network.train_data_idx()).unwrap()
  bn.fit_cpds(
    @network.train_data_idx(),
    "MaximumLikelihoodEstimator",
    "",
    0.0,
  ).unwrap()
}

///| The network of the training data with the states and the conditional
///| probability distributions of the discrete data.
fn discrete_bn() -> @network.BayesianNetwork {
  let bn = @network.BayesianNetwork::new(@network.train_model()).unwrap()
  bn.fit_node_states_and_cpds(
    @network.train_data_discrete(),
    "MaximumLikelihoodEstimator",
    "",
    0.0,
  ).unwrap()
}

///| The probability of a state of a node.
fn probability(
  marginals : @inference.Marginals,
  node : String,
  state : String,
) -> Double {
  marginals.get(node).unwrap().get(state).unwrap_or(0.0)
}

///| The expected marginals of the training data, in the order of the states.
fn expected_marginals() -> Map[String, Array[Double]] {
  @network.train_data_marginals()
}

test "create inference from bn" {
  let bn = idx_bn()
  let _ = @inference.InferenceEngine::new(bn).unwrap()
}

test "create inference with bad variable names fails" {
  let bn = @network.BayesianNetwork::new(@inference.bad_name_model()).unwrap()
  let bn = bn.fit_node_states(@inference.bad_name_data()).unwrap()
  let bn = bn.fit_cpds(
    @inference.bad_name_data(),
    "MaximumLikelihoodEstimator",
    "",
    0.0,
  ).unwrap()
  match @inference.InferenceEngine::new(bn) {
    Err(@inference.InvalidVariableName(nodes)) => {
      assert_eq(nodes, ["$a"])
    }
    _ => assert_true(false)
  }
}

test "invalid observations" {
  // the type system of MoonBit only accepts a map of observations, the
  // `TypeError` of the Python original cannot happen
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let observations = Map([], capacity=0)
  observations.set("unknown", @data.Value::Int(0))
  match ie.query(observations) {
    Err(@inference.UnknownNode(node)) => assert_eq(node, "unknown")
    _ => assert_true(false)
  }
}

test "empty query returns marginals" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  let expected = expected_marginals()
  for node in ["a", "b", "c", "d", "e"] {
    let states = dist.get(node).unwrap()
    let values = expected.get(node).unwrap()
    for i = 0; i < values.length(); i = i + 1 {
      let label = i.to_string()
      assert_close(states.get(label).unwrap_or(0.0), values[i], 0.05)
    }
  }
}

test "observations affect marginals" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let m1 = ie.query(Map([], capacity=0)).unwrap()
  let observations = Map([], capacity=0)
  observations.set("d", @data.Value::Int(1))
  let m2 = ie.query(observations).unwrap()
  assert_close(probability(m2, "d", "0"), 0.0, 1.0e-9)
  assert_close(probability(m2, "d", "1"), 1.0, 1.0e-9)
  let b1 = probability(m1, "b", "1")
  let b2 = probability(m2, "b", "1")
  assert_true((b1 - b2).abs() > 0.01)
}

test "observations does not affect marginals of independent nodes" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let m1 = ie.query(Map([], capacity=0)).unwrap()
  let observations = Map([], capacity=0)
  observations.set("d", @data.Value::Int(1))
  let m2 = ie.query(observations).unwrap()
  assert_close(probability(m2, "d", "0"), 0.0, 1.0e-9)
  assert_close(probability(m2, "d", "1"), 1.0, 1.0e-9)
  assert_close(probability(m2, "e", "1"), probability(m1, "e", "1"), 0.05)
}

test "do sets state probability to one" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let ie = ie.do_intervention("d", @data.Value::Int(1)).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, "d", "1"), 1.0, 1.0e-9)
}

test "do on node with no effects not allowed" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  match ie.do_intervention("a", @data.Value::Int(1)) {
    Err(@inference.Isolate(node)) => assert_eq(node, "a")
    _ => assert_true(false)
  }
}

test "do sets other state probabilitys to zero" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let ie = ie.do_intervention("d", @data.Value::Int(1)).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, "d", "0"), 0.0, 1.0e-9)
}

test "do accepts all state probabilities" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("0", 0.7)
  distribution.set("1", 0.3)
  let ie = ie.do_intervention_with("d", distribution).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, "d", "0"), 0.7, 1.0e-9)
  assert_close(probability(dist, "d", "1"), 0.3, 1.0e-9)
}

test "do expects all state probabilities sum to one" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("0", 0.7)
  distribution.set("1", 0.4)
  match ie.do_intervention_with("d", distribution) {
    Err(@inference.CpdDoesNotSumToOne) => ()
    _ => assert_true(false)
  }
}

test "do expects all state probabilities within 0 and 1" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("0", -1.0)
  distribution.set("1", 2.0)
  match ie.do_intervention_with("d", distribution) {
    Err(@inference.CpdOutOfRange) => ()
    _ => assert_true(false)
  }
}

test "do expects all states have a probability" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("1", 1.0)
  match ie.do_intervention_with("d", distribution) {
    Err(@inference.CpdStatesMismatch(_)) => ()
    _ => assert_true(false)
  }
}

test "do prevents new states being added" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("0", 0.7)
  distribution.set("1", 0.3)
  distribution.set("2", 0.0)
  match ie.do_intervention_with("d", distribution) {
    Err(@inference.CpdStatesMismatch(_)) => ()
    _ => assert_true(false)
  }
}

test "do reflected in query" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let observations = Map([], capacity=0)
  observations.set("a", @data.Value::Int(1))
  let before = ie.query(observations).unwrap()
  assert_true(probability(before, "d", "1") != 1.0)
  let ie = ie.do_intervention("d", @data.Value::Int(1)).unwrap()
  let after = ie.query(observations).unwrap()
  assert_close(probability(after, "d", "1"), 1.0, 1.0e-9)
}

test "reset do sets probabilities back to initial state" {
  let ie = @inference.InferenceEngine::new(idx_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("0", 0.7)
  distribution.set("1", 0.3)
  let ie = ie.do_intervention_with("d", distribution).unwrap()
  let ie = ie.reset_do("d").unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  let expected = expected_marginals()
  let values = expected.get("d").unwrap()
  assert_close(probability(dist, "d", "0"), values[0], 1.0e-9)
  assert_close(probability(dist, "d", "1"), values[1], 1.0e-9)
}

test "query when cpds not fit" {
  let bn = @network.BayesianNetwork::new(@network.train_model()).unwrap()
  let bn = bn.fit_node_states(@network.train_data_discrete()).unwrap()
  match @inference.InferenceEngine::new(bn) {
    Err(@inference.NoCpds) => ()
    _ => assert_true(false)
  }
}

test "empty query returns marginals of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  let expected = expected_marginals()
  let labels = {
    "a": ["a", "b", "c", "d"],
    "b": ["x", "y", "z"],
    "c": ["0", "1", "2", "3", "4"],
    "d": ["False", "True"],
    "e": ["False", "True"],
  }
  for node in ["a", "b", "c", "d", "e"] {
    let states = dist.get(node).unwrap()
    let values = expected.get(node).unwrap()
    let names = labels.get(node).unwrap()
    for i = 0; i < values.length(); i = i + 1 {
      assert_close(states.get(names[i]).unwrap_or(0.0), values[i], 0.05)
    }
  }
}

test "observations affect marginals of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let m1 = ie.query(Map([], capacity=0)).unwrap()
  let observations = Map([], capacity=0)
  observations.set("d", @data.Value::Bool(true))
  let m2 = ie.query(observations).unwrap()
  assert_close(probability(m2, "d", "False"), 0.0, 1.0e-9)
  assert_close(probability(m2, "d", "True"), 1.0, 1.0e-9)
  let b1 = probability(m1, "b", "x")
  let b2 = probability(m2, "b", "x")
  assert_true((b1 - b2).abs() > 0.05)
}

test "observations does not affect marginals of independent nodes of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let m1 = ie.query(Map([], capacity=0)).unwrap()
  let observations = Map([], capacity=0)
  observations.set("d", @data.Value::Bool(true))
  let m2 = ie.query(observations).unwrap()
  assert_close(probability(m2, "d", "False"), 0.0, 1.0e-9)
  assert_close(probability(m2, "d", "True"), 1.0, 1.0e-9)
  assert_close(probability(m2, "e", "True"), probability(m1, "e", "True"), 0.05)
}

test "do sets state probability to one of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let ie = ie.do_intervention("d", @data.Value::Bool(true)).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, "d", "True"), 1.0, 1.0e-9)
}

test "do on node with no effects not allowed of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  match ie.do_intervention("a", @data.Value::Str("b")) {
    Err(@inference.Isolate(node)) => assert_eq(node, "a")
    _ => assert_true(false)
  }
}

test "do sets other state probabilitys to zero of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let ie = ie.do_intervention("d", @data.Value::Bool(true)).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, "d", "False"), 0.0, 1.0e-9)
}

test "do accepts all state probabilities of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("False", 0.7)
  distribution.set("True", 0.3)
  let ie = ie.do_intervention_with("d", distribution).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, "d", "False"), 0.7, 1.0e-9)
  assert_close(probability(dist, "d", "True"), 0.3, 1.0e-9)
}

test "do expects all state probabilities sum to one of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("False", 0.7)
  distribution.set("True", 0.4)
  match ie.do_intervention_with("d", distribution) {
    Err(@inference.CpdDoesNotSumToOne) => ()
    _ => assert_true(false)
  }
}

test "do expects all states have a probability of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("False", 1.0)
  match ie.do_intervention_with("d", distribution) {
    Err(@inference.CpdStatesMismatch(_)) => ()
    _ => assert_true(false)
  }
}

test "do prevents new states being added of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("False", 0.7)
  distribution.set("True", 0.3)
  distribution.set("other", 0.0)
  match ie.do_intervention_with("d", distribution) {
    Err(@inference.CpdStatesMismatch(_)) => ()
    _ => assert_true(false)
  }
}

test "do reflected in query of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let observations = Map([], capacity=0)
  observations.set("a", @data.Value::Str("b"))
  let before = ie.query(observations).unwrap()
  assert_true(probability(before, "d", "True") != 1.0)
  let ie = ie.do_intervention("d", @data.Value::Bool(true)).unwrap()
  let after = ie.query(observations).unwrap()
  assert_close(probability(after, "d", "True"), 1.0, 1.0e-9)
}

test "reset do sets probabilities back to initial state of the discrete network" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let distribution = Map([], capacity=0)
  distribution.set("False", 0.7)
  distribution.set("True", 0.3)
  let ie = ie.do_intervention_with("d", distribution).unwrap()
  let ie = ie.reset_do("d").unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  let expected = expected_marginals()
  let values = expected.get("d").unwrap()
  assert_close(probability(dist, "d", "False"), values[0], 1.0e-9)
  assert_close(probability(dist, "d", "False"), values[0], 1.0e-9)
}

test "multi query" {
  let ie = @inference.InferenceEngine::new(discrete_bn()).unwrap()
  let first = Map([], capacity=0)
  first.set("a", @data.Value::Str("a"))
  first.set("b", @data.Value::Str("x"))
  let second = Map([], capacity=0)
  second.set("a", @data.Value::Str("c"))
  second.set("e", @data.Value::Bool(false))
  let third = Map([], capacity=0)
  third.set("b", @data.Value::Str("x"))
  let results = ie.query_many([first, second, third]).unwrap()
  assert_eq(results.length(), 3)
  assert_close(probability(results[0], "a", "a"), 1.0, 1.0e-9)
  assert_close(probability(results[1], "e", "False"), 1.0, 1.0e-9)
  assert_close(probability(results[2], "b", "x"), 1.0, 1.0e-9)
  let single_0 = ie.query(first).unwrap()
  let single_1 = ie.query(second).unwrap()
  let single_2 = ie.query(third).unwrap()
  assert_eq(single_0.get("a").unwrap().get("a").unwrap(), 1.0)
  assert_eq(single_1.get("e").unwrap().get("False").unwrap(), 1.0)
  assert_eq(single_2.get("b").unwrap().get("x").unwrap(), 1.0)
}

test "query after do intervention has split graph" {
  // chain network: a → b → c → d → e
  //
  // test 1.
  // - do intervention on node c generates 2 graphs (a → b) and (c → d → e)
  // - assert the query can be run
  // - assert rest_do works
  let ie = @inference.InferenceEngine::new(@inference.chain_network()).unwrap()
  let original = ie.query(Map([], capacity=0)).unwrap()
  let intervened = "c"
  let distribution = Map([], capacity=0)
  distribution.set("0", 1.0)
  distribution.set("1", 0.0)
  let ie = ie.do_intervention_with(intervened, distribution).unwrap()
  // assert the intervention node has indeed the right state
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, intervened, "0"), 1.0, 1.0e-9)
  assert_close(probability(dist, intervened, "1"), 0.0, 1.0e-9)
  // assert the upstream nodes have the default marginals (no info
  // propagates in the upstream graph)
  assert_close(probability(dist, "a", "0"), probability(original, "a", "0"), 1.0e-9)
  assert_close(probability(dist, "a", "1"), probability(original, "a", "1"), 1.0e-9)
  assert_close(probability(dist, "b", "0"), probability(original, "b", "0"), 1.0e-9)
  assert_close(probability(dist, "b", "1"), probability(original, "b", "1"), 1.0e-9)
  let ie = ie.reset_do(intervened).unwrap()
  let reset = ie.query(Map([], capacity=0)).unwrap()
  for node in ["a", "b", "c", "d", "e"] {
    for state in ["0", "1"] {
      assert_close(
        probability(reset, node, state),
        probability(original, node, state),
        1.0e-9,
      )
    }
  }
  // repeating above tests intervening on b, so that there is one single
  // isolate
  let var_b = "b"
  let distribution_b = Map([], capacity=0)
  distribution_b.set("0", 1.0)
  distribution_b.set("1", 0.0)
  let ie = ie.do_intervention_with(var_b, distribution_b).unwrap()
  let dist = ie.query(Map([], capacity=0)).unwrap()
  assert_close(probability(dist, var_b, "0"), 1.0, 1.0e-9)
  assert_close(probability(dist, var_b, "1"), 0.0, 1.0e-9)
  assert_close(probability(dist, "a", "0"), probability(original, "a", "0"), 1.0e-9)
  assert_close(probability(dist, "a", "1"), probability(original, "a", "1"), 1.0e-9)
  let ie = ie.reset_do(var_b).unwrap()
  let reset = ie.query(Map([], capacity=0)).unwrap()
  for node in ["a", "b", "c", "d", "e"] {
    for state in ["0", "1"] {
      assert_close(
        probability(reset, node, state),
        probability(original, node, state),
        1.0e-9,
      )
    }
  }
}
