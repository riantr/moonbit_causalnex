///| The port of `tests/test_bayesiannetwork.py`.
///
///| The tests that need the EM algorithm of `causalnex/estimator/em.py` are
///| not part of this port: the EM estimator lives in its own package.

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

///| The value of a cell of a table.
fn cell(table : Array[Array[Double]], row : Int, column : Int) -> Double {
  let values = table[row]
  values[column]
}

///| True when the list holds the value.
fn contains_value(values : Array[@data.Value], value : @data.Value) -> Bool {
  for v in values {
    if v.equal(value) {
      return true
    }
  }
  false
}

///| Flatten a table of rows into a single array.
fn flatten(rows : Array[Array[Double]]) -> Array[Double] {
  let out = Array(capacity=0)
  for row in rows {
    for value in row {
      out.push(value)
    }
  }
  out
}

///| The mean absolute difference of two tables.
///
///| The actual table is flat (row major), the expected table is a list of
///| rows, exactly like the Python original.
fn mean_absolute_difference(
  actual : Array[Double],
  expected : Array[Array[Double]],
) -> Double {
  let reference = flatten(expected)
  let mut total = 0.0
  let mut count = 0
  for i = 0; i < actual.length(); i = i + 1 {
    let d = actual[i] - reference[i]
    total = total + (if d < 0.0 { -d } else { d })
    count = count + 1
  }
  total / count.to_double()
}

///| The network of the training data, with the states and the conditional
///| probability distributions fitted.
fn fitted_bn() -> @network.BayesianNetwork {
  let bn = @network.BayesianNetwork::new(@network.train_model()).unwrap()
  bn.fit_node_states_and_cpds(
    @network.train_data_discrete(),
    "MaximumLikelihoodEstimator",
    "",
    0.0,
  ).unwrap()
}

///| A valid conditional probability distribution of the node b.
fn good_cpd() -> @cpd.CpdTable {
  @cpd.CpdTable::new(
    "b",
    ["x", "y", "z"],
    ["d", "e"],
    [["False", "True"], ["False", "True"]],
    [
      0.2, 1.0, 0.4, 0.1,
      0.7, 0.0, 0.0, 0.1,
      0.1, 0.0, 0.6, 0.8,
    ],
  )
}

///| A conditional probability distribution whose columns do not sum to one.
fn bad_cpd() -> @cpd.CpdTable {
  @cpd.CpdTable::new(
    "b",
    ["x", "y", "z"],
    ["d", "e"],
    [["False", "True"], ["False", "True"]],
    [
      0.2, 1.0, 0.4, 0.1,
      0.7, 2.0, 3.0, 0.1,
      0.3, 1.0, 0.6, 5.8,
    ],
  )
}

///| A valid conditional probability distribution of a node without parents.
fn parentless_cpd() -> @cpd.CpdTable {
  @cpd.CpdTable::new("e", ["False", "True"], [], [], [0.3, 0.7])
}

test "all nodes included" {
  let cg = @graph.StructureModel::new()
  cg.add_weighted_edges_from([("a", "b", 1.0)], @graph.EdgeOrigin::Unknown)
  let data = @data.DataFrame::from_records(
    [
      [
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(1),
      ],
    ],
    ["a", "b", "c", "d"],
  )
  let bn = @network.BayesianNetwork::new(cg).unwrap()
  let bn = bn.fit_node_states(data).unwrap()
  for node in bn.node_states().keys() {
    assert_true(data.has_column(node))
  }
}

test "all states included" {
  let cg = @graph.StructureModel::new()
  cg.add_weighted_edges_from([("a", "b", 1.0)], @graph.EdgeOrigin::Unknown)
  let records = Array(capacity=0)
  for i in 0..<10 {
    records.push([@data.Value::Int(i), @data.Value::Int(i)])
  }
  let data = @data.DataFrame::from_records(records, ["a", "b"])
  let bn = @network.BayesianNetwork::new(cg).unwrap()
  let bn = bn.fit_node_states(data).unwrap()
  let states = bn.states_of("a")
  for i in 0..<10 {
    assert_true(contains_value(states, @data.Value::Int(i)))
  }
}

test "fit with null states raises error" {
  let cg = @graph.StructureModel::new()
  cg.add_weighted_edges_from([("a", "b", 1.0)], @graph.EdgeOrigin::Unknown)
  let data = @data.DataFrame::from_records(
    [[@data.Value::Null, @data.Value::Int(1)]],
    ["a", "b"],
  )
  let bn = @network.BayesianNetwork::new(cg).unwrap()
  match bn.fit_node_states(data) {
    Err(@network.NullState(_)) => ()
    _ => assert_true(false)
  }
}

test "fit with missing feature in data" {
  let cg = @graph.StructureModel::new()
  cg.add_weighted_edges_from([("a", "e", 1.0)], @graph.EdgeOrigin::Unknown)
  let data = @data.DataFrame::from_records(
    [
      [
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(1),
      ],
    ],
    ["a", "b", "c", "d"],
  )
  let bn = @network.BayesianNetwork::new(cg).unwrap()
  match bn.fit_node_states(data) {
    Err(@network.MissingFeature(features)) => assert_eq(features, ["e"])
    _ => assert_true(false)
  }
}

test "invalid method" {
  let bn = fitted_bn()
  match bn.fit_cpds(
    @network.train_data_discrete(),
    "INVALID",
    "",
    0.0,
  ) {
    Err(@network.InvalidMethod(_)) => ()
    _ => assert_true(false)
  }
}

test "invalid prior" {
  let bn = fitted_bn()
  match bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "INVALID",
    0.0,
  ) {
    Err(@network.InvalidBayesPrior(_)) => ()
    _ => assert_true(false)
  }
}

test "cause only node with the maximum likelihood estimator" {
  let bn = fitted_bn()
  let cpds = bn.cpd_tables()
  let d = cpds.get("d").unwrap().values()
  assert_close(
    mean_absolute_difference(d, @network.cpd_d()),
    0.0,
    1.0e-7,
  )
  let e = cpds.get("e").unwrap().values()
  assert_close(
    mean_absolute_difference(e, @network.cpd_e()),
    0.0,
    1.0e-7,
  )
}

test "dependent node with the maximum likelihood estimator" {
  let bn = fitted_bn()
  let cpds = bn.cpd_tables()
  let a = cpds.get("a").unwrap().values()
  assert_close(
    mean_absolute_difference(a, @network.cpd_a()),
    0.0,
    1.0e-7,
  )
  let b = cpds.get("b").unwrap().values()
  assert_close(
    mean_absolute_difference(b, @network.cpd_b()),
    0.0,
    1.0e-7,
  )
  let c = cpds.get("c").unwrap().values()
  assert_close(
    mean_absolute_difference(c, @network.cpd_c()),
    0.0,
    1.0e-7,
  )
}

test "fit missing states with the maximum likelihood estimator" {
  let sm = @graph.StructureModel::new()
  sm.add_edges_from(
    [("a", "b"), ("c", "b")],
    @graph.EdgeOrigin::Unknown,
  )
  let bn = @network.BayesianNetwork::new(sm).unwrap()
  let train = @data.DataFrame::from_records(
    [
      [
        @data.Value::Int(0),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(1),
      ],
    ],
    ["a", "b", "c"],
  )
  let test_data = @data.DataFrame::from_records(
    [
      [
        @data.Value::Int(0),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(2),
      ],
    ],
    ["a", "b", "c"],
  )
  let data = @data.DataFrame::concat(train, test_data)
  let bn = bn.fit_node_states(data).unwrap()
  let bn = bn.fit_cpds(train, "MaximumLikelihoodEstimator", "", 0.0).unwrap()
  let cpd = bn.cpd_tables().get("c").unwrap()
  assert_eq(cpd.get(0, 0), 1.0)
  assert_eq(cpd.get(1, 0), 0.0)
}

test "cause only node with the BDeu prior" {
  let bn = fitted_bn()
  let bn = bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "BDeu",
    5.0,
  ).unwrap()
  let cpds = bn.cpd_tables()
  let d = cpds.get("d").unwrap().values()
  assert_close(
    mean_absolute_difference(d, @network.cpd_d()),
    0.0,
    0.02,
  )
  let e = cpds.get("e").unwrap().values()
  assert_close(
    mean_absolute_difference(e, @network.cpd_e()),
    0.0,
    0.02,
  )
}

test "cause only node with the K2 prior" {
  let bn = fitted_bn()
  let bn = bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "K2",
    0.0,
  ).unwrap()
  let cpds = bn.cpd_tables()
  let d = cpds.get("d").unwrap().values()
  assert_close(
    mean_absolute_difference(d, @network.cpd_d()),
    0.0,
    0.02,
  )
  let e = cpds.get("e").unwrap().values()
  assert_close(
    mean_absolute_difference(e, @network.cpd_e()),
    0.0,
    0.02,
  )
}

test "dependent node with the BDeu prior" {
  let bn = fitted_bn()
  let bn = bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "BDeu",
    1.0,
  ).unwrap()
  let cpds = bn.cpd_tables()
  let a = cpds.get("a").unwrap().values()
  assert_close(
    mean_absolute_difference(a, @network.cpd_a()),
    0.0,
    0.02,
  )
  let b = cpds.get("b").unwrap().values()
  assert_close(
    mean_absolute_difference(b, @network.cpd_b()),
    0.0,
    0.02,
  )
  let c = cpds.get("c").unwrap().values()
  assert_close(
    mean_absolute_difference(c, @network.cpd_c()),
    0.0,
    0.02,
  )
}

test "dependent node with the K2 prior" {
  let bn = fitted_bn()
  let bn = bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "K2",
    0.0,
  ).unwrap()
  let cpds = bn.cpd_tables()
  let a = cpds.get("a").unwrap().values()
  assert_close(
    mean_absolute_difference(a, @network.cpd_k2_a()),
    0.0,
    1.0e-7,
  )
  let b = cpds.get("b").unwrap().values()
  assert_close(
    mean_absolute_difference(b, @network.cpd_k2_b()),
    0.0,
    1.0e-7,
  )
  let c = cpds.get("c").unwrap().values()
  assert_close(
    mean_absolute_difference(c, @network.cpd_k2_c()),
    0.0,
    1.0e-7,
  )
}

test "fit missing states with the K2 prior" {
  let sm = @graph.StructureModel::new()
  sm.add_edges_from(
    [("a", "b"), ("c", "b")],
    @graph.EdgeOrigin::Unknown,
  )
  let bn = @network.BayesianNetwork::new(sm).unwrap()
  let train = @data.DataFrame::from_records(
    [
      [
        @data.Value::Int(0),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(1),
      ],
    ],
    ["a", "b", "c"],
  )
  let test_data = @data.DataFrame::from_records(
    [
      [
        @data.Value::Int(0),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(0),
        @data.Value::Int(1),
      ],
      [
        @data.Value::Int(1),
        @data.Value::Int(1),
        @data.Value::Int(2),
      ],
    ],
    ["a", "b", "c"],
  )
  let data = @data.DataFrame::concat(train, test_data)
  let bn = bn.fit_node_states(data).unwrap()
  let bn = bn.fit_cpds(train, "BayesianEstimator", "K2", 0.0).unwrap()
  let cpd = bn.cpd_tables().get("c").unwrap()
  assert_close(cpd.get(0, 0), 0.8, 1.0e-9)
  assert_close(cpd.get(1, 0), 0.2, 1.0e-9)
}

test "predictions are based on probabilities" {
  let bn = fitted_bn()
  let predictions = bn.predict(@network.test_data_c_discrete(), "c").unwrap()
  let expected = @network.test_data_c_discrete().get_column("c")
  let actual = predictions.get_column("c_prediction")
  assert_eq(actual.len(), expected.len())
  for i = 0; i < actual.len(); i = i + 1 {
    assert_true(actual.get(i).equal(expected.get(i)))
  }
}

test "prediction node suffixed as prediction" {
  let bn = fitted_bn()
  let predictions = bn.predict(@network.test_data_c_discrete(), "c").unwrap()
  assert_true(predictions.has_column("c_prediction"))
}

test "only predicted column returned" {
  let bn = fitted_bn()
  let predictions = bn.predict(@network.test_data_c_discrete(), "c").unwrap()
  assert_eq(predictions.columns().length(), 1)
}

test "predictions are not appended to input df" {
  let bn = fitted_bn()
  let data = @network.test_data_c_discrete()
  let expected = data.columns()
  let _ = bn.predict(data, "c").unwrap()
  assert_eq(data.columns(), expected)
}

test "missing parent" {
  let bn = fitted_bn()
  let data = @network.test_data_c_discrete()
  let predictions = bn.predict(data.select(["a", "b", "c", "d"]), "c").unwrap()
  let expected = data.get_column("c")
  let actual = predictions.get_column("c_prediction")
  let mut correct = 0
  for i = 0; i < actual.len(); i = i + 1 {
    if actual.get(i).equal(expected.get(i)) {
      correct = correct + 1
    }
  }
  let accuracy = correct.to_double() / actual.len().to_double()
  assert_true(accuracy > 0.9)
}

test "missing non parent" {
  let bn = fitted_bn()
  let data = @network.test_data_c_discrete()
  let predictions = bn.predict(data.select(["b", "c", "d", "e"]), "c").unwrap()
  let expected = data.get_column("c")
  let actual = predictions.get_column("c_prediction")
  for i = 0; i < actual.len(); i = i + 1 {
    assert_true(actual.get(i).equal(expected.get(i)))
  }
}

test "predictions are based on probabilities with the BDeu prior" {
  let bn = fitted_bn()
  let bn = bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "BDeu",
    5.0,
  ).unwrap()
  let predictions = bn.predict(@network.test_data_c_discrete(), "c").unwrap()
  let expected = @network.test_data_c_discrete().get_column("c")
  let actual = predictions.get_column("c_prediction")
  for i = 0; i < actual.len(); i = i + 1 {
    assert_true(actual.get(i).equal(expected.get(i)))
  }
}

test "predictions are based on probabilities with the K2 prior" {
  let bn = fitted_bn()
  let bn = bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "K2",
    5.0,
  ).unwrap()
  let predictions = bn.predict(@network.test_data_c_discrete(), "c").unwrap()
  let expected = @network.test_data_c_discrete().get_column("c")
  let actual = predictions.get_column("c_prediction")
  for i = 0; i < actual.len(); i = i + 1 {
    assert_true(actual.get(i).equal(expected.get(i)))
  }
}

test "expected probabilities are predicted" {
  let bn = fitted_bn()
  let probability = bn
    .predict_probability(@network.test_data_c_discrete(), "c")
    .unwrap()
  let likelihood = @network.test_data_c_likelihood()
  for s in 0..<5 {
    let column = probability.get_column("c_" + s.to_string())
    for r in 0..<12 {
      assert_close(column.get(r).as_float(), cell(likelihood, r, s), 1.0e-9)
    }
  }
}

test "expected probabilities are predicted with a missing parent" {
  let bn = fitted_bn()
  let data = @network.test_data_c_discrete()
  let probability = bn
    .predict_probability(data.select(["a", "b", "c", "d"]), "c")
    .unwrap()
  let likelihood = @network.test_data_c_likelihood()
  let mut correct = 0
  let mut total = 0
  for s in 0..<5 {
    let column = probability.get_column("c_" + s.to_string())
    for r in 0..<12 {
      total = total + 1
      let d = column.get(r).as_float() - cell(likelihood, r, s)
      if (if d < 0.0 { -d } else { d }) <= 0.15 {
        correct = correct + 1
      }
    }
  }
  assert_true(correct.to_double() / total.to_double() > 0.8)
}

test "expected probabilities are predicted with a missing non parent" {
  let bn = fitted_bn()
  let data = @network.test_data_c_discrete()
  let probability = bn
    .predict_probability(data.select(["b", "c", "d", "e"]), "c")
    .unwrap()
  let likelihood = @network.test_data_c_likelihood()
  for s in 0..<5 {
    let column = probability.get_column("c_" + s.to_string())
    for r in 0..<12 {
      assert_close(column.get(r).as_float(), cell(likelihood, r, s), 1.0e-9)
    }
  }
}

test "expected probabilities are predicted with the BDeu prior" {
  let bn = fitted_bn()
  let bn = bn.fit_cpds(
    @network.train_data_discrete(),
    "BayesianEstimator",
    "BDeu",
    1.0,
  ).unwrap()
  let probability = bn
    .predict_probability(@network.test_data_c_discrete(), "c")
    .unwrap()
  let likelihood = @network.test_data_c_likelihood()
  for s in 0..<5 {
    let column = probability.get_column("c_" + s.to_string())
    for r in 0..<12 {
      assert_close(column.get(r).as_float(), cell(likelihood, r, s), 0.1)
    }
  }
}

test "fit node states and cpds behaves like separate calls" {
  let bn1 = @network.BayesianNetwork::new(@network.train_model()).unwrap()
  let bn2 = @network.BayesianNetwork::new(@network.train_model()).unwrap()
  let bn1 = bn1
    .fit_node_states(@network.train_data_discrete())
    .unwrap()
    .fit_cpds(@network.train_data_discrete(), "MaximumLikelihoodEstimator", "", 0.0)
    .unwrap()
  let bn2 = bn2
    .fit_node_states_and_cpds(
      @network.train_data_discrete(),
      "MaximumLikelihoodEstimator",
      "",
      0.0,
    )
    .unwrap()
  assert_eq(bn1.edges(), bn2.edges())
  let states1 = bn1.states_of("a")
  let states2 = bn2.states_of("a")
  assert_eq(states1.length(), states2.length())
  for i in 0..<states1.length() {
    assert_true(states1[i].equal(states2[i]))
  }
  let cpds1 = bn1.cpd_tables()
  let cpds2 = bn2.cpd_tables()
  for node in cpds1.keys() {
    assert_eq(cpds1.get(node).unwrap().values(), cpds2.get(node).unwrap().values())
  }
}

test "add node not in edges to add" {
  let sm = @graph.StructureModel::new()
  sm.add_edges_from(
    [("a", "z"), ("b", "z")],
    @graph.EdgeOrigin::Unknown,
  )
  let bn = @network.BayesianNetwork::new(sm).unwrap()
  match bn.add_node("d", [("a", "z"), ("b", "z")], []) {
    Err(@network.WrongIndexValues(_)) => ()
    _ => assert_true(false)
  }
}

test "add node in edges to remove" {
  let sm = @graph.StructureModel::new()
  sm.add_edges_from(
    [("a", "z"), ("b", "z")],
    @graph.EdgeOrigin::Unknown,
  )
  let bn = @network.BayesianNetwork::new(sm).unwrap()
  match bn.add_node("d", [], [("a", "d"), ("b", "d")]) {
    Err(@network.WrongIndexValues(_)) => ()
    _ => assert_true(false)
  }
}

test "set cpd" {
  let bn = fitted_bn()
  let bn = bn.set_cpd("b", good_cpd()).unwrap()
  let cpd = bn.cpd_tables().get("b").unwrap()
  assert_eq(cpd.values(), good_cpd().values())
}

test "set other cpd" {
  let bn = fitted_bn()
  let before = bn.cpd_tables().get("a").unwrap().values()
  let bn = bn.set_cpd("b", good_cpd()).unwrap()
  assert_eq(bn.cpd_tables().get("a").unwrap().values(), before)
}

test "set parentless cpd" {
  let bn = fitted_bn()
  let bn = bn.set_cpd("e", parentless_cpd()).unwrap()
  let cpd = bn.cpd_tables().get("e").unwrap()
  assert_eq(cpd.values(), parentless_cpd().values())
}

test "set cpd to non existent node" {
  let bn = fitted_bn()
  match bn.set_cpd("test", good_cpd()) {
    Err(@network.NonExistingNode(node)) => assert_eq(node, "test")
    _ => assert_true(false)
  }
}

test "set bad cpd" {
  let bn = fitted_bn()
  match bn.set_cpd("b", bad_cpd()) {
    Err(@network.InvalidCpd(_)) => ()
    _ => assert_true(false)
  }
}

test "no overwritten after setting bad cpd" {
  let bn = fitted_bn()
  let original = bn.cpd_tables().get("b").unwrap().values()
  match bn.set_cpd("b", bad_cpd()) {
    Err(_) => assert_eq(bn.cpd_tables().get("b").unwrap().values(), original)
    _ => assert_true(false)
  }
}

test "bad node index" {
  let bn = fitted_bn()
  let cpd = @cpd.CpdTable::new(
    "test",
    good_cpd().states(),
    good_cpd().parents(),
    good_cpd().parent_states(),
    good_cpd().values(),
  )
  match bn.set_cpd("b", cpd) {
    Err(@network.WrongIndexValues(_)) => ()
    _ => assert_true(false)
  }
}

test "bad node states index" {
  let bn = fitted_bn()
  let cpd = @cpd.CpdTable::new(
    "b",
    ["1", "2", "3"],
    good_cpd().parents(),
    good_cpd().parent_states(),
    good_cpd().values(),
  )
  match bn.set_cpd("b", cpd) {
    Err(@network.WrongIndexValues(_)) => ()
    _ => assert_true(false)
  }
}

test "bad parent node index" {
  let bn = fitted_bn()
  let cpd = @cpd.CpdTable::new(
    "b",
    good_cpd().states(),
    ["d", "test"],
    good_cpd().parent_states(),
    good_cpd().values(),
  )
  match bn.set_cpd("b", cpd) {
    Err(@network.WrongIndexValues(_)) => ()
    _ => assert_true(false)
  }
}

test "bad parent node states index" {
  let bn = fitted_bn()
  let cpd = @cpd.CpdTable::new(
    "b",
    good_cpd().states(),
    good_cpd().parents(),
    [["test1", "test2"], ["test1", "test2"]],
    good_cpd().values(),
  )
  match bn.set_cpd("b", cpd) {
    Err(@network.WrongIndexValues(_)) => ()
    _ => assert_true(false)
  }
}

test "row index of state values" {
  let bn = fitted_bn()
  let cpd = bn.cpd_tables().get("a").unwrap()
  assert_eq(cpd.states(), ["a", "b", "c", "d"])
}

test "col index of parent state combinations" {
  let bn = fitted_bn()
  let cpd = bn.cpd_tables().get("a").unwrap()
  assert_eq(cpd.parents(), ["b", "d"])
}

test "cycles in structure" {
  let sm = @graph.StructureModel::new()
  sm.add_edges_from(
    [("0", "1"), ("1", "2"), ("2", "0")],
    @graph.EdgeOrigin::Unknown,
  )
  match @network.BayesianNetwork::new(sm) {
    Err(@network.CyclicStructure(_)) => ()
    _ => assert_true(false)
  }
}

test "disconnected components" {
  let sm = @graph.StructureModel::new()
  sm.add_edges_from(
    [("0", "1"), ("1", "2"), ("3", "4"), ("4", "6")],
    @graph.EdgeOrigin::Unknown,
  )
  match @network.BayesianNetwork::new(sm) {
    Err(@network.DisconnectedStructure(n)) => assert_eq(n, 2)
    _ => assert_true(false)
  }
}

test "get structure" {
  let sm = @graph.StructureModel::new()
  sm.add_weighted_edges_from([("1", "2", 2.0)], @graph.EdgeOrigin::Unknown)
  sm.add_weighted_edges_from([("1", "3", 1.0)], @graph.EdgeOrigin::Learned)
  sm.add_weighted_edges_from([("3", "5", 0.7)], @graph.EdgeOrigin::Expert)
  let bn = @network.BayesianNetwork::new(sm).unwrap()
  let sm_from_bn = bn.structure()
  assert_eq(
    sm_from_bn.weighted_edges().length(),
    sm.weighted_edges().length(),
  )
  assert_eq(sm_from_bn.nodes(), sm.nodes())
}
