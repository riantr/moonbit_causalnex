///| The port of `tests/structure/data_generators/test_core.py`.
///
/// The Python tests draw from the global numpy random state, which cannot be
/// reproduced. The port takes an explicit seed, so every generator is
/// reproducible, and the tests assert the same structural and statistical
/// properties as the Python tests.

///| The graph of the Python fixture: the edges `(n, n + 1, 1)` for `n` in
///| `range(5)`, so the nodes `0` to `5`.
fn core_test_graph() -> @graph.StructureModel {
  let graph = @graph.StructureModel::new()
  for n in 0..<5 {
    graph.add_weighted_edge(
      n.to_string(),
      (n + 1).to_string(),
      1.0,
      @graph.EdgeOrigin::Unknown,
    )
  }
  graph
}

///| The schema of the Python fixture.
fn core_test_schema() -> @cvm.Schema {
  [
    ("0", "binary"),
    ("1", "categorical:3"),
    ("2", "binary"),
    ("4", "continuous"),
    ("5", "categorical:5"),
  ]
}

///| Assert that two doubles are close enough.
fn core_assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| The mean of an array.
fn core_mean(values : Array[Double]) -> Double {
  if values.is_empty() {
    return 0.0
  }
  let mut total = 0.0
  for v in values {
    total = total + v
  }
  total / values.length().to_double()
}

///| The variance of an array, with the `ddof=0` of numpy.
fn core_variance(values : Array[Double]) -> Double {
  if values.is_empty() {
    return 0.0
  }
  let mean = core_mean(values)
  let mut acc = 0.0
  for v in values {
    acc = acc + (v - mean) * (v - mean)
  }
  acc / values.length().to_double()
}

///| The number of edges of a structure.
fn core_edge_count(graph : @graph.StructureModel) -> Int {
  graph.edges().length()
}

test "the generated structure is a dag for every graph type" {
  for graph_type in ["erdos-renyi", "barabasi-albert", "full"] {
    let sm = @datagen.generate_structure(10, 4.0, graph_type=graph_type).unwrap()
    assert_true(sm.is_directed_acyclic_graph())
  }
}

test "the generated structure is a dag for every number of nodes and degree" {
  for pair in [(5, 2.0), (10, 3.0), (15, 5.0)] {
    let sm = @datagen.generate_structure(pair.0, pair.1).unwrap()
    assert_true(sm.is_directed_acyclic_graph())
  }
}

test "an unknown graph type is rejected" {
  match @datagen.generate_structure(10, 4.0, graph_type="invalid") {
    Err(message) => assert_true(
      message.contains(
        "Unknown graph type invalid. Available types are ['erdos-renyi', 'barabasi-albert', 'full']",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "the generated structure has the expected number of nodes" {
  for pair in [(5, 2.0), (10, 3.0), (15, 5.0)] {
    let sm = @datagen.generate_structure(pair.0, pair.1).unwrap()
    assert_eq(sm.number_of_nodes(), pair.0)
  }
}

test "the weights of the generated structure respect the weight range" {
  for triple in [(5, 2.0, 1.0, 2.0), (10, 3.0, 100.0, 200.0), (15, 5.0, 1.0, 1.0)] {
    let sm = @datagen
      .generate_structure(triple.0, triple.1, w_min=triple.2, w_max=triple.3)
      .unwrap()
    for e in sm.weighted_edges() {
      let w = e.2.abs()
      assert_true(w >= triple.2)
      assert_true(w <= triple.3)
    }
  }
}

test "a structure with less than two nodes is rejected" {
  for n in [-1, 0, 1] {
    match @datagen.generate_structure(n, 1.0) {
      Err(message) => assert_true(message.contains("DAG must have at least 2 nodes"))
      Ok(_) => assert_true(false)
    }
  }
}

test "a minimum weight above the maximum weight is rejected" {
  match @datagen.generate_structure(4, 1.0, w_min=0.5, w_max=0.0) {
    Err(message) => assert_true(
      message.contains(
        "Absolute minimum weight must be less than or equal to maximum weight",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "an equal weight range gives only three possible weights" {
  let w = 1.0
  let sm = @datagen.generate_structure(4, 1.0, w_min=w, w_max=w).unwrap()
  for e in sm.weighted_edges() {
    assert_true(e.2 == 0.0 || e.2 == w || e.2 == -w)
  }
}

test "a higher erdos-renyi degree gives more edges" {
  let counts = Array(capacity=0)
  for degree in [10.0, 90.0] {
    let mut maximum = 0
    for _ in 0..<10 {
      let sm = @datagen
        .generate_structure(100, degree, graph_type="erdos-renyi")
        .unwrap()
      let n = core_edge_count(sm)
      if n > maximum {
        maximum = n
      }
    }
    counts.push(maximum)
  }
  assert_true(counts[0] <= counts[1])
}

test "a higher barabasi-albert degree gives more edges" {
  let counts = Array(capacity=0)
  for degree in [10.0, 90.0] {
    let mut maximum = 0
    for _ in 0..<10 {
      let sm = @datagen
        .generate_structure(100, degree, graph_type="barabasi-albert")
        .unwrap()
      let n = core_edge_count(sm)
      if n > maximum {
        maximum = n
      }
    }
    counts.push(maximum)
  }
  assert_true(counts[0] <= counts[1])
}

test "a full network has the expected number of edges" {
  let sm = @datagen.generate_structure(40, 0.0, graph_type="full").unwrap()
  assert_eq(core_edge_count(sm), (40 * 39) / 2)
}

test "the mixed data generator produces the expected value ranges" {
  let graph = core_test_graph()
  let df = @datagen
    .sem_generator(
      graph,
      core_test_schema(),
      "continuous",
      1.0,
      1000,
      @datagen.Distributions::new(),
      false,
      12,
    )
    .unwrap()
  // The binary variables have two distinct values.
  assert_eq(df.nunique("0"), 2)
  assert_eq(df.nunique("2"), 2)
  // The categorical variables are expanded into one-hot columns, every one of
  // them has two distinct values.
  for i in 0..<3 {
    assert_eq(df.nunique("1_" + i.to_string()), 2)
  }
  assert_eq(df.nunique("5_0"), 2)
  assert_eq(df.nunique("5_4"), 2)
  // The continuous variables have a distinct value for every sample.
  assert_eq(df.nunique("3"), 1000)
  assert_eq(df.nunique("4"), 1000)
  // The one-hot columns of the categorical variables add up to one.
  for i in 0..<150 {
    let mut total = 0.0
    for c in 0..<3 {
      total = total + df.column("1_" + c.to_string()).unwrap()[i]
    }
    core_assert_close(total, 1.0, 1.0e-12)
  }
}

test "a graph that is not a dag is rejected" {
  let graph = @graph.StructureModel::new()
  graph.add_edge("0", "1", @graph.EdgeOrigin::Unknown)
  graph.add_edge("1", "2", @graph.EdgeOrigin::Unknown)
  graph.add_edge("2", "0", @graph.EdgeOrigin::Unknown)
  match
    @datagen.sem_generator(
      graph,
      [],
      "continuous",
      1.0,
      100,
      @datagen.Distributions::new(),
      false,
      42,
    ) {
    Err(message) => assert_true(message.contains("Provided graph is not a DAG"))
    Ok(_) => assert_true(false)
  }
}

test "an unknown data type is rejected" {
  let graph = core_test_graph()
  match
    @datagen.sem_generator(
      graph,
      [("0", "unknown data type")],
      "continuous",
      1.0,
      100,
      @datagen.Distributions::new(),
      false,
      12,
    ) {
    Err(message) => assert_true(message.contains("Unknown data type"))
    Ok(_) => assert_true(false)
  }
}

test "a categorical variable without a cardinality is rejected" {
  let graph = core_test_graph()
  match
    @datagen.sem_generator(
      graph,
      [("0", "categorical"), ("1", "categorical:3"), ("5", "categorical:5")],
      "continuous",
      1.0,
      100,
      @datagen.Distributions::new(),
      false,
      12,
    ) {
    Err(message) => assert_true(
      message.contains("Missing cardinality for categorical"),
    )
    Ok(_) => assert_true(false)
  }
}

test "an unknown default data type is rejected" {
  let graph = core_test_graph()
  match
    @datagen.sem_generator(
      graph,
      core_test_schema(),
      "unknown",
      1.0,
      100,
      @datagen.Distributions::new(),
      false,
      12,
    ) {
    Err(message) => assert_true(message.contains("Unknown default data type"))
    Ok(_) => assert_true(false)
  }
}

test "an unknown weight distribution is rejected" {
  let sm = @graph.StructureModel::new()
  sm.add_nodes_from(["0", "1", "2", "3", "4", "5"])
  // The edges carry no weight, so the weight is drawn from the distribution.
  sm.add_edge("0", "1", @graph.EdgeOrigin::Unknown)
  sm.add_edge("2", "4", @graph.EdgeOrigin::Unknown)
  match
    @datagen.sem_generator(
      sm,
      [],
      "continuous",
      2.0,
      100,
      @datagen.Distributions::of(
        "gaussian",
        "logit",
        "logit",
        "unknown",
        "uniform",
        0.05,
      ),
      false,
      10,
    ) {
    Err(message) => assert_true(
      message.contains("Unknown weight distribution"),
    )
    Ok(_) => assert_true(false)
  }
}

test "an unknown intercept distribution is rejected" {
  let graph = core_test_graph()
  match
    @datagen.sem_generator(
      graph,
      [],
      "continuous",
      2.0,
      10,
      @datagen.Distributions::of(
        "gaussian",
        "logit",
        "logit",
        "uniform",
        "unknown",
        0.05,
      ),
      true,
      10,
    ) {
    Err(message) => assert_true(
      message.contains("Unknown intercept distribution"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the binary sampler keeps the requested imbalance" {
  for distribution in ["probit", "logit"] {
    for max_imbalance in [0.01, 0.05, 0.1, 0.5] {
      let eta = Array(capacity=0)
      for _ in 0..<1000 {
        eta.push(1000.0)
      }
      let sample = @datagen
        .sample_binary_from_latent(
          @datagen.Rng::new(7),
          eta,
          distribution,
          0.1,
          false,
          max_imbalance=max_imbalance,
        )
        .unwrap()
      let positives = Array(capacity=0)
      for s in sample {
        positives.push(s.to_double())
      }
      let share = core_mean(positives)
      // The tolerance of the Python test is a relative one of one percent.
      core_assert_close(share, max_imbalance, max_imbalance * 0.01)
    }
  }
}

test "the poisson sampler has the moments of a poisson distribution" {
  for lambda in [0.1, 1.0, 10.0, 100.0] {
    let expected = Array(capacity=0)
    for _ in 0..<100000 {
      expected.push(lambda)
    }
    let sample = @datagen.sample_poisson(@datagen.Rng::new(3), expected)
    let values = Array(capacity=0)
    for s in sample {
      values.push(s.to_double())
    }
    // The tolerance of the Python test is a relative one of five percent.
    core_assert_close(core_mean(values), lambda, lambda * 0.05)
    core_assert_close(core_variance(values), lambda, lambda * 0.05)
  }
}

test "the count sampler applies the zero inflation" {
  for lambda in [-0.5, 0.1, 1.0, 10.0, 100.0] {
    for zero_inflation in [0.0, 0.01, 0.1, 0.5, 1.0] {
      let eta = Array(capacity=0)
      for _ in 0..<100000 {
        eta.push(lambda)
      }
      let sample = @datagen
        .sample_count_from_latent(
          @datagen.Rng::new(5),
          eta,
          false,
          zero_inflation,
        )
        .unwrap()
      let values = Array(capacity=0)
      for s in sample {
        values.push(s.to_double())
      }
      let rate = if lambda < 0.0 { @math.exp(lambda) } else { lambda }
      // The tolerance of the Python test is a relative one of ten percent.
      let expected_mean = (1.0 - zero_inflation) * rate
      let expected_var =
        (1.0 + zero_inflation * rate) * (1.0 - zero_inflation) * rate
      core_assert_close(
        core_mean(values),
        expected_mean,
        expected_mean.abs() * 0.1,
      )
      core_assert_close(
        core_variance(values),
        expected_var,
        expected_var.abs() * 0.1,
      )
    }
  }
}

test "the count generator only produces non negative counts" {
  for zero_inflation in [0.0, 0.01, 0.1, 0.5, 1.0] {
    let df = @datagen
      .sem_generator(
        core_test_graph(),
        [],
        "count",
        1.0,
        1000,
        @datagen.Distributions::of(
          "gaussian",
          "logit",
          "logit",
          "uniform",
          "uniform",
          zero_inflation,
        ),
        false,
        43,
      )
      .unwrap()
    let names = df.columns()
    for name in names {
      assert_true(df.min(name) >= 0.0)
      // The zero inflation puts a lower bound on the share of zeros.
      let values = df.column(name).unwrap()
      let mut zeros = 0.0
      for v in values {
        if v == 0.0 {
          zeros = zeros + 1.0
        }
      }
      assert_true(zeros / values.length().to_double() >= zero_inflation)
    }
  }
}

test "an unsupported zero inflation factor is rejected" {
  for wrong in [-0.1, 1.01] {
    match
      @datagen.sem_generator(
        core_test_graph(),
        [],
        "count",
        1.0,
        100,
        @datagen.Distributions::of(
          "gaussian",
          "logit",
          "logit",
          "uniform",
          "uniform",
          wrong,
        ),
        false,
        42,
      ) {
      Err(message) => assert_true(
        message.contains("Unsupported zero-inflation factor"),
      )
      Ok(_) => assert_true(false)
    }
  }
}

test "the non-linear generator produces the expected value ranges" {
  let df = @datagen
    .nonlinear_sem_generator(
      core_test_graph(),
      @datagen.Kernel::rbf(1.0),
      core_test_schema(),
      "continuous",
      1.0,
      1000,
      @datagen.Distributions::new(),
      13,
    )
    .unwrap()
  assert_eq(df.nunique("0"), 2)
  assert_eq(df.nunique("2"), 2)
  for i in 0..<3 {
    assert_eq(df.nunique("1_" + i.to_string()), 2)
  }
  for i in 0..<5 {
    assert_eq(df.nunique("5_" + i.to_string()), 2)
  }
  assert_eq(df.nunique("3"), 1000)
  assert_eq(df.nunique("4"), 1000)
}

test "the generators are reproducible for a given seed" {
  let first = @datagen
    .generate_structure(10, 3.0, seed=99)
    .unwrap()
  let second = @datagen
    .generate_structure(10, 3.0, seed=99)
    .unwrap()
  assert_true(first.equals(second))
  let third = @datagen.generate_structure(10, 3.0, seed=100).unwrap()
  assert_true(!first.equals(third))
}

test "the inter structure connects the lagged nodes to the current ones" {
  let g = @datagen
    .generate_inter_structure(5, 2, 3.0, "erdos-renyi", 0.5, 0.5, 1.0, 0.5, 10)
    .unwrap()
  let nodes = g.nodes()
  for l_val in 1..<3 {
    for v in 0..<5 {
      assert_true(nodes.contains(v.to_string() + "_lag" + l_val.to_string()))
    }
  }
  for v in 0..<5 {
    assert_true(nodes.contains(v.to_string() + "_lag0"))
  }
  // Every edge goes from a lagged node to a current node.
  for e in g.edges() {
    assert_true(!e.0.contains("_lag0"))
    assert_true(e.1.contains("_lag0"))
  }
}

test "the full inter structure connects every lagged node to every current node" {
  let g = @datagen
    .generate_inter_structure(4, 2, 3.0, "full", 0.5, 0.5, 1.0, 0.5, 10)
    .unwrap()
  assert_eq(g.edges().length(), 4 * 4 * 2)
}

test "an unknown inter-slice graph type is rejected" {
  match
    @datagen.generate_inter_structure(
      5,
      2,
      3.0,
      "invalid",
      0.5,
      0.5,
      1.0,
      0.5,
      10,
    ) {
    Err(message) => assert_true(
      message.contains(
        "Unknown inter-slice graph type `invalid`. Valid types are 'erdos-renyi' and 'full'",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "a minimum weight above the maximum weight of the inter structure is rejected" {
  match
    @datagen.generate_inter_structure(
      5,
      2,
      3.0,
      "erdos-renyi",
      3.0,
      2.0,
      1.0,
      0.5,
      10,
    ) {
    Err(message) => assert_true(
      message.contains(
        "Absolute minimum weight must be less than or equal to maximum weight: 3 > 2",
      ),
    )
    Ok(_) => assert_true(false)
  }
}
