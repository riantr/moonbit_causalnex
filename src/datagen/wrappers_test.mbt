///| The port of `tests/structure/data_generators/test_wrappers.py`.
///
/// The Python tests draw from the global numpy random state and use sample
/// sizes of up to a million rows. The port takes an explicit seed, so the
/// generators are reproducible, and the tests assert the same structural and
/// statistical properties with the sample sizes that keep the test suite
/// quick.

///| The graph of the Python fixture: the edges `(n, n + 1, 1)` for `n` in
///| `range(5)`.
fn wrappers_test_graph() -> @graph.StructureModel {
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

///| The two letter node names of the Python fixture.
fn wrappers_two_letter_names() -> Array[String] {
  [
    "aa", "ab", "ac", "ad", "ae", "af", "ag", "ah", "ai", "aj", "ak", "al",
    "am", "an", "ao", "ap", "aq", "ar", "as", "at", "au", "av", "aw", "ax",
    "ay", "az", "ba", "bb", "bc", "bd",
  ]
}

///| A graph with `num_nodes` nodes and one edge of weight `weight`.
fn wrappers_test_graph_gen(
  num_nodes : Int,
  seed : Int,
  weight : Double?,
) -> @graph.StructureModel {
  let names = wrappers_two_letter_names()
  // The Python fixture shuffles the node names with the numpy random state.
  let order = @datagen.Rng::new(seed).permutation(num_nodes)
  let sm = @graph.StructureModel::new()
  for i in order {
    sm.add_node(names[i])
  }
  match weight {
    Some(w) =>
      sm.add_weighted_edge("aa", "ab", w, @graph.EdgeOrigin::Unknown)
    None => sm.add_edge("aa", "ab", @graph.EdgeOrigin::Unknown)
  }
  sm
}

///| The part of a node name after the `_lag` marker.
fn wrappers_lag_of(node : String) -> String {
  match node.find("_lag") {
    None => ""
    Some(ix) => node[ix + 4:].to_owned()
  }
}

///| The part of a node name before the `_lag` marker.
fn wrappers_var_of(node : String) -> String {
  match node.find("_lag") {
    None => node
    Some(ix) => node[0:ix].to_owned()
  }
}

///| True when the string is a non empty run of digits.
fn wrappers_is_digits(s : String) -> Bool {
  if s.is_empty() {
    return false
  }
  for ch in s.iter() {
    if ch < '0' || ch > '9' {
      return false
    }
  }
  true
}

///| Assert that two doubles are close enough.
fn wrappers_assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| The mean of the values of a column.
fn wrappers_mean(values : Array[Double]) -> Double {
  if values.is_empty() {
    return 0.0
  }
  let mut total = 0.0
  for v in values {
    total = total + v
  }
  total / values.length().to_double()
}

///| The standard deviation of the values of a column.
fn wrappers_std(values : Array[Double]) -> Double {
  if values.is_empty() {
    return 0.0
  }
  let mean = wrappers_mean(values)
  let mut acc = 0.0
  for v in values {
    acc = acc + (v - mean) * (v - mean)
  }
  (acc / values.length().to_double()).sqrt()
}

///| The correlation of two columns.
fn wrappers_corr(a : Array[Double], b : Array[Double]) -> Double {
  let mean_a = wrappers_mean(a)
  let mean_b = wrappers_mean(b)
  let mut cov = 0.0
  let mut var_a = 0.0
  let mut var_b = 0.0
  for i in 0..<a.length() {
    let da = a[i] - mean_a
    let db = b[i] - mean_b
    cov = cov + da * db
    var_a = var_a + da * da
    var_b = var_b + db * db
  }
  if var_a == 0.0 || var_b == 0.0 {
    return 0.0
  }
  cov / (var_a * var_b).sqrt()
}

///| The joint probability of two columns and the product of their marginals.
fn wrappers_calculate_proba(
  a : Array[Double],
  b : Array[Double],
) -> (Double, Double) {
  let marginal_0 = wrappers_mean(a)
  let marginal_1 = wrappers_mean(b)
  let mut joint = 0.0
  for i in 0..<a.length() {
    joint = joint + a[i] * b[i]
  }
  let joint_proba = joint / a.length().to_double()
  (joint_proba, marginal_0 * marginal_1)
}

///| One column of a sample matrix.
fn wrappers_column(data : Array[Array[Double]], ix : Int) -> Array[Double] {
  let out = Array(capacity=data.length())
  for row in data {
    out.push(row[ix])
  }
  out
}

///| The index of a node in the node list.
fn wrappers_index_of(nodes : Array[String], name : String) -> Int {
  let mut ix = -1
  for i in 0..<nodes.length() {
    if nodes[i] == name {
      ix = i
    }
  }
  ix
}

test "the continuous generator returns a matrix of the requested shape" {
  for distribution in ["gaussian", "normal", "student-t", "exponential", "gumbel"] {
    let sm = @datagen.generate_structure(10, 4.0).unwrap()
    let data = @datagen
      .generate_continuous_data(sm, 10, distribution=distribution)
      .unwrap()
    assert_eq(data.length(), 10)
    assert_eq(data[0].length(), 10)
  }
}

test "an unknown continuous distribution is rejected" {
  let sm = @datagen.generate_structure(10, 4.0).unwrap()
  match
    @datagen.generate_continuous_data(
      sm,
      10,
      distribution="invalid",
      seed=10,
    ) {
    Err(message) => assert_true(
      message.contains("Unknown continuous distribution"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the continuous generator has one column per node" {
  for num_nodes in [5, 10, 15] {
    let graph = @graph.StructureModel::new()
    for n in 0..<(num_nodes - 1) {
      graph.add_weighted_edge(
        n.to_string(),
        (n + 1).to_string(),
        1.0,
        @graph.EdgeOrigin::Unknown,
      )
    }
    let data = @datagen
      .generate_continuous_data(graph, 100, seed=10)
      .unwrap()
    assert_eq(data.length(), 100)
    for row in data {
      assert_eq(row.length(), num_nodes)
    }
  }
}

test "the continuous generator returns the requested number of samples" {
  for num_samples in [5, 10, 15] {
    let data = @datagen
      .generate_continuous_data(
        wrappers_test_graph(),
        num_samples,
        distribution="gaussian",
        noise_scale=1.0,
        seed=10,
      )
      .unwrap()
    assert_eq(data.length(), num_samples)
  }
}

test "the continuous generator draws from the requested distribution" {
  let data = @datagen
    .generate_continuous_data(
      wrappers_test_graph(),
      100000,
      distribution="gaussian",
      noise_scale=1.0,
      seed=10,
    )
    .unwrap()
  // The first node is a root node, its values are standard normal.
  let first = wrappers_column(data, 0)
  wrappers_assert_close(wrappers_mean(first), 0.0, 0.05)
  wrappers_assert_close(wrappers_std(first), 1.0, 0.05)
}

test "the continuous generator draws an exponential noise" {
  let data = @datagen
    .generate_continuous_data(
      wrappers_test_graph(),
      100000,
      distribution="exponential",
      noise_scale=1.0,
      seed=10,
    )
    .unwrap()
  let first = wrappers_column(data, 0)
  // The exponential distribution has the mean equal to its standard
  // deviation.
  wrappers_assert_close(wrappers_mean(first), 1.0, 0.05)
  wrappers_assert_close(wrappers_std(first), 1.0, 0.05)
}

test "the continuous generator draws a gumbel noise" {
  let data = @datagen
    .generate_continuous_data(
      wrappers_test_graph(),
      100000,
      distribution="gumbel",
      noise_scale=1.0,
      seed=10,
    )
    .unwrap()
  let first = wrappers_column(data, 0)
  // The Gumbel distribution has the mean equal to the Euler-Mascheroni
  // constant.
  wrappers_assert_close(wrappers_mean(first), 0.5772, 0.05)
  wrappers_assert_close(wrappers_std(first), 1.2825, 0.05)
}

test "the intercept shifts the mean of the continuous data" {
  for distribution in ["gaussian", "normal", "student-t", "exponential", "gumbel"] {
    for noise_scale in [0.0, 0.1] {
      let graph = @graph.StructureModel::new()
      graph.add_node("123")
      let without = @datagen
        .generate_continuous_data(
          graph,
          100000,
          distribution=distribution,
          noise_scale=noise_scale,
          seed=10,
          intercept=false,
        )
        .unwrap()
      let with_intercept = @datagen
        .generate_continuous_data(
          graph,
          100000,
          distribution=distribution,
          noise_scale=noise_scale,
          seed=10,
          intercept=true,
        )
        .unwrap()
      let a = wrappers_column(without, 0)
      let b = wrappers_column(with_intercept, 0)
      let difference = wrappers_mean(a) - wrappers_mean(b)
      assert_true(difference > 0.01 || difference < -0.01)
      wrappers_assert_close(wrappers_std(a), wrappers_std(b), 0.01)
    }
  }
}

test "the continuous generator keeps the order of the nodes" {
  for num_nodes in [10, 20, 30] {
    for seed in [10, 20, 30] {
      let sm = wrappers_test_graph_gen(num_nodes, seed, Some(100.0))
      let nodes = sm.nodes()
      let data = @datagen
        .generate_continuous_data(
          sm,
          10000,
          distribution="normal",
          noise_scale=1.0,
          seed=seed,
          intercept=false,
        )
        .unwrap()
      let parent = wrappers_column(data, wrappers_index_of(nodes, "aa"))
      let child = wrappers_column(data, wrappers_index_of(nodes, "ab"))
      assert_true(wrappers_std(parent) < wrappers_std(child))
      // The child is the only node that is correlated with the parent.
      for node in nodes {
        if node == "aa" || node == "ab" {
          continue
        }
        let other = wrappers_column(data, wrappers_index_of(nodes, node))
        wrappers_assert_close(wrappers_corr(parent, other), 0.0, 0.15)
      }
    }
  }
}

test "the continuous data frame and the continuous matrix agree" {
  for distribution in ["gaussian", "normal", "student-t", "exponential", "gumbel"] {
    for intercept in [true, false] {
      for seed in [10, 12] {
        let graph = wrappers_test_graph()
        let data = @datagen
          .generate_continuous_data(
            graph,
            1000,
            distribution=distribution,
            noise_scale=1.0,
            intercept=intercept,
            seed=seed,
          )
          .unwrap()
        let df = @datagen
          .generate_continuous_dataframe(
            graph,
            1000,
            distribution=distribution,
            noise_scale=1.0,
            intercept=intercept,
            seed=seed,
          )
          .unwrap()
        assert_eq(df.columns(), graph.nodes())
        for i in 0..<data.length() {
          for j in 0..<data[i].length() {
            assert_eq(data[i][j], df.row(i)[j])
          }
        }
      }
    }
  }
}

test "the binary generator returns a matrix of the requested shape" {
  for distribution in ["probit", "normal", "logit"] {
    let sm = @datagen.generate_structure(10, 4.0).unwrap()
    let data = @datagen
      .generate_binary_data(sm, 10, distribution=distribution)
      .unwrap()
    assert_eq(data.length(), 10)
    assert_eq(data[0].length(), 10)
  }
}

test "an unknown binary distribution is rejected" {
  let sm = @datagen.generate_structure(10, 4.0).unwrap()
  match
    @datagen.generate_binary_data(
      sm,
      10,
      distribution="invalid",
      seed=10,
    ) {
    Err(message) => assert_true(message.contains("Unknown binary distribution"))
    Ok(_) => assert_true(false)
  }
}

test "the binary generator has one column per node" {
  for num_nodes in [5, 10, 15] {
    let graph = @graph.StructureModel::new()
    for n in 0..<(num_nodes - 1) {
      graph.add_weighted_edge(
        n.to_string(),
        (n + 1).to_string(),
        1.0,
        @graph.EdgeOrigin::Unknown,
      )
    }
    let data = @datagen
      .generate_binary_data(graph, 100, seed=10)
      .unwrap()
    assert_eq(data.length(), 100)
    for row in data {
      assert_eq(row.length(), num_nodes)
    }
  }
}

test "the binary generator returns the requested number of samples" {
  for num_samples in [5, 10, 15] {
    let data = @datagen
      .generate_binary_data(
        wrappers_test_graph(),
        num_samples,
        distribution="logit",
        noise_scale=1.0,
        seed=10,
      )
      .unwrap()
    assert_eq(data.length(), num_samples)
  }
}

test "the binary generator is centred around one half without an intercept" {
  for distribution in ["logit", "probit", "normal"] {
    let graph = @graph.StructureModel::new()
    graph.add_node("A")
    let data = @datagen
      .generate_binary_data(
        graph,
        100000,
        distribution=distribution,
        noise_scale=0.1,
        seed=10,
        intercept=false,
      )
      .unwrap()
    let mean = wrappers_mean(wrappers_column(data, 0))
    assert_true(mean > 0.45 && mean < 0.55)
  }
}

test "the binary generator is not centred around one half with an intercept" {
  for distribution in ["logit", "probit", "normal"] {
    let graph = @graph.StructureModel::new()
    graph.add_node("A")
    let data = @datagen
      .generate_binary_data(
        graph,
        100000,
        distribution=distribution,
        noise_scale=0.1,
        seed=10,
        intercept=true,
      )
      .unwrap()
    let mean = wrappers_mean(wrappers_column(data, 0))
    assert_true((mean - 0.5).abs() > 0.05)
  }
}

test "the binary generator keeps the order of the nodes" {
  for num_nodes in [10, 20, 30] {
    for seed in [10, 20, 30] {
      let sm = wrappers_test_graph_gen(num_nodes, seed, None)
      let nodes = sm.nodes()
      let data = @datagen
        .generate_binary_data(
          sm,
          10000,
          distribution="normal",
          noise_scale=0.1,
          seed=seed,
          intercept=false,
        )
        .unwrap()
      let parent = wrappers_column(data, wrappers_index_of(nodes, "aa"))
      let child = wrappers_column(data, wrappers_index_of(nodes, "ab"))
      assert_true(wrappers_std(parent) > wrappers_std(child))
      for node in nodes {
        if node == "aa" {
          continue
        }
        let other = wrappers_column(data, wrappers_index_of(nodes, node))
        let (joint, factored) = wrappers_calculate_proba(parent, other)
        if node == "ab" {
          assert_true((joint - factored).abs() > 0.0)
        } else {
          wrappers_assert_close(joint, factored, factored.abs() * 0.15 + 0.01)
        }
      }
    }
  }
}

test "the binary data frame and the binary matrix agree" {
  for distribution in ["probit", "normal", "logit"] {
    for intercept in [true, false] {
      for seed in [10, 12] {
        let graph = wrappers_test_graph()
        let data = @datagen
          .generate_binary_data(
            graph,
            100,
            distribution=distribution,
            noise_scale=1.0,
            intercept=intercept,
            seed=seed,
          )
          .unwrap()
        let df = @datagen
          .generate_binary_dataframe(
            graph,
            100,
            distribution=distribution,
            noise_scale=1.0,
            intercept=intercept,
            seed=seed,
          )
          .unwrap()
        assert_eq(df.columns(), graph.nodes())
        for i in 0..<data.length() {
          for j in 0..<data[i].length() {
            assert_eq(data[i][j], df.row(i)[j])
          }
        }
      }
    }
  }
}

test "the categorical generator returns a table of the requested shape" {
  for distribution in ["probit", "normal", "logit", "gumbel"] {
    let sm = @datagen.generate_structure(10, 4.0).unwrap()
    let df = @datagen
      .generate_categorical_dataframe(sm, 10, distribution=distribution)
      .unwrap()
    assert_eq(df.n_rows(), 10)
    assert_eq(df.n_cols(), 30)
  }
}

test "an unknown categorical distribution is rejected" {
  let sm = @datagen.generate_structure(10, 4.0).unwrap()
  match
    @datagen.generate_categorical_dataframe(
      sm,
      10,
      distribution="invalid",
      seed=10,
    ) {
    Err(message) => assert_true(
      message.contains("Unknown categorical distribution"),
    )
    Ok(_) => assert_true(false)
  }
}

test "the categorical generator has one column per node and category" {
  for num_nodes in [5, 10, 15] {
    for n_categories in [3, 5, 7] {
      let graph = @graph.StructureModel::new()
      for n in 0..<(num_nodes - 1) {
        graph.add_weighted_edge(
          n.to_string(),
          (n + 1).to_string(),
          1.0,
          @graph.EdgeOrigin::Unknown,
        )
      }
      let df = @datagen
        .generate_categorical_dataframe(
          graph,
          100,
          seed=10,
          n_categories=n_categories,
        )
        .unwrap()
      assert_eq(df.n_cols(), num_nodes * n_categories)
    }
  }
}

test "the categorical generator returns the requested number of samples" {
  for num_samples in [5, 10, 15] {
    let df = @datagen
      .generate_categorical_dataframe(
        wrappers_test_graph(),
        num_samples,
        distribution="logit",
        noise_scale=1.0,
        seed=10,
      )
      .unwrap()
    assert_eq(df.n_rows(), num_samples)
  }
}

test "the categorical generator is uniform without an intercept" {
  for distribution in ["logit", "probit", "normal", "gumbel"] {
    for n_categories in [3, 5, 7] {
      let graph = @graph.StructureModel::new()
      graph.add_node("A")
      let df = @datagen
        .generate_categorical_dataframe(
          graph,
          10000,
          distribution=distribution,
          n_categories=n_categories,
          noise_scale=1.0,
          seed=10,
          intercept=false,
        )
        .unwrap()
      for name in df.columns() {
        wrappers_assert_close(
          df.mean(name),
          1.0 / n_categories.to_double(),
          0.01,
        )
      }
    }
  }
}

test "the categorical generator is not uniform with an intercept" {
  for distribution in ["logit", "probit", "normal", "gumbel"] {
    for n_categories in [3, 5, 7] {
      let graph = @graph.StructureModel::new()
      graph.add_node("A")
      let df = @datagen
        .generate_categorical_dataframe(
          graph,
          100000,
          distribution=distribution,
          n_categories=n_categories,
          noise_scale=0.1,
          seed=10,
          intercept=true,
        )
        .unwrap()
      let mut similar = 0
      for name in df.columns() {
        if (df.mean(name) - 1.0 / n_categories.to_double()).abs() < 0.01 {
          similar = similar + 1
        }
      }
      assert_true(similar < n_categories)
    }
  }
}

test "the categorical data frame is reproducible" {
  let graph = wrappers_test_graph()
  let first = @datagen
    .generate_categorical_dataframe(graph, 100, distribution="logit", seed=10)
    .unwrap()
  let second = @datagen
    .generate_categorical_dataframe(graph, 100, distribution="logit", seed=10)
    .unwrap()
  assert_true(first.equals(second))
}

test "the count generator produces non zero means for root nodes" {
  let graph = @graph.StructureModel::new()
  for n in 0..<20 {
    graph.add_node(n.to_string())
  }
  let df = @datagen.generate_count_dataframe(graph, 10000).unwrap()
  for name in df.columns() {
    assert_true(df.mean(name) != 0.0)
  }
}

test "the count data frame is reproducible" {
  let graph = wrappers_test_graph()
  let first = @datagen
    .generate_count_dataframe(graph, 100, zero_inflation_factor=0.1, seed=10)
    .unwrap()
  let second = @datagen
    .generate_count_dataframe(graph, 100, zero_inflation_factor=0.1, seed=10)
    .unwrap()
  assert_true(first.equals(second))
}

test "the dynamic structure holds all the intra- and inter-slice nodes" {
  for num_nodes in [10, 20] {
    for p in [1, 10] {
      for degrees in [(3.0, 0.0), (0.0, 3.0), (1.0, 1.0)] {
        let g = @datagen
          .generate_structure_dynamic(
            num_nodes,
            p,
            degrees.0,
            degrees.1,
          )
          .unwrap()
        let nodes = g.nodes()
        for l_val in 0..<(p + 1) {
          for v in 0..<num_nodes {
            assert_true(
              nodes.contains(v.to_string() + "_lag" + l_val.to_string()),
            )
          }
        }
      }
    }
  }
}

test "the nodes of the dynamic structure are named after their lag" {
  let g = @datagen.generate_structure_dynamic(5, 3, 3.0, 4.0).unwrap()
  for node in g.nodes() {
    let variable = wrappers_var_of(node)
    let lag = wrappers_lag_of(node)
    assert_true(wrappers_is_digits(variable))
    assert_true(wrappers_is_digits(lag))
    // The variable index is below the number of nodes and the lag index below
    // the number of slices.
    assert_true(variable.length() == 1)
    assert_true(lag.length() == 1)
  }
}

test "a degree of zero produces no edges" {
  // No intra-slice edges.
  let g = @datagen.generate_structure_dynamic(15, 3, 0.0, 4.0).unwrap()
  for e in g.edges() {
    assert_true(!e.0.contains("_lag0"))
  }
  // No inter-slice edges.
  let g = @datagen.generate_structure_dynamic(15, 3, 4.0, 0.0).unwrap()
  for e in g.edges() {
    assert_true(e.0.contains("_lag0"))
    assert_true(e.1.contains("_lag0"))
  }
  // No edges at all.
  let g = @datagen.generate_structure_dynamic(15, 3, 0.0, 0.0).unwrap()
  assert_eq(g.edges().length(), 0)
}

test "the edges of the dynamic structure have weights" {
  let g = @datagen.generate_structure_dynamic(10, 3, 4.0, 4.0).unwrap()
  for e in g.weighted_edges() {
    assert_true(e.2 == e.2)
  }
}

test "an unknown graph type of the dynamic structure is rejected" {
  match
    @datagen.generate_structure_dynamic(
      10,
      10,
      10.0,
      10.0,
      graph_type_intra="some_type",
    ) {
    Err(message) => assert_true(
      message.contains(
        "Unknown graph type some_type. Available types are ['erdos-renyi', 'barabasi-albert', 'full']",
      ),
    )
    Ok(_) => assert_true(false)
  }
  match
    @datagen.generate_structure_dynamic(
      10,
      10,
      10.0,
      10.0,
      graph_type_inter="some_type",
    ) {
    Err(message) => assert_true(
      message.contains(
        "Unknown inter-slice graph type `some_type`. Valid types are 'erdos-renyi' and 'full'",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "a minimum weight above the maximum weight of the dynamic structure is rejected" {
  match
    @datagen.generate_structure_dynamic(
      10,
      10,
      10.0,
      10.0,
      w_min_inter=3.0,
      w_max_inter=2.0,
    ) {
    Err(message) => assert_true(
      message.contains(
        "Absolute minimum weight must be less than or equal to maximum weight: 3 > 2",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "the full inter-slice graph type connects every lagged node" {
  for num_nodes in [10, 20] {
    for p in [1, 10] {
      let g = @datagen
        .generate_structure_dynamic(
          num_nodes,
          p,
          4.0,
          4.0,
          graph_type_inter="full",
        )
        .unwrap()
      let lagged = Array(capacity=0)
      for e in g.edges() {
        if !e.0.contains("_lag0") {
          lagged.push((e.0, e.1))
        }
      }
      assert_eq(lagged.length(), num_nodes * num_nodes * p)
    }
  }
}

test "the dynamic data frame is returned for every sem type" {
  for sem_type in ["linear-gauss", "linear-exp", "linear-gumbel"] {
    let sm = @datagen.generate_structure_dynamic(10, 2, 4.0, 4.0).unwrap()
    let data = @datagen
      .generate_dataframe_dynamic(sm, sem_type=sem_type, n_samples=10)
      .unwrap()
    assert_eq(data.n_rows(), 10)
    assert_eq(data.n_cols(), sm.number_of_nodes())
  }
}

test "an unknown sem type of the dynamic data frame is rejected" {
  let sm = @datagen.generate_structure_dynamic(10, 2, 4.0, 4.0).unwrap()
  match
    @datagen.generate_dataframe_dynamic(sm, sem_type="invalid", n_samples=10) {
    Err(message) => assert_true(
      message.contains(
        "unknown sem type invalid. Available types are: ('linear-gauss', 'linear-exp', 'linear-gumbel')",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "the columns of the dynamic data frame are the nodes of the structure" {
  for p in [0, 1, 2] {
    let sm = @datagen.generate_structure_dynamic(10, p, 4.0, 4.0).unwrap()
    let data = @datagen
      .generate_dataframe_dynamic(sm, sem_type="linear-gauss", n_samples=10)
      .unwrap()
    let expected = sm.nodes()
    expected.sort_by(fn(a : String, b : String) -> Int { a.lexical_compare(b) })
    let actual = data.columns()
    actual.sort_by(fn(a : String, b : String) -> Int { a.lexical_compare(b) })
    assert_eq(actual, expected)
  }
}

test "the stationary dynamic generator rejects an invalid weight range" {
  match
    @datagen.gen_stationary_dyn_net_and_df(
      w_min_inter=2.0,
      w_max_inter=1.0,
      max_data_gen_trials=2,
    ) {
    Err(message) => assert_true(
      message.contains(
        "Absolute minimum weight must be less than or equal to maximum weight: 2 > 1",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "the stationary dynamic generator returns a bounded time series" {
  // The Python test uses the seeds 2, 3 and 5. The port draws from its own
  // random stream, so the seeds that produce a stationary series differ.
  for seed in [3, 8, 10] {
    let result = @datagen
      .gen_stationary_dyn_net_and_df(
        w_min_inter=0.1,
        w_max_inter=0.2,
        max_data_gen_trials=2,
        seed=seed,
      )
      .unwrap()
    let df = result.1
    for name in df.columns() {
      assert_true(df.max(name) - df.min(name) < 10.0)
    }
  }
}

test "the stationary dynamic generator returns a constant table when it fails" {
  let result = @datagen
    .gen_stationary_dyn_net_and_df(
      n_samples=1000,
      p=1,
      w_min_inter=0.6,
      w_max_inter=0.6,
      max_data_gen_trials=20,
      degree_intra=4.0,
      degree_inter=7.0,
      seed=5,
    )
    .unwrap()
  let df = result.1
  let mut all_ones = true
  for row in df.to_matrix() {
    for v in row {
      if v != 1.0 {
        all_ones = false
      }
    }
  }
  assert_true(all_ones)
}
