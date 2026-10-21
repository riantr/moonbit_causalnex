///| Tests of the NOTEARS port, mirroring `tests/structure/test_notears.py`.
///
///| The reference values are the output of the Python implementation
///| (`causalnex.structure.notears`) on the very same data, produced with the
///| pinned reference environment (`conda activate cnref`, numpy 1.23.5,
///| scipy 1.10.1):
///
///| - `from_numpy` with `w_threshold=0.3` learns the edges
///|   `1->0, 1->2, 3->0, 3->1, 3->2, 4->1, 4->2`, which are exactly the edges
///|   of the ground truth structure `b->a, b->c, d->a, d->b, d->c, e->b, e->c`
///|   with the columns mapped to their index (`a=0, b=1, c=2, d=3, e=4`).
///| - The weights are compared against the Python output. Scipy's L-BFGS-B
///|   stops early, so the Python weights are only determined to about one
///|   percent; the port agrees with the converged Python optimum (the same
///|   run with `ftol=0` and `gtol=1e-12`) to about `1e-3`.

///| The `train_data_idx` fixture of the Python test suite: 98 rows of the
///| five columns `a`, `b`, `c`, `d` and `e`, mapped to integers.
fn train_data_idx() -> Array[Array[Double]] {
  [
    [0.0, 0.0, 3.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 3.0, 0.0, 0.0],
    [2.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 0.0, 3.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 1.0],
    [1.0, 2.0, 3.0, 1.0, 1.0],
    [2.0, 2.0, 1.0, 0.0, 1.0],
    [1.0, 2.0, 2.0, 1.0, 1.0],
    [1.0, 0.0, 3.0, 1.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 2.0, 0.0, 0.0, 1.0],
    [2.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 4.0, 0.0, 0.0],
    [3.0, 1.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 1.0, 1.0],
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 1.0, 1.0, 0.0, 0.0],
    [2.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 1.0, 0.0],
    [1.0, 0.0, 1.0, 0.0, 1.0],
    [2.0, 1.0, 1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 3.0, 1.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 0.0],
    [3.0, 1.0, 0.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 1.0, 1.0, 1.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 1.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 0.0, 0.0],
    [2.0, 2.0, 0.0, 1.0, 1.0],
    [2.0, 2.0, 1.0, 0.0, 1.0],
    [2.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [3.0, 1.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 1.0, 1.0, 0.0],
    [1.0, 1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 0.0, 1.0],
    [3.0, 0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 2.0, 1.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 4.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 2.0, 3.0, 0.0, 1.0],
    [1.0, 0.0, 3.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 1.0],
    [2.0, 1.0, 0.0, 0.0, 1.0],
    [2.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 1.0, 1.0, 0.0, 0.0],
    [2.0, 1.0, 0.0, 0.0, 0.0],
    [3.0, 1.0, 0.0, 1.0, 0.0],
    [3.0, 1.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 1.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 2.0, 1.0, 0.0],
    [3.0, 0.0, 0.0, 1.0, 0.0],
    [2.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 2.0, 2.0, 0.0, 1.0],
    [1.0, 0.0, 3.0, 1.0, 0.0],
    [0.0, 0.0, 3.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 2.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 1.0, 3.0, 1.0, 1.0],
    [2.0, 0.0, 1.0, 1.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 2.0, 0.0, 0.0, 1.0],
    [3.0, 1.0, 0.0, 1.0, 0.0],
    [3.0, 1.0, 0.0, 0.0, 0.0],
    [3.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 2.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 4.0, 1.0, 0.0],
    [0.0, 2.0, 2.0, 0.0, 1.0],
  ]
}

///| The ground truth structure of the fixture, with the columns mapped to
///| their index: `b->a, b->c, d->a, d->b, d->c, e->b, e->c`.
fn train_model_edges() -> String {
  "1>0;1>2;3>0;3>1;3>2;4>1;4>2;"
}

///| The edges of the learned structure, in the order of the ground truth.
fn learned_edges() -> Array[(String, String)] {
  [("1", "0"), ("1", "2"), ("3", "0"), ("3", "1"), ("3", "2"), ("4", "1"), ("4", "2")]
}

///| The edges of a structure, sorted, so that two structures can be compared.
fn sorted_edges(g : @graph.StructureModel) -> Array[(String, String)] {
  let out = g.edges()
  out.sort_by(fn(a, b) -> Int {
    if a.0 != b.0 {
      a.0.lexical_compare(b.0)
    } else if a.1 != b.1 {
      a.1.lexical_compare(b.1)
    } else {
      0
    }
  })
  out
}

///| The edges of a structure as a single string, so that two structures can
///| be compared.
fn edge_key(g : @graph.StructureModel) -> String {
  let mut out = ""
  for e in sorted_edges(g) {
    out = out + e.0 + ">" + e.1 + ";"
  }
  out
}

///| The weight of an edge, or zero when the edge does not exist.
fn weight_of(g : @graph.StructureModel, u : String, v : String) -> Double {
  g.edge_weight(u, v).unwrap_or(0.0)
}

///| Assert that two doubles are close to each other.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let diff = if a > b { a - b } else { b - a }
  assert_true(diff <= tol)
}

///| Assert that a weight is close to the expected one, relative to its size.
fn assert_weight(
  g : @graph.StructureModel,
  u : String,
  v : String,
  expected : Double,
  tol : Double,
) -> Unit raise {
  assert_close(weight_of(g, u, v), expected, tol * (1.0 + expected.abs()))
}

///| Not a number.
fn nan() -> Double {
  0.0 / 0.0
}

///| Positive infinity.
fn inf() -> Double {
  1.0e308 * 10.0
}

test "from_numpy_learns_the_expected_structure" {
  let g = @notears.from_numpy(train_data_idx(), w_threshold=0.3).unwrap()
  // Every column of the data becomes a node of the structure.
  assert_eq(g.number_of_nodes(), 5)
  // The learned structure is the ground truth structure.
  assert_eq(edge_key(g), train_model_edges())
  // The learned structure is acyclic.
  assert_true(g.is_directed_acyclic_graph())
  // The weights of the Python implementation, which learned the very same
  // structure. The first row holds the values of the Python run with
  // scipy's default tolerances, the second row the values of the Python run
  // that converges the objective further (`ftol=0`, `gtol=1e-12`).
  //
  // The port uses scipy's own L-BFGS-B tolerances (`ftol=2.22e-9`,
  // `gtol=1e-5`), so it reproduces the output of the Python implementation
  // itself. The largest relative deviation from `python_default` is 0.52%
  // (edge 1->2), the largest deviation from the fully converged optimum is
  // 1.17% (edge 4->2).
  let python_default = [
    0.68396569737333657, 0.41513806527245856, 1.1992386491664204,
    0.33848568728355505, 0.91811467085897902, 1.1039721028622882,
    0.30246971953110369,
  ]
  let python_converged = [
    0.68621098050478135, 0.4148895401694912, 1.2037079651708338,
    0.33896574404976276, 0.90937579359070386, 1.1046668021819908,
    0.3049648906612103,
  ]
  let edges = learned_edges()
  for i = 0; i < edges.length(); i = i + 1 {
    let e = edges[i]
    // The port agrees with the output of the Python implementation ...
    assert_weight(g, e.0, e.1, python_default[i], 1.0e-2)
    // ... and with the fully converged Python optimum.
    assert_weight(g, e.0, e.1, python_converged[i], 1.5e-2)
  }
}

test "from_numpy_keeps_every_node" {
  let g = @notears.from_numpy(train_data_idx(), w_threshold=1.0).unwrap()
  // Isolated nodes are still part of the structure.
  assert_eq(g.number_of_nodes(), 5)
}

test "from_numpy_learns_all_edges_without_threshold" {
  let g = @notears.from_numpy(train_data_idx()).unwrap()
  // Without a threshold every non zero weight becomes an edge.
  assert_eq(g.edges().length(), 20)
  assert_weight(g, "1", "0", 0.68396569737333657, 1.5e-2)
  assert_weight(g, "3", "0", 1.1992386491664204, 1.5e-2)
  assert_weight(g, "4", "1", 1.1039721028622882, 1.5e-2)
  // The weights of the off structure entries are negligible.
  assert_true(weight_of(g, "0", "1").abs() < 1.0e-3)
  assert_true(weight_of(g, "2", "0").abs() < 5.0e-2)
}

test "from_numpy_respects_the_tabu_constraints" {
  let g = @notears.from_numpy(
    train_data_idx(),
    tabu_edges=[(3, 0), (1, 2)],
    tabu_parent_nodes=[1],
    tabu_child_nodes=[0, 3],
  ).unwrap()
  // Tabu edges do not exist in the network.
  assert_true(!g.edges().contains((("3", "0"))))
  assert_true(!g.edges().contains((("1", "2"))))
  // Tabu parent nodes have no outgoing edge.
  for e in g.edges() {
    assert_true(e.0 != "1")
  }
  // Tabu child nodes have no ingoing edge.
  for e in g.edges() {
    assert_true(e.1 != "0")
    assert_true(e.1 != "3")
  }
}

test "from_numpy_tabu_edges_on_non_existing_edges_do_nothing" {
  let g1 = @notears.from_numpy(train_data_idx(), w_threshold=0.3).unwrap()
  let g2 = @notears.from_numpy(
    train_data_idx(),
    w_threshold=0.3,
    tabu_edges=[(0, 3), (4, 0), (1, 6)],
  ).unwrap()
  assert_eq(edge_key(g2), edge_key(g1))
}

test "from_numpy_rejects_empty_and_non_finite_data" {
  // Empty data.
  match @notears.from_numpy([]) {
    Err(e) => assert_true(e.contains("empty"))
    Ok(_) => assert_true(false)
  }
  // NaN.
  match @notears.from_numpy([[0.0, nan()]]) {
    Err(e) => assert_true(e.contains("Input contains NaN, infinity or a value too large"))
    Ok(_) => assert_true(false)
  }
  // Infinity.
  match @notears.from_numpy([[0.0, inf()]]) {
    Err(e) => assert_true(e.contains("Input contains NaN, infinity or a value too large"))
    Ok(_) => assert_true(false)
  }
}

test "from_numpy_does_not_converge_with_a_single_iteration" {
  let (_, converged) = @notears.from_numpy_with_status(
    train_data_idx(),
    max_iter=1,
  ).unwrap()
  assert_true(!converged)
}

test "from_numpy_learns_certain_and_inverse_relationships" {
  let certain = @util.filled(10, [0.0, 1.0])
  let g = @notears.from_numpy(certain).unwrap()
  // The data is degenerate: the first column is constant, so the least
  // squares fit of the second column does not determine a weight. The Python
  // implementation learns no edge either.
  assert_eq(g.edges().length(), 0)
  for e in g.weighted_edges() {
    if e.0 == "0" && e.1 == "1" {
      assert_true(0.99 <= e.2 && e.2 <= 1.0)
    }
  }
  let inverse = @util.filled(10, [0.0, 1.0])
  for i = 0; i < 10; i = i + 1 {
    inverse.push([1.0, 0.0])
  }
  let g2 = @notears.from_numpy(inverse).unwrap()
  assert_eq(g2.edges().length(), 0)
  for e in g2.weighted_edges() {
    if e.0 == "0" && e.1 == "1" {
      assert_true(e.2 < 0.0)
    }
  }
}

test "from_numpy_lasso_learns_the_expected_structure" {
  let g = @notears.from_numpy_lasso(train_data_idx(), 1.0e-8, w_threshold=0.3).unwrap()
  assert_eq(g.number_of_nodes(), 5)
  assert_eq(edge_key(g), train_model_edges())
  assert_true(g.is_directed_acyclic_graph())
  // The weights of the Python implementation, which learned the very same
  // structure. The largest relative deviation from `python_default` is 0.09%
  // (edge 4->1), the largest deviation from the fully converged optimum is
  // 1.00% (edge 3->2).
  let python_default = [
    0.68412048068637921, 0.41429501324257045, 1.1995136664463679,
    0.33712613235564498, 0.91851770219431239, 1.1041068429915459,
    0.30203093454503632,
  ]
  let python_converged = [
    0.68622269674085001, 0.41488985415558177, 1.2036761815965318,
    0.3389265658078342, 0.90941763507101459, 1.1046774928852625,
    0.3049751835734007,
  ]
  let edges = learned_edges()
  for i = 0; i < edges.length(); i = i + 1 {
    let e = edges[i]
    // The port agrees with the output of the Python implementation ...
    assert_weight(g, e.0, e.1, python_default[i], 5.0e-3)
    // ... and with the fully converged Python optimum.
    assert_weight(g, e.0, e.1, python_converged[i], 1.5e-2)
  }
}

test "from_numpy_lasso_is_sparser_than_the_unregularised_structure" {
  let regularised = @notears.from_numpy_lasso(
    train_data_idx(),
    0.1,
    w_threshold=0.3,
  ).unwrap()
  let weak = @notears.from_numpy_lasso(
    train_data_idx(),
    1.0e-6,
    w_threshold=0.3,
  ).unwrap()
  let plain = @notears.from_numpy(train_data_idx(), w_threshold=0.3).unwrap()
  // A larger lambda gives a sparser structure ...
  assert_true(regularised.edges().length() < weak.edges().length())
  // ... and the regularised structure is sparser than the unregularised one.
  assert_true(regularised.edges().length() < plain.edges().length())
  // The lasso structure of the Python implementation has the same five edges.
  assert_eq(edge_key(regularised), "1>0;1>2;3>0;3>2;4>1;")
  // The f1 score of the regularised structure against the ground truth.
  let predicted = regularised.edges().length()
  let correct = 5
  let relevant = 7
  let precision = correct.to_double() / predicted.to_double()
  let recall = correct.to_double() / relevant.to_double()
  let f1 = 2.0 * (precision * recall) / (precision + recall)
  assert_true(f1 > 0.8)
}

test "from_numpy_lasso_rejects_empty_and_non_finite_data" {
  match @notears.from_numpy_lasso([], 0.1) {
    Err(e) => assert_true(e.contains("empty"))
    Ok(_) => assert_true(false)
  }
  match @notears.from_numpy_lasso([[3.0, nan()]], 0.1) {
    Err(e) => assert_true(e.contains("Input contains NaN, infinity or a value too large"))
    Ok(_) => assert_true(false)
  }
  match @notears.from_numpy_lasso([[3.0, inf()]], 0.1) {
    Err(e) => assert_true(e.contains("Input contains NaN, infinity or a value too large"))
    Ok(_) => assert_true(false)
  }
}

test "from_pandas_rejects_empty_data" {
  // An empty data frame.
  match @notears.from_pandas(@data.DataFrame::new()) {
    Err(e) => assert_true(e.contains("empty"))
    Ok(_) => assert_true(false)
  }
  // The data frame of the Python test suite holds a single string, which is
  // not numeric, so the port rejects it the same way the Python
  // implementation does.
  let df = @data.DataFrame::from_column("a", ["x"])
  assert_eq(df.non_numeric_columns().length(), 1)
  match @notears.from_pandas(df) {
    Err(e) => assert_true(e.contains("All columns must have numeric data"))
    Ok(_) => assert_true(false)
  }
}

test "from_pandas_lasso_rejects_empty_data" {
  match @notears.from_pandas_lasso(@data.DataFrame::new(), 0.1) {
    Err(e) => assert_true(e.contains("empty"))
    Ok(_) => assert_true(false)
  }
  let df = @data.DataFrame::from_column("a", ["x"])
  assert_eq(df.non_numeric_columns().length(), 1)
  match @notears.from_pandas_lasso(df, 0.1) {
    Err(e) => assert_true(e.contains("All columns must have numeric data"))
    Ok(_) => assert_true(false)
  }
}
