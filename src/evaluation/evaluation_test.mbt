// The ported tests of `tests/test_metrics.py`.
//
// The Python tests build their data on the fly. The tables are rebuilt here
// the same way, so that the ported assertions are the same assertions.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| A table with the three columns `a`, `b` and `c`.
fn build_table(
  a_values : Array[Int],
  b_values : Array[Int],
  c_values : Array[Int],
) -> @estimator.Table {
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

///| The structure of the ROC tests: `a -> c` and `b -> c`.
fn roc_structure() -> @graph.StructureModel {
  @graph.StructureModel::from_weighted_edges(
    [("a", "c", 1.0), ("b", "c", 1.0)],
    @graph.EdgeOrigin::Unknown,
  )
}

///| The network of the ROC tests, fitted on the training data.
fn roc_network(train : @estimator.Table) -> @evaluation.MiniBayesianNetwork {
  @evaluation.MiniBayesianNetwork::new(roc_structure())
    .fit_node_states(train)
    .fit_cpds(train)
}

///| The training data of the "incorrect" tests: `c = 1` is always more
///| likely, to varying amounts.
fn train_incorrect() -> @estimator.Table {
  let a_values = Array(capacity=0)
  let b_values = Array(capacity=0)
  let c_values = Array(capacity=0)
  for a in 0..<3 {
    for b in 0..<3 {
      a_values.push(a)
      b_values.push(b)
      c_values.push(0)
    }
  }
  for a in 0..<3 {
    for b in 0..<3 {
      for _ in 0..<(a * 1000 + b * 1000 + 1000) {
        a_values.push(a)
        b_values.push(b)
        c_values.push(1)
      }
    }
  }
  build_table(a_values, b_values, c_values)
}

///| The test data of the "incorrect" tests: `c = 0` is more likely, the
///| opposite of the training data.
fn test_incorrect() -> @estimator.Table {
  let a_values = Array(capacity=0)
  let b_values = Array(capacity=0)
  let c_values = Array(capacity=0)
  for a in 0..<3 {
    for b in 0..<3 {
      for _ in 0..<1000 {
        a_values.push(a)
        b_values.push(b)
        c_values.push(0)
      }
    }
  }
  for a in 0..<3 {
    for b in 0..<3 {
      a_values.push(a)
      b_values.push(b)
      c_values.push(1)
    }
  }
  build_table(a_values, b_values, c_values)
}

///| The training data of the "accurate" tests: the state of `c` is determined
///| by the quadrant of `a` and `b`.
///
///| `zero_repeat` is the number of rows of the classes that dominate their
///| quadrant; the Python test uses 10 for the ROC curve and 1 for the area
///| under the curve.
fn train_accurate(zero_repeat : Int) -> @estimator.Table {
  let a_values = Array(capacity=0)
  let b_values = Array(capacity=0)
  let c_values = Array(capacity=0)
  for a in 0..<2 {
    for b in 0..<2 {
      for _ in 0..<zero_repeat {
        a_values.push(a)
        b_values.push(b)
        c_values.push(0)
      }
      for _ in 0..<(a * 10 + b * 10 + 1000) {
        a_values.push(a)
        b_values.push(b)
        c_values.push(1)
      }
    }
  }
  for a in 2..<4 {
    for b in 2..<4 {
      for _ in 0..<(a * 10 + b * 10 + 1000) {
        a_values.push(a)
        b_values.push(b)
        c_values.push(0)
      }
      for _ in 0..<zero_repeat {
        a_values.push(a)
        b_values.push(b)
        c_values.push(1)
      }
    }
  }
  build_table(a_values, b_values, c_values)
}

///| The test data of the "random" tests: the state of `c` is a coin flip.
///
///| The Python test draws the state with the unseeded `random` module, so the
/// port draws it with the MT19937 of numpy instead. The property of the test
/// holds for any unbiased draw.
fn test_random() -> @estimator.Table {
  let a_values = Array(capacity=0)
  let b_values = Array(capacity=0)
  let c_values = Array(capacity=0)
  let state = @estimator.mt19937_init(22L)
  for a in 0..<3 {
    for b in 0..<3 {
      for _ in 0..<1000 {
        let draw = @estimator.mt19937_uniform01(state)
        a_values.push(a)
        b_values.push(b)
        c_values.push(if draw < 0.5 { 0 } else { 1 })
      }
    }
  }
  build_table(a_values, b_values, c_values)
}

///| The network of the classification report tests: the structure learned by
///| NOTEARS on the training data of the test suite.
fn fitted_network() -> @evaluation.MiniBayesianNetwork {
  let data = @evaluation.train_data_discrete()
  @evaluation.MiniBayesianNetwork::new(@evaluation.learned_structure())
    .fit_node_states(data)
    .fit_cpds(data)
}

test "the roc of incorrect predictions has a false positive rate below the true positive rate" {
  let train = train_incorrect()
  let bn = roc_network(train)
  // The state 1 of `c` is almost certain in the training data.
  let cpd = bn.cpds().get("c").unwrap()
  for column in 0..<cpd.n_cols() {
    assert_close(cpd.get(1, column), 1.0, 0.02)
  }
  // In the test data `c = 0` is more likely, the opposite of the training.
  let (roc, _auc) = @evaluation.roc_auc(bn, test_incorrect(), "c")
  assert_true(roc.length() > 3)
  for point in roc {
    let fpr = point.0
    let tpr = point.1
    if tpr != 0.0 && tpr != 1.0 {
      assert_true(fpr > tpr)
    }
  }
}

test "the auc of incorrect predictions is close to zero" {
  let train = train_incorrect()
  let bn = roc_network(train)
  let (_roc, auc) = @evaluation.roc_auc(bn, test_incorrect(), "c")
  assert_close(auc, 0.0, 0.001)
}

test "the roc of random predictions has a unit gradient" {
  let train = train_incorrect()
  let bn = roc_network(train)
  let (roc, _auc) = @evaluation.roc_auc(bn, test_random(), "c")
  assert_true(roc.length() > 3)
  for point in roc {
    assert_close(point.0, point.1, 0.03)
  }
}

test "the auc of random predictions is half" {
  let train = train_incorrect()
  let bn = roc_network(train)
  let (_roc, auc) = @evaluation.roc_auc(bn, test_random(), "c")
  assert_close(auc, 0.5, 0.03)
}

test "the roc of accurate predictions has a true positive rate above the false positive rate" {
  let train = train_accurate(10)
  let bn = roc_network(train)
  let (roc, _auc) = @evaluation.roc_auc(bn, train, "c")
  for point in roc {
    let fpr = point.0
    let tpr = point.1
    if tpr != 0.0 && tpr != 1.0 {
      assert_true(tpr > fpr)
    }
  }
}

test "the auc of accurate predictions is one" {
  let train = train_accurate(1)
  let bn = roc_network(train)
  let (_roc, auc) = @evaluation.roc_auc(bn, train, "c")
  assert_close(auc, 1.0, 0.001)
}

test "the auc is still calculated correctly with a state missing in the test set" {
  let train = train_accurate(1)
  let bn = roc_network(train)
  // Only the rows with `c = 1` are kept.
  let c_values = train.column("c")
  let rows = Array(capacity=0)
  for i in 0..<c_values.length() {
    if c_values[i].as_int() == 1 {
      rows.push(i)
    }
  }
  assert_true(rows.length() > 0)
  let a_column = Array(capacity=rows.length())
  let b_column = Array(capacity=rows.length())
  let c_column = Array(capacity=rows.length())
  for r in rows {
    a_column.push(train.column("a")[r])
    b_column.push(train.column("b")[r])
    c_column.push(train.column("c")[r])
  }
  let sample = @estimator.Table::new()
  sample.assign("a", a_column)
  sample.assign("b", b_column)
  sample.assign("c", c_column)
  let (_roc, auc) = @evaluation.roc_auc(bn, sample, "c")
  assert_close(auc, 1.0, 0.01)
}

test "the auc of a node without parents is half" {
  let train = train_accurate(1)
  let bn = roc_network(train)
  let (_roc, auc) = @evaluation.roc_auc(bn, train, "a")
  assert_close(auc, 0.5, 0.01)
}

test "the auc of accurate predictions is one after the numbers are mapped to strings" {
  let train = train_accurate(1)
  // The state of `c` is remapped to strings.
  let c_column = Array(capacity=train.n_rows())
  for v in train.column("c") {
    c_column.push(if v.as_int() == 0 {
      @data.Value::Str("f")
    } else {
      @data.Value::Str("g")
    })
  }
  let remapped = @estimator.Table::new()
  remapped.assign("a", train.column("a"))
  remapped.assign("b", train.column("b"))
  remapped.assign("c", c_column)
  let bn = roc_network(remapped)
  let (_roc, auc) = @evaluation.roc_auc(bn, remapped, "c")
  assert_close(auc, 1.0, 0.001)
}

test "the classification report contains the data of every class" {
  let bn = fitted_network()
  let report = @evaluation.classification_report(
    bn,
    @evaluation.test_data_c_discrete(),
    "c",
  )
  for label in ["c_0", "c_1", "c_2", "c_3", "c_4"] {
    assert_true(report.get(label) is Some(_))
  }
}

test "the classification report ignores the columns that are not needed" {
  let bn = fitted_network()
  let data = @evaluation.train_data_discrete()
  let extra = Array(capacity=data.n_rows())
  for _ in 0..<data.n_rows() {
    extra.push(@data.Value::Int(1))
  }
  data.assign("NEW_COL", extra)
  let report = @evaluation.classification_report(
    bn,
    @evaluation.test_data_c_discrete(),
    "c",
  )
  assert_true(report.get("c_0") is Some(_))
}

test "the classification report of a node without parents uses the modal state" {
  let bn = fitted_network()
  let report = @evaluation.classification_report(
    bn,
    @evaluation.train_data_discrete(),
    "d",
  )
  // The network always predicts the most likely state.
  let false_scores = report.get("d_False").unwrap()
  assert_close(false_scores.recall, 1.0, 1.0e-12)
  let true_scores = report.get("d_True").unwrap()
  assert_close(true_scores.recall, 0.0, 1.0e-12)
}
