///| The threshold extraction of `causalnex.utils.decision_tree_tools`.

test "extract_thresholds_from_dtree returns the thresholds per feature" {
  let params = @dtree.TreeParams::new(Some(3), Some(2020), 2, 1, @dtree.Criterion::Gini)
  let model = @dtree.DecisionTreeClassifier::new(params).fit(@dtree.iris_matrix(), @dtree.iris_target())
  let thresholds = @dtree.extract_thresholds_from_classifier(model, 4)
  assert_eq(thresholds.length(), 4)
  // The tree never splits on the first two features.
  assert_eq(thresholds[0].length(), 0)
  assert_eq(thresholds[1].length(), 0)
  assert_eq(thresholds[2].length(), 2)
  assert_eq(thresholds[3].length(), 2)
  assert_close(thresholds[2][0], 4.8500001430511475, 1.0e-15)
  assert_close(thresholds[2][1], 4.950000047683716, 1.0e-15)
  assert_close(thresholds[3][0], 0.800000011920929, 1.0e-15)
  assert_close(thresholds[3][1], 1.75, 1.0e-15)
}

test "extract_thresholds_from_dtree works for a regressor" {
  let params = @dtree.TreeParams::new(Some(2), None, 2, 1, @dtree.Criterion::SquaredError)
  let x = Array(capacity=@dtree.diabetes_s6().length())
  for v in @dtree.diabetes_s6() {
    x.push([v])
  }
  let model = @dtree.DecisionTreeRegressor::new(params).fit(x, @dtree.diabetes_target())
  let thresholds = @dtree.extract_thresholds_from_regressor(model, 1)
  assert_eq(thresholds.length(), 1)
  assert_eq(thresholds[0].length(), 3)
  assert_close(thresholds[0][0], -0.03214349877089262, 1.0e-15)
  assert_close(thresholds[0][1], 0.03413021191954613, 1.0e-15)
  assert_close(thresholds[0][2], 0.12318551167845726, 1.0e-15)
}
