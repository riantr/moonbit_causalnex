///| The ported tree has to agree with scikit-learn node for node.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| The iris feature matrix as a list of single column matrices.
fn iris_column(j : Int) -> Array[Array[Double]] {
  let x = @dtree.iris_matrix()
  let out = Array(capacity=x.length())
  for row in x {
    out.push([row[j]])
  }
  out
}

test "the classifier over all iris features matches scikit-learn" {
  let params = @dtree.TreeParams::new(Some(3), Some(2020), 2, 1, @dtree.Criterion::Gini)
  let model = @dtree.DecisionTreeClassifier::new(params).fit(@dtree.iris_matrix(), @dtree.iris_target())
  let tree = model.tree_()
  assert_eq(tree.node_count(), 9)
  assert_eq(tree.feature(), [3, -2, 3, 2, -2, -2, 2, -2, -2])
  assert_eq(tree.children_left(), [1, -1, 3, 4, -1, -1, 7, -1, -1])
  assert_eq(tree.children_right(), [2, -1, 6, 5, -1, -1, 8, -1, -1])
  let thresholds = tree.threshold()
  assert_close(thresholds[0], 0.800000011920929, 1.0e-15)
  assert_close(thresholds[2], 1.75, 1.0e-15)
  assert_close(thresholds[3], 4.950000047683716, 1.0e-15)
  assert_close(thresholds[6], 4.8500001430511475, 1.0e-15)
  let values = tree.value()
  assert_close(values[0][0], 0.3333333333333333, 1.0e-12)
  assert_close(values[3][1], 0.9074074074074074, 1.0e-12)
  assert_close(values[6][2], 0.9782608695652174, 1.0e-12)
}

test "a single feature classifier matches scikit-learn" {
  let params = @dtree.TreeParams::new(Some(2), None, 2, 1, @dtree.Criterion::Gini)
  let model = @dtree.DecisionTreeClassifier::new(params).fit(iris_column(3), @dtree.iris_target())
  let tree = model.tree_()
  assert_eq(tree.node_count(), 5)
  assert_eq(tree.feature(), [0, -2, 0, -2, -2])
  let thresholds = tree.threshold()
  assert_close(thresholds[0], 0.800000011920929, 1.0e-15)
  assert_close(thresholds[2], 1.75, 1.0e-15)
}

test "a single feature classifier on sepal length matches scikit-learn" {
  let params = @dtree.TreeParams::new(Some(2), Some(2020), 2, 1, @dtree.Criterion::Gini)
  let model = @dtree.DecisionTreeClassifier::new(params).fit(iris_column(0), @dtree.iris_target())
  let tree = model.tree_()
  assert_eq(tree.node_count(), 7)
  assert_eq(tree.feature(), [0, 0, -2, -2, 0, -2, -2])
  let thresholds = tree.threshold()
  assert_close(thresholds[0], 5.450000047683716, 1.0e-15)
  assert_close(thresholds[1], 4.8500001430511475, 1.0e-15)
  assert_close(thresholds[4], 6.1499998569488525, 1.0e-15)
}

test "a single feature classifier on petal length matches scikit-learn" {
  let params = @dtree.TreeParams::new(Some(2), Some(2020), 2, 1, @dtree.Criterion::Gini)
  let model = @dtree.DecisionTreeClassifier::new(params).fit(iris_column(2), @dtree.iris_target())
  let tree = model.tree_()
  assert_eq(tree.node_count(), 5)
  assert_eq(tree.feature(), [0, -2, 0, -2, -2])
  let thresholds = tree.threshold()
  assert_close(thresholds[0], 2.449999988079071, 1.0e-15)
  assert_close(thresholds[2], 4.75, 1.0e-15)
}

test "the regressor over the diabetes feature matches scikit-learn" {
  let params = @dtree.TreeParams::new(Some(2), None, 2, 1, @dtree.Criterion::SquaredError)
  let x = Array(capacity=@dtree.diabetes_s6().length())
  for v in @dtree.diabetes_s6() {
    x.push([v])
  }
  let model = @dtree.DecisionTreeRegressor::new(params).fit(x, @dtree.diabetes_target())
  let tree = model.tree_()
  assert_eq(tree.node_count(), 7)
  assert_eq(tree.feature(), [0, 0, -2, -2, 0, -2, -2])
  let thresholds = tree.threshold()
  assert_close(thresholds[0], 0.03413021191954613, 1.0e-15)
  assert_close(thresholds[1], -0.03214349877089262, 1.0e-15)
  assert_close(thresholds[4], 0.12318551167845726, 1.0e-15)
}

test "the classifier on the 50 row sample matches scikit-learn" {
  let (sepal, target) = @dtree.iris_sample_50()
  let x = Array(capacity=sepal.length())
  for v in sepal {
    x.push([v])
  }
  let params = @dtree.TreeParams::new(Some(2), None, 2, 1, @dtree.Criterion::Gini)
  let model = @dtree.DecisionTreeClassifier::new(params).fit(x, target)
  let tree = model.tree_()
  assert_eq(tree.node_count(), 5)
  assert_eq(tree.feature(), [0, -2, 0, -2, -2])
  let thresholds = tree.threshold()
  assert_close(thresholds[0], 5.1499998569488525, 1.0e-15)
  assert_close(thresholds[2], 6.25, 1.0e-15)
}

test "the classifier predicts the iris classes" {
  let params = @dtree.TreeParams::new(Some(3), Some(2020), 2, 1, @dtree.Criterion::Gini)
  let model = @dtree.DecisionTreeClassifier::new(params).fit(@dtree.iris_matrix(), @dtree.iris_target())
  let predictions = model.predict(@dtree.iris_matrix())
  assert_eq(predictions.length(), 150)
  // The tree reproduces the training labels of the iris dataset.
  let target = @dtree.iris_target()
  let mut correct = 0
  for i = 0; i < 150; i = i + 1 {
    if predictions[i] == target[i] {
      correct = correct + 1
    }
  }
  assert_true(correct > 140)
}
