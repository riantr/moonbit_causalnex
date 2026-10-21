///| Tests of the scikit-learn style wrappers of the NOTEARS structure model.
///
/// Mirroring `tests/structure/test_sklearn.py`.
///
/// The Python tests use the pseudo random data of `numpy.random`; the port
/// uses a deterministic pseudo random generator, so the numbers differ but
/// the assertions hold.

///| The `i`-th pseudo random uniform of `[0, 1)`.
fn uniform(i : Int, seed : Int) -> Double {
  let x = (i.to_double() + 1.0) * 12.9898 + (seed.to_double() + 1.0) * 78.233
  let s = @math.sin(x) * 43758.5453
  s - s.floor()
}

///| A matrix of pseudo random normal values.
fn normal_matrix(n : Int, k : Int, seed : Int) -> Array[Array[Double]] {
  let out = Array(capacity=n)
  for i in 0..<n {
    let row = Array(capacity=k)
    for j in 0..<k {
      let u1 = uniform(i * k + j, seed)
      let u2 = uniform(i * k + j + 1, seed + 7919)
      // The logarithm needs a strictly positive argument.
      let u1 = if u1 <= 0.0 { 1.0e-10 } else { u1 }
      let radius = (-2.0 * @math.ln(u1)).sqrt()
      row.push(radius * @math.cos(2.0 * @math.PI * u2))
    }
    out.push(row)
  }
  out
}

///| A column of pseudo random normal values.
fn normal_column(n : Int, seed : Int) -> Array[Double] {
  let matrix = normal_matrix(n, 1, seed)
  let out = Array(capacity=n)
  for row in matrix {
    out.push(row[0])
  }
  out
}

///| A data frame of the given columns.
fn frame_of(
  columns : Array[String],
  matrix : Array[Array[Double]],
) -> @data.DataFrame {
  let df = @data.DataFrame::new()
  for j in 0..<columns.length() {
    let values = Array(capacity=matrix.length())
    for row in matrix {
      values.push(@data.Value::Float(row[j]))
    }
    df.assign(columns[j], values)
  }
  df
}

///| A data frame with a single column.
fn frame_of_column(
  name : String,
  values : Array[Double],
) -> @data.DataFrame {
  let df = @data.DataFrame::new()
  let column = Array(capacity=values.length())
  for v in values {
    column.push(@data.Value::Float(v))
  }
  df.assign(name, column)
  df
}

///| A series of the given values.
fn series_of(name : String, values : Array[Double]) -> @data.Series {
  let out = Array(capacity=values.length())
  for v in values {
    out.push(@data.Value::Float(v))
  }
  @data.Series::named(name, out)
}

///| A series of the given integer values.
fn int_series_of(name : String, values : Array[Int]) -> @data.Series {
  let out = Array(capacity=values.length())
  for v in values {
    out.push(@data.Value::Int(v))
  }
  @data.Series::named(name, out)
}

///| Assert that two doubles are close to each other.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let diff = if a > b { a - b } else { b - a }
  assert_true(diff <= tol)
}

///| The features of a frame, by name.
fn feature_index(features : Array[String], name : String) -> Int {
  for i in 0..<features.length() {
    if features[i] == name {
      return i
    }
  }
  -1
}

test "the parameters of the estimator are readable" {
  let params = @dagsklearn.DAGParams::new(
    alpha=0.1,
    beta=0.2,
    threshold=0.3,
    fit_intercept=false,
    standardize=true,
    dependent_target=false,
    enforce_dag=true,
  )
  let reg = @dagsklearn.DAGRegressor::new(params)
  assert_close(reg.get_params().alpha(), 0.1, 0.0)
  assert_close(reg.get_params().beta(), 0.2, 0.0)
  assert_close(reg.get_params().threshold(), 0.3, 0.0)
  assert_true(!reg.get_params().fit_intercept())
  assert_true(reg.get_params().standardize())
  assert_true(!reg.get_params().dependent_target())
  assert_true(reg.get_params().enforce_dag())
  // The parameters can be replaced.
  let updated = reg.set_params(
    @dagsklearn.DAGParams::update(reg.get_params(), alpha=Some(0.5)),
  )
  assert_close(updated.get_params().alpha(), 0.5, 0.0)
  assert_close(updated.get_params().beta(), 0.2, 0.0)
}

test "predicting_before_fitting_raises_an_error" {
  let reg = @dagsklearn.DAGRegressor::new(@dagsklearn.DAGParams::default())
  let x = frame_of(["a", "b"], normal_matrix(20, 2, 1))
  match reg.predict(x) {
    Ok(_) => abort("expected an error")
    Err(e) => assert_true(e.contains("not fitted yet"))
  }
  let clf = @dagsklearn.DAGClassifier::new(@dagsklearn.DAGParams::default())
  match clf.predict(x) {
    Ok(_) => abort("expected an error")
    Err(e) => assert_true(e.contains("not fitted yet"))
  }
}

test "the_regressor_fits_a_frame" {
  let x = frame_of(["a", "b"], normal_matrix(40, 2, 3))
  let y = series_of("y", normal_column(40, 5))
  let reg = @dagsklearn.DAGRegressor::new(@dagsklearn.DAGParams::default())
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  assert_eq(fitted.features().length(), 2)
  // The learned structure has a node for every feature and for the target.
  assert_eq(fitted.graph_().number_of_nodes(), 3)
}

test "the_classifier_fits_a_frame" {
  let matrix = normal_matrix(40, 2, 7)
  let x = frame_of(["a", "b"], matrix)
  let y = series_of("y", normal_column(40, 9))
  let clf = @dagsklearn.DAGClassifier::new(@dagsklearn.DAGParams::default())
  let fitted = match clf.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  assert_eq(fitted.features().length(), 2)
  // The classes are the sorted distinct values of the target.
  assert_eq(fitted.classes_().length(), 40)
}

test "the_tabu_parent_nodes_are_kept" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 11))
  let y = series_of("test", normal_column(30, 13))
  let params = @dagsklearn.DAGParams::new(
    dependent_target=true,
    tabu_parent_nodes=["test"],
  )
  let reg = @dagsklearn.DAGRegressor::new(params)
  assert_true(reg.get_params().tabu_parent_nodes().contains("test"))
  let empty = @dagsklearn.DAGParams::new(
    dependent_target=true,
    tabu_parent_nodes=[],
  )
  let reg = @dagsklearn.DAGRegressor::new(empty)
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  assert_true(!fitted.get_params().tabu_parent_nodes().contains("test"))
}

test "the_hidden_layer_units_are_accepted" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 17))
  let y = series_of("y", normal_column(30, 19))
  for units in [[], [0], [1]] {
    let params = @dagsklearn.DAGParams::new(hidden_layer_units=units)
    let reg = @dagsklearn.DAGRegressor::new(params)
    match reg.fit(x, y) {
      Ok(_) => ()
      Err(e) => abort(e)
    }
  }
}

test "the_enforce_dag_flag_makes_the_graph_acyclic" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 23))
  let y = series_of("y", normal_column(30, 29))
  let params = @dagsklearn.DAGParams::new(enforce_dag=true)
  let reg = @dagsklearn.DAGRegressor::new(params)
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  assert_true(fitted.graph_().is_directed_acyclic_graph())
}

test "the_regressor_predicts_a_value_for_every_row" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 31))
  let y = series_of("y", normal_column(30, 37))
  let reg = @dagsklearn.DAGRegressor::new(@dagsklearn.DAGParams::default())
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let predicted = match fitted.predict(x) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  assert_eq(predicted.length(), 30)
}

test "the_classifier_predicts_a_class_for_every_row" {
  let matrix = normal_matrix(30, 2, 41)
  let x = frame_of(["a", "b"], matrix)
  let values = Array(capacity=30)
  for i in 0..<30 {
    values.push(if matrix[i][0] < 0.0 { 0 } else { 1 })
  }
  let y = int_series_of("y", values)
  let clf = @dagsklearn.DAGClassifier::new(@dagsklearn.DAGParams::default())
  let fitted = match clf.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let predicted = match fitted.predict(x) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  assert_eq(predicted.length(), 30)
  let probabilities = match fitted.predict_proba(x) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  assert_eq(probabilities.length(), 30)
  assert_eq(probabilities[0].length(), 2)
  for row in probabilities {
    assert_close(row[0] + row[1], 1.0, 1.0e-9)
  }
}

test "the_classifier_needs_at_least_two_classes" {
  let x = frame_of(["a", "b"], normal_matrix(20, 2, 43))
  let y = int_series_of("y", [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
  let clf = @dagsklearn.DAGClassifier::new(@dagsklearn.DAGParams::default())
  match clf.fit(x, y) {
    Ok(_) => abort("expected an error")
    Err(e) => assert_true(e.contains("at least 2 classes"))
  }
}

test "the_unsupported_target_distribution_types_are_rejected" {
  let x = frame_of(["a", "b"], normal_matrix(20, 2, 47))
  let y = series_of("y", normal_column(20, 53))
  let params = @dagsklearn.DAGParams::new(target_dist_type=Some("cat"))
  let reg = @dagsklearn.DAGRegressor::new(params)
  match reg.fit(x, y) {
    Ok(_) => abort("expected an error")
    Err(e) => assert_true(e.contains("Currently only implements"))
  }
  let params = @dagsklearn.DAGParams::new(target_dist_type=Some("cont"))
  let clf = @dagsklearn.DAGClassifier::new(params)
  match clf.fit(x, y) {
    Ok(_) => abort("expected an error")
    Err(e) => assert_true(e.contains("Currently only implements"))
  }
}

test "the_regressor_intercept_is_zero_without_an_intercept" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 59))
  let y = series_of("y", normal_column(30, 61))
  for fit_intercept in [true, false] {
    let params = @dagsklearn.DAGParams::new(fit_intercept=fit_intercept)
    let reg = @dagsklearn.DAGRegressor::new(params)
    let fitted = match reg.fit(x, y) {
      Ok(m) => m
      Err(e) => abort(e)
    }
    let intercept = fitted.intercept_()
    assert_true((intercept == 0.0) != fit_intercept)
  }
}

test "the_classifier_intercept_is_zero_without_an_intercept" {
  let matrix = normal_matrix(30, 2, 67)
  let x = frame_of(["a", "b"], matrix)
  let values = Array(capacity=30)
  for i in 0..<30 {
    values.push(if matrix[i][0] < 0.0 { 0 } else { 1 })
  }
  let y = int_series_of("y", values)
  for fit_intercept in [true, false] {
    let params = @dagsklearn.DAGParams::new(fit_intercept=fit_intercept)
    let clf = @dagsklearn.DAGClassifier::new(params)
    let fitted = match clf.fit(x, y) {
      Ok(m) => m
      Err(e) => abort(e)
    }
    let intercept = fitted.intercept_()
    assert_eq(intercept.length(), 1)
    assert_true((intercept[0] == 0.0) != fit_intercept)
  }
}

test "the_regressor_coefficient_has_the_right_sign" {
  let y = normal_column(40, 71)
  let matrix = normal_matrix(40, 1, 73)
  for i in 0..<40 {
    matrix[i].push(y[i] * -3.0)
  }
  let x = frame_of(["noise", "true_feat"], matrix)
  let y = series_of("y", y)
  let reg = @dagsklearn.DAGRegressor::new(@dagsklearn.DAGParams::default())
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let coefficients = fitted.coef_()
  let idx = feature_index(fitted.features(), "true_feat")
  assert_true(idx >= 0)
  assert_true(coefficients[idx] < 0.0)
}

test "the_regressor_feature_importances_are_positive" {
  let y = normal_column(40, 79)
  let matrix = normal_matrix(40, 1, 83)
  for i in 0..<40 {
    matrix[i].push(y[i] * -3.0)
  }
  let x = frame_of(["noise", "true_feat"], matrix)
  let y = series_of("y", y)
  let reg = @dagsklearn.DAGRegressor::new(@dagsklearn.DAGParams::default())
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let importances = fitted.feature_importances_()
  let idx = feature_index(fitted.features(), "true_feat")
  assert_true(idx >= 0)
  assert_true(importances[idx] > 0.0)
}

test "the_classifier_coefficient_has_the_right_sign" {
  let matrix = normal_matrix(40, 2, 89)
  let x = frame_of(["a", "b"], matrix)
  let values = Array(capacity=40)
  for i in 0..<40 {
    values.push(if matrix[i][0] < 0.0 { 1 } else { 0 })
  }
  let y = int_series_of("y", values)
  let params = @dagsklearn.DAGParams::new(alpha=0.1)
  let clf = @dagsklearn.DAGClassifier::new(params)
  let fitted = match clf.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let coefficients = fitted.coef_()
  assert_eq(coefficients.length(), 1)
  assert_eq(coefficients[0].length(), 2)
  assert_true(coefficients[0][0] < 0.0)
}

test "the_categorical_classifier_has_one_row_per_class" {
  let matrix = normal_matrix(40, 2, 97)
  let x = frame_of(["a", "b"], matrix)
  let values = Array(capacity=40)
  for i in 0..<40 {
    if matrix[i][0] < -0.1 {
      values.push(1)
    } else if matrix[i][0] > 0.1 {
      values.push(2)
    } else {
      values.push(0)
    }
  }
  let y = int_series_of("y", values)
  let params = @dagsklearn.DAGParams::new(alpha=0.1)
  let clf = @dagsklearn.DAGClassifier::new(params)
  let fitted = match clf.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  assert_eq(fitted.classes_().length(), 3)
  let coefficients = fitted.coef_()
  assert_eq(coefficients.length(), 3)
  assert_eq(coefficients[0].length(), 2)
  let importances = fitted.feature_importances_()
  assert_eq(importances.length(), 3)
  let intercept = fitted.intercept_()
  assert_eq(intercept.length(), 3)
  let probabilities = match fitted.predict_proba(x) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  assert_eq(probabilities[0].length(), 3)
}

test "the_count_target_is_accepted_by_the_regressor" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 101))
  let counts = Array(capacity=30)
  for i in 0..<30 {
    counts.push((i % 40).to_double())
  }
  let y = series_of("y", counts)
  let params = @dagsklearn.DAGParams::new(target_dist_type=Some("poiss"))
  let reg = @dagsklearn.DAGRegressor::new(params)
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  match fitted.predict(x) {
    Ok(p) => assert_eq(p.length(), 30)
    Err(e) => abort(e)
  }
}

test "the_ordinal_target_is_accepted_by_the_classifier" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 103))
  let values = Array(capacity=30)
  for i in 0..<30 {
    values.push(i % 3)
  }
  let y = int_series_of("y", values)
  let params = @dagsklearn.DAGParams::new(target_dist_type=Some("ord"))
  let clf = @dagsklearn.DAGClassifier::new(params)
  let fitted = match clf.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  match fitted.predict(x) {
    Ok(p) => assert_eq(p.length(), 30)
    Err(e) => abort(e)
  }
}

test "the_predictions_do_not_depend_on_the_other_rows" {
  let x_values = Array(capacity=30)
  for i in 0..<30 {
    x_values.push(i.to_double() * 3.0)
  }
  let y_values = Array(capacity=30)
  for v in x_values {
    y_values.push(v * v)
  }
  let x = frame_of_column("x", x_values)
  let y = series_of("y", y_values)
  let params = @dagsklearn.DAGParams::new(
    threshold=0.0,
    alpha=0.0,
    beta=0.5,
    fit_intercept=true,
    hidden_layer_units=[2],
    standardize=false,
  )
  let reg = @dagsklearn.DAGRegressor::new(params)
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let alone = match fitted.predict(frame_of_column("x", [10.0])) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  let joint0 = match fitted.predict(frame_of_column("x", [10.0, 0.0])) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  let joint1_input = [10.0]
  for v in x_values {
    joint1_input.push(v)
  }
  let joint1 = match fitted.predict(frame_of_column("x", joint1_input)) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  assert_close(alone[0], joint0[0], 1.0e-9)
  assert_close(alone[0], joint1[0], 1.0e-9)
  assert_close(joint0[0], joint1[0], 1.0e-9)
}

test "the_integer_and_the_float_features_give_the_same_prediction" {
  let x_values = Array(capacity=40)
  for i in 0..<40 {
    x_values.push(i.to_double() * 12.5)
  }
  let y_values = Array(capacity=40)
  for v in x_values {
    y_values.push(v * 0.5)
  }
  let x = frame_of_column("x", x_values)
  let y = series_of("y", y_values)
  let params = @dagsklearn.DAGParams::new(
    threshold=0.0,
    alpha=0.0001,
    beta=0.5,
    fit_intercept=true,
    hidden_layer_units=[2],
  )
  let reg = @dagsklearn.DAGRegressor::new(params)
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let integers = @data.DataFrame::new()
  integers.assign("x", [@data.Value::Int(0), @data.Value::Int(250), @data.Value::Int(500)])
  let floats = @data.DataFrame::new()
  floats.assign("x", [@data.Value::Float(0.0), @data.Value::Float(250.0), @data.Value::Float(500.0)])
  let from_int = match fitted.predict(integers) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  let from_float = match fitted.predict(floats) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  assert_eq(from_int.length(), 3)
  for i in 0..<3 {
    assert_close(from_int[i], from_float[i], 0.0)
  }
}

test "the_standardised_fit_predicts_the_target" {
  let x = frame_of(["a", "b"], normal_matrix(30, 2, 107))
  let y = series_of("y", normal_column(30, 109))
  let params = @dagsklearn.DAGParams::new(standardize=true)
  let reg = @dagsklearn.DAGRegressor::new(params)
  let fitted = match reg.fit(x, y) {
    Ok(m) => m
    Err(e) => abort(e)
  }
  let predicted = match fitted.predict(x) {
    Ok(p) => p
    Err(e) => abort(e)
  }
  assert_eq(predicted.length(), 30)
  // The predictions stay in the range of the target.
  for v in predicted {
    assert_true(v > -10.0 && v < 10.0)
  }
}
