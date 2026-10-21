// The ported tests of `tests/estimator/test_em.py`.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| Compare the learned CPDs with the ideal ones.
///
/// Returns the maximum absolute difference and the root mean square of the
/// differences, exactly like `compare_result_with_ideal` of the Python tests.
fn compare_result_with_ideal(
  em_cpds : Map[String, @estimator.Cpd],
  ideal : Map[String, @estimator.Cpd],
) -> (Double, Double) {
  let mut max_delta = -1.0
  let mut avg_delta = 0.0
  let mut count = 0
  for node in em_cpds.keys() {
    let learned = em_cpds.get(node).unwrap()
    let expected = ideal.get(node).unwrap()
    let mut sum = 0.0
    for i in 0..<learned.values.length() {
      let d = learned.values[i] - expected.values[i]
      let abs = if d < 0.0 { -d } else { d }
      if abs > max_delta {
        max_delta = abs
      }
      sum = sum + d * d
    }
    avg_delta = avg_delta + sum / learned.values.length().to_double()
    count = count + 1
  }
  (max_delta, (avg_delta / count.to_double()).sqrt())
}

///| A copy of a CPD with every value multiplied by `factor`.
fn scaled_cpd(cpd : @estimator.Cpd, factor : Double) -> @estimator.Cpd {
  let values = Array(capacity=cpd.values.length())
  for i in 0..<cpd.values.length() {
    values.push(cpd.values[i] * factor)
  }
  @estimator.Cpd::new(cpd.node, cpd.var_states, cpd.evidence, cpd.evidence_states, values)
}

///| A copy of a CPD with every value shifted by `delta`.
fn shifted_cpd(cpd : @estimator.Cpd, delta : Double) -> @estimator.Cpd {
  let values = Array(capacity=cpd.values.length())
  for i in 0..<cpd.values.length() {
    values.push(cpd.values[i] + delta)
  }
  @estimator.Cpd::new(cpd.node, cpd.var_states, cpd.evidence, cpd.evidence_states, values)
}

///| A CPD built from a table of values.
fn table_cpd(
  node : String,
  parents : Array[String],
  rows : Array[Array[Double]],
  factor : Double,
) -> @estimator.Cpd {
  let var_states = [
    @data.Value::Int(0),
    @data.Value::Int(1),
    @data.Value::Int(2),
  ]
  let evidence_states = Array(capacity=parents.length())
  for _ in 0..<parents.length() {
    evidence_states.push(var_states.copy())
  }
  let values = Array(capacity=rows.length() * rows[0].length())
  for r in 0..<rows.length() {
    for c in 0..<rows[r].length() {
      values.push(rows[r][c] * factor)
    }
  }
  @estimator.Cpd::new(node, var_states, parents, evidence_states, values)
}

///| The largest absolute difference between two sets of CPDs.
fn max_cpd_difference(
  a : Map[String, @estimator.Cpd],
  b : Map[String, @estimator.Cpd],
) -> Double {
  let mut delta = 0.0
  for node in a.keys() {
    let left = a.get(node).unwrap()
    let right = b.get(node).unwrap()
    for i in 0..<left.values.length() {
      let d = left.values[i] - right.values[i]
      let abs = if d < 0.0 { -d } else { d }
      if abs > delta {
        delta = abs
      }
    }
  }
  delta
}

test "test_em_no_missing_data" {
  let fixture = @estimator.naive_bayes_no_missing()
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    n_jobs = 1,
  ).unwrap()
  em.run(50, stopping_delta=0.001)
  let ideal = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let (max_error, _) = compare_result_with_ideal(em.cpds(), ideal)
  assert_true(max_error == 0.0)
}

test "test_em_missing_data" {
  let fixture = @estimator.naive_bayes_missing()
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    n_jobs = 1,
  ).unwrap()
  em.run(50, stopping_delta=0.001)
  let ideal = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let (max_error, rmse_error) = compare_result_with_ideal(em.cpds(), ideal)
  assert_true(max_error < 0.02)
  assert_true(rmse_error < 1.0e-2)
}

test "test_em_no_parents" {
  let fixture = @estimator.naive_bayes_no_parents()
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    n_jobs = 1,
  ).unwrap()
  em.run(50, stopping_delta=0.001)
  let ideal = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let (max_error, rmse_error) = compare_result_with_ideal(em.cpds(), ideal)
  assert_true(max_error < 0.02)
  assert_true(rmse_error < 1.0e-2)
}

test "test_em_likelihood_always_go_up" {
  let fixture = @estimator.naive_bayes_likelihood_up()
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    n_jobs = 1,
  ).unwrap()
  let mut likelihood_old = -1.0 / 0.0
  for _ in 0..<50 {
    let likelihood = em.compute_total_likelihood()
    assert_true(likelihood > likelihood_old)
    likelihood_old = likelihood
    let _ = em.e_step()
    let _ = em.m_step()
    em.apply_box_constraints()
    let delta = em.stopping_criteria()
    if delta < 0.01 {
      break
    }
  }
}

test "test_initial_params_provided" {
  let fixture = @estimator.naive_bayes_big()
  let correct = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let initial = Map([], capacity=3)
  for node in ["z", "c_0", "c_1"] {
    initial.set(node, correct.get(node).unwrap())
  }
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    initial_params = @estimator.InitialParams::Fixed(initial),
  ).unwrap()
  em.run(20, stopping_delta=0.001)
  let ideal = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let (max_error, rmse_error) = compare_result_with_ideal(em.cpds(), ideal)
  assert_true(max_error < 0.01)
  assert_true(rmse_error < 4.0e-3)
}

test "test_invalid_initial_params_dict" {
  let fixture = @estimator.naive_bayes_small()
  let wrong = Map([], capacity=1)
  wrong.set(
    "xyd",
    @estimator.initialise_node_cpd("z", fixture.states(), fixture.structure()),
  )
  let result = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    initial_params = @estimator.InitialParams::Fixed(wrong),
  )
  assert_true(result is Err(_))
}

test "test_get_default_priors" {
  let fixture = @estimator.naive_bayes_small()
  let priors = @estimator.get_default_priors(fixture.structure(), fixture.states(), "z")
  assert_eq(priors.length(), 3)
  for node in priors.keys() {
    let prior = priors.get(node).unwrap()
    for v in prior.values {
      assert_true(v == 0.0)
    }
  }
}

test "test_em_with_priors" {
  let fixture = @estimator.naive_bayes_small()
  let priors = @estimator.get_default_priors(fixture.structure(), fixture.states(), "z")
  priors.set(
    "c_0",
    table_cpd(
      "c_0",
      ["z"],
      [[0.61, 0.0, 0.34], [0.39, 0.6, 0.0], [0.0, 0.4, 0.66]],
      70.0,
    ),
  )
  priors.set(
    "c_1",
    table_cpd(
      "c_1",
      ["z"],
      [[0.61, 0.0, 0.4], [0.39, 0.6, 0.0], [0.0, 0.4, 0.6]],
      70.0,
    ),
  )
  priors.set(
    "z",
    table_cpd(
      "z",
      ["p_0"],
      [[0.91, 0.0, 0.08], [0.09, 0.89, 0.0], [0.0, 0.11, 0.92]],
      70.0,
    ),
  )
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    priors = priors,
  ).unwrap()
  em.run(20, stopping_delta=0.01)
  let ideal = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let (max_error, rmse_error) = compare_result_with_ideal(em.cpds(), ideal)
  assert_true(max_error < 0.02)
  assert_true(rmse_error < 1.0e-2)
}

test "test_em_with_close_priors" {
  let fixture = @estimator.naive_bayes_small()
  let correct = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let priors = @estimator.get_default_priors(fixture.structure(), fixture.states(), "z")
  for node in ["c_1", "c_0", "z"] {
    priors.set(node, scaled_cpd(correct.get(node).unwrap(), 200.0))
  }
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    priors = priors,
  ).unwrap()
  em.run(20, stopping_delta=0.01)
  let ideal = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let (max_error, rmse_error) = compare_result_with_ideal(em.cpds(), ideal)
  assert_true(max_error < 0.01)
  assert_true(rmse_error < 4.0e-3)
}

test "test_default_priors_do_not_affect_result" {
  let fixture = @estimator.naive_bayes_small()
  let priors = @estimator.get_default_priors(fixture.structure(), fixture.states(), "z")
  let em_box = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    priors = priors,
  ).unwrap()
  em_box.run(20, stopping_delta=0.06)
  let em_no_box = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
  ).unwrap()
  em_no_box.run(20, stopping_delta=0.06)
  assert_true(max_cpd_difference(em_box.cpds(), em_no_box.cpds()) < 1.0e-15)
}

test "test_default_boxes" {
  let fixture = @estimator.naive_bayes_small()
  let box = @estimator.get_default_box(fixture.structure(), fixture.states(), "z")
  assert_eq(box.min.length(), 3)
  assert_eq(box.max.length(), 3)
  for node in box.min.keys() {
    let lower = box.min.get(node).unwrap()
    let upper = box.max.get(node).unwrap()
    for v in lower.values {
      assert_true(v == 0.0)
    }
    for v in upper.values {
      assert_true(v == 1.0)
    }
  }
}

test "test_em_with_close_box_constraints" {
  let fixture = @estimator.naive_bayes_big()
  let correct = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let min = Map([], capacity=3)
  let max = Map([], capacity=3)
  for node in ["c_1", "c_0", "z"] {
    min.set(node, shifted_cpd(correct.get(node).unwrap(), -0.0001))
    max.set(node, shifted_cpd(correct.get(node).unwrap(), 0.0001))
  }
  let box = @estimator.BoxConstraints::new(min, max)
  let em = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    box_constraints = box,
  ).unwrap()
  em.run(20, stopping_delta=0.01)
  let ideal = @estimator.maximum_likelihood_cpds(fixture.structure(), fixture.complete_data(), fixture.states())
  let (max_error, rmse_error) = compare_result_with_ideal(em.cpds(), ideal)
  assert_true(max_error < 0.0002)
  assert_true(rmse_error < 1.0e-4)
}

test "test_default_boxes_do_not_affect_result" {
  let fixture = @estimator.naive_bayes_small()
  let box = @estimator.get_default_box(fixture.structure(), fixture.states(), "z")
  let em_box = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    box_constraints = box,
  ).unwrap()
  em_box.run(20, stopping_delta=0.06)
  let em_no_box = @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
  ).unwrap()
  em_no_box.run(20, stopping_delta=0.06)
  assert_true(max_cpd_difference(em_box.cpds(), em_no_box.cpds()) < 1.0e-15)
}

test "test_mt19937_matches_numpy" {
  let state = @estimator.mt19937_init(22L)
  assert_close(@estimator.mt19937_uniform01(state), 0.20846053735884262, 1.0e-15)
  assert_close(@estimator.mt19937_uniform01(state), 0.4816810617633659, 1.0e-15)
  assert_close(@estimator.mt19937_uniform01(state), 0.4205380353143747, 1.0e-15)
  assert_close(@estimator.mt19937_uniform01(state), 0.8591819985213441, 1.0e-15)
}
