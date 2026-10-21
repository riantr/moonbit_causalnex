///| The port of `tests/discretiser/test_base.py`.

///| The abstract base class of the supervised discretisation methods.
fn abstract_method() -> @discretiser.AbstractSupervisedDiscretiserMethod {
  @discretiser.AbstractSupervisedDiscretiserMethod::new()
}

test "the fit of the abstract method is not implemented" {
  let obj = abstract_method()
  match
    obj.fit(["petal width (cm)"], [], [], false) {
    Err(message) => assert_true(message.contains("The method is not implemented"))
    Ok(_) => assert_true(false)
  }
}

test "the fit transform of the abstract method is not implemented" {
  let obj = abstract_method()
  match
    obj.fit_transform(["petal width (cm)"], [], [], false) {
    Err(message) => assert_true(
      message.contains(
        "fit_transform is not implemented. Please use .fit() and .transform() separately",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "the abstract method starts without thresholds and without features" {
  let obj = abstract_method()
  assert_eq(obj.feat_names().length(), 0)
  assert_eq(obj.map_thresholds().length(), 0)
}

test "the abstract method leaves the columns it does not know unchanged" {
  let obj = abstract_method()
  let out = obj.transform(["petal width (cm)"], [[1.0, 2.0]])
  assert_eq(out.values[0], [1.0, 2.0])
  assert_eq(out.warnings.length(), 1)
  assert_true(out.warnings[0].contains("The column is left unchanged"))
}
