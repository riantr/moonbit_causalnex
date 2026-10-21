// Small shared helpers used across the port.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

test "filled repeats a value n times" {
  assert_eq(@util.filled(3, 7), [7, 7, 7])
  assert_eq(@util.filled(0, 7), [])
}

test "zeros and zeros_int build zero filled arrays" {
  assert_eq(@util.zeros(3), [0.0, 0.0, 0.0])
  assert_eq(@util.zeros_int(2), [0, 0])
  assert_eq(@util.zeros(0), [])
}

test "iota and range build index sequences" {
  assert_eq(@util.iota(4), [0, 1, 2, 3])
  assert_eq(@util.iota(0), [])
  assert_eq(@util.range(2, 3), [2, 3, 4])
  assert_eq(@util.range(-1, 2), [-1, 0])
}

test "repeat_value clones the element" {
  assert_eq(@util.repeat_value(2, "x"), ["x", "x"])
  assert_eq(@util.repeat_value(3, 1.5), [1.5, 1.5, 1.5])
  assert_eq(@util.repeat_value(0, 1), [])
}

test "sum and mean aggregate doubles" {
  assert_close(@util.sum([1.0, 2.0, 3.0]), 6.0, 1.0e-12)
  assert_close(@util.mean([1.0, 2.0, 3.0]), 2.0, 1.0e-12)
  assert_close(@util.sum([]), 0.0, 1.0e-12)
  assert_close(@util.mean([]), 0.0, 1.0e-12)
  assert_close(@util.mean([2.0]), 2.0, 1.0e-12)
}
