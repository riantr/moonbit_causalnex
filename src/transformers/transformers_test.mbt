///| Tests of the transformers port, mirroring
///| `tests/structure/test_transformers.py`.
///
///| The reference data is the `data_dynotears_p3` fixture of the Python test
///| suite: 50 time points of the five variables `a`, `b`, `c`, `d` and `e`.

///| The `data_dynotears_p3` fixture of the Python test suite.
fn dynotears_p3_x() -> Array[Array[Double]] {
  [
    [-21.5, 26.1, -56.8, -15.4, 82.4],
    [14.4, 20.3, -51.3, -18.8, -4.6],
    [16.5, -17.0, 48.2, 18.7, -100.2],
    [5.1, -38.8, 70.5, 5.1, 8.6],
    [-19.4, 20.5, -47.8, -4.3, 86.9],
    [9.8, 28.7, -69.5, -18.3, 8.2],
    [9.5, -7.1, 42.4, 13.3, -107.0],
    [2.8, -42.5, 83.7, 1.5, 3.1],
    [-25.7, 18.6, -42.4, -8.5, 112.6],
    [11.5, 34.3, -94.2, -20.5, 33.3],
    [19.0, -9.7, 39.5, 18.2, -137.5],
    [7.9, -60.4, 122.3, 8.1, -33.3],
    [-32.5, 6.0, -19.4, -11.0, 130.2],
    [3.5, 48.0, -127.1, -33.7, 81.8],
    [28.4, 7.6, 1.0, 16.3, -146.2],
    [20.0, -71.8, 153.1, 17.9, -93.3],
    [-34.3, -13.0, 20.5, -4.4, 130.2],
    [-9.4, 58.4, -150.8, -41.9, 141.6],
    [26.7, 32.9, -49.8, 7.9, -134.1],
    [34.3, -74.1, 161.6, 26.1, -152.1],
    [-34.2, -35.1, 75.5, 8.0, 105.1],
    [-21.9, 54.5, -151.3, -49.8, 199.9],
    [19.2, 54.9, -98.1, -8.1, -95.3],
    [47.4, -72.0, 158.9, 22.4, -192.6],
    [-25.7, -60.3, 129.5, 21.9, 54.6],
    [-26.9, 42.2, -136.6, -48.4, 243.1],
    [12.6, 79.6, -153.1, -11.6, -57.4],
    [54.1, -66.7, 153.3, 17.7, -241.5],
    [-26.1, -79.5, 185.0, 25.9, 19.5],
    [-34.8, 36.3, -133.8, -54.2, 311.0],
    [10.6, 105.3, -219.7, -19.1, -15.3],
    [73.9, -58.5, 138.7, 25.1, -307.4],
    [-17.7, -107.1, 257.4, 47.9, -58.4],
    [-51.3, 17.0, -93.4, -59.1, 354.7],
    [-13.4, 140.4, -287.4, -43.0, 83.7],
    [85.8, -28.4, 71.1, 11.6, -310.8],
    [4.5, -130.3, 310.9, 68.7, -171.8],
    [-51.1, -25.3, -12.3, -46.8, 361.3],
    [-34.2, 158.2, -341.9, -48.7, 191.1],
    [92.6, 7.7, -9.7, -2.9, -314.2],
    [20.2, -143.1, 363.2, 83.7, -294.6],
    [-54.6, -69.6, 82.3, -36.4, 356.7],
    [-60.4, 176.2, -390.3, -61.8, 319.4],
    [97.2, 53.8, -116.7, -18.9, -289.0],
    [46.0, -152.8, 400.1, 103.7, -440.8],
    [-52.1, -124.2, 206.7, -16.7, 307.3],
    [-93.8, 183.7, -415.9, -74.5, 465.6],
    [92.4, 118.4, -265.0, -47.7, -202.0],
    [76.5, -140.2, 396.2, 116.8, -592.8],
    [-36.6, -195.8, 366.6, 8.3, 202.5],
  ]
}

///| The names of the five variables of the fixture.
fn variable_names() -> Array[String] {
  ["a", "b", "c", "d", "e"]
}

///| The integers `start` .. `start + n - 1`.
fn int_range(start : Int, n : Int) -> Array[Int] {
  let out = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    out.push(start + i)
  }
  out
}

///| A time series of the fixture, with the default integer time index.
fn fixture() -> @transformers.TimeSeries {
  @transformers.TimeSeries::new(
    @transformers.TimeIndex::integer(int_range(0, 50)),
    variable_names(),
    dynotears_p3_x(),
  )
}

///| The time series of the fixture with a time index of the given values.
fn fixture_with_index(index : @transformers.TimeIndex) -> @transformers.TimeSeries {
  @transformers.TimeSeries::new(index, variable_names(), dynotears_p3_x())
}

///| The values of the frame of a transformation result.
fn frame_of(out : @transformers.DynamicDataOutput) -> @transformers.DynamicFrame {
  match out {
    Frame(frame) => frame
    Arrays(_, _) => abort("expected a frame")
  }
}

///| The arrays of a transformation result.
fn arrays_of(
  out : @transformers.DynamicDataOutput,
) -> (Array[Array[Double]], Array[Array[Double]]) {
  match out {
    Frame(_) => abort("expected the arrays")
    Arrays(x, xlags) => (x, xlags)
  }
}

test "transformer_names_the_nodes" {
  let out = @transformers.DynamicDataTransformer::new(3)
    .fit_transform([fixture()])
    .unwrap()
  let frame = frame_of(out)
  let columns = frame.columns()
  // The nodes have the format {var}_lag{l}, with l between 0 and 3.
  assert_eq(columns.length(), 20)
  let names = variable_names()
  for lag = 0; lag < 4; lag = lag + 1 {
    for v = 0; v < 5; v = v + 1 {
      assert_eq(columns[lag * 5 + v], names[v] + "_lag" + lag.to_string())
    }
  }
}

test "transformer_returns_the_arrays_and_the_frame" {
  let frame_out = @transformers.DynamicDataTransformer::new(3)
    .fit_transform([fixture()], return_df=true)
    .unwrap()
  let array_out = @transformers.DynamicDataTransformer::new(3)
    .fit_transform([fixture()], return_df=false)
    .unwrap()
  let frame = frame_of(frame_out)
  let (x, xlags) = arrays_of(array_out)
  // The frame holds the current state and the lagged states.
  assert_eq(frame.n_rows(), x.length())
  assert_eq(frame.n_rows(), xlags.length())
  assert_eq(frame.columns().length(), 5 + 15)
  for i = 0; i < x.length(); i = i + 1 {
    for j = 0; j < 5; j = j + 1 {
      assert_eq(frame.to_matrix()[i][j], x[i][j])
      assert_eq(frame.to_matrix()[i][5 + j], xlags[i][j])
    }
  }
  // The first row of the current state is the fourth row of the input, the
  // lagged states hold the three previous rows.
  let input = dynotears_p3_x()
  assert_eq(x[0], input[3])
  assert_eq(xlags[0][0], input[2][0])
  assert_eq(xlags[0][5], input[1][0])
  assert_eq(xlags[0][10], input[0][0])
}

test "transformer_cuts_the_time_series_on_discontinuities" {
  // A time series whose index jumps from 2 to 5 is cut in two.
  let index = @transformers.TimeIndex::integer([0, 1, 2, 5, 6])
  let values = [
    [0.0, 1.0],
    [2.0, 3.0],
    [4.0, 5.0],
    [6.0, 7.0],
    [8.0, 9.0],
  ]
  let t = @transformers.TimeSeries::new(index, ["a", "b"], values)
  let out = @transformers.DynamicDataTransformer::new(1)
    .fit_transform([t], return_df=false)
    .unwrap()
  let (x, xlags) = arrays_of(out)
  // The first realisation holds the rows 0..2, the second one the rows 3..4.
  // With one lag the first realisation gives the rows 1 and 2, the second one
  // the single row 4.
  assert_eq(x.length(), 3)
  assert_eq(x[0], [2.0, 3.0])
  assert_eq(x[1], [4.0, 5.0])
  assert_eq(x[2], [8.0, 9.0])
  assert_eq(xlags.length(), 3)
  assert_eq(xlags[0], [0.0, 1.0])
  assert_eq(xlags[1], [2.0, 3.0])
  assert_eq(xlags[2], [6.0, 7.0])
}

test "transformer_rejects_an_empty_list_of_time_series" {
  match @transformers.DynamicDataTransformer::new(3).fit_transform([]) {
    Err(e) => assert_true(
      e.contains("Provided empty list of time_series. At least one DataFrame must be provided"),
    )
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_a_negative_lag_order" {
  match @transformers.DynamicDataTransformer::new(-1).fit_transform([fixture()]) {
    Err(e) => assert_true(e.contains("p must be non-negative"))
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_non_numeric_columns" {
  let t = @transformers.TimeSeries::with_dtypes(
    @transformers.TimeIndex::integer([0, 1]),
    ["a"],
    [[1.0], [2.0]],
    ["str"],
  )
  match @transformers.DynamicDataTransformer::new(1).fit_transform([t]) {
    Err(e) => assert_true(
      e.contains(
        "All columns must have numeric data. Consider mapping the following columns to int: ['a']",
      ),
    )
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_a_decreasing_index" {
  let index = @transformers.TimeIndex::integer([3, 1, 2, 5, 0])
  match @transformers.DynamicDataTransformer::new(1).fit_transform([fixture_with_index(index)]) {
    Err(e) => assert_true(
      e.contains("Index for dataframe must be provided in increasing order"),
    )
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_a_non_integer_index" {
  let index = @transformers.TimeIndex::real([0.0, 1.0, 2.0, 3.0, 4.0])
  match @transformers.DynamicDataTransformer::new(1).fit_transform([fixture_with_index(index)]) {
    Err(e) => assert_true(e.contains("Index must be integers"))
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_different_columns" {
  let other = @transformers.TimeSeries::new(
    @transformers.TimeIndex::integer(int_range(0, 50)),
    ["a", "b", "c", "d", "f"],
    dynotears_p3_x(),
  )
  match @transformers.DynamicDataTransformer::new(1).fit_transform([fixture(), other]) {
    Err(e) => assert_true(e.contains("All inputs must have the same columns and same types"))
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_different_types" {
  let other = @transformers.TimeSeries::with_dtypes(
    @transformers.TimeIndex::integer(int_range(0, 50)),
    variable_names(),
    dynotears_p3_x(),
    ["int", "float", "float", "float", "float"],
  )
  match @transformers.DynamicDataTransformer::new(1).fit_transform([fixture(), other]) {
    Err(e) => assert_true(e.contains("All inputs must have the same columns and same types"))
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_a_transform_before_a_fit" {
  match @transformers.DynamicDataTransformer::new(1).transform([fixture()]) {
    Err(e) => assert_true(
      e.contains("This DynamicDataTransformer is not fitted yet. Call `fit` before using this method"),
    )
    Ok(_) => assert_true(false)
  }
}

test "transformer_rejects_missing_columns" {
  let ddt = @transformers.DynamicDataTransformer::new(1).fit([fixture()]).unwrap()
  let shorter = @transformers.TimeSeries::new(
    @transformers.TimeIndex::integer(int_range(0, 50)),
    ["a", "b", "c"],
    dynotears_p3_x(),
  )
  match ddt.transform([shorter]) {
    Err(e) => assert_true(
      e.contains(
        "We should provide all necessary columns in the time series. Columns not provided: ['d', 'e']",
      ),
    )
    Ok(_) => assert_true(false)
  }
}
