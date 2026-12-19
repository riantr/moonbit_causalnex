// Port of `tests/structure/test_dist_type.py`.
//
// The Python test only checks that the loss is a scalar tensor. The MoonBit
// port additionally asserts the concrete loss / probability values, which
// were produced by the Python implementation (see the report). The
// reference values are computed from float32 data, so the tolerance is
// 1e-6.

///| A deterministic data matrix, shared with the Python oracle.
fn make_data(
  n_rows : Int,
  n_cols : Int,
  scale : Double,
  integer : Bool,
) -> Array[Array[Double]] {
  let out = Array(capacity=n_rows)
  for i in 0..<n_rows {
    let row = Array(capacity=n_cols)
    for j in 0..<n_cols {
      let v = (i * 7 + j * 13) % 11
      if integer {
        row.push((v % 3).to_double())
      } else {
        row.push((v.to_double() - 5.0) / 3.0 * scale)
      }
    }
    out.push(row)
  }
  out
}

///| A matrix of categorical values cycling through `n_classes`.
fn make_categorical(
  n_rows : Int,
  n_cols : Int,
  n_classes : Int,
) -> Array[Array[Double]] {
  let out = Array(capacity=n_rows)
  for i in 0..<n_rows {
    let row = Array(capacity=n_cols)
    for j in 0..<n_cols {
      row.push(((i + j) % n_classes).to_double())
    }
    out.push(row)
  }
  out
}

fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

test "test_default_init" {
  let idx = 1
  assert_eq(@disttype.DistType::binary(idx).idx(), idx)
  assert_eq(@disttype.DistType::continuous(idx).idx(), idx)
  assert_eq(@disttype.DistType::categorical(idx).idx(), idx)
}

test "test_loss" {
  // continuous
  let data_c = make_data(5, 2, 1.0, false)
  let reconstruction_c = make_data(5, 2, 2.0, false)
  let dts_c = [
    @disttype.DistType::continuous(0),
    @disttype.DistType::continuous(1),
  ]
  let mut loss_c = 0.0
  for dt in dts_c {
    loss_c = loss_c + dt.loss(data_c, reconstruction_c)
  }
  assert_true(loss_c >= 0.0)

  // binary
  let data_b = make_data(6, 2, 1.0, true)
  let reconstruction_b = make_data(6, 2, 2.0, false)
  let dts_b = [@disttype.DistType::binary(0), @disttype.DistType::binary(1)]
  let mut loss_b = 0.0
  for dt in dts_b {
    loss_b = loss_b + dt.loss(data_b, reconstruction_b)
  }
  assert_true(loss_b >= 0.0)

  // categorical
  let data_cat = make_data(7, 1, 1.0, true)
  let reconstruction_cat = make_data(7, 3, 1.5, false)
  let dts_cat = [@disttype.DistType::categorical(0)]
  let mut processed_cat = data_cat
  let mut loss_cat = 0.0
  for dt in dts_cat {
    processed_cat = dt.preprocess_x(processed_cat).unwrap()
    loss_cat = loss_cat + dt.loss(processed_cat, reconstruction_cat)
  }
  assert_true(loss_cat >= 0.0)

  // poisson
  let data_p = make_data(5, 2, 1.0, true)
  let reconstruction_p = make_data(5, 2, 0.5, false)
  let dts_p = [@disttype.DistType::poisson(0), @disttype.DistType::poisson(1)]
  let mut loss_p = 0.0
  for dt in dts_p {
    loss_p = loss_p + dt.loss(data_p, reconstruction_p)
  }
  assert_true(loss_p >= 0.0)

  // ordinal
  let data_o = make_data(8, 2, 1.0, true)
  let reconstruction_o = make_data(8, 2, 1.0, false)
  let dts_o = [@disttype.DistType::ordinal(0), @disttype.DistType::ordinal(1)]
  let mut processed_o = data_o
  let mut loss_o = 0.0
  for dt in dts_o {
    processed_o = dt.preprocess_x(processed_o).unwrap()
    loss_o = loss_o + dt.loss(processed_o, reconstruction_o)
  }
  assert_true(loss_o >= 0.0)
}

test "test_preprocess_type_checks" {
  // Poisson requires positive data.
  let data = make_data(100, 2, 1.0, false)
  let dt = @disttype.DistType::poisson(0)
  let res = dt.preprocess_x(data)
  assert_true(res is Err(_))
  assert_true(res.unwrap_err().contains("All data must be positive for Poisson."))
}

test "test_inverse_link_functions" {
  let reconstruction = make_data(5, 2, 2.0, false)
  for dt in [
    @disttype.DistType::binary(0),
    @disttype.DistType::continuous(0),
    @disttype.DistType::categorical(0),
    @disttype.DistType::poisson(0),
    @disttype.DistType::ordinal(0),
  ] {
    let pred = dt.inverse_link_function(reconstruction)
    assert_eq(pred.length(), reconstruction.length())
  }
}

test "test_preprocess_X_expanded_cols" {
  let data = make_categorical(50, 2, 3)
  let dts = [@disttype.DistType::categorical(0), @disttype.DistType::categorical(1)]
  let mut expanded = data
  for dt in dts {
    expanded = dt.preprocess_x(expanded).unwrap()
  }

  // check size of column expansion
  assert_eq(@disttype.n_cols(expanded), 6)

  // check that the correct indices are pulled out
  assert_eq(dts[0].idx_group(), [0, 2, 3])
  assert_eq(dts[1].idx_group(), [1, 4, 5])

  // test that the expanded get_columns works
  let cols = dts[0].get_columns(expanded)
  assert_eq(@disttype.n_cols(cols), 3)
  for i in 0..<expanded.length() {
    for j in 0..<3 {
      assert_eq(cols[i][j], expanded[i][dts[0].idx_group()[j]])
    }
  }
}

test "test_expanded_cols_recovery" {
  let data = make_categorical(50, 2, 3)
  let original = data.copy()
  let dts = [@disttype.DistType::categorical(0), @disttype.DistType::categorical(1)]
  let mut expanded = data
  for dt in dts {
    expanded = dt.preprocess_x(expanded).unwrap()
  }
  // check that the original X can be recovered from the expanded cols
  for dt in dts {
    let group = dt.idx_group()
    let mut n_recovered = 0
    for i in 0..<expanded.length() {
      let mut best = 0
      for j in 1..<group.length() {
        if expanded[i][group[j]] > expanded[i][group[best]] {
          best = j
        }
      }
      if best == original[i][dt.idx()].to_int() {
        n_recovered = n_recovered + 1
      }
    }
    assert_eq(n_recovered, expanded.length())
  }
}

test "test_preprocess_tabu_nodes" {
  // continuous
  let data = make_data(50, 2, 1.0, false)
  let dts = [@disttype.DistType::continuous(0), @disttype.DistType::continuous(1)]
  let mut current = data
  let mut tabu_nodes = [0]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_nodes = dt.preprocess_tabu_nodes(tabu_nodes)
  }
  assert_eq(tabu_nodes, [0])

  // binary
  let dts = [@disttype.DistType::binary(0), @disttype.DistType::binary(1)]
  let mut current = data
  let mut tabu_nodes = [0]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_nodes = dt.preprocess_tabu_nodes(tabu_nodes)
  }
  assert_eq(tabu_nodes, [0])

  // categorical: the column expands into 3 classes
  let data = make_categorical(50, 1, 3)
  let dts = [@disttype.DistType::categorical(0)]
  let mut current = data
  let mut tabu_nodes = [0]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_nodes = dt.preprocess_tabu_nodes(tabu_nodes)
  }
  assert_eq(tabu_nodes, [0, 1, 2])

  // poisson
  let dts = [@disttype.DistType::poisson(0)]
  let mut current = data
  let mut tabu_nodes = [0]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_nodes = dt.preprocess_tabu_nodes(tabu_nodes)
  }
  assert_eq(tabu_nodes, [0])

  // ordinal
  let dts = [@disttype.DistType::ordinal(0)]
  let mut current = data
  let mut tabu_nodes = [0]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_nodes = dt.preprocess_tabu_nodes(tabu_nodes)
  }
  assert_eq(tabu_nodes, [0])
}

test "test_preprocess_tabu_edges" {
  // continuous
  let data = make_data(50, 2, 1.0, false)
  let dts = [@disttype.DistType::continuous(0), @disttype.DistType::continuous(1)]
  let mut current = data
  let mut tabu_edges = [(0, 1)]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_edges = dt.preprocess_tabu_edges(tabu_edges)
  }
  assert_eq(tabu_edges, [(0, 1)])

  // binary
  let dts = [@disttype.DistType::binary(0), @disttype.DistType::binary(1)]
  let mut current = data
  let mut tabu_edges = [(0, 1)]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_edges = dt.preprocess_tabu_edges(tabu_edges)
  }
  assert_eq(tabu_edges, [(0, 1)])

  // categorical with 2 classes, no user defined tabu edges
  let data = make_categorical(50, 2, 2)
  let dts = [@disttype.DistType::categorical(0), @disttype.DistType::categorical(1)]
  let mut current = data
  let mut tabu_edges = []
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_edges = dt.preprocess_tabu_edges(tabu_edges)
  }
  let expected = [(0, 2), (2, 0), (1, 3), (3, 1)]
  assert_eq(tabu_edges.length(), expected.length())
  for e in tabu_edges {
    assert_true(expected.contains(e))
  }
  assert_eq(tabu_edges.length(), unique_edges(tabu_edges))

  // categorical with 2 classes and a user defined tabu edge
  let dts = [@disttype.DistType::categorical(0), @disttype.DistType::categorical(1)]
  let mut current = data
  let mut tabu_edges = [(0, 1)]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_edges = dt.preprocess_tabu_edges(tabu_edges)
  }
  let expected = [
    (0, 2), (2, 0), (1, 3), (3, 1), (0, 1), (2, 1), (0, 3), (2, 3),
  ]
  assert_eq(tabu_edges.length(), expected.length())
  for e in tabu_edges {
    assert_true(expected.contains(e))
  }
  assert_eq(tabu_edges.length(), unique_edges(tabu_edges))

  // poisson
  let dts = [@disttype.DistType::poisson(0), @disttype.DistType::poisson(1)]
  let mut current = data
  let mut tabu_edges = [(0, 1)]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_edges = dt.preprocess_tabu_edges(tabu_edges)
  }
  assert_eq(tabu_edges, [(0, 1)])

  // ordinal
  let dts = [@disttype.DistType::ordinal(0), @disttype.DistType::ordinal(1)]
  let mut current = data
  let mut tabu_edges = [(0, 1)]
  for dt in dts {
    current = dt.preprocess_x(current).unwrap()
    tabu_edges = dt.preprocess_tabu_edges(tabu_edges)
  }
  assert_eq(tabu_edges, [(0, 1)])
}

///| The number of distinct edges.
fn unique_edges(edges : Array[(Int, Int)]) -> Int {
  let seen = Array(capacity=edges.length())
  for e in edges {
    if !seen.contains(e) {
      seen.push(e)
    }
  }
  seen.length()
}

test "test_update_idx_col" {
  // Test to ensure that the first column is always preserved.
  let data = make_categorical(50, 2, 3)
  let dts = [@disttype.DistType::categorical(0), @disttype.DistType::categorical(1)]
  let mut expanded = data
  for dt in dts {
    expanded = dt.preprocess_x(expanded).unwrap()
  }
  let idx_col_original = Map([], capacity=2)
  idx_col_original.set(0, "0")
  idx_col_original.set(1, "1")
  let mut idx_col_new = idx_col_original
  for dt in dts {
    idx_col_new = dt.update_idx_col(idx_col_new)
  }
  for idx in 0..<2 {
    assert_eq(idx_col_original.get(idx).unwrap(), idx_col_new.get(idx).unwrap())
  }
  // the expanded columns are named after their parent column
  assert_eq(idx_col_new.get(2).unwrap(), "01")
  assert_eq(idx_col_new.get(3).unwrap(), "02")
  assert_eq(idx_col_new.get(4).unwrap(), "11")
  assert_eq(idx_col_new.get(5).unwrap(), "12")
}

test "numerical agreement: continuous loss" {
  let data = make_data(5, 2, 1.0, false)
  let reconstruction = make_data(5, 2, 2.0, false)
  let dt = @disttype.DistType::continuous(0)
  // python: 0.6555555760860449
  assert_close(dt.loss(data, reconstruction), 0.6555555760860449, 1.0e-6)
  let pred = dt.inverse_link_function(reconstruction)
  // python: [-3.3333333333333335, -2.0]
  assert_close(pred[0][0], -3.3333333333333335, 1.0e-12)
  assert_close(pred[0][1], -2.0, 1.0e-12)
}

test "numerical agreement: binary loss" {
  let data = make_data(6, 2, 1.0, true)
  let reconstruction = make_data(6, 2, 2.0, false)
  let dt = @disttype.DistType::binary(0)
  // python: 0.957665741443634
  assert_close(dt.loss(data, reconstruction), 0.957665741443634, 1.0e-6)
  let pred = dt.inverse_link_function(reconstruction)
  // python: [0.03444519566621117, -2.0]
  assert_close(pred[0][0], 0.03444519566621117, 1.0e-9)
  assert_close(pred[0][1], -2.0, 1.0e-12)
}

test "numerical agreement: categorical loss" {
  let data = make_data(7, 1, 1.0, true)
  let reconstruction = make_data(7, 3, 1.5, false)
  let dt = @disttype.DistType::categorical(0)
  let processed = dt.preprocess_x(data).unwrap()
  // python: 1.790389455844864
  assert_close(dt.loss(processed, reconstruction), 1.790389455844864, 1.0e-6)
  let pred = dt.inverse_link_function(reconstruction)
  // python: [0.09003057317038045, 0.2447284710547976, 0.6652409557748218]
  assert_close(pred[0][0], 0.09003057317038045, 1.0e-6)
  assert_close(pred[0][1], 0.2447284710547976, 1.0e-6)
  assert_close(pred[0][2], 0.6652409557748218, 1.0e-6)
}

test "numerical agreement: poisson loss" {
  let data = make_data(5, 2, 1.0, true)
  let reconstruction = make_data(5, 2, 0.5, false)
  let dt = @disttype.DistType::poisson(0)
  // python: 0.9724823162517522
  assert_close(dt.loss(data, reconstruction), 0.9724823162517522, 1.0e-6)
  let pred = dt.inverse_link_function(reconstruction)
  // python: [0.4345982085070782, -0.5]
  assert_close(pred[0][0], 0.4345982085070782, 1.0e-9)
  assert_close(pred[0][1], -0.5, 1.0e-12)
}

test "select_columns treats negative indices as missing" {
  let data : Array[Array[Double]] = [[1.0, 2.0]]
  let selected = @disttype.select_columns(data, [-1, 0, 2])
  assert_eq(selected.length(), 1)
  assert_eq(selected[0].length(), 3)
  assert_true(selected[0][0] == 0.0)
  assert_true(selected[0][1] == 1.0)
  assert_true(selected[0][2] == 0.0)
  let cols = @disttype.DistType::binary(-1).get_columns(data)
  assert_eq(cols.length(), 1)
  assert_eq(cols[0].length(), 1)
  assert_true(cols[0][0] == 0.0)
}

test "numerical agreement: ordinal loss" {
  let data = make_data(8, 2, 1.0, true)
  let reconstruction = make_data(8, 2, 1.0, false)
  let dt = @disttype.DistType::ordinal(0)
  let dt1 = @disttype.DistType::ordinal(1)
  let mut processed = data
  processed = dt.preprocess_x(processed).unwrap()
  processed = dt1.preprocess_x(processed).unwrap()
  // python: 1.1930619478225708
  assert_close(dt.loss(processed, reconstruction), 1.1930619478225708, 1.0e-6)
  let pred = dt.inverse_link_function(reconstruction)
  // python: [0.8411309123039246, 0.09963957220315933, 0.0592295303940773]
  assert_close(pred[0][0], 0.8411309123039246, 1.0e-6)
  assert_close(pred[0][1], 0.09963957220315933, 1.0e-6)
  assert_close(pred[0][2], 0.0592295303940773, 1.0e-6)
}
