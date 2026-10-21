///| The port of `causalnex/utils/data_utils.py`.
///
/// The Python helpers work on pandas data frames, the port works on the plain
/// arrays the discretiser uses.

test "the rows of the table are split into the requested number of chunks" {
  let chunks = @discretiser.chunk_data(10, 3)
  assert_eq(chunks.length(), 3)
  // The chunk size is the ceiling of the number of rows over the number of
  // chunks, the last chunks may be empty.
  assert_eq(chunks[0], (0, 4))
  assert_eq(chunks[1], (4, 8))
  assert_eq(chunks[2], (8, 12))
}

test "a table with fewer rows than chunks has empty chunks" {
  let chunks = @discretiser.chunk_data(2, 4)
  assert_eq(chunks.length(), 4)
  assert_eq(chunks[0], (0, 1))
  assert_eq(chunks[1], (1, 2))
  assert_eq(chunks[2], (2, 3))
  assert_eq(chunks[3], (3, 4))
}

test "the states of the nodes become a table with one column per node" {
  let node_states = Map([
    ("a", ["x", "y"]),
    ("b", ["1", "2", "3"]),
  ], capacity=2)
  let (nodes, rows) = @discretiser.states_to_df(node_states)
  assert_eq(nodes.length(), 2)
  assert_eq(rows.length(), 3)
  // The states of a node are repeated until the table is filled.
  let all = Array(capacity=0)
  for row in rows {
    assert_eq(row.length(), 2)
    for v in row {
      all.push(v)
    }
  }
  assert_eq(all.length(), 6)
  assert_true(all.contains("x"))
  assert_true(all.contains("y"))
  assert_true(all.contains("1"))
  assert_true(all.contains("2"))
  assert_true(all.contains("3"))
}

test "the repeated rows are counted" {
  let rows = [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
  let (unique, counts) = @discretiser.count_unique_rows(rows, -1.0e300)
  assert_eq(unique.length(), 2)
  assert_eq(counts.length(), 2)
  assert_eq(counts[0], 2)
  assert_eq(counts[1], 3)
}

test "the rows with the placeholder are grouped together" {
  let rows = [[0.0, 1.0], [0.0, 1.0], [0.0, 2.0]]
  let (unique, counts) = @discretiser.count_unique_rows(rows, -1.0e300)
  assert_eq(unique.length(), 2)
  assert_eq(counts[0], 2)
  assert_eq(counts[1], 1)
}
