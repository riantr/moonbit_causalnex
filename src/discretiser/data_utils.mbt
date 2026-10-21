///| The data helpers of `causalnex/utils/data_utils.py`.
///
/// The Python helpers work on pandas data frames. The port works on the
/// plain arrays the discretiser uses, so the helpers keep the behaviour of
/// the originals without needing a data frame.

///| The row ranges of the chunks of a table with `n_rows` rows.
///
/// The Python implementation computes the size of a chunk as
/// `ceil(n_rows / n_chunks)` and yields `n_chunks` chunks, the last ones
/// being empty when the rows do not fill them.
pub fn chunk_data(n_rows : Int, n_chunks : Int) -> Array[(Int, Int)] {
  let out = Array(capacity=n_chunks)
  if n_chunks <= 0 {
    return out
  }
  let k = (n_rows.to_double() / n_chunks.to_double()).ceil().to_int()
  for i = 0; i < n_chunks; i = i + 1 {
    out.push((i * k, (i + 1) * k))
  }
  out
}

///| The states of the nodes as a table, one column per node.
///
/// The table has as many rows as the node with the most states. The states
/// of a node are repeated until the table is filled, exactly like the
/// Python implementation does.
pub fn states_to_df(
  node_states : Map[String, Array[String]],
) -> (Array[String], Array[Array[String]]) {
  let nodes = Array(capacity=0)
  for node in node_states.keys() {
    nodes.push(node)
  }
  let mut max_card = 0
  for node in nodes {
    let states = match node_states.get(node) {
      Some(values) => values
      None => []
    }
    if states.length() > max_card {
      max_card = states.length()
    }
  }
  let rows = Array(capacity=max_card)
  for i = 0; i < max_card; i = i + 1 {
    let row = Array(capacity=nodes.length())
    for j = 0; j < nodes.length(); j = j + 1 {
      row.push("")
    }
    rows.push(row)
  }
  for j = 0; j < nodes.length(); j = j + 1 {
    let states = match node_states.get(nodes[j]) {
      Some(values) => values
      None => []
    }
    if states.length() == 0 {
      continue
    }
    for i = 0; i < max_card; i = i + 1 {
      rows[i][j] = states[i % states.length()]
    }
  }
  (nodes, rows)
}

///| The distinct rows of a table with the number of times they occur.
///
/// The rows that hold the `placeholder` are grouped together, like the
/// missing values of the Python implementation are.
pub fn count_unique_rows(
  rows : Array[Array[Double]],
  placeholder : Double,
) -> (Array[Array[Double]], Array[Int]) {
  let order = Array(capacity=0)
  let rows_by_key = Map([], capacity=16)
  let counts = Map([], capacity=16)
  for row in rows {
    let key = row_key(row, placeholder)
    if !rows_by_key.contains(key) {
      rows_by_key.set(key, row)
      order.push(key)
      counts.set(key, 0)
    }
    counts.set(key, counts.get(key).unwrap_or(0) + 1)
  }
  let unique = Array(capacity=order.length())
  let unique_counts = Array(capacity=order.length())
  for key in order {
    let row = match rows_by_key.get(key) {
      Some(r) => r
      None => []
    }
    unique.push(row)
    unique_counts.push(counts.get(key).unwrap_or(0))
  }
  (unique, unique_counts)
}

///| The key that groups the rows, with the placeholder standing in for the
///| missing values.
fn row_key(row : Array[Double], placeholder : Double) -> String {
  let parts = Array(capacity=row.length())
  for v in row {
    let value = if v != v { placeholder } else { v }
    parts.push(value.to_string())
  }
  parts.join("|")
}
