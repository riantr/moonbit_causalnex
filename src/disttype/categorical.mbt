// The categorical distribution type.
//
// Port of `causalnex/structure/pytorch/dist_type/categorical.py`.

///| Expand the feature dimension of the categorical column.
///
/// The column is one-hot encoded, the first one-hot column replaces the
/// original column and the remaining ones are appended to the data matrix.
/// The indices of the expanded columns are recorded in `idx_group`.
pub fn DistTypeCategorical::preprocess_x(
  self : DistTypeCategorical,
  data : Array[Array[Double]],
) -> Result[Array[Array[Double]], String] {
  let out = copy_matrix(data)
  let column = Array(capacity=out.length())
  for row in out {
    column.push(row[self.idx])
  }
  let categories = unique_sorted(column)
  let n_cat = categories.length()
  if n_cat == 0 {
    self.categories = categories
    self.idx_group = [self.idx]
    return Ok(out)
  }

  // One hot encode the column.
  let expanded = Array(capacity=out.length())
  for v in column {
    let row = Array(capacity=n_cat)
    for c in categories {
      row.push(if c == v { 1.0 } else { 0.0 })
    }
    expanded.push(row)
  }

  // Update the original column with the first expanded column.
  for i in 0..<out.length() {
    out[i][self.idx] = expanded[i][0]
  }

  // Append the remaining columns and remember where they went.
  let old_width = n_cols(out)
  for i in 0..<out.length() {
    for j in 1..<n_cat {
      out[i].push(expanded[i][j])
    }
  }
  self.categories = categories
  self.idx_group = [self.idx]
  for ix in old_width..<(old_width + n_cat - 1) {
    self.idx_group.push(ix)
  }
  Ok(out)
}

///| Update the tabu edges taking the expanded columns into account.
pub fn DistTypeCategorical::preprocess_tabu_edges(
  self : DistTypeCategorical,
  tabu_edges : Array[(Int, Int)],
) -> Array[(Int, Int)] {
  update_tabu_edges(self.idx_group, tabu_edges, true)
}

///| Update the tabu nodes taking the expanded columns into account.
pub fn DistTypeCategorical::preprocess_tabu_nodes(
  self : DistTypeCategorical,
  tabu_nodes : Array[Int],
) -> Array[Int] {
  update_tabu_nodes(self.idx_group, tabu_nodes)
}

///| Tabu edges are
///|
///| 1. all user defined connections to the original feature column
///| 2. all inter-feature connections (optional)
pub fn update_tabu_edges(
  idx_group : Array[Int],
  tabu_edges : Array[(Int, Int)],
  tabu_idx_group : Bool,
) -> Array[(Int, Int)] {
  let out = tabu_edges.copy()
  for e in tabu_edges {
    // `idx_group[0]` is the original column index
    if e.0 == idx_group[0] {
      for idx in idx_group[1:] {
        out.push((idx, e.1))
      }
    } else if e.1 == idx_group[0] {
      for idx in idx_group[1:] {
        out.push((e.0, idx))
      }
    }
  }
  if tabu_idx_group {
    // Add on all pairwise permutations of the feature group, the
    // permutations are needed for the edge directionality.
    for i in 0..<idx_group.length() {
      for j in 0..<idx_group.length() {
        if i != j {
          out.push((idx_group[i], idx_group[j]))
        }
      }
    }
  }
  out
}

///| Tabu nodes are all user defined connections to the original feature
///| column.
pub fn update_tabu_nodes(
  idx_group : Array[Int],
  tabu_nodes : Array[Int],
) -> Array[Int] {
  let out = tabu_nodes.copy()
  for i in tabu_nodes {
    // The first element of the idx_group is guaranteed to be `self.idx`.
    if i == idx_group[0] {
      for idx in idx_group[1:] {
        out.push(idx)
      }
    }
  }
  out
}

///| Prevent spurious cycles between the expanded columns and other features.
///
/// For example `A_cat1 -> B -> A_cat2` would not be penalised by the `h(W)`
/// constraint. This modification superimposes all expanded column
/// connections onto a single connection.
pub fn DistTypeCategorical::modify_h(
  self : DistTypeCategorical,
  square_weight_mat : Array[Array[Double]],
) -> Array[Array[Double]] {
  let out = copy_matrix(square_weight_mat)
  let orig_idx = self.idx_group[0]
  let expand_idx = self.idx_group[1:]

  // Add on the edges from the expanded nodes.
  for j in 0..<n_cols(out) {
    let mut acc = out[orig_idx][j]
    for ix in expand_idx {
      acc = acc + out[ix][j]
    }
    out[orig_idx][j] = acc
  }
  // Add on the edges to the expanded nodes.
  for i in 0..<out.length() {
    let mut acc = out[i][orig_idx]
    for ix in expand_idx {
      acc = acc + out[i][ix]
    }
    out[i][orig_idx] = acc
  }
  out
}

///| Collapse the categories into one column through summation.
pub fn DistTypeCategorical::collapse_adj(
  self : DistTypeCategorical,
  adj : Array[Array[Double]],
) -> Array[Array[Double]] {
  self.modify_h(adj)
}

///| Recover the numerical column by argmaxing a one-hot vector.
pub fn DistTypeCategorical::to_index(
  self : DistTypeCategorical,
  one_hot : Array[Array[Double]],
) -> Array[Int] {
  ignore(self)
  let out = Array(capacity=one_hot.length())
  for row in one_hot {
    out.push(argmax(row))
  }
  out
}

///| The mean row wise cross entropy loss for a group of categorical columns.
pub fn DistTypeCategorical::loss(
  self : DistTypeCategorical,
  data : Array[Array[Double]],
  reconstruction : Array[Array[Double]],
) -> Double {
  let n = data.length()
  if n == 0 {
    return 0.0
  }
  let targets = self.to_index(select_columns(data, self.idx_group))
  let mut acc = 0.0
  for i in 0..<n {
    let logits = Array(capacity=self.idx_group.length())
    for ix in self.idx_group {
      logits.push(reconstruction[i][ix])
    }
    let lse = logsumexp(logits)
    let target = if targets[i] < logits.length() {
      targets[i]
    } else {
      0
    }
    acc = acc + (lse - logits[target])
  }
  acc / n.to_double()
}

///| The softmax inverse link function for categorical data.
pub fn DistTypeCategorical::inverse_link_function(
  self : DistTypeCategorical,
  reconstruction : Array[Array[Double]],
) -> Array[Array[Double]] {
  let out = copy_matrix(reconstruction)
  for i in 0..<out.length() {
    let logits = Array(capacity=self.idx_group.length())
    for ix in self.idx_group {
      logits.push(out[i][ix])
    }
    let probs = softmax(logits)
    for j in 0..<probs.length() {
      out[i][self.idx_group[j]] = probs[j]
    }
  }
  out
}

///| The renaming scheme for the expanded categorical columns.
///
/// The column is not renamed when `catidx` is zero, the original column name
/// has to stay constant.
pub fn DistTypeCategorical::make_node_name(
  colname : String,
  catidx : Int,
) -> String {
  if catidx != 0 {
    colname + catidx.to_string()
  } else {
    colname
  }
}

///| Expand the named columns to include the category names.
pub fn DistTypeCategorical::update_idx_col(
  self : DistTypeCategorical,
  idx_col : Map[Int, String],
) -> Map[Int, String] {
  let out = Map([], capacity=idx_col.length())
  for kv in idx_col {
    out.set(kv.0, kv.1)
  }
  let orig_idx = self.idx_group[0]
  let colname = out.get(orig_idx).unwrap_or("")
  let _ = out.remove(orig_idx)
  for catidx in 0..<self.idx_group.length() {
    out.set(
      self.idx_group[catidx],
      DistTypeCategorical::make_node_name(colname, catidx),
    )
  }
  out
}
