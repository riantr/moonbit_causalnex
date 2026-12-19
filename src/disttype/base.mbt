// Distribution types.
//
// Port of `causalnex/structure/pytorch/dist_type/_base.py`.
//
// The Python implementation is a hierarchy of `torch.nn.Module`s. MoonBit has
// no tensor autograd, so the mathematics is ported into plain functions that
// take dense `Array[Array[Double]]` matrices (rows are observations, columns
// are features) and return plain `Double`s.

///| A binary distribution type.
pub struct DistTypeBinary {
  idx : Int
}

///| A continuous distribution type.
pub struct DistTypeContinuous {
  idx : Int
}

///| A count (Poisson) distribution type.
pub struct DistTypePoisson {
  idx : Int
}

///| A categorical distribution type.
///
/// The one-hot expansion of the column is tracked in `idx_group`: the first
/// entry is the original column, the remaining ones are the appended
/// one-hot columns.
pub struct DistTypeCategorical {
  idx : Int
  mut idx_group : Array[Int]
  mut categories : Array[Double]
}

///| An ordinal distribution type.
///
/// `log_cum_odds` holds the log cumulative odds of the original
/// distribution.
pub struct DistTypeOrdinal {
  idx : Int
  mut log_cum_odds : Array[Double]
}

///| The distribution type of one column of the data.
///
/// The variants mirror the Python classes `DistTypeBinary`,
/// `DistTypeContinuous`, `DistTypeCategorical`, `DistTypeOrdinal` and
/// `DistTypePoisson`.
pub enum DistType {
  Binary(DistTypeBinary)
  Continuous(DistTypeContinuous)
  Categorical(DistTypeCategorical)
  Ordinal(DistTypeOrdinal)
  Poisson(DistTypePoisson)
}

///| A binary distribution type for the column at `idx`.
pub fn DistType::binary(idx : Int) -> DistType {
  Binary({ idx, })
}

///| A continuous distribution type for the column at `idx`.
pub fn DistType::continuous(idx : Int) -> DistType {
  Continuous({ idx, })
}

///| A categorical distribution type for the column at `idx`.
pub fn DistType::categorical(idx : Int) -> DistType {
  Categorical({ idx, idx_group: [], categories: [] })
}

///| An ordinal distribution type for the column at `idx`.
pub fn DistType::ordinal(idx : Int) -> DistType {
  Ordinal({ idx, log_cum_odds: [] })
}

///| A count (Poisson) distribution type for the column at `idx`.
pub fn DistType::poisson(idx : Int) -> DistType {
  Poisson({ idx, })
}

///| The positional index of the column this distribution type describes.
pub fn DistType::idx(self : DistType) -> Int {
  match self {
    Binary(d) => d.idx
    Continuous(d) => d.idx
    Categorical(d) => d.idx
    Ordinal(d) => d.idx
    Poisson(d) => d.idx
  }
}

///| The index group of the one-hot expanded columns.
///
/// Only categorical variables have more than one index, the other types
/// report the index of their own column.
pub fn DistType::idx_group(self : DistType) -> Array[Int] {
  match self {
    Binary(d) => [d.idx]
    Continuous(d) => [d.idx]
    Categorical(d) => d.idx_group
    Ordinal(d) => [d.idx]
    Poisson(d) => [d.idx]
  }
}

///| Preprocess the data matrix.
///
/// The base implementation returns the data unchanged. Categorical variables
/// are one-hot expanded, ordinal variables are label encoded and count
/// variables are checked for positivity.
pub fn DistType::preprocess_x(
  self : DistType,
  data : Array[Array[Double]],
) -> Result[Array[Array[Double]], String] {
  match self {
    Binary(_) => Ok(data)
    Continuous(_) => Ok(data)
    Poisson(d) => DistTypePoisson::preprocess_x(d, data)
    Ordinal(d) => DistTypeOrdinal::preprocess_x(d, data)
    Categorical(d) => DistTypeCategorical::preprocess_x(d, data)
  }
}

///| The column(s) associated with this distribution type.
pub fn DistType::get_columns(
  self : DistType,
  data : Array[Array[Double]],
) -> Array[Array[Double]] {
  match self {
    Binary(d) => select_columns(data, [d.idx])
    Continuous(d) => select_columns(data, [d.idx])
    Poisson(d) => select_columns(data, [d.idx])
    Ordinal(_) => data
    Categorical(d) => select_columns(data, d.idx_group)
  }
}

///| Preprocess the tabu edges.
pub fn DistType::preprocess_tabu_edges(
  self : DistType,
  tabu_edges : Array[(Int, Int)],
) -> Array[(Int, Int)] {
  match self {
    Categorical(d) => DistTypeCategorical::preprocess_tabu_edges(d, tabu_edges)
    _ => tabu_edges
  }
}

///| Preprocess the tabu nodes.
pub fn DistType::preprocess_tabu_nodes(
  self : DistType,
  tabu_nodes : Array[Int],
) -> Array[Int] {
  match self {
    Categorical(d) => DistTypeCategorical::preprocess_tabu_nodes(d, tabu_nodes)
    _ => tabu_nodes
  }
}

///| Update the index to column mapping with the expanded column names.
pub fn DistType::update_idx_col(
  self : DistType,
  idx_col : Map[Int, String],
) -> Map[Int, String] {
  match self {
    Categorical(d) => DistTypeCategorical::update_idx_col(d, idx_col)
    _ => idx_col
  }
}

///| Apply the updates to the weight matrix used in `h(W)`.
pub fn DistType::modify_h(
  self : DistType,
  square_weight_mat : Array[Array[Double]],
) -> Array[Array[Double]] {
  match self {
    Categorical(d) => DistTypeCategorical::modify_h(d, square_weight_mat)
    _ => square_weight_mat
  }
}

///| Collapse the weight matrix of a multi-parameter distribution.
pub fn DistType::collapse_adj(
  self : DistType,
  adj : Array[Array[Double]],
) -> Array[Array[Double]] {
  match self {
    Categorical(d) => DistTypeCategorical::collapse_adj(d, adj)
    _ => adj
  }
}

///| The reconstruction loss between `data` and `reconstruction`.
pub fn DistType::loss(
  self : DistType,
  data : Array[Array[Double]],
  reconstruction : Array[Array[Double]],
) -> Double {
  match self {
    Binary(d) => DistTypeBinary::loss(d, data, reconstruction)
    Continuous(d) => DistTypeContinuous::loss(d, data, reconstruction)
    Poisson(d) => DistTypePoisson::loss(d, data, reconstruction)
    Ordinal(d) => DistTypeOrdinal::loss(d, data, reconstruction)
    Categorical(d) => DistTypeCategorical::loss(d, data, reconstruction)
  }
}

///| The inverse link function, projecting the latent space back onto the
///| distribution type space.
pub fn DistType::inverse_link_function(
  self : DistType,
  reconstruction : Array[Array[Double]],
) -> Array[Array[Double]] {
  match self {
    Binary(d) => DistTypeBinary::inverse_link_function(d, reconstruction)
    Continuous(d) => DistTypeContinuous::inverse_link_function(d, reconstruction)
    Poisson(d) => DistTypePoisson::inverse_link_function(d, reconstruction)
    Ordinal(d) => DistTypeOrdinal::inverse_link_function(d, reconstruction)
    Categorical(d) => DistTypeCategorical::inverse_link_function(d, reconstruction)
  }
}

///| The columns of `data` at the given indices.
pub fn select_columns(
  data : Array[Array[Double]],
  indices : Array[Int],
) -> Array[Array[Double]] {
  let out = Array(capacity=data.length())
  for row in data {
    let selected = Array(capacity=indices.length())
    for ix in indices {
      selected.push(if ix >= 0 && ix < row.length() { row[ix] } else { 0.0 })
    }
    out.push(selected)
  }
  out
}

///| A deep copy of a data matrix.
pub fn copy_matrix(data : Array[Array[Double]]) -> Array[Array[Double]] {
  let out = Array(capacity=data.length())
  for row in data {
    out.push(row.copy())
  }
  out
}

///| The number of columns of a data matrix.
pub fn n_cols(data : Array[Array[Double]]) -> Int {
  if data.is_empty() {
    return 0
  }
  data[0].length()
}

///| The number of rows of a data matrix.
pub fn n_rows(data : Array[Array[Double]]) -> Int {
  data.length()
}
