///| The NOTEARS MLP model: the port of `NotearsMLP` in
///| `causalnex/structure/pytorch/core.py`.
///
/// The model weights consist of the `dag_layer` and the `loc_lin_layer`
/// weights. The `dag_layer` weight is the weight of the first fully connected
/// layer, which determines the causal structure; the `loc_lin_layer` weights
/// are the weights of the hidden layers after the first fully connected layer.

///| A distribution type of a column, together with the kind that selected
///| it.
pub struct DistSpec {
  kind : String
  dist : @disttype.DistType
}

///| A distribution type for the column at `idx`.
///
/// The kind is the alias of the distribution type: `cont`, `bin`, `cat`,
///| `ord` or `poiss`.
pub fn DistSpec::new(kind : String, idx : Int) -> DistSpec {
  let dist = if kind == "bin" {
    @disttype.DistType::binary(idx)
  } else if kind == "poiss" {
    @disttype.DistType::poisson(idx)
  } else if kind == "cat" {
    @disttype.DistType::categorical(idx)
  } else if kind == "ord" {
    @disttype.DistType::ordinal(idx)
  } else {
    @disttype.DistType::continuous(idx)
  }
  { kind, dist }
}

///| The kind of the distribution type.
pub fn DistSpec::kind(self : DistSpec) -> String {
  self.kind
}

///| The distribution type.
pub fn DistSpec::dist(self : DistSpec) -> @disttype.DistType {
  self.dist
}

///| The NOTEARS MLP model.
pub struct NotearsMLP {
  n_features : Int
  dims : Array[Int]
  dist_types : Array[DistSpec]
  use_bias : Bool
  lasso_beta : Double
  ridge_beta : Double
  nonlinear_clamp : Double
  hidden_layer_units : Array[Int]
  dag_weight : Array[Double]
  dag_bias : Array[Double]
  loc_layers : Array[LocallyConnected]
}

///| Create the NOTEARS MLP model.
///
/// `hidden_layer_units` determines the number of layers: its length is the
/// number of hidden layers and its entries the number of units per layer. An
/// empty list or a list whose first entry is zero selects the linear model.
pub fn NotearsMLP::new(
  n_features : Int,
  dist_types : Array[DistSpec],
  use_bias : Bool,
  hidden_layer_units : Array[Int],
  lasso_beta : Double,
  ridge_beta : Double,
  nonlinear_clamp : Double,
  seed : Int,
) -> NotearsMLP {
  let dims = Array(capacity=0)
  if hidden_layer_units[0] != 0 {
    dims.push(n_features)
    for u in hidden_layer_units {
      dims.push(u)
    }
    dims.push(1)
  } else {
    dims.push(n_features)
    dims.push(1)
  }
  let rng = Rng::new(seed)
  let dag_weight = @util.filled(dims[0] * dims[1] * n_features, 0.0)
  let dag_bias = @util.filled(dims[0] * dims[1], 0.0)
  let loc_layers = Array(capacity=0)
  for k in 1..<(dims.length() - 1) {
    loc_layers.push(
      LocallyConnected::new(dims[0], dims[k], dims[k + 1], use_bias, rng),
    )
  }
  {
    n_features,
    dims,
    dist_types,
    use_bias,
    lasso_beta,
    ridge_beta,
    nonlinear_clamp,
    hidden_layer_units,
    dag_weight,
    dag_bias,
    loc_layers,
  }
}

///| The number of parameters of the model.
pub fn NotearsMLP::num_parameters(self : NotearsMLP) -> Int {
  let mut n = self.dag_weight.length()
  if self.use_bias {
    n = n + self.dag_bias.length()
  }
  for layer in self.loc_layers {
    n = n + layer.num_parameters()
  }
  n
}

///| The initial value of the flat parameter vector.
///
/// The `dag_layer` weights start at zero, exactly like the Python
/// implementation, the locally connected layers are drawn at random.
pub fn NotearsMLP::initial_params(self : NotearsMLP) -> Array[Double] {
  let out = @util.filled(self.num_parameters(), 0.0)
  let mut offset = self.dag_weight.length()
  if self.use_bias {
    offset = offset + self.dag_bias.length()
  }
  for layer in self.loc_layers {
    let n = layer.weight.length()
    for i in 0..<n {
      out[offset + i] = layer.weight[i]
    }
    offset = offset + n
    if layer.has_bias {
      let nb = layer.bias.length()
      for i in 0..<nb {
        out[offset + i] = layer.bias[i]
      }
      offset = offset + nb
    }
  }
  out
}

///| A copy of the values of `a`, starting at `start`.
fn slice_ints(a : Array[Int], start : Int) -> Array[Int] {
  let out = Array(capacity=a.length() - start)
  for i in start..<a.length() {
    out.push(a[i])
  }
  out
}

///| A copy of `len` values of `a`, starting at `start`.
fn slice_copy(a : Array[Double], start : Int, len : Int) -> Array[Double] {
  let out = @util.filled(len, 0.0)
  for i in 0..<len {
    out[i] = a[start + i]
  }
  out
}

///| The parameters of the model, laid out as autodiff tensors.
priv struct ParamTensors {
  dag_weight : @autodiff.Tensor
  dag_bias : @autodiff.Tensor
  loc_weights : Array[@autodiff.Tensor]
  loc_biases : Array[@autodiff.Tensor]
}

///| Build the parameter tensors from the flat parameter vector.
///
/// The order of the parameters is the order of `torch.nn.Module.parameters`:
/// the `dag_layer` weight, the `dag_layer` bias and then, for every locally
/// connected layer, its weight and its bias.
fn build_params(
  model : NotearsMLP,
  flat : Array[Double],
  graph : @autodiff.Graph,
) -> ParamTensors {
  let d = model.n_features
  let m1 = model.dims[1]
  let mut offset = 0
  let n_dag = d * m1 * d
  let dag_weight = graph.leaf(d * m1, d, slice_copy(flat, offset, n_dag))
  offset = offset + n_dag
  let dag_bias = if model.use_bias {
    let n = d * m1
    let b = graph.leaf(1, n, slice_copy(flat, offset, n))
    offset = offset + n
    b
  } else {
    graph.leaf(1, d * m1, @util.filled(d * m1, 0.0))
  }
  let loc_weights = Array(capacity=model.loc_layers.length())
  let loc_biases = Array(capacity=model.loc_layers.length())
  for layer in model.loc_layers {
    let n = layer.weight.length()
    let w = graph.leaf(layer.num_linear, n / layer.num_linear, slice_copy(flat, offset, n))
    offset = offset + n
    loc_weights.push(w)
    if layer.has_bias {
      let nb = layer.bias.length()
      let b = graph.leaf(layer.num_linear, nb / layer.num_linear, slice_copy(flat, offset, nb))
      offset = offset + nb
      loc_biases.push(b)
    } else {
      loc_biases.push(graph.leaf(layer.num_linear, layer.output_features, @util.filled(layer.num_linear * layer.output_features, 0.0)))
    }
  }
  { dag_weight, dag_bias, loc_weights, loc_biases }
}

///| Collect the gradients of the parameters into the flat gradient vector.
fn pack_grad(
  model : NotearsMLP,
  params : ParamTensors,
) -> Array[Double] {
  let out = @util.filled(model.num_parameters(), 0.0)
  let mut offset = 0
  let g = params.dag_weight.grad_flat()
  for i in 0..<g.length() {
    out[offset + i] = g[i]
  }
  offset = offset + g.length()
  if model.use_bias {
    let gb = params.dag_bias.grad_flat()
    for i in 0..<gb.length() {
      out[offset + i] = gb[i]
    }
    offset = offset + gb.length()
  }
  for k in 0..<model.loc_layers.length() {
    let layer = model.loc_layers[k]
    let gw = params.loc_weights[k].grad_flat()
    for i in 0..<gw.length() {
      out[offset + i] = gw[i]
    }
    offset = offset + gw.length()
    if layer.has_bias {
      let gb = params.loc_biases[k].grad_flat()
      for i in 0..<gb.length() {
        out[offset + i] = gb[i]
      }
      offset = offset + gb.length()
    }
  }
  out
}

///| The forward pass of the model: `[n, d] -> [n, d]`.
fn forward(
  model : NotearsMLP,
  params : ParamTensors,
  x : @autodiff.Tensor,
) -> @autodiff.Tensor {
  let n = x.n_rows()
  let d = model.n_features
  let mut h = x.matmul(params.dag_weight.transpose())
  if model.use_bias {
    h = h.add_row(params.dag_bias)
  }
  for k in 0..<model.loc_layers.length() {
    let layer = model.loc_layers[k]
    let m = layer.input_features
    let mo = layer.output_features
    let parts = Array(capacity=d)
    for j in 0..<d {
      let xs = h.slice(0, n, j * m, (j + 1) * m)
      let xs = xs.sigmoid()
      let xs = xs.layernorm_last(model.nonlinear_clamp)
      let wj = params.loc_weights[k].slice(j, j + 1, 0, m * mo).reshape(m, mo)
      let out_j = xs.matmul(wj)
      if model.use_bias {
        let bj = params.loc_biases[k].slice(j, j + 1, 0, mo)
        parts.push(out_j.add_row(bj))
      } else {
        parts.push(out_j)
      }
    }
    h = @autodiff.concat_cols(parts)
  }
  h
}

///| The squared weight matrix of the constraint function.
///
/// `square_weight_mat[i][j]` is the sum of the squares of the weights that
/// connect the column `i` to the column `j`.
fn square_weight_matrix(
  dag_weight : @autodiff.Tensor,
  d : Int,
  m1 : Int,
) -> @autodiff.Tensor {
  let sq = dag_weight.hadamard(dag_weight)
  if m1 == 1 {
    return sq.transpose()
  }
  let parts = Array(capacity=d)
  for j in 0..<d {
    let mut acc = sq.slice(j * m1, j * m1 + 1, 0, d)
    for m in 1..<m1 {
      acc = acc.add(sq.slice(j * m1 + m, j * m1 + m + 1, 0, d))
    }
    parts.push(acc)
  }
  @autodiff.concat_rows(parts).transpose()
}

///| The modification of the weight matrix that prevents spurious cycles
///| between the expanded columns of a categorical variable.
fn modify_h_tensor(
  s : @autodiff.Tensor,
  orig : Int,
  expand : Array[Int],
) -> @autodiff.Tensor {
  let cols = s.n_cols()
  let rows = s.n_rows()
  // The row of the original column collects the rows of the expanded columns.
  let mut acc = s.slice(orig, orig + 1, 0, cols)
  for ix in expand {
    acc = acc.add(s.slice(ix, ix + 1, 0, cols))
  }
  let row_parts = Array(capacity=rows)
  for i in 0..<rows {
    if i == orig {
      row_parts.push(acc)
    } else {
      row_parts.push(s.slice(i, i + 1, 0, cols))
    }
  }
  let m = @autodiff.concat_rows(row_parts)
  // The column of the original column collects the columns of the expanded
  // columns.
  let col_parts = Array(capacity=rows)
  for i in 0..<rows {
    let mut value = m.element(i, orig)
    for ix in expand {
      value = value.add(m.element(i, ix))
    }
    let head = m.slice(i, i + 1, 0, orig)
    let tail = m.slice(i, i + 1, orig + 1, cols)
    col_parts.push(@autodiff.concat_cols([head, value, tail]))
  }
  @autodiff.concat_rows(col_parts)
}

///| The constraint function of the NOTEARS algorithm.
///
/// The DAG-ness of the graph, `h(W) = trace(expm(W * W)) - d`, computed with
/// the formulation of Yu et al. (2019).
fn h_func(
  model : NotearsMLP,
  dag_weight : @autodiff.Tensor,
  graph : @autodiff.Graph,
) -> @autodiff.Tensor {
  let d = model.n_features
  let m1 = model.dims[1]
  let mut s = square_weight_matrix(dag_weight, d, m1)
  for spec in model.dist_types {
    if spec.kind == "cat" {
      let group = spec.dist.idx_group()
      s = modify_h_tensor(s, group[0], slice_ints(group, 1))
    }
  }
  // The original size is the largest original index.
  let mut original_size = 0
  for spec in model.dist_types {
    let ix = spec.dist.idx()
    if ix + 1 > original_size {
      original_size = ix + 1
    }
  }
  let s = s.slice(0, original_size, 0, original_size)
  let eye = graph.leaf(
    original_size,
    original_size,
    identity_flat(original_size),
  )
  let c = eye.add(s.scale(1.0 / original_size.to_double()))
  let p = if original_size <= 1 {
    eye
  } else {
    let mut acc = c
    for _ in 1..<(original_size - 1) {
      acc = acc.matmul(c)
    }
    acc
  }
  // `h = (P^T * C).sum() - d`, where `*` is the element-wise product, as in
  // the PyTorch implementation. The constant `-d` does not contribute to the
  // gradient.
  p.transpose().hadamard(c).sum().add_scalar(-original_size.to_double())
}

///| The flat, row-major values of the identity matrix.
fn identity_flat(n : Int) -> Array[Double] {
  let out = @util.filled(n * n, 0.0)
  for i in 0..<n {
    out[i * n + i] = 1.0
  }
  out
}

///| True when every column of the data is continuous.
///
/// The reconstruction loss of the continuous distribution type can then be
/// computed from the Gram matrix of the data, which avoids the `n x d`
/// reconstruction entirely.
fn all_continuous(model : NotearsMLP) -> Bool {
  for spec in model.dist_types {
    if spec.kind != "cont" {
      return false
    }
  }
  true
}

///| The Gram matrix `X^T X` of the data.
fn gram_matrix(x : Array[Array[Double]]) -> @linalg.Matrix {
  let n = x.length()
  let d = if n == 0 { 0 } else { x[0].length() }
  let out = @linalg.Matrix::zeros(d, d)
  for i in 0..<d {
    for j in 0..<d {
      let mut acc = 0.0
      for k in 0..<n {
        acc = acc + x[k][i] * x[k][j]
      }
      out.set(i, j, acc)
    }
  }
  out
}

///| The reconstruction loss of the linear model.
///
/// `0.5 / n * || X - X W ||_F^2` is `0.5 / n * trace((I - W)^T S (I - W))`
/// with `S = X^T X`, which only needs the `d x d` matrices.
fn linear_loss(
  graph : @autodiff.Graph,
  w : @autodiff.Tensor,
  xtx : @linalg.Matrix,
  n : Int,
  d : Int,
) -> @autodiff.Tensor {
  let eye = graph.leaf(d, d, identity_flat(d))
  let m = eye.sub(w)
  let s = graph.leaf(d, d, xtx.to_flat())
  m.hadamard(s.matmul(m)).sum().scale(0.5 / n.to_double())
}

///| The reconstruction of the data with the given parameters.
///
/// This is the port of `NotearsMLP.reconstruct_data`, without the inverse
/// link function of the distribution types.
pub fn reconstruct(
  model : NotearsMLP,
  flat : Array[Double],
  x : Array[Array[Double]],
) -> Array[Array[Double]] {
  let graph = @autodiff.Graph::new()
  let params = build_params(model, flat, graph)
  let x_tensor = graph.from_rows(x)
  forward(model, params, x_tensor).to_rows()
}

///| The objective function that the NOTEARS algorithm tries to minimise.
///
/// Returns the loss and the gradient of the loss with respect to the flat
/// parameter vector.
pub fn objective(
  model : NotearsMLP,
  flat : Array[Double],
  x : Array[Array[Double]],
  rho : Double,
  alpha : Double,
) -> (Double, Array[Double]) {
  let graph = @autodiff.Graph::new()
  let n = x.length()
  let d = model.n_features
  let params = build_params(model, flat, graph)
  // The sum of the losses of the distribution types.
  let mut loss = graph.leaf(1, 1, [0.0])
  if model.dims.length() <= 2 && all_continuous(model) && !model.use_bias {
    // The linear model with continuous data: the loss is computed from the
    // Gram matrix of the data. The shortcut does not cover the intercept,
    // which would have to be centred out of the data first.
    let w = params.dag_weight.transpose()
    loss = linear_loss(graph, w, gram_matrix(x), n, d)
  } else {
    let x_tensor = graph.from_rows(x)
    let recon = forward(model, params, x_tensor)
    for spec in model.dist_types {
      loss = loss.add(dist_loss(spec, recon, x_tensor, n, graph))
    }
  }
  // The Lagrange penalty of the augmented Lagrangian.
  let h = h_func(model, params.dag_weight, graph)
  let lagrange = h.hadamard(h).scale(0.5 * rho).add(h.scale(alpha))
  // The l1 and the l2 regularisation, which are not applied to the bias.
  let l1 = params.dag_weight.abs().mean().scale(model.lasso_beta * d.to_double())
  let mut reg = params.dag_weight.sum_squares()
  let mut n_elements = params.dag_weight.to_flat().length()
  for k in 0..<model.loc_layers.length() {
    reg = reg.add(params.loc_weights[k].sum_squares())
    n_elements = n_elements + params.loc_weights[k].to_flat().length()
  }
  let l2 = reg.scale(
    0.5 * model.ridge_beta * d.to_double() / n_elements.to_double(),
  )
  let total = loss.add(lagrange).add(l1).add(l2)
  total.backward_ones()
  (total.value(), pack_grad(model, params))
}
