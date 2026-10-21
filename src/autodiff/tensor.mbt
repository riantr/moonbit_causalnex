///| A minimal reverse-mode automatic differentiation engine over dense
///| matrices of doubles.
///
/// The engine is deliberately small and explicit: every operation records its
/// inputs and the local derivative of the operation on a *tape*, and
///| `backward` sweeps the tape in reverse topological order, accumulating the
///| gradients into the leaves.
///
/// The tensor carries its own storage: `@linalg.Matrix` is a plain matrix
/// without gradient plumbing, so the two cannot be mixed.

///| The computation graph of a reverse-mode differentiation.
///
/// The graph holds one node per tensor. The nodes are shared between the
/// tensors of the same graph, so copying a `Graph` (which happens whenever a
/// tensor is copied) keeps the tape intact.
pub struct Graph {
  nodes : Array[GraphNode]
  visited : Array[Bool]
}

///| A node of the tape. There is exactly one node per tensor.
pub struct GraphNode {
  edges : Array[Edge]
  data : Array[Double]
  grad : Array[Double]
}

///| A link from an operation to one of its inputs.
///
/// The `backward` function receives the gradient of the operation's output
/// and returns the gradient of the input.
pub struct Edge {
  parent_id : Int
  backward : (Array[Double]) -> Array[Double]
}

///| A dense matrix of doubles that takes part in reverse-mode automatic
///| differentiation.
pub struct Tensor {
  rows : Int
  cols : Int
  data : Array[Double]
  grad : Array[Double]
  graph : Graph
  id : Int
}

///| An empty computation graph.
pub fn Graph::new() -> Graph {
  { nodes: [], visited: [] }
}

///| Register a tensor holding `data` on the graph.
///
/// The tensor is a leaf: it has no inputs, so the gradient of the loss is
/// accumulated into its `grad` buffer.
pub fn Graph::leaf(
  self : Graph,
  rows : Int,
  cols : Int,
  data : Array[Double],
) -> Tensor {
  let id = self.nodes.length()
  let grad = @util.filled(rows * cols, 0.0)
  self.nodes.push({ edges: [], data, grad })
  self.visited.push(false)
  { rows, cols, data, grad, graph: self, id }
}

///| A tensor of zeros.
pub fn Graph::zeros(self : Graph, rows : Int, cols : Int) -> Tensor {
  self.leaf(rows, cols, @util.filled(rows * cols, 0.0))
}

///| A tensor built from a list of rows.
pub fn Graph::from_rows(self : Graph, rows : Array[Array[Double]]) -> Tensor {
  let r = rows.length()
  let c = if r == 0 { 0 } else { rows[0].length() }
  let flat = @util.filled(r * c, 0.0)
  for i in 0..<r {
    for j in 0..<c {
      flat[i * c + j] = rows[i][j]
    }
  }
  self.leaf(r, c, flat)
}

///| A tensor built from a flat, row-major list of values.
pub fn Graph::from_flat(
  self : Graph,
  rows : Int,
  cols : Int,
  data : Array[Double],
) -> Tensor {
  self.leaf(rows, cols, data.copy())
}

///| Reset the gradient of every tensor of the graph.
pub fn Graph::zero_grads(self : Graph) -> Unit {
  for node in self.nodes {
    for i in 0..<node.grad.length() {
      node.grad[i] = 0.0
    }
  }
}

///| Number of rows.
pub fn Tensor::n_rows(self : Tensor) -> Int {
  self.rows
}

///| Number of columns.
pub fn Tensor::n_cols(self : Tensor) -> Int {
  self.cols
}

///| The element at `(i, j)`.
pub fn Tensor::get(self : Tensor, i : Int, j : Int) -> Double {
  self.data[i * self.cols + j]
}

///| Set the element at `(i, j)`.
pub fn Tensor::set(self : Tensor, i : Int, j : Int, v : Double) -> Unit {
  self.data[i * self.cols + j] = v
}

///| The flat, row-major backing array.
pub fn Tensor::to_flat(self : Tensor) -> Array[Double] {
  self.data.copy()
}

///| The matrix as a list of rows.
pub fn Tensor::to_rows(self : Tensor) -> Array[Array[Double]] {
  let out = Array(capacity=self.rows)
  for i in 0..<self.rows {
    let row = @util.filled(self.cols, 0.0)
    for j in 0..<self.cols {
      row[j] = self.data[i * self.cols + j]
    }
    out.push(row)
  }
  out
}

///| The value of a `1 x 1` tensor.
pub fn Tensor::value(self : Tensor) -> Double {
  self.data[0]
}

///| The gradient of the tensor, as a flat, row-major list.
pub fn Tensor::grad_flat(self : Tensor) -> Array[Double] {
  self.grad.copy()
}

///| The gradient of a `1 x 1` tensor.
pub fn Tensor::grad_value(self : Tensor) -> Double {
  self.grad[0]
}

///| Record the dependency of an operation on one of its inputs.
fn link(
  out : Tensor,
  parent : Tensor,
  backward : (Array[Double]) -> Array[Double],
) -> Unit {
  out.graph.nodes[out.id].edges.push({ parent_id: parent.id, backward })
}

///| Walk the tape and collect the nodes in post order.
fn visit(
  graph : Graph,
  id : Int,
  order : Array[Int],
  seen : Array[Bool],
) -> Unit {
  if seen[id] {
    return
  }
  seen[id] = true
  for e in graph.nodes[id].edges {
    visit(graph, e.parent_id, order, seen)
  }
  order.push(id)
}

///| Accumulate the gradient of the loss into the leaves.
///
/// `seed` is the gradient of the loss with respect to this tensor; it must
/// have the same shape as the tensor.
pub fn Tensor::backward(self : Tensor, seed : Array[Double]) -> Unit {
  let graph = self.graph
  for i in 0..<graph.visited.length() {
    graph.visited[i] = false
  }
  for i in 0..<self.grad.length() {
    self.grad[i] = self.grad[i] + seed[i]
  }
  let order = Array(capacity=0)
  let seen = Array(capacity=graph.nodes.length())
  for _ in 0..<graph.nodes.length() {
    seen.push(false)
  }
  visit(graph, self.id, order, seen)
  let mut k = order.length() - 1
  while k >= 0 {
    let id = order[k]
    let node = graph.nodes[id]
    let og = node.grad
    for e in node.edges {
      let g = (e.backward)(og)
      let parent = graph.nodes[e.parent_id]
      for i in 0..<parent.grad.length() {
        parent.grad[i] = parent.grad[i] + g[i]
      }
    }
    k = k - 1
  }
}

///| Accumulate the gradient of the loss into the leaves, with a unit seed.
pub fn Tensor::backward_ones(self : Tensor) -> Unit {
  self.backward(@util.filled(self.rows * self.cols, 1.0))
}
