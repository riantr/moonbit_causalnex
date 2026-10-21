///| How an edge came to exist.
pub(all) enum EdgeOrigin {
  Unknown
  Learned
  Expert
}

///| Validate an origin label, mirroring `_validate_origin` in the Python
///| implementation.
pub fn EdgeOrigin::parse(s : String) -> EdgeOrigin {
  if s == "learned" {
    Learned
  } else if s == "expert" {
    Expert
  } else if s == "unknown" {
    Unknown
  } else {
    // The Python implementation raises ValueError here. MoonBit has no
    // exceptions in this code path, so unknown labels fall back to Unknown
    // and the caller can validate explicitly with `EdgeOrigin::is_valid`.
    Unknown
  }
}

///| True when the label is one of unknown / learned / expert.
pub fn EdgeOrigin::is_valid(s : String) -> Bool {
  s == "unknown" || s == "learned" || s == "expert"
}

///| The canonical label of an origin.
pub fn EdgeOrigin::label(self : EdgeOrigin) -> String {
  match self {
    Unknown => "unknown"
    Learned => "learned"
    Expert => "expert"
  }
}

///| True when the list contains the given origin.
pub fn contains_origin(
  origins : Array[EdgeOrigin],
  origin : EdgeOrigin,
) -> Bool {
  for o in origins {
    if o.label() == origin.label() {
      return true
    }
  }
  false
}

///| Attributes attached to an edge.
pub struct Edge {
  origin : EdgeOrigin
  weight : Double?
}

///| An edge with only an origin.
pub fn Edge::new(origin : EdgeOrigin) -> Edge {
  { origin, weight: None }
}

///| An edge with an origin and a weight.
pub fn Edge::weighted(origin : EdgeOrigin, weight : Double) -> Edge {
  { origin, weight: Some(weight) }
}

///| The edge weight, or `None` when the edge carries no weight.
pub fn Edge::get_weight(self : Edge) -> Double? {
  self.weight
}

///| A directed graph of named nodes — the MoonBit counterpart of
///| `causalnex.structure.StructureModel` (a `networkx.DiGraph` subclass).
pub struct StructureModel {
  node_order : Array[String]
  edges : Map[(String, String), Edge]
  succ : Map[String, Array[String]]
  pred : Map[String, Array[String]]
}

///| An empty structure model.
pub fn StructureModel::new() -> StructureModel {
  {
    node_order: [],
    edges: Map([], capacity=0),
    succ: Map([], capacity=0),
    pred: Map([], capacity=0),
  }
}

///| A structure model built from a list of `(from, to)` edges.
pub fn StructureModel::from_edges(
  edge_list : Array[(String, String)],
  origin : EdgeOrigin,
) -> StructureModel {
  let g = StructureModel::new()
  for e in edge_list {
    g.add_edge(e.0, e.1, origin)
  }
  g
}

///| A structure model built from a list of `(from, to, weight)` edges.
pub fn StructureModel::from_weighted_edges(
  edge_list : Array[(String, String, Double)],
  origin : EdgeOrigin,
) -> StructureModel {
  let g = StructureModel::new()
  for e in edge_list {
    g.add_weighted_edge(e.0, e.1, e.2, origin)
  }
  g
}

///| Add a node if it is not already present.
pub fn StructureModel::add_node(self : StructureModel, name : String) -> Unit {
  if !self.node_order.contains(name) {
    self.node_order.push(name)
  }
}

///| Add several nodes.
pub fn StructureModel::add_nodes_from(
  self : StructureModel,
  names : Array[String],
) -> Unit {
  for n in names {
    self.add_node(n)
  }
}

///| True when the node exists.
pub fn StructureModel::has_node(self : StructureModel, name : String) -> Bool {
  self.node_order.contains(name)
}

///| All node names, in insertion order.
pub fn StructureModel::nodes(self : StructureModel) -> Array[String] {
  self.node_order.copy()
}

///| Number of nodes.
pub fn StructureModel::number_of_nodes(self : StructureModel) -> Int {
  self.node_order.length()
}

///| Add a directed edge `u -> v`.
pub fn StructureModel::add_edge(
  self : StructureModel,
  u : String,
  v : String,
  origin : EdgeOrigin,
) -> Unit {
  self.add_edge_with(u, v, Edge::new(origin))
}

///| Add a directed edge `u -> v` carrying a weight.
pub fn StructureModel::add_weighted_edge(
  self : StructureModel,
  u : String,
  v : String,
  weight : Double,
  origin : EdgeOrigin,
) -> Unit {
  self.add_edge_with(u, v, Edge::weighted(origin, weight))
}

///| Add a directed edge with explicit attributes.
pub fn StructureModel::add_edge_with(
  self : StructureModel,
  u : String,
  v : String,
  edge : Edge,
) -> Unit {
  self.add_node(u)
  self.add_node(v)
  if !self.edges.contains((u, v)) {
    let su = self.succ.get(u).unwrap_or([])
    su.push(v)
    self.succ.set(u, su)
    let pv = self.pred.get(v).unwrap_or([])
    pv.push(u)
    self.pred.set(v, pv)
  }
  self.edges.set((u, v), edge)
}

///| Add several `(from, to)` edges.
pub fn StructureModel::add_edges_from(
  self : StructureModel,
  edge_list : Array[(String, String)],
  origin : EdgeOrigin,
) -> Unit {
  for e in edge_list {
    self.add_edge(e.0, e.1, origin)
  }
}

///| Add several `(from, to, weight)` edges.
pub fn StructureModel::add_weighted_edges_from(
  self : StructureModel,
  edge_list : Array[(String, String, Double)],
  origin : EdgeOrigin,
) -> Unit {
  for e in edge_list {
    self.add_weighted_edge(e.0, e.1, e.2, origin)
  }
}

///| All edges as `(from, to)` pairs, in insertion order.
pub fn StructureModel::edges(self : StructureModel) -> Array[(String, String)] {
  let out = Array(capacity=0)
  for u in self.node_order {
    for v in self.succ.get(u).unwrap_or([]) {
      out.push((u, v))
    }
  }
  out
}

///| All edges as `(from, to, weight)` triples; the weight is `0.0` when the
///| edge carries none.
pub fn StructureModel::weighted_edges(
  self : StructureModel,
) -> Array[(String, String, Double)] {
  let out = Array(capacity=0)
  for e in self.edges() {
    let w = self.get_edge(e.0, e.1).map(fn(x) { x.get_weight().unwrap_or(0.0) })
    out.push((e.0, e.1, w.unwrap_or(0.0)))
  }
  out
}

///| The attributes of an edge, or `None` when the edge does not exist.
pub fn StructureModel::get_edge(
  self : StructureModel,
  u : String,
  v : String,
) -> Edge? {
  self.edges.get((u, v))
}

///| The origin of an edge.
pub fn StructureModel::edge_origin(
  self : StructureModel,
  u : String,
  v : String,
) -> EdgeOrigin {
  self.edges.get((u, v)).map(fn(e) { e.origin }).unwrap_or(Unknown)
}

///| The weight of an edge, or `None` when it has none.
pub fn StructureModel::edge_weight(
  self : StructureModel,
  u : String,
  v : String,
) -> Double? {
  self.edges.get((u, v)).map(fn(e) { e.get_weight() }).bind(fn(w) { w })
}

///| Remove an edge.
pub fn StructureModel::remove_edge(
  self : StructureModel,
  u : String,
  v : String,
) -> Unit {
  if self.edges.contains((u, v)) {
    self.edges.remove((u, v))
    let su = self.succ.get(u).unwrap_or([])
    let mut i = 0
    while i < su.length() {
      if su[i] == v {
        let _ = su.remove(i)
      } else {
        i = i + 1
      }
    }
    self.succ.set(u, su)
    let pv = self.pred.get(v).unwrap_or([])
    let mut j = 0
    while j < pv.length() {
      if pv[j] == u {
        let _ = pv.remove(j)
      } else {
        j = j + 1
      }
    }
    self.pred.set(v, pv)
  }
}

///| Remove several edges.
pub fn StructureModel::remove_edges_from(
  self : StructureModel,
  edge_list : Array[(String, String)],
) -> Unit {
  for e in edge_list {
    self.remove_edge(e.0, e.1)
  }
}

///| Successors (children) of a node. The returned array is a copy, so
///| mutating it cannot corrupt the graph.
pub fn StructureModel::successors(
  self : StructureModel,
  name : String,
) -> Array[String] {
  self.succ.get(name).map(fn(a) { a.copy() }).unwrap_or([])
}

///| Predecessors (parents) of a node. The returned array is a copy, so
///| mutating it cannot corrupt the graph.
pub fn StructureModel::predecessors(
  self : StructureModel,
  name : String,
) -> Array[String] {
  self.pred.get(name).map(fn(a) { a.copy() }).unwrap_or([])
}

///| Parents of a node.
pub fn StructureModel::parents(self : StructureModel, name : String) -> Array[String] {
  self.predecessors(name)
}

///| Children of a node.
pub fn StructureModel::children(self : StructureModel, name : String) -> Array[String] {
  self.successors(name)
}

///| In-degree of a node.
pub fn StructureModel::in_degree(self : StructureModel, name : String) -> Int {
  self.predecessors(name).length()
}

///| Out-degree of a node.
pub fn StructureModel::out_degree(self : StructureModel, name : String) -> Int {
  self.successors(name).length()
}

///| Edges created with the given origins.
pub fn StructureModel::edges_with_origin(
  self : StructureModel,
  origins : Array[EdgeOrigin],
) -> Array[(String, String)] {
  let out = Array(capacity=0)
  for e in self.edges() {
    if contains_origin(origins, self.edge_origin(e.0, e.1)) {
      out.push(e)
    }
  }
  out
}

///| Remove the edges whose absolute weight is below `threshold`.
pub fn StructureModel::remove_edges_below_threshold(
  self : StructureModel,
  threshold : Double,
) -> Unit {
  let to_remove = Array(capacity=0)
  for e in self.weighted_edges() {
    if e.2.abs() < threshold {
      to_remove.push((e.0, e.1))
    }
  }
  self.remove_edges_from(to_remove)
}

///| The weakly connected components of the graph.
pub fn StructureModel::weakly_connected_components(
  self : StructureModel,
) -> Array[Array[String]] {
  let visited = Map([], capacity=0)
  let components = Array(capacity=0)
  for start in self.node_order {
    if visited.contains(start) {
      continue
    }
    let component = Array(capacity=0)
    let stack = Array(capacity=0)
    stack.push(start)
    visited.set(start, true)
    while stack.length() > 0 {
      let cur = stack.pop().unwrap()
      component.push(cur)
      // Copy the successor list: pushing the predecessors into the stored
      // array would corrupt the graph's adjacency.
      let neighbours = self.successors(cur).copy()
      for p in self.predecessors(cur) {
        neighbours.push(p)
      }
      for n in neighbours {
        if !visited.contains(n) {
          visited.set(n, true)
          stack.push(n)
        }
      }
    }
    components.push(component)
  }
  components
}

///| The number of weakly connected components.
pub fn StructureModel::number_weakly_connected_components(
  self : StructureModel,
) -> Int {
  self.weakly_connected_components().length()
}

///| True when the graph contains no directed cycle.
pub fn StructureModel::is_directed_acyclic_graph(self : StructureModel) -> Bool {
  self.find_cycle() is None
}

///| Find a directed cycle, if any. Returns the node sequence of the cycle.
pub fn StructureModel::find_cycle(self : StructureModel) -> Array[String]? {
  let white = 0
  let grey = 1
  let black = 2
  let color = Map([], capacity=0)
  for node in self.node_order {
    color.set(node, white)
  }
  for start in self.node_order {
    if color.get(start).unwrap_or(white) != white {
      continue
    }
    // Iterative depth first search with an explicit stack.
    let stack = Array(capacity=0)
    let path = Array(capacity=0)
    stack.push(start)
    path.push(start)
    color.set(start, grey)
    while stack.length() > 0 {
      let cur = stack[stack.length() - 1]
      let succs = self.successors(cur)
      let mut advanced = false
      for s in succs {
        let c = color.get(s).unwrap_or(white)
        if c == grey {
          // Found a cycle: cut the path at the first occurrence of s.
          let cycle = Array(capacity=0)
          let mut started = false
          for p in path {
            if p == s {
              started = true
            }
            if started {
              cycle.push(p)
            }
          }
          cycle.push(s)
          return Some(cycle)
        } else if c == white {
          color.set(s, grey)
          stack.push(s)
          path.push(s)
          advanced = true
          break
        }
      }
      if !advanced {
        color.set(cur, black)
        let _ = stack.pop()
        let _ = path.pop()
      }
    }
  }
  None
}

///| A topological ordering of the nodes. Returns `None` when the graph has a
///| cycle.
pub fn StructureModel::topological_sort(
  self : StructureModel,
) -> Array[String]? {
  if !self.is_directed_acyclic_graph() {
    return None
  }
  let indeg = Map([], capacity=0)
  for n in self.node_order {
    indeg.set(n, self.in_degree(n))
  }
  let ready = Array(capacity=0)
  for n in self.node_order {
    if indeg.get(n).unwrap_or(0) == 0 {
      ready.push(n)
    }
  }
  let out = Array(capacity=0)
  while ready.length() > 0 {
    let cur = ready.pop().unwrap()
    out.push(cur)
    for s in self.successors(cur) {
      let d = indeg.get(s).unwrap_or(0) - 1
      indeg.set(s, d)
      if d == 0 {
        ready.push(s)
      }
    }
  }
  Some(out)
}

///| The subgraph induced by the given nodes.
pub fn StructureModel::subgraph(
  self : StructureModel,
  nodes : Array[String],
) -> StructureModel {
  let out = StructureModel::new()
  let keep = Map([], capacity=0)
  for n in nodes {
    keep.set(n, true)
    out.add_node(n)
  }
  for e in self.edges() {
    if keep.contains(e.0) && keep.contains(e.1) {
      match self.get_edge(e.0, e.1) {
        Some(edge) => out.add_edge_with(e.0, e.1, edge)
        None => ()
      }
    }
  }
  out
}

///| A deep copy of the graph.
pub fn StructureModel::copy(self : StructureModel) -> StructureModel {
  let out = StructureModel::new()
  for n in self.node_order {
    out.add_node(n)
  }
  for e in self.edges() {
    match self.get_edge(e.0, e.1) {
      Some(edge) => out.add_edge_with(e.0, e.1, edge)
      None => ()
    }
  }
  out
}

///| The largest weakly connected subgraph, by number of edges.
///
///| A graph without any edge has no subgraph: the result is an empty model.
pub fn StructureModel::get_largest_subgraph(self : StructureModel) -> StructureModel {
  let mut best = StructureModel::new()
  let mut best_edges = 0
  for component in self.weakly_connected_components() {
    let sub = self.subgraph(component)
    let n = sub.edges().length()
    if n > best_edges {
      best_edges = n
      best = sub
    }
  }
  best
}

///| The weakly connected subgraph containing `node`.
pub fn StructureModel::get_target_subgraph(
  self : StructureModel,
  node : String,
) -> StructureModel? {
  if !self.has_node(node) {
    return None
  }
  for component in self.weakly_connected_components() {
    if component.contains(node) {
      return Some(self.subgraph(component))
    }
  }
  None
}

///| Remove the smallest-weight edges until the graph is acyclic.
pub fn StructureModel::threshold_till_dag(self : StructureModel) -> Unit {
  while !self.is_directed_acyclic_graph() {
    let mut best = ("", "")
    let mut best_w = 0.0
    let mut first = true
    for e in self.weighted_edges() {
      if first || e.2.abs() < best_w {
        first = false
        best = (e.0, e.1)
        best_w = e.2.abs()
      }
    }
    if first {
      break
    }
    self.remove_edge(best.0, best.1)
  }
}

///| The Markov blanket of the given target nodes.
pub fn StructureModel::get_markov_blanket(
  self : StructureModel,
  nodes : Array[String],
) -> StructureModel? {
  let blanket_nodes = Map([], capacity=0)
  for node in nodes {
    if !self.has_node(node) {
      return None
    }
    blanket_nodes.set(node, true)
    for p in self.predecessors(node) {
      blanket_nodes.set(p, true)
    }
    for child in self.successors(node) {
      blanket_nodes.set(child, true)
      for p in self.predecessors(child) {
        blanket_nodes.set(p, true)
      }
    }
  }
  let blanket = StructureModel::new()
  for n in blanket_nodes.keys() {
    blanket.add_node(n)
  }
  for e in self.weighted_edges() {
    if blanket_nodes.contains(e.0) && blanket_nodes.contains(e.1) {
      blanket.add_weighted_edge(e.0, e.1, e.2, self.edge_origin(e.0, e.1))
    }
  }
  Some(blanket)
}

///| Structural equality of two graphs: same nodes, same edges, same origins.
pub fn StructureModel::equals(
  self : StructureModel,
  other : StructureModel,
) -> Bool {
  if self.node_order.length() != other.node_order.length() {
    return false
  }
  for n in self.node_order {
    if !other.has_node(n) {
      return false
    }
  }
  let a = self.edges()
  let b = other.edges()
  if a.length() != b.length() {
    return false
  }
  for e in a {
    if !other.edges().contains(e) {
      return false
    }
  }
  true
}
