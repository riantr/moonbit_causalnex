///| Data structures to represent a BBN as a DAG.
///
///| Port of `causalnex/ebaybbn/bbn.py`. The Python original represents every
///| factor as a Python callable carrying an `argspec`; the MoonBit port uses a
///| first class `Factor` value that keeps the argument names (`args`) and the
///| truth table of the factor (`values`, keyed by the argument tuple).

///| A probabilistic factor `P(variable | args)`.
pub struct Factor {
  name : String
  args : Array[String]
  values : Map[String, Double]
}

///| Create a factor.
pub fn Factor::new(
  name : String,
  args : Array[String],
  values : Map[String, Double],
) -> Factor {
  { name, args: args.copy(), values }
}

///| The name of the factor.
pub fn Factor::name(self : Factor) -> String {
  self.name
}

///| The argument names of the factor.
pub fn Factor::args(self : Factor) -> Array[String] {
  self.args.copy()
}

///| The key under which an assignment of argument values is stored.
pub fn factor_key(values : Array[@data.Value]) -> String {
  let buf = StringBuilder()
  for v in values {
    let k = v.key()
    buf.write_string(k.length().to_string())
    buf.write_string(":")
    buf.write_string(k)
  }
  buf.to_string()
}

///| The probability of an assignment of the factor's arguments.
///
///| Missing entries are zero, like the `KeyError` free lookup of the Python
///| truth tables would be.
pub fn Factor::value(self : Factor, values : Array[@data.Value]) -> Double {
  self.values.get(factor_key(values)).unwrap_or(0.0)
}

///| Structural equality: same name, same arguments, same table.
pub fn Factor::equals(self : Factor, other : Factor) -> Bool {
  if self.name != other.name || self.args.length() != other.args.length() {
    return false
  }
  for i = 0; i < self.args.length(); i = i + 1 {
    if self.args[i] != other.args[i] {
      return false
    }
  }
  let mut count = 0
  for entry in self.values {
    count = count + 1
    match other.values.get(entry.0) {
      Some(w) => if entry.1 != w { return false }
      None => return false
    }
  }
  count == count_entries(other.values)
}

///| The number of entries of a map.
pub fn[K, V] count_entries(m : Map[K, V]) -> Int {
  let mut n = 0
  for _ in m.keys() {
    n = n + 1
  }
  n
}

///| A node of the BBN: a factor together with its place in the graph.
pub struct BBNNode {
  name : String
  variable_name : String
  func : Factor
  argspec : Array[String]
  parents : Array[Int]
  children : Array[Int]
}

///| Create a node of the BBN.
pub fn BBNNode::new(
  name : String,
  variable_name : String,
  factor : Factor,
) -> BBNNode {
  {
    name,
    variable_name,
    func: factor,
    argspec: factor.args.copy(),
    parents: [],
    children: [],
  }
}

///| Python-like representation, e.g. `<BBNNode f_a (['a', 'b'])>`.
pub fn BBNNode::to_repr(self : BBNNode) -> String {
  let args = StringBuilder()
  args.write_string("[")
  for i = 0; i < self.argspec.length(); i = i + 1 {
    if i > 0 {
      args.write_string(", ")
    }
    args.write_string("'" + self.argspec[i] + "'")
  }
  args.write_string("]")
  "<BBNNode " + self.name + " (" + args.to_string() + ")>"
}

///| A Bayesian Belief Network: a DAG of factors over valued variables.
pub struct BBN {
  nodes : Array[BBNNode]
  vars_to_nodes : Map[String, Int]
  domains : Map[String, Array[@data.Value]]
  name : String
}

///| Create a BBN from a list of nodes.
pub fn BBN::new(
  nodes : Array[BBNNode],
  domains : Map[String, Array[@data.Value]],
) -> BBN {
  let vars_to_nodes = Map([], capacity=0)
  for i = 0; i < nodes.length(); i = i + 1 {
    vars_to_nodes.set(nodes[i].variable_name, i)
  }
  { nodes, vars_to_nodes, domains, name: "" }
}

///| The default domain of a variable: `[true, false]`.
pub fn default_domain() -> Array[@data.Value] {
  [@data.Value::Bool(true), @data.Value::Bool(false)]
}

///| Build a BBN from a list of factors.
///
///| The factor that introduces a variable is its parent factor; the order of
///| the factors is the order of the Python `build_bbn`. Every variable uses
///| the default domain `[true, false]`.
pub fn build_bbn(factors : Array[Factor]) -> BBN {
  build_bbn_with_domains(factors, Map([], capacity=0))
}

///| Build a BBN from a list of factors and the domains of the variables.
pub fn build_bbn_with_domains(
  factors : Array[Factor],
  domains : Map[String, Array[@data.Value]],
) -> BBN {
  let introduced = get_original_factors_ordered(factors)
  let nodes = Array(capacity=introduced.length())
  for entry in introduced {
    let factor = factors[entry.1]
    nodes.push(BBNNode::new(factor.name, entry.0, factor))
  }
  // connect every factor to the factors that introduce its parents
  for i = 0; i < factors.length(); i = i + 1 {
    let child = index_of_node(introduced, i)
    if child < 0 {
      continue
    }
    for a in factors[i].args {
      match lookup_introduced(introduced, a) {
        Some(parent_factor) => {
          if parent_factor == i {
            continue
          }
          let parent = index_of_node(introduced, parent_factor)
          if parent < 0 {
            continue
          }
          nodes[parent].children.push(child)
          nodes[child].parents.push(parent)
        }
        None => ()
      }
    }
  }
  BBN::new(nodes, domains)
}

///| The index of the node of the factor `factor`.
fn index_of_node(introduced : Array[(String, Int)], factor : Int) -> Int {
  let mut index = 0
  for entry in introduced {
    if entry.1 == factor {
      return index
    }
    index = index + 1
  }
  -1
}

///| The domain of a variable, defaulting to `[true, false]`.
pub fn BBN::domain_of(self : BBN, variable : String) -> Array[@data.Value] {
  match self.domains.get(variable) {
    Some(d) => d.copy()
    None => default_domain()
  }
}

///| The names of the variables of the network.
pub fn BBN::variables(self : BBN) -> Array[String] {
  let out = Array(capacity=self.nodes.length())
  for n in self.nodes {
    out.push(n.variable_name)
  }
  out
}

///| The nodes of the network.
pub fn BBN::nodes(self : BBN) -> Array[BBNNode] {
  self.nodes
}

///| The names of the parents of a node.
pub fn BBN::parent_names(self : BBN, node : Int) -> Array[String] {
  let out = Array(capacity=0)
  for p in self.nodes[node].parents {
    out.push(self.nodes[p].variable_name)
  }
  out
}

///| The names of the children of a node.
pub fn BBN::child_names(self : BBN, node : Int) -> Array[String] {
  let out = Array(capacity=0)
  for c in self.nodes[node].children {
    out.push(self.nodes[c].variable_name)
  }
  out
}

///| The graphviz source of the network.
pub fn BBN::get_graphviz_source(self : BBN) -> String {
  let fh = StringBuilder()
  fh.write_string("digraph G {\n")
  fh.write_string("  graph [ dpi = 300 bgcolor=\"transparent\" rankdir=\"LR\"];\n")
  let order = Array(capacity=0)
  for i = 0; i < self.nodes.length(); i = i + 1 {
    order.push(i)
  }
  order.sort_by(fn(a, b) -> Int {
    compare_strings(self.nodes[a].name, self.nodes[b].name)
  })
  let edges = Array(capacity=0)
  for i in order {
    let node = self.nodes[i]
    fh.write_string("  " + node.name + " [ shape=\"ellipse\" color=\"blue\"];\n")
    for child in node.children {
      edges.push((node.name, self.nodes[child].name))
    }
  }
  edges.sort_by(fn(a, b) -> Int {
    if a.0 != b.0 {
      compare_strings(a.0, b.0)
    } else {
      compare_strings(a.1, b.1)
    }
  })
  for e in edges {
    fh.write_string("  " + e.0 + " -> " + e.1 + ";\n")
  }
  fh.write_string("}\n")
  fh.to_string()
}

///| A potential: a table of numbers over a set of variables.
///
///| The values are stored in a flat array where the *first* variable varies
///| fastest.
pub struct Potential {
  variables : Array[String]
  domains : Array[Array[@data.Value]]
  values : Array[Double]
}

///| The number of entries of a table over the given domains.
pub fn potential_size(domains : Array[Array[@data.Value]]) -> Int {
  let mut total = 1
  for d in domains {
    total = total * d.length()
  }
  total
}

///| The stride of every axis of a table (the first axis varies fastest).
pub fn potential_strides(domains : Array[Array[@data.Value]]) -> Array[Int] {
  let out = Array(capacity=domains.length())
  let mut stride = 1
  for d in domains {
    out.push(stride)
    stride = stride * d.length()
  }
  out
}

///| Create a potential filled with ones.
pub fn Potential::new(
  variables : Array[String],
  domains : Array[Array[@data.Value]],
) -> Potential {
  {
    variables: variables.copy(),
    domains: domains.copy(),
    values: @util.filled(potential_size(domains), 1.0),
  }
}

///| Create a potential filled with zeros.
pub fn Potential::zeros(
  variables : Array[String],
  domains : Array[Array[@data.Value]],
) -> Potential {
  {
    variables: variables.copy(),
    domains: domains.copy(),
    values: @util.filled(potential_size(domains), 0.0),
  }
}

///| A deep copy of the potential.
pub fn Potential::copy(self : Potential) -> Potential {
  {
    variables: self.variables.copy(),
    domains: self.domains.copy(),
    values: self.values.copy(),
  }
}

///| The variables of the potential.
pub fn Potential::variables(self : Potential) -> Array[String] {
  self.variables.copy()
}

///| The domains of the potential.
pub fn Potential::domains(self : Potential) -> Array[Array[@data.Value]] {
  self.domains.copy()
}

///| The values of the potential, in the flat layout.
pub fn Potential::values(self : Potential) -> Array[Double] {
  self.values.copy()
}

///| The position of a variable in the potential, or `-1`.
pub fn Potential::position(self : Potential, variable : String) -> Int {
  for i = 0; i < self.variables.length(); i = i + 1 {
    if self.variables[i] == variable {
      return i
    }
  }
  -1
}

///| The value of the potential for an assignment of domain indices.
pub fn Potential::get(self : Potential, assignment : Array[Int]) -> Double {
  let strides = potential_strides(self.domains)
  let mut index = 0
  for i = 0; i < assignment.length(); i = i + 1 {
    index = index + assignment[i] * strides[i]
  }
  self.values[index]
}

///| Set the value of the potential for an assignment of domain indices.
pub fn Potential::set(self : Potential, assignment : Array[Int], v : Double) -> Unit {
  let strides = potential_strides(self.domains)
  let mut index = 0
  for i = 0; i < assignment.length(); i = i + 1 {
    index = index + assignment[i] * strides[i]
  }
  self.values[index] = v
}

///| The potential restricted to `keep`, summing out the other variables.
pub fn Potential::marginalize(self : Potential, keep : Array[String]) -> Potential {
  let strides = potential_strides(self.domains)
  let cards = Array(capacity=self.domains.length())
  for d in self.domains {
    cards.push(d.length())
  }
  let new_vars = Array(capacity=0)
  let new_domains = Array(capacity=0)
  let positions = Array(capacity=0)
  for v in keep {
    let pos = self.position(v)
    positions.push(pos)
    new_vars.push(v)
    new_domains.push(self.domains[pos])
  }
  let out = Potential::zeros(new_vars, new_domains)
  let new_strides = potential_strides(new_domains)
  let total = self.values.length()
  for idx = 0; idx < total; idx = idx + 1 {
    let mut new_index = 0
    for i = 0; i < positions.length(); i = i + 1 {
      let pos = positions[i]
      let a = (idx / strides[pos]) % cards[pos]
      new_index = new_index + a * new_strides[i]
    }
    out.values[new_index] = out.values[new_index] + self.values[idx]
  }
  out
}

///| Set every entry that is inconsistent with `value` for `variable` to zero.
pub fn Potential::zero_unless(
  self : Potential,
  variable : String,
  value : @data.Value,
) -> Unit {
  let pos = self.position(variable)
  if pos < 0 {
    return
  }
  let card = self.domains[pos].length()
  let strides = potential_strides(self.domains)
  let mut value_index = -1
  for i = 0; i < card; i = i + 1 {
    if self.domains[pos][i].equal(value) {
      value_index = i
    }
  }
  if value_index < 0 {
    return
  }
  for idx = 0; idx < self.values.length(); idx = idx + 1 {
    if (idx / strides[pos]) % card != value_index {
      self.values[idx] = 0.0
    }
  }
}

///| Multiply the potential by the ratio of two messages over `variables`.
///
///| Mirrors the eBay `absorb` step. A division by zero yields zero instead of
///| raising (the Python original raises `ZeroDivisionError`).
pub fn Potential::absorb(
  self : Potential,
  new_msg : Potential,
  old_msg : Potential,
  variables : Array[String],
) -> Unit {
  let strides = potential_strides(self.domains)
  let cards = Array(capacity=self.domains.length())
  for d in self.domains {
    cards.push(d.length())
  }
  let msg_strides = potential_strides(new_msg.domains)
  let positions = Array(capacity=0)
  for v in variables {
    positions.push(new_msg.position(v))
  }
  for idx = 0; idx < self.values.length(); idx = idx + 1 {
    if self.values[idx] == 0.0 {
      continue
    }
    let mut m = 0
    for i = 0; i < positions.length(); i = i + 1 {
      let pos = self.position(variables[i])
      let a = (idx / strides[pos]) % cards[pos]
      m = m + a * msg_strides[positions[i]]
    }
    let n = new_msg.values[m]
    let o = old_msg.values[m]
    let ratio = if o == 0.0 { 0.0 } else { n / o }
    self.values[idx] = self.values[idx] * ratio
  }
}

///| A clique of the join tree.
pub struct Clique {
  id : Int
  nodes : Array[Int]
  variables : Array[String]
  domains : Array[Array[@data.Value]]
}

///| Create a clique of the join tree.
pub fn Clique::new(
  nodes : Array[Int],
  variables : Array[String],
  domains : Array[Array[@data.Value]],
) -> Clique {
  {
    id: 0,
    nodes: nodes.copy(),
    variables: variables.copy(),
    domains: domains.copy(),
  }
}

///| Python-like representation, e.g. `Clique_ACE`.
pub fn Clique::to_repr(self : Clique) -> String {
  let buf = StringBuilder()
  buf.write_string("Clique_")
  for v in self.variables {
    buf.write_string(v.to_upper())
  }
  buf.to_string()
}

///| The variables of the clique.
pub fn Clique::variables(self : Clique) -> Array[String] {
  self.variables.copy()
}

///| A separator set between two cliques.
pub struct SepSet {
  id : Int
  clique_a : Int
  clique_b : Int
  label : Array[String]
  domains : Array[Array[@data.Value]]
  clique_a_size : Int
  clique_b_size : Int
}

///| Create a separator between two cliques.
pub fn SepSet::new(
  clique_a : Int,
  clique_b : Int,
  label : Array[String],
  domains : Array[Array[@data.Value]],
  clique_a_size : Int,
  clique_b_size : Int,
) -> SepSet {
  {
    id: 0,
    clique_a,
    clique_b,
    label: label.copy(),
    domains: domains.copy(),
    clique_a_size,
    clique_b_size,
  }
}

///| The number of nodes shared by the two cliques of a separator.
pub fn sepset_mass(s : SepSet) -> Int {
  s.label.length()
}

///| The cost of a separator: the size of the two cliques it connects.
pub fn sepset_cost(s : SepSet) -> Int {
  pow2(s.clique_a_size) + pow2(s.clique_b_size)
}

///| `2` raised to the power of `n`.
fn pow2(n : Int) -> Int {
  let mut out = 1
  for _ in 0..<n {
    out = out * 2
  }
  out
}

///| Python-like representation of a separator.
pub fn sepset_repr(s : SepSet) -> String {
  let buf = StringBuilder()
  buf.write_string("SepSet_")
  for v in s.label {
    buf.write_string(v.to_upper())
  }
  buf.to_string()
}

///| A node of the join tree that stands for a clique.
///
///| The Python original names the node after the representation of the clique
///| it holds.
pub struct JoinTreeCliqueNode {
  name : String
  clique : Int
}

///| Create a join tree clique node.
pub fn JoinTreeCliqueNode::new(name : String, clique : Int) -> JoinTreeCliqueNode {
  { name, clique }
}

///| The name of the node.
pub fn JoinTreeCliqueNode::name(self : JoinTreeCliqueNode) -> String {
  self.name
}

///| Python-like representation, e.g. `<JoinTreeCliqueNode: Clique_ACE>`.
pub fn JoinTreeCliqueNode::to_repr(self : JoinTreeCliqueNode) -> String {
  "<JoinTreeCliqueNode: " + self.name + ">"
}

///| A forest of join trees, used while the join tree is built.
pub struct JoinTreeForest {
  ///| For every clique, the index of the tree it belongs to.
  tree_of : Array[Int]
  ///| The separators inserted into the forest so far.
  sepsets : Array[SepSet]
  ///| For every clique, the identifiers of the separators it is incident to.
  incident : Array[Array[Int]]
}

///| Create a forest with one tree per clique.
pub fn JoinTreeForest::new(n_cliques : Int) -> JoinTreeForest {
  let tree_of = Array(capacity=n_cliques)
  let incident = Array(capacity=n_cliques)
  for i in 0..<n_cliques {
    tree_of.push(i)
    incident.push(Array(capacity=0))
  }
  { tree_of, sepsets: [], incident }
}

///| The number of trees of the forest.
pub fn JoinTreeForest::n_trees(self : JoinTreeForest) -> Int {
  let mut count = 0
  for i in 0..<self.tree_of.length() {
    let mut first = true
    for j in 0..<i {
      if self.tree_of[j] == self.tree_of[i] {
        first = false
      }
    }
    if first {
      count = count + 1
    }
  }
  count
}

///| The separators of the forest.
pub fn JoinTreeForest::sepsets(self : JoinTreeForest) -> Array[SepSet] {
  self.sepsets.copy()
}

///| The separators a clique is incident to.
pub fn JoinTreeForest::incident_sepsets(
  self : JoinTreeForest,
  clique : Int,
) -> Array[Int] {
  self.incident[clique].copy()
}

///| True when the two cliques of the separator are in different trees.
pub fn SepSet::insertable(self : SepSet, forest : JoinTreeForest) -> Bool {
  forest.tree_of[self.clique_a] != forest.tree_of[self.clique_b]
}

///| Insert the separator into the forest, joining the two trees.
pub fn SepSet::insert(self : SepSet, forest : JoinTreeForest) -> Unit {
  let id = forest.sepsets.length()
  forest.sepsets.push({
    id,
    clique_a: self.clique_a,
    clique_b: self.clique_b,
    label: self.label.copy(),
    domains: self.domains.copy(),
    clique_a_size: self.clique_a_size,
    clique_b_size: self.clique_b_size,
  })
  forest.incident[self.clique_a].push(id)
  forest.incident[self.clique_b].push(id)
  let ta = forest.tree_of[self.clique_a]
  let tb = forest.tree_of[self.clique_b]
  if ta != tb {
    for c = 0; c < forest.tree_of.length(); c = c + 1 {
      if forest.tree_of[c] == tb {
        forest.tree_of[c] = ta
      }
    }
  }
}

///| The join tree: the cliques of the triangulated graph and their separators.
pub struct JoinTree {
  cliques : Array[Clique]
  sepsets : Array[SepSet]
  potentials : Array[Potential]
  sepset_potentials : Array[Potential]
  sepset_potentials_old : Array[Potential]
}

///| The cliques of the join tree.
pub fn JoinTree::cliques(self : JoinTree) -> Array[Clique] {
  self.cliques.copy()
}

///| The separators of the join tree.
pub fn JoinTree::sepsets(self : JoinTree) -> Array[SepSet] {
  self.sepsets.copy()
}

///| The potential of a clique.
pub fn JoinTree::potential(self : JoinTree, clique : Int) -> Potential {
  self.potentials[clique]
}

///| The ids of the separators adjacent to a clique.
pub fn clique_sepsets(jt : JoinTree, clique : Int) -> Array[Int] {
  let out = Array(capacity=0)
  for s in jt.sepsets {
    if s.clique_a == clique || s.clique_b == clique {
      out.push(s.id)
    }
  }
  out
}

///| The cliques adjacent to a clique.
pub fn neighbouring_cliques(jt : JoinTree, clique : Int) -> Array[Int] {
  let out = Array(capacity=0)
  for sid in clique_sepsets(jt, clique) {
    let s = jt.sepsets[sid]
    let other = if s.clique_a == clique { s.clique_b } else { s.clique_a }
    if !out.contains(other) {
      out.push(other)
    }
  }
  out
}

///| The separator shared by two cliques.
pub fn find_sepset(jt : JoinTree, a : Int, b : Int) -> Int {
  for s in jt.sepsets {
    if (s.clique_a == a && s.clique_b == b) || (s.clique_a == b && s.clique_b == a) {
      return s.id
    }
  }
  -1
}

///| The priority of a node during triangulation.
///
///| The first element is the number of edges that would be added, the second a
///| tie breaker.
pub type PriorityFunc = (
  String,
  Array[String],
  Map[String, Array[String]],
) -> (Int, Int)

///| The number of edges that would be added if the node were eliminated.
pub fn introduced_arcs(
  name : String,
  neighbours : Array[String],
  adjacency : Map[String, Array[String]],
) -> Int {
  let cluster = Array(capacity=0)
  cluster.push(name)
  for n in neighbours {
    cluster.push(n)
  }
  let mut count = 0
  for i = 0; i < cluster.length(); i = i + 1 {
    for j = i + 1; j < cluster.length(); j = j + 1 {
      if !is_neighbour(adjacency, cluster[i], cluster[j]) {
        count = count + 1
      }
    }
  }
  count
}

///| True when `b` is a neighbour of `a`.
pub fn is_neighbour(
  adjacency : Map[String, Array[String]],
  a : String,
  b : String,
) -> Bool {
  match adjacency.get(a) {
    Some(ns) => ns.contains(b)
    None => false
  }
}

///| The default priority function of the triangulation.
pub fn priority_func(
  name : String,
  neighbours : Array[String],
  adjacency : Map[String, Array[String]],
) -> (Int, Int) {
  (introduced_arcs(name, neighbours, adjacency), 2)
}

///| An undirected copy of the network, with the directions dropped.
pub fn make_undirected_copy(bbn : BBN) -> UndirectedGraph {
  let nodes = Array(capacity=bbn.nodes.length())
  for node in bbn.nodes {
    nodes.push(UndirectedNode::new(node.name))
  }
  for i = 0; i < bbn.nodes.length(); i = i + 1 {
    for p in bbn.nodes[i].parents {
      nodes[i].neighbours.push(bbn.nodes[p].name)
      nodes[p].neighbours.push(bbn.nodes[i].name)
    }
  }
  UndirectedGraph::new(nodes)
}

///| The moralised graph: the parents of a common child are connected.
pub fn make_moralized_copy(gu : UndirectedGraph, bbn : BBN) -> UndirectedGraph {
  let nodes = Array(capacity=gu.nodes.length())
  for n in gu.nodes {
    nodes.push(UndirectedNode::with_neighbours(n.name, n.neighbours))
  }
  for node in bbn.nodes {
    let parents = node.parents
    for i = 0; i < parents.length(); i = i + 1 {
      for j = i + 1; j < parents.length(); j = j + 1 {
        let p1 = bbn.nodes[parents[i]].name
        let p2 = bbn.nodes[parents[j]].name
        add_neighbour(nodes, p1, p2)
        add_neighbour(nodes, p2, p1)
      }
    }
  }
  UndirectedGraph::named(nodes, gu.name)
}

///| Add `b` to the neighbours of `a` if it is not there yet.
fn add_neighbour(nodes : Array[UndirectedNode], a : String, b : String) -> Unit {
  for n in nodes {
    if n.name == a && !n.neighbours.contains(b) {
      n.neighbours.push(b)
      return
    }
  }
}

///| Triangulate the moralised graph.
///
///| Returns the cliques (as indices into the nodes of the graph) and the
///| elimination ordering. The graph is modified in place: the fill in edges
///| are added to it, exactly like the Python original.
pub fn triangulate(
  gm : UndirectedGraph,
  priority : PriorityFunc,
) -> (Array[Array[Int]], Array[String]) {
  let n = gm.nodes.length()
  let names = gm.node_names()
  // the working copy of the adjacency
  let work = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    let row = Array(capacity=0)
    for nb in gm.nodes[i].neighbours {
      match index_of(names, nb) {
        Some(j) => row.push(j)
        None => ()
      }
    }
    work.push(row)
  }
  let alive = Array(capacity=n)
  for _ in 0..<n {
    alive.push(true)
  }
  let cliques = Array(capacity=0)
  let ordering = Array(capacity=0)
  let mut remaining = n
  while remaining > 0 {
    // the adjacency of the working graph, by name
    let adjacency = Map([], capacity=0)
    for i = 0; i < n; i = i + 1 {
      if !alive[i] {
        continue
      }
      let row = Array(capacity=0)
      for j in work[i] {
        row.push(names[j])
      }
      adjacency.set(names[i], row)
    }
    // pick the node with the smallest priority
    let mut best = -1
    let mut best_priority = (0, 0)
    for i = 0; i < n; i = i + 1 {
      if !alive[i] {
        continue
      }
      let row = Array(capacity=0)
      for j in work[i] {
        row.push(names[j])
      }
      let p = priority(names[i], row, adjacency)
      if best < 0 ||
         priority_less(p, names[i], best_priority, names[best]) {
        best = i
        best_priority = p
      }
    }
    // the cluster of the eliminated node
    let cluster = Array(capacity=0)
    cluster.push(best)
    for j in work[best] {
      cluster.push(j)
    }
    // connect the cluster
    for i = 0; i < cluster.length(); i = i + 1 {
      for j = i + 1; j < cluster.length(); j = j + 1 {
        if !work[cluster[i]].contains(cluster[j]) {
          work[cluster[i]].push(cluster[j])
          work[cluster[j]].push(cluster[i])
          // and add the fill in edge to the graph itself
          for node in gm.nodes {
            if node.name == names[cluster[i]] &&
               !node.neighbours.contains(names[cluster[j]]) {
              node.neighbours.push(names[cluster[j]])
            }
            if node.name == names[cluster[j]] &&
               !node.neighbours.contains(names[cluster[i]]) {
              node.neighbours.push(names[cluster[i]])
            }
          }
        }
      }
    }
    // record the clique
    let clique = Array(capacity=0)
    for c in cluster {
      clique.push(c)
    }
    clique.sort()
    if !is_recorded_clique(cliques, clique) {
      cliques.push(clique)
    }
    // remove the node from the working graph
    for j in work[best] {
      let mut k = 0
      while k < work[j].length() {
        if work[j][k] == best {
          let _ = work[j].remove(k)
        } else {
          k = k + 1
        }
      }
    }
    alive[best] = false
    remaining = remaining - 1
    ordering.push(names[best])
  }
  (cliques, ordering)
}

///| True when the cluster is already contained in one of the cliques.
fn is_recorded_clique(cliques : Array[Array[Int]], clique : Array[Int]) -> Bool {
  for c in cliques {
    let mut subset = true
    for n in clique {
      if !c.contains(n) {
        subset = false
      }
    }
    if subset {
      return true
    }
  }
  false
}

///| Compare two priorities the way the Python priority queue does.
fn priority_less(
  a : (Int, Int),
  a_name : String,
  b : (Int, Int),
  b_name : String,
) -> Bool {
  if a.0 != b.0 {
    return a.0 < b.0
  }
  if a.1 != b.1 {
    return a.1 < b.1
  }
  compare_strings(a_name, b_name) < 0
}

///| The index of a name in a list.
pub fn index_of(names : Array[String], name : String) -> Int? {
  for i = 0; i < names.length(); i = i + 1 {
    if names[i] == name {
      return Some(i)
    }
  }
  None
}

///| The position of a name in a list, or `-1` when it is absent.
pub fn find_position(names : Array[String], name : String) -> Int? {
  index_of(names, name)
}

///| Build the join tree of a network.
pub fn build_join_tree(bbn : BBN, priority : PriorityFunc) -> JoinTree {
  let gu = make_undirected_copy(bbn)
  let gm = make_moralized_copy(gu, bbn)
  let (clique_nodes, _ordering) = triangulate(gm, priority)
  // the cliques
  let cliques = Array(capacity=0)
  for i = 0; i < clique_nodes.length(); i = i + 1 {
    let variables = Array(capacity=0)
    for n in clique_nodes[i] {
      variables.push(bbn.nodes[n].variable_name)
    }
    sort_strings(variables)
    let domains = Array(capacity=0)
    for v in variables {
      domains.push(bbn.domain_of(v))
    }
    cliques.push(
      Clique::new(clique_nodes[i].copy(), variables, domains),
    )
  }
  // the candidate separators
  let pending = Array(capacity=0)
  for i = 0; i < cliques.length(); i = i + 1 {
    for j = i + 1; j < cliques.length(); j = j + 1 {
      let shared = Array(capacity=0)
      for n in cliques[i].nodes {
        if cliques[j].nodes.contains(n) {
          shared.push(n)
        }
      }
      if shared.length() > 0 {
        let variables = Array(capacity=0)
        for n in shared {
          variables.push(bbn.nodes[n].variable_name)
        }
        sort_strings(variables)
        let domains = Array(capacity=0)
        for v in variables {
          domains.push(bbn.domain_of(v))
        }
        pending.push(
          SepSet::new(
            i,
            j,
            variables,
            domains,
            cliques[i].nodes.length(),
            cliques[j].nodes.length(),
          ),
        )
      }
    }
  }
  pending.sort_by(sepset_order)
  // insert the separators, the ones with the largest mass first
  let forest = JoinTreeForest::new(cliques.length())
  let mut inserted = 0
  while inserted < cliques.length() - 1 && pending.length() > 0 {
    let mut chosen = -1
    for i = 0; i < pending.length(); i = i + 1 {
      if pending[i].insertable(forest) {
        chosen = i
        break
      }
    }
    if chosen < 0 {
      break
    }
    pending[chosen].insert(forest)
    let _ = pending.remove(chosen)
    inserted = inserted + 1
  }
  // the potentials start as ones
  let potentials = Array(capacity=0)
  let sepset_potentials = Array(capacity=0)
  let sepset_potentials_old = Array(capacity=0)
  for c in cliques {
    potentials.push(Potential::new(c.variables, c.domains))
  }
  for s in forest.sepsets {
    sepset_potentials.push(Potential::new(s.label, s.domains))
    sepset_potentials_old.push(Potential::new(s.label, s.domains))
  }
  {
    cliques,
    sepsets: forest.sepsets,
    potentials,
    sepset_potentials,
    sepset_potentials_old,
  }
}

///| Order the separators the way the Python does: by decreasing mass, then by
///| increasing cost and finally by their name.
fn sepset_order(a : SepSet, b : SepSet) -> Int {
  let mass_a = sepset_mass(a)
  let mass_b = sepset_mass(b)
  if mass_a != mass_b {
    return if mass_a > mass_b { -1 } else { 1 }
  }
  let cost_a = sepset_cost(a)
  let cost_b = sepset_cost(b)
  if cost_a != cost_b {
    return if cost_a < cost_b { -1 } else { 1 }
  }
  compare_strings(sepset_repr(a), sepset_repr(b))
}

///| Assign every factor of the network to a clique containing its variables.
pub fn assign_clusters(jt : JoinTree, bbn : BBN) -> Array[Array[Int]] {
  let assignments = Array(capacity=0)
  for _ in jt.cliques {
    assignments.push(Array(capacity=0))
  }
  let assigned = Array(capacity=0)
  for _ in bbn.nodes {
    assigned.push(false)
  }
  for i = 0; i < bbn.nodes.length(); i = i + 1 {
    let family = bbn.nodes[i].argspec
    for c = 0; c < jt.cliques.length(); c = c + 1 {
      if clique_contains_all(jt.cliques[c].variables, family) {
        if assigned[i] {
          // every original factor is assigned once and once only
          break
        }
        assignments[c].push(i)
        assigned[i] = true
      }
    }
  }
  assignments
}

///| True when the clique contains every variable of the family.
fn clique_contains_all(variables : Array[String], family : Array[String]) -> Bool {
  for f in family {
    if !variables.contains(f) {
      return false
    }
  }
  true
}

///| Initialise the potentials of the join tree.
///
///| Every clique gets the product of the factors assigned to it; the evidence
///| zeroes out the entries that are inconsistent with it.
pub fn initialize_potentials(
  jt : JoinTree,
  bbn : BBN,
  assignments : Array[Array[Int]],
  evidence : Map[String, @data.Value],
) -> JoinTree {
  for c = 0; c < jt.cliques.length(); c = c + 1 {
    let clique = jt.cliques[c]
    let potential = Potential::new(clique.variables, clique.domains)
    let strides = potential_strides(clique.domains)
    let cards = Array(capacity=0)
    for d in clique.domains {
      cards.push(d.length())
    }
    let total = potential.values.length()
    for idx = 0; idx < total; idx = idx + 1 {
      let mut value = 1.0
      for node_index in assignments[c] {
        let node = bbn.nodes[node_index]
        let arg_values = Array(capacity=0)
        for a in node.argspec {
          let p = find_position(clique.variables, a)
          match p {
            Some(pos) =>
              arg_values.push(clique.domains[pos][(idx / strides[pos]) % cards[pos]])
            None => ()
          }
        }
        value = value * node.func.value(arg_values)
      }
      potential.values[idx] = value
    }
    // apply the evidence
    for node_index in assignments[c] {
      let node = bbn.nodes[node_index]
      match evidence.get(node.variable_name) {
        Some(v) => potential.zero_unless(node.variable_name, v)
        None => ()
      }
    }
    jt.potentials[c] = potential
  }
  for s = 0; s < jt.sepsets.length(); s = s + 1 {
    let sep = jt.sepsets[s]
    jt.sepset_potentials[s] = Potential::new(sep.label, sep.domains)
    jt.sepset_potentials_old[s] = Potential::new(sep.label, sep.domains)
  }
  jt
}

///| Propagate the evidence through the join tree.
pub fn JoinTree::propagate(self : JoinTree, starting_clique : Int) -> Unit {
  let marked = Array(capacity=0)
  for _ in self.cliques {
    marked.push(false)
  }
  collect_evidence(self, starting_clique, None, marked)
  for i = 0; i < marked.length(); i = i + 1 {
    marked[i] = false
  }
  distribute_evidence(self, starting_clique, marked)
}

///| Collect the evidence towards the root of the tree.
fn collect_evidence(
  jt : JoinTree,
  sender : Int,
  receiver : Int?,
  marked : Array[Bool],
) -> Unit {
  marked[sender] = true
  for n in neighbouring_cliques(jt, sender) {
    if !marked[n] {
      collect_evidence(jt, n, Some(sender), marked)
    }
  }
  match receiver {
    Some(r) => pass_message(jt, sender, r)
    None => ()
  }
}

///| Distribute the evidence from the root of the tree.
fn distribute_evidence(jt : JoinTree, sender : Int, marked : Array[Bool]) -> Unit {
  marked[sender] = true
  for n in neighbouring_cliques(jt, sender) {
    if !marked[n] {
      pass_message(jt, sender, n)
    }
  }
  for n in neighbouring_cliques(jt, sender) {
    if !marked[n] {
      distribute_evidence(jt, n, marked)
    }
  }
}

///| Pass a message from one clique to another.
fn pass_message(jt : JoinTree, source : Int, target : Int) -> Unit {
  let sid = find_sepset(jt, source, target)
  if sid < 0 {
    return
  }
  let sep = jt.sepsets[sid]
  jt.sepset_potentials_old[sid] = jt.sepset_potentials[sid].copy()
  jt.sepset_potentials[sid] = jt.potentials[source].marginalize(sep.label)
  jt.potentials[target].absorb(
    jt.sepset_potentials[sid],
    jt.sepset_potentials_old[sid],
    sep.label,
  )
}

///| The marginal distribution of one node of the network.
pub fn JoinTree::marginal(
  self : JoinTree,
  bbn : BBN,
  node_index : Int,
) -> Map[String, Double] {
  let node = bbn.nodes[node_index]
  let mut clique = -1
  for c = 0; c < self.cliques.length(); c = c + 1 {
    if self.cliques[c].nodes.contains(node_index) {
      clique = c
      break
    }
  }
  if clique < 0 {
    return Map([], capacity=0)
  }
  let potential = self.potentials[clique].marginalize([node.variable_name])
  let out = Map([], capacity=0)
  let domain = potential.domains[0]
  for i = 0; i < domain.length(); i = i + 1 {
    out.set(domain[i].key(), potential.values[i])
  }
  out
}

///| The marginals of every variable of the network.
pub fn BBN::marginals(
  self : BBN,
  jt : JoinTree,
) -> Map[String, Map[String, Double]] {
  let out = Map([], capacity=0)
  for i = 0; i < self.nodes.length(); i = i + 1 {
    out.set(self.nodes[i].variable_name, jt.marginal(self, i))
  }
  out
}

///| Query the network for the marginals of every variable.
///
///| With evidence, the marginals of every variable are normalised.
pub fn BBN::query(
  self : BBN,
  evidence : Map[String, @data.Value],
) -> Result[Map[String, Map[String, Double]], BbnError] {
  for entry in evidence {
    if !self.vars_to_nodes.contains(entry.0) {
      return Err(
        VariableNotInGraph(
          VariableNotInGraphError("Variable " + entry.0 + " not in graph"),
        ),
      )
    }
    let domain = self.domain_of(entry.0)
    if !domain_contains(domain, entry.1) {
      return Err(
        VariableValueNotInDomain(
          VariableValueNotInDomainError(entry.0 + "=" + entry.1.to_repr()),
        ),
      )
    }
  }
  let jt = build_join_tree(self, priority_func)
  let assignments = assign_clusters(jt, self)
  let jt = initialize_potentials(jt, self, assignments, evidence)
  jt.propagate(0)
  let out = self.marginals(jt)
  if count_entries(evidence) > 0 {
    let variables = self.variables()
    for variable in variables {
      match out.get(variable) {
        Some(marginals) => {
          let mut total = 0.0
          for entry in marginals {
            total = total + entry.1
          }
          if total != 0.0 {
            let scaled = Map([], capacity=0)
            for entry in marginals {
              scaled.set(entry.0, entry.1 / total)
            }
            out.set(variable, scaled)
          }
        }
        None => ()
      }
    }
  }
  Ok(out)
}

///| True when the domain contains the value.
pub fn domain_contains(domain : Array[@data.Value], value : @data.Value) -> Bool {
  for v in domain {
    if v.equal(value) {
      return true
    }
  }
  false
}

///| A conditional probability table of a node.
///
///| Every entry is a pair of the values given by the parents and the
///| probabilities of the states of the node.
pub type Conditionals = Array[(Array[(String, @data.Value)], Array[(String, Double)])]

///| Build the factor of a node from its conditional probability table.
///
///| The argument names of the factor are the sorted names of the parents
///| followed by the name of the node itself, like the Python `make_node_func`.
pub fn make_node_func(
  variable_name : String,
  conditions : Conditionals,
) -> Factor {
  make_node_func_with_domain(variable_name, conditions).0
}

///| Build the factor of a node and the domain of its states.
pub fn make_node_func_with_domain(
  variable_name : String,
  conditions : Conditionals,
) -> (Factor, Array[@data.Value]) {
  let entries = Array(capacity=0)
  let domain = Array(capacity=0)
  let mut argspec = Array(capacity=0)
  for condition in conditions {
    let givens = condition.0
    let sorted_givens = givens.copy()
    sorted_givens.sort_by(fn(a, b) -> Int {
      compare_strings(a.0, b.0)
    })
    for conditional in condition.1 {
      let pairs = Array(capacity=0)
      for given in sorted_givens {
        pairs.push(given)
      }
      let value = @data.Value::Str(conditional.0)
      pairs.push((variable_name, value))
      argspec = Array(capacity=0)
      for pair in pairs {
        argspec.push(pair.0)
      }
      entries.push((pairs, conditional.1))
      if !value_contains(domain, value) {
        domain.push(value)
      }
    }
  }
  let values = Map([], capacity=0)
  for entry in entries {
    let assignment = Array(capacity=0)
    for name in argspec {
      let mut found = @data.Value::Null
      for pair in entry.0 {
        if pair.0 == name {
          found = pair.1
        }
      }
      assignment.push(found)
    }
    values.set(factor_key(assignment), entry.1)
  }
  (Factor::new("f_" + variable_name, argspec, values), domain)
}

///| True when the list holds the value.
fn value_contains(values : Array[@data.Value], value : @data.Value) -> Bool {
  for v in values {
    if v.equal(value) {
      return true
    }
  }
  false
}

///| Build a BBN from the conditional probability tables of its nodes.
pub fn build_bbn_from_conditionals(
  conds : Array[(String, Conditionals)],
) -> BBN {
  let factors = Array(capacity=0)
  let domains = Map([], capacity=0)
  for entry in conds {
    let (factor, domain) = make_node_func_with_domain(entry.0, entry.1)
    domains.set(entry.0, domain)
    factors.push(factor)
  }
  build_bbn_with_domains(factors, domains)
}

///| A deterministic random number generator, used by `draw_samples`.
pub struct Rng {
  rand : @random.Rand
}

///| A generator seeded with `seed`.
pub fn Rng::new(seed : Int) -> Rng {
  let parts = @util.filled(8, 0)
  let mut x = seed
  for i in 0..<8 {
    parts[i] = x & 0xFF
    x = x >> 8
  }
  {
    rand: @random.Rand::chacha8(
      seed=Bytes::makei(32, fn(i) -> Byte { parts[i % 8].to_byte() }),
    ),
  }
}

///| A uniform sample from `[0, 1)`.
pub fn Rng::double(self : Rng) -> Double {
  self.rand.double()
}

///| A uniform integer in `[0, n)`.
pub fn Rng::int(self : Rng, n : Int) -> Int {
  if n <= 0 {
    return 0
  }
  self.rand.int(limit=n)
}

///| Draw samples from the network.
///
///| `query` holds the states that are already known; every sample is drawn
///| from the marginals of the network conditioned on them. The generator is
///| seeded with `0`, use `draw_samples_with_seed` for another seed.
pub fn BBN::draw_samples(
  self : BBN,
  query : Map[String, @data.Value],
  n : Int,
) -> Array[Map[String, @data.Value]] {
  self.draw_samples_with_seed(query, n, 0)
}

///| Draw samples from the network with an explicit seed.
pub fn BBN::draw_samples_with_seed(
  self : BBN,
  query : Map[String, @data.Value],
  n : Int,
  seed : Int,
) -> Array[Map[String, @data.Value]] {
  let rng = Rng::new(seed)
  let samples = Array(capacity=0)
  let cache = Map([], capacity=0)
  while samples.length() < n {
    let sample = Map([], capacity=0)
    for entry in query {
      sample.set(entry.0, entry.1)
    }
    while sample.length() < self.nodes.length() {
      // pick a node that is not part of the sample yet
      let candidates = Array(capacity=0)
      for node in self.nodes {
        if !sample.contains(node.variable_name) {
          candidates.push(node)
        }
      }
      if candidates.length() == 0 {
        break
      }
      let next = candidates[rng.int(candidates.length())]
      let key = sample_cache_key(sample)
      let result = match cache.get(key) {
        Some(r) => r
        None => {
          let r = match self.query(sample) {
            Ok(marginals) => marginals
            Err(_) => Map([], capacity=0)
          }
          cache.set(key, r)
          r
        }
      }
      // the density of the states of the node
      let domain = self.domain_of(next.variable_name)
      let marginal = match result.get(next.variable_name) {
        Some(m) => m
        None => Map([], capacity=0)
      }
      let cumulative = Array(capacity=0)
      let mut acc = 0.0
      for v in domain {
        acc = acc + marginal.get(v.key()).unwrap_or(0.0)
        cumulative.push((v, acc))
      }
      let r = rng.double()
      let mut i = 0
      while i < cumulative.length() - 1 && r > cumulative[i].1 {
        i = i + 1
      }
      sample.set(next.variable_name, cumulative[i].0)
    }
    samples.push(sample)
  }
  samples
}

///| A canonical key of a sample, used to cache the marginals.
fn sample_cache_key(sample : Map[String, @data.Value]) -> String {
  let names = Array(capacity=0)
  for name in sample.keys() {
    names.push(name)
  }
  sort_strings(names)
  let buf = StringBuilder()
  for name in names {
    match sample.get(name) {
      Some(v) => {
        buf.write_string(name)
        buf.write_string("=")
        buf.write_string(v.key())
        buf.write_string(";")
      }
      None => ()
    }
  }
  buf.to_string()
}
