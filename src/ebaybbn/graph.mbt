///| Generic graph classes of the Bayesian Belief Network framework.
///
///| The Python original mutates nodes in place; MoonBit structs have value
///| semantics, so `connect` returns the updated pair of nodes instead.

///| A node of a directed graph.
pub struct Node {
  name : String
  parents : Array[String]
  children : Array[String]
}

///| Create a node without relatives.
pub fn Node::new(name : String) -> Node {
  { name, parents: [], children: [] }
}

///| Create a node with the given parents and children.
pub fn Node::with_relatives(
  name : String,
  parents : Array[String],
  children : Array[String],
) -> Node {
  { name, parents: parents.copy(), children: children.copy() }
}

///| The name of the node.
pub fn Node::name(self : Node) -> String {
  self.name
}

///| The names of the parents of the node.
pub fn Node::parents(self : Node) -> Array[String] {
  self.parents.copy()
}

///| The names of the children of the node.
pub fn Node::children(self : Node) -> Array[String] {
  self.children.copy()
}

///| Python-like representation, e.g. `<Node test>`.
pub fn Node::to_repr(self : Node) -> String {
  "<Node " + self.name + ">"
}

///| A node of an undirected graph.
pub struct UndirectedNode {
  name : String
  neighbours : Array[String]
}

///| Create an undirected node without neighbours.
pub fn UndirectedNode::new(name : String) -> UndirectedNode {
  { name, neighbours: [] }
}

///| Create an undirected node with the given neighbours.
pub fn UndirectedNode::with_neighbours(
  name : String,
  neighbours : Array[String],
) -> UndirectedNode {
  { name, neighbours: neighbours.copy() }
}

///| The name of the node.
pub fn UndirectedNode::name(self : UndirectedNode) -> String {
  self.name
}

///| The names of the neighbours of the node.
pub fn UndirectedNode::neighbours(self : UndirectedNode) -> Array[String] {
  self.neighbours.copy()
}

///| Python-like representation, e.g. `<UndirectedNode test>`.
pub fn UndirectedNode::to_repr(self : UndirectedNode) -> String {
  "<UndirectedNode " + self.name + ">"
}

///| An undirected graph.
pub struct UndirectedGraph {
  nodes : Array[UndirectedNode]
  name : String
}

///| Create an undirected graph from a list of nodes.
pub fn UndirectedGraph::new(nodes : Array[UndirectedNode]) -> UndirectedGraph {
  { nodes: nodes.copy(), name: "" }
}

///| Create a named undirected graph from a list of nodes.
pub fn UndirectedGraph::named(
  nodes : Array[UndirectedNode],
  name : String,
) -> UndirectedGraph {
  { nodes: nodes.copy(), name }
}

///| The nodes of the graph.
pub fn UndirectedGraph::nodes(self : UndirectedGraph) -> Array[UndirectedNode] {
  self.nodes
}

///| The name of the graph.
pub fn UndirectedGraph::name(self : UndirectedGraph) -> String {
  self.name
}

///| The names of the nodes of the graph.
pub fn UndirectedGraph::node_names(self : UndirectedGraph) -> Array[String] {
  let out = Array(capacity=self.nodes.length())
  for n in self.nodes {
    out.push(n.name)
  }
  out
}

///| The node of the graph with the given name, if any.
pub fn UndirectedGraph::find(
  self : UndirectedGraph,
  name : String,
) -> UndirectedNode? {
  for n in self.nodes {
    if n.name == name {
      return Some(n)
    }
  }
  None
}

///| The neighbours of the node with the given name.
pub fn UndirectedGraph::neighbours(
  self : UndirectedGraph,
  name : String,
) -> Array[String] {
  match self.find(name) {
    Some(n) => n.neighbours.copy()
    None => []
  }
}

///| Make an edge between a parent node and a child node.
///
///| Returns the updated parent and child.
pub fn connect(parent : Node, child : Node) -> (Node, Node) {
  let p = Node::with_relatives(parent.name, parent.parents, parent.children)
  let c = Node::with_relatives(child.name, child.parents, child.children)
  p.children.push(child.name)
  c.parents.push(parent.name)
  (p, c)
}
