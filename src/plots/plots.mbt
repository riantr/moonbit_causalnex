///| Visualisation of a `StructureModel`.
///
///| The Python original returns a `pyvis.network.Network`. MoonBit has no
///| pyvis, so the port models the same information directly: a graph of nodes
///| and edges, each carrying a flat attribute map, plus the graph level
///| options. `PlotGraph::to_html` renders it as a self-contained
///| vis-network page.
///| A node in a plotted graph.
pub struct PlotNode {
  id : String
  attributes : Map[String, String]
}

///| An edge in a plotted graph.
pub struct PlotEdge {
  from : String
  to : String
  attributes : Map[String, String]
}

///| The result of `plot_structure`.
pub struct PlotGraph {
  nodes : Array[PlotNode]
  edges : Array[PlotEdge]
  graph_attributes : Map[String, String]
  widget : Bool
}

///| The identifier of a node.
pub fn PlotNode::id(self : PlotNode) -> String {
  self.id
}

///| The attributes of a node. Nested attributes use a dotted key, e.g.
///| `color.background`.
pub fn PlotNode::attributes(self : PlotNode) -> Map[String, String] {
  self.attributes
}

///| The attributes of a node, flattened.
pub fn PlotNode::attr(self : PlotNode, key : String) -> String? {
  self.attributes.get(key)
}

///| The source node of an edge.
pub fn PlotEdge::from(self : PlotEdge) -> String {
  self.from
}

///| The target node of an edge.
pub fn PlotEdge::to(self : PlotEdge) -> String {
  self.to
}

///| The attributes of an edge.
pub fn PlotEdge::attributes(self : PlotEdge) -> Map[String, String] {
  self.attributes
}

///| The attributes of an edge, flattened.
pub fn PlotEdge::attr(self : PlotEdge, key : String) -> String? {
  self.attributes.get(key)
}

///| The identifiers of every node in the graph.
pub fn PlotGraph::get_nodes(self : PlotGraph) -> Array[String] {
  let out = Array(capacity=0)
  for n in self.nodes {
    out.push(n.id)
  }
  out
}

///| A node by identifier.
pub fn PlotGraph::get_node(self : PlotGraph, id : String) -> PlotNode? {
  for n in self.nodes {
    if n.id == id {
      return Some(n)
    }
  }
  None
}

///| Every edge in the graph.
pub fn PlotGraph::get_edges(self : PlotGraph) -> Array[PlotEdge] {
  self.edges
}

///| The graph level attributes.
pub fn PlotGraph::graph_attributes(self : PlotGraph) -> Map[String, String] {
  self.graph_attributes
}

///| A graph level attribute.
pub fn PlotGraph::graph_attr(self : PlotGraph, key : String) -> String? {
  self.graph_attributes.get(key)
}

///| The background colour of the graph.
pub fn PlotGraph::bgcolor(self : PlotGraph) -> String {
  self.graph_attributes.get("bgcolor").unwrap_or("")
}

///| How the CDN resources are referenced.
pub fn PlotGraph::cdn_resources(self : PlotGraph) -> String {
  self.graph_attributes.get("cdn_resources").unwrap_or("")
}

///| Whether the graph is a widget. Always false, matching the Python default.
pub fn PlotGraph::is_widget(self : PlotGraph) -> Bool {
  self.widget
}

///| The graph width.
pub fn PlotGraph::width(self : PlotGraph) -> String {
  self.graph_attributes.get("width").unwrap_or("")
}

///| The graph height.
pub fn PlotGraph::height(self : PlotGraph) -> String {
  self.graph_attributes.get("height").unwrap_or("")
}

///| Render the graph as a self-contained vis-network HTML page.
pub fn PlotGraph::to_html(self : PlotGraph) -> String {
  let sb = StringBuilder()
  sb.write_string("<!DOCTYPE html>\n<html>\n<head>\n")
  sb.write_string(
    "<script type=\"text/javascript\" src=\"https://unpkg.com/vis-network/standalone/umd/vis-network.min.js\"></script>\n",
  )
  sb.write_string("<style>#mynetwork { width: ")
  sb.write_string(self.width())
  sb.write_string("; height: ")
  sb.write_string(self.height())
  sb.write_string("; border: 1px solid lightgray; background-color: ")
  sb.write_string(self.bgcolor())
  sb.write_string("; }\n</style>\n</head>\n<body>\n<div id=\"mynetwork\"></div>\n")
  sb.write_string("<script type=\"text/javascript\">\n")
  sb.write_string("  const nodes = new vis.DataSet([\n")
  for n in self.nodes {
    sb.write_string("    {id: \"")
    sb.write_string(n.id)
    sb.write_string("\", label: \"")
    sb.write_string(n.attributes.get("label").unwrap_or(n.id))
    sb.write_string("\", ")
    sb.write_string(_attributes_to_js(n.attributes, "label"))
    sb.write_string("},\n")
  }
  sb.write_string("  ]);\n")
  sb.write_string("  const edges = new vis.DataSet([\n")
  for e in self.edges {
    sb.write_string("    {from: \"")
    sb.write_string(e.from)
    sb.write_string("\", to: \"")
    sb.write_string(e.to)
    sb.write_string("\", ")
    sb.write_string(_attributes_to_js(e.attributes, ""))
    sb.write_string("},\n")
  }
  sb.write_string("  ]);\n")
  sb.write_string(
    "  const container = document.getElementById('mynetwork');\n  new vis.Network(container, {nodes: nodes, edges: edges}, {});\n",
  )
  sb.write_string("</script>\n</body>\n</html>\n")
  sb.to_string()
}

///| Render an attribute map as a JavaScript object literal, skipping `skip`.
fn _attributes_to_js(attributes : Map[String, String], skip : String) -> String {
  let parts = Array(capacity=0)
  for k in attributes.keys() {
    if k == skip {
      continue
    }
    parts.push("\"" + k + "\": \"" + attributes.get(k).unwrap_or("") + "\"")
  }
  parts.join(", ")
}

///| Default graph styling.
pub fn graph_style() -> Map[String, String] {
  let m = Map([], capacity=8)
  m.set("height", "600px")
  m.set("width", "100%")
  m.set("heading", "")
  m.set("notebook", "True")
  m.set("bgcolor", "#001521")
  m.set("cdn_resources", "in_line")
  m.set("directed", "True")
  m
}

///| Default node styling.
pub fn node_style_normal() -> Map[String, String] {
  let m = Map([], capacity=8)
  m.set("font.color", "#FFFFFFD9")
  m.set("font.face", "Helvetica")
  m.set("font.size", "40")
  m.set("shape", "dot")
  m.set("size", "25")
  m.set("borderWidth", "5")
  m.set("color.border", "#4a90e220")
  m.set("color.background", "#4a90e2d9")
  m.set("mass", "1.3")
  m
}

///| Node styling for less important nodes.
pub fn node_style_weak() -> Map[String, String] {
  let m = Map([], capacity=8)
  m.set("font.color", "#FFFFFF8c")
  m.set("font.face", "Helvetica")
  m.set("font.size", "25")
  m.set("shape", "dot")
  m.set("size", "15")
  m.set("borderWidth", "5")
  m.set("color.border", "#FFFFFFD9")
  m.set("color.background", "#4a90e2d9")
  m.set("mass", "1")
  m
}

///| Node styling for more important nodes.
pub fn node_style_strong() -> Map[String, String] {
  let m = Map([], capacity=8)
  m.set("font.color", "#4a90e2")
  m.set("font.face", "Helvetica")
  m.set("font.size", "60")
  m.set("shape", "dot")
  m.set("size", "35")
  m.set("borderWidth", "5")
  m.set("color.border", "#4a90e2")
  m.set("color.background", "#4a90e2d9")
  m.set("mass", "2")
  m
}

///| Default edge styling.
pub fn edge_style_normal() -> Map[String, String] {
  let m = Map([], capacity=8)
  m.set("color", "#ffffffaa")
  m.set("arrows.to.enabled", "True")
  m.set("arrows.to.scaleFactor", "1.0")
  m.set("endPointOffset.from", "1")
  m.set("endPointOffset.to", "-1")
  m.set("width", "5")
  m.set("length", "300")
  m
}

///| Edge styling for less important edges.
pub fn edge_style_weak() -> Map[String, String] {
  let m = Map([], capacity=8)
  m.set("color", "#ffffffaa")
  m.set("arrows.to.enabled", "True")
  m.set("arrows.to.scaleFactor", "0.5")
  m.set("endPointOffset.from", "1")
  m.set("endPointOffset.to", "-1")
  m.set("width", "2")
  m.set("length", "15")
  m
}

///| Edge styling for more important edges.
pub fn edge_style_strong() -> Map[String, String] {
  let m = Map([], capacity=8)
  m.set("color", "#1F78B4aa")
  m.set("arrows.to.enabled", "True")
  m.set("arrows.to.scaleFactor", "1.5")
  m.set("endPointOffset.from", "1")
  m.set("endPointOffset.to", "-1")
  m.set("width", "30")
  m.set("length", "500")
  m
}

fn _merge(
  base : Map[String, String],
  overrides : Map[String, String],
) -> Map[String, String] {
  let out = base.copy()
  for k in overrides.keys() {
    out.set(k, overrides.get(k).unwrap_or(""))
  }
  out
}

///| Plot a `StructureModel`.
///
///| Attributes are applied in the order the Python original documents:
///| 1. the defaults,
///| 2. `all_node_attributes` / `all_edge_attributes`,
///| 3. `node_attributes` / `edge_attributes`.
pub fn plot_structure(
  sm : @graph.StructureModel,
  all_node_attributes : Map[String, String],
  all_edge_attributes : Map[String, String],
  node_attributes : Map[String, Map[String, String]],
  edge_attributes : Map[(String, String), Map[String, String]],
  plot_options : Map[String, String],
) -> PlotGraph {
  let graph_attrs = _merge(graph_style(), plot_options)
  let node_defaults = _merge(node_style_normal(), all_node_attributes)
  let edge_defaults = _merge(edge_style_normal(), all_edge_attributes)
  let nodes = Array(capacity=0)
  for name in sm.nodes() {
    let attrs = node_defaults.copy()
    let specific = node_attributes.get(name)
    match specific {
      Some(s) => {
        for k in s.keys() {
          attrs.set(k, s.get(k).unwrap_or(""))
        }
      }
      None => ()
    }
    attrs.set("label", name)
    nodes.push({ id: name, attributes: attrs })
  }
  let edges = Array(capacity=0)
  for e in sm.edges() {
    let attrs = edge_defaults.copy()
    let specific = edge_attributes.get((e.0, e.1))
    match specific {
      Some(s) => {
        for k in s.keys() {
          attrs.set(k, s.get(k).unwrap_or(""))
        }
      }
      None => ()
    }
    edges.push({ from: e.0, to: e.1, attributes: attrs })
  }
  {
    nodes,
    edges,
    graph_attributes: graph_attrs,
    widget: false,
  }
}
