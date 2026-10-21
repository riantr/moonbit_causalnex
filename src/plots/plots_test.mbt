///| Port of tests/test_plotting.py.

///|
///| The Python original asserts against a `pyvis.network.Network`. The MoonBit
///| port models the same information with `PlotGraph`, so the assertions
///| translate one to one: nodes, edges, node attributes, edge attributes and
///| the default graph attributes.
fn default_graph() -> @plots.PlotGraph {
  let sm = @graph.StructureModel::from_edges([("a", "b")], @graph.EdgeOrigin::Unknown)
  @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
}

test "all_nodes_exist" {
  let sm = @graph.StructureModel::from_edges([("a", "b")], @graph.EdgeOrigin::Unknown)
  sm.add_node("c")
  let g = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  let nodes = g.get_nodes()
  assert_true(nodes.contains("a"))
  assert_true(nodes.contains("b"))
  assert_true(nodes.contains("c"))
}

test "all_edges_exist" {
  let edges = [
    ("0", "2"),
    ("0", "3"),
    ("0", "4"),
    ("1", "2"),
    ("1", "3"),
    ("1", "4"),
  ]
  let sm = @graph.StructureModel::from_edges(edges, @graph.EdgeOrigin::Unknown)
  let g = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  let plotted = g.get_edges()
  for e in edges {
    let mut found = false
    for p in plotted {
      if p.from() == e.0 && p.to() == e.1 {
        found = true
      }
    }
    assert_true(found)
  }
}

test "all_node_attributes" {
  let sm = @graph.StructureModel::from_edges([("a", "b")], @graph.EdgeOrigin::Unknown)
  let g = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  let default_color = g
    .get_node("a")
    .map(fn(n) { n.attr("color.background").unwrap_or("") })
    .unwrap_or("")
  assert_true(default_color != "black")
  for name in g.get_nodes() {
    let colour = g
      .get_node(name)
      .map(fn(n) { n.attr("color.background").unwrap_or("") })
      .unwrap_or("")
    assert_true(colour != "black")
  }
  // Override the colour of every node.
  let overrides = Map([], capacity=1)
  overrides.set("color.background", "black")
  let g2 = @plots.plot_structure(
    sm,
    overrides,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  for name in g2.get_nodes() {
    let colour = g2
      .get_node(name)
      .map(fn(n) { n.attr("color.background").unwrap_or("") })
      .unwrap_or("")
    assert_eq(colour, "black")
  }
}

test "all_edge_attributes" {
  let sm = @graph.StructureModel::from_edges(
    [("a", "b"), ("b", "c")],
    @graph.EdgeOrigin::Unknown,
  )
  let g = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  let default_edge_color = @plots.edge_style_normal().get("color").unwrap_or("")
  for e in g.get_edges() {
    assert_eq(e.attr("color").unwrap_or(""), default_edge_color)
  }
  let overrides = Map([], capacity=1)
  overrides.set("color", "white")
  let g2 = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    overrides,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  for e in g2.get_edges() {
    assert_eq(e.attr("color").unwrap_or(""), "white")
  }
}

test "node_attributes" {
  let sm = @graph.StructureModel::from_edges(
    [("a", "b"), ("b", "c")],
    @graph.EdgeOrigin::Unknown,
  )
  let g = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  let default_color = g
    .get_node("a")
    .map(fn(n) { n.attr("color").unwrap_or("") })
    .unwrap_or("")
  assert_true(default_color != "white")
  for name in g.get_nodes() {
    let colour = g
      .get_node(name)
      .map(fn(n) { n.attr("color").unwrap_or("") })
      .unwrap_or("")
    assert_eq(colour, default_color)
  }
  let specific = Map([], capacity=1)
  let node_attr = Map([], capacity=1)
  node_attr.set("color", "white")
  specific.set("a", node_attr)
  let g2 = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    specific,
    Map([], capacity=0),
    Map([], capacity=0),
  )
  for name in g2.get_nodes() {
    if name == "a" {
      continue
    }
    let colour = g2
      .get_node(name)
      .map(fn(n) { n.attr("color").unwrap_or("") })
      .unwrap_or("")
    assert_eq(colour, default_color)
  }
  let colour_a = g2
    .get_node("a")
    .map(fn(n) { n.attr("color").unwrap_or("") })
    .unwrap_or("")
  assert_eq(colour_a, "white")
}

test "edge_attributes" {
  let sm = @graph.StructureModel::from_edges(
    [("a", "b"), ("b", "c")],
    @graph.EdgeOrigin::Unknown,
  )
  let g = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
  let default_color = g
    .get_node("a")
    .map(fn(n) { n.attr("color").unwrap_or("") })
    .unwrap_or("")
  assert_true(default_color != "white")
  for e in g.get_edges() {
    assert_true(e.attr("color") is Some(_))
  }
  let edge_attr = Map([], capacity=1)
  edge_attr.set("color", "white")
  let specific = Map([], capacity=1)
  specific.set(("a", "b"), edge_attr)
  let g2 = @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    specific,
    Map([], capacity=0),
  )
  for e in g2.get_edges() {
    if e.from() == "a" && e.to() == "b" {
      assert_eq(e.attr("color").unwrap_or(""), "white")
    } else {
      assert_eq(e.attr("color").unwrap_or(""), @plots.edge_style_normal().get("color").unwrap_or(""))
    }
  }
}

test "default_graph_attributes" {
  let g = default_graph()
  assert_false(g.is_widget())
  assert_eq(g.bgcolor(), @plots.graph_style().get("bgcolor").unwrap_or(""))
  assert_eq(g.cdn_resources(), @plots.graph_style().get("cdn_resources").unwrap_or(""))
}

test "html_rendering" {
  let g = default_graph()
  let html = g.to_html()
  assert_true(html.contains("mynetwork"))
  assert_true(html.contains("\"a\""))
  assert_true(html.contains("\"b\""))
}
