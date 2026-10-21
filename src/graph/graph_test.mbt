///| Tests of the structure model, mirroring
///| `tests/structure/test_structuremodel.py`.
///
///| The Python implementation uses a `networkx.DiGraph` whose nodes can be any
///| hashable; the MoonBit `StructureModel` addresses its nodes by name, so the
///| integer nodes of the Python tests are spelled with their `str()` form.

///| The edges of a graph, sorted, as a single comparable string.
fn edge_key(g : @graph.StructureModel) -> String {
  let edges = g.edges()
  edges.sort_by(fn(a, b) -> Int {
    if a.0 != b.0 {
      a.0.lexical_compare(b.0)
    } else if a.1 != b.1 {
      a.1.lexical_compare(b.1)
    } else {
      0
    }
  })
  let mut out = ""
  for e in edges {
    out = out + e.0 + ">" + e.1 + ";"
  }
  out
}

///| The nodes of a graph, sorted, as a single comparable string.
fn node_key(g : @graph.StructureModel) -> String {
  let nodes = g.nodes()
  nodes.sort_by(fn(a, b) -> Int {
    a.lexical_compare(b)
  })
  let mut out = ""
  for n in nodes {
    out = out + n + ";"
  }
  out
}

///| Assert that the weighted edges of a graph are exactly the expected ones.
///| The weights are compared numerically, the edges as strings.
fn assert_weighted_edges(
  g : @graph.StructureModel,
  expected : Array[(String, String, Double)],
) -> Unit raise {
  let actual = g.weighted_edges()
  assert_eq(actual.length(), expected.length())
  for e in expected {
    let found = actual.filter(fn(a) { a.0 == e.0 && a.1 == e.1 })
    assert_eq(found.length(), 1)
    let diff = found[0].2 - e.2
    assert_true((if diff < 0.0 { -diff } else { diff }) < 1.0e-12)
  }
}

test "a structure model created from edges has the unknown origin" {
  let g = @graph.StructureModel::from_edges([("1", "2")], @graph.EdgeOrigin::Unknown)
  assert_eq(g.edges(), [("1", "2")])
  assert_eq(g.edge_origin("1", "2").label(), "unknown")
}

test "a structure model can be created with an explicit origin" {
  let g = @graph.StructureModel::from_edges([("1", "2")], @graph.EdgeOrigin::Learned)
  assert_eq(g.edge_origin("1", "2").label(), "learned")
}

test "edges can be filtered by their origin" {
  let g = @graph.StructureModel::new()
  g.add_edge("1", "2", @graph.EdgeOrigin::Unknown)
  g.add_edge("1", "3", @graph.EdgeOrigin::Learned)
  g.add_edge("1", "4", @graph.EdgeOrigin::Expert)
  assert_eq(
    g.edges_with_origin([@graph.EdgeOrigin::Unknown]),
    [("1", "2")],
  )
  assert_eq(
    g.edges_with_origin([@graph.EdgeOrigin::Learned]),
    [("1", "3")],
  )
  assert_eq(
    g.edges_with_origin([@graph.EdgeOrigin::Expert]),
    [("1", "4")],
  )
  assert_eq(g.edges_with_origin([@graph.EdgeOrigin::Unknown, @graph.EdgeOrigin::Expert]).length(), 2)
}

test "only unknown, learned and expert are valid origins" {
  assert_true(@graph.EdgeOrigin::is_valid("unknown"))
  assert_true(@graph.EdgeOrigin::is_valid("learned"))
  assert_true(@graph.EdgeOrigin::is_valid("expert"))
  assert_false(@graph.EdgeOrigin::is_valid("other"))
  assert_false(@graph.EdgeOrigin::is_valid(""))
}

test "adding an edge again updates its origin" {
  let g = @graph.StructureModel::new()
  g.add_edge("1", "2", @graph.EdgeOrigin::Unknown)
  assert_eq(g.edge_origin("1", "2").label(), "unknown")
  g.add_edge("1", "2", @graph.EdgeOrigin::Learned)
  assert_eq(g.edge_origin("1", "2").label(), "learned")
  assert_eq(g.edges().length(), 1)
}

test "several edges can be added at once" {
  let g = @graph.StructureModel::new()
  g.add_edges_from([("1", "2"), ("2", "3")], @graph.EdgeOrigin::Learned)
  assert_eq(edge_key(g), "1>2;2>3;")
  assert_eq(g.edge_origin("2", "3").label(), "learned")
}

test "weighted edges keep their weight and origin" {
  let g = @graph.StructureModel::new()
  g.add_weighted_edges_from(
    [("1", "2", 0.5), ("2", "3", 0.5)],
    @graph.EdgeOrigin::Expert,
  )
  assert_weighted_edges(g, [("1", "2", 0.5), ("2", "3", 0.5)])
  assert_eq(g.edge_origin("1", "2").label(), "expert")
  assert_eq(g.edge_weight("1", "2").unwrap(), 0.5)
}

test "edges below the threshold are removed" {
  let g = @graph.StructureModel::new()
  g.add_weighted_edges_from(
    [("1", "2", 1.0), ("1", "3", 0.8), ("1", "5", 2.0)],
    @graph.EdgeOrigin::Unknown,
  )
  g.add_weighted_edges_from(
    [("1", "4", 0.4), ("2", "3", 0.6), ("3", "5", 0.5)],
    @graph.EdgeOrigin::Unknown,
  )
  g.remove_edges_below_threshold(0.7)
  assert_weighted_edges(g, [("1", "2", 1.0), ("1", "3", 0.8), ("1", "5", 2.0)])
}

test "negative edges whose weight is large enough are kept" {
  let g = @graph.StructureModel::new()
  g.add_weighted_edges_from(
    [("1", "2", -3.0), ("3", "1", 0.7), ("1", "5", -2.0)],
    @graph.EdgeOrigin::Unknown,
  )
  g.add_weighted_edges_from(
    [("1", "4", 0.4), ("2", "3", -0.6), ("3", "5", -0.5)],
    @graph.EdgeOrigin::Unknown,
  )
  g.remove_edges_below_threshold(0.7)
  assert_weighted_edges(g, [("1", "2", -3.0), ("3", "1", 0.7), ("1", "5", -2.0)])
}

test "edges whose weight equals the threshold are kept" {
  let g = @graph.StructureModel::new()
  g.add_weighted_edges_from(
    [("1", "2", 1.0), ("1", "5", 2.0)],
    @graph.EdgeOrigin::Unknown,
  )
  g.add_weighted_edges_from(
    [("1", "3", 0.6), ("2", "3", 0.6)],
    @graph.EdgeOrigin::Unknown,
  )
  g.add_weighted_edges_from(
    [("1", "4", 0.4), ("3", "5", 0.5)],
    @graph.EdgeOrigin::Unknown,
  )
  g.remove_edges_below_threshold(0.6)
  assert_weighted_edges(
    g,
    [("1", "2", 1.0), ("1", "5", 2.0), ("1", "3", 0.6), ("2", "3", 0.6)],
  )
}

test "a graph without edges can be thresholded" {
  let g = @graph.StructureModel::new()
  g.add_nodes_from(["1", "2", "3"])
  g.remove_edges_below_threshold(0.6)
  assert_eq(node_key(g), "1;2;3;")
  assert_eq(g.edges().length(), 0)
}

test "the largest subgraph is returned" {
  let g = @graph.StructureModel::from_edges(
    [("0", "1"), ("1", "2"), ("1", "3"), ("4", "6")],
    @graph.EdgeOrigin::Unknown,
  )
  let largest = g.get_largest_subgraph()
  assert_eq(node_key(largest), "0;1;2;3;")
  assert_eq(edge_key(largest), "0>1;1>2;1>3;")
}

test "the first of several equally large subgraphs is returned" {
  let g = @graph.StructureModel::from_edges(
    [("0", "1"), ("1", "2"), ("3", "4"), ("3", "5")],
    @graph.EdgeOrigin::Unknown,
  )
  let largest = g.get_largest_subgraph()
  assert_eq(node_key(largest), "0;1;2;")
  assert_eq(edge_key(largest), "0>1;1>2;")
}

test "an empty graph has no largest subgraph" {
  let g = @graph.StructureModel::new()
  assert_eq(g.get_largest_subgraph().number_of_nodes(), 0)
  assert_eq(g.get_largest_subgraph().edges().length(), 0)
}

test "a graph of isolated nodes has no largest subgraph" {
  let g = @graph.StructureModel::new()
  g.add_nodes_from(["1", "3", "5", "2", "7"])
  assert_eq(g.get_largest_subgraph().number_of_nodes(), 0)
  assert_eq(g.get_largest_subgraph().edges().length(), 0)
}

test "isolated nodes do not join the largest subgraph" {
  let g = @graph.StructureModel::from_edges(
    [("0", "1"), ("1", "2"), ("1", "3"), ("5", "6")],
    @graph.EdgeOrigin::Unknown,
  )
  g.add_nodes_from(["7", "8", "9"])
  let largest = g.get_largest_subgraph()
  assert_eq(node_key(largest), "0;1;2;3;")
  assert_eq(edge_key(largest), "0>1;1>2;1>3;")
}

test "the largest subgraph keeps the edge data of the original graph" {
  let g = @graph.StructureModel::new()
  g.add_weighted_edge("1", "2", 2.0, @graph.EdgeOrigin::Unknown)
  g.add_weighted_edge("1", "3", 1.0, @graph.EdgeOrigin::Learned)
  g.add_weighted_edge("5", "6", 0.7, @graph.EdgeOrigin::Expert)
  let largest = g.get_largest_subgraph()
  assert_weighted_edges(largest, [("1", "2", 2.0), ("1", "3", 1.0)])
  assert_eq(largest.edge_origin("1", "2").label(), "unknown")
  assert_eq(largest.edge_origin("1", "3").label(), "learned")
}

test "the target subgraph contains the requested node" {
  let g = @graph.StructureModel::from_edges(
    [("0", "1"), ("1", "2"), ("1", "3"), ("4", "6")],
    @graph.EdgeOrigin::Unknown,
  )
  let sub = g.get_target_subgraph("1").unwrap()
  assert_eq(node_key(sub), "0;1;2;3;")
  assert_eq(edge_key(sub), "0>1;1>2;1>3;")
  let other = @graph.StructureModel::from_edges(
    [("3", "4"), ("3", "5"), ("7", "6")],
    @graph.EdgeOrigin::Unknown,
  )
  let sub2 = other.get_target_subgraph("3").unwrap()
  assert_eq(node_key(sub2), "3;4;5;")
  assert_eq(edge_key(sub2), "3>4;3>5;")
  assert_true(other.get_target_subgraph("42") is None)
}

test "the target subgraph works with string node names" {
  let g = @graph.StructureModel::from_edges(
    [
      ("a", "b"),
      ("a", "c"),
      ("c", "d"),
      ("e", "f"),
    ],
    @graph.EdgeOrigin::Unknown,
  )
  let sub = g.get_target_subgraph("a").unwrap()
  assert_eq(node_key(sub), "a;b;c;d;")
  assert_eq(edge_key(sub), "a>b;a>c;c>d;")
}

test "the graph knows whether it is acyclic" {
  let dag = @graph.StructureModel::from_edges(
    [("1", "2"), ("2", "3"), ("3", "4")],
    @graph.EdgeOrigin::Unknown,
  )
  assert_true(dag.is_directed_acyclic_graph())
  assert_true(dag.find_cycle() is None)
  let cyclic = @graph.StructureModel::from_edges(
    [("1", "2"), ("2", "3"), ("3", "1")],
    @graph.EdgeOrigin::Unknown,
  )
  assert_false(cyclic.is_directed_acyclic_graph())
  assert_true(cyclic.find_cycle() is Some(_))
}

test "a topological order respects the edges" {
  let g = @graph.StructureModel::from_edges(
    [("1", "2"), ("2", "3"), ("3", "4")],
    @graph.EdgeOrigin::Unknown,
  )
  let order = g.topological_sort().unwrap()
  assert_eq(order.length(), 4)
  let position = Map([], capacity=4)
  for i = 0; i < order.length(); i = i + 1 {
    position.set(order[i], i)
  }
  assert_true(position.get("1").unwrap() < position.get("2").unwrap())
  assert_true(position.get("2").unwrap() < position.get("3").unwrap())
  assert_true(position.get("3").unwrap() < position.get("4").unwrap())
}

test "thresholding until the graph is a dag removes the weakest edge" {
  let g = @graph.StructureModel::new()
  g.add_weighted_edge("1", "2", 1.0, @graph.EdgeOrigin::Unknown)
  g.add_weighted_edge("2", "3", 2.0, @graph.EdgeOrigin::Unknown)
  g.add_weighted_edge("3", "1", 0.5, @graph.EdgeOrigin::Unknown)
  g.threshold_till_dag()
  assert_true(g.is_directed_acyclic_graph())
  assert_weighted_edges(g, [("1", "2", 1.0), ("2", "3", 2.0)])
}

test "the markov blanket holds the family of a node" {
  // `a <- b -> c <- d`, `e -> c`
  let g = @graph.StructureModel::from_edges(
    [("b", "a"), ("b", "c"), ("d", "c"), ("e", "c")],
    @graph.EdgeOrigin::Unknown,
  )
  let blanket = g.get_markov_blanket(["c"]).unwrap()
  // The blanket of `c` is `c`, its parents `b` and `d`, and the other parents
  // of its children.
  assert_true(blanket.has_node("c"))
  assert_true(blanket.has_node("b"))
  assert_true(blanket.has_node("d"))
  assert_true(blanket.has_node("e"))
  assert_false(blanket.has_node("a"))
  assert_true(g.get_markov_blanket(["missing"]) is None)
}

test "the weakly connected components partition the nodes" {
  let g = @graph.StructureModel::from_edges(
    [("b", "a"), ("b", "c"), ("d", "a"), ("d", "c"), ("d", "b"), ("e", "c"), ("e", "b")],
    @graph.EdgeOrigin::Unknown,
  )
  assert_eq(g.number_weakly_connected_components(), 1)
  let g2 = @graph.StructureModel::from_edges(
    [("a", "b"), ("c", "d")],
    @graph.EdgeOrigin::Unknown,
  )
  assert_eq(g2.number_weakly_connected_components(), 2)
}

test "a copy of a graph is independent of the original" {
  let g = @graph.StructureModel::from_edges(
    [("1", "2")],
    @graph.EdgeOrigin::Unknown,
  )
  let c = g.copy()
  c.add_edge("2", "3", @graph.EdgeOrigin::Unknown)
  assert_eq(g.edges().length(), 1)
  assert_eq(c.edges().length(), 2)
  assert_true(g.equals(@graph.StructureModel::from_edges([("1", "2")], @graph.EdgeOrigin::Unknown)))
}

test "the adjacency lists cannot corrupt the graph" {
  // Regression: `successors` used to return the internal array, so pushing
  // into it changed the graph.
  let g = @graph.StructureModel::from_edges(
    [("b", "a"), ("b", "c"), ("d", "a"), ("d", "c"), ("d", "b"), ("e", "c"), ("e", "b")],
    @graph.EdgeOrigin::Unknown,
  )
  let succ = g.successors("b")
  succ.push("zzz")
  assert_eq(g.successors("b").length(), 2)
  assert_eq(g.children("b").length(), 2)
  assert_eq(g.predecessors("b").length(), 2)
  assert_eq(g.parents("b").length(), 2)
  assert_eq(g.out_degree("b"), 2)
  assert_eq(g.in_degree("b"), 2)
}
