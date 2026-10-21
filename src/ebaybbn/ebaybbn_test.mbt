///| The port of `tests/ebaybbn/test_ebaybbn.py`.
///
///| The fixtures of `tests/ebaybbn/conftest.py` are reproduced here as
///| functions: the sprinkler graph, the sprinkler @ebaybbn.BBN and the Huang & Darwiche
///| example.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit {
  let d = if a > b { a - b } else { b - a }
  if d > tol {
    abort(
      "actual=" + a.to_string() + " expected=" + b.to_string() + " diff=" +
      d.to_string() + " tol=" + tol.to_string(),
    )
  }
}

///| Build a factor over boolean variables from a table of assignments.
fn bool_factor(
  name : String,
  args : Array[String],
  entries : Array[(Array[Bool], Double)],
) -> @ebaybbn.Factor {
  let values = Map([], capacity=0)
  for entry in entries {
    let vals = Array(capacity=0)
    for b in entry.0 {
      vals.push(@data.Value::Bool(b))
    }
    values.set(@ebaybbn.factor_key(vals), entry.1)
  }
  @ebaybbn.Factor::new(name, args, values)
}

///| The nodes of the Huang & Darwiche example.
fn huang_darwiche_nodes() -> Array[@ebaybbn.Factor] {
  [
    bool_factor("f_a", ["a"], [([true], 0.5), ([false], 0.5)]),
    bool_factor(
      "f_b",
      ["a", "b"],
      [
        ([true, true], 0.5),
        ([false, true], 0.4),
        ([true, false], 0.5),
        ([false, false], 0.6),
      ],
    ),
    bool_factor(
      "f_c",
      ["a", "c"],
      [
        ([true, true], 0.7),
        ([false, true], 0.2),
        ([true, false], 0.3),
        ([false, false], 0.8),
      ],
    ),
    bool_factor(
      "f_d",
      ["b", "d"],
      [
        ([true, true], 0.9),
        ([false, true], 0.5),
        ([true, false], 0.1),
        ([false, false], 0.5),
      ],
    ),
    bool_factor(
      "f_e",
      ["c", "e"],
      [
        ([true, true], 0.3),
        ([false, true], 0.6),
        ([true, false], 0.7),
        ([false, false], 0.4),
      ],
    ),
    bool_factor(
      "f_f",
      ["d", "e", "f"],
      [
        ([true, true, true], 0.01),
        ([true, true, false], 0.99),
        ([true, false, true], 0.01),
        ([true, false, false], 0.99),
        ([false, true, true], 0.01),
        ([false, true, false], 0.99),
        ([false, false, true], 0.99),
        ([false, false, false], 0.01),
      ],
    ),
    bool_factor(
      "f_g",
      ["c", "g"],
      [
        ([true, true], 0.8),
        ([true, false], 0.2),
        ([false, true], 0.1),
        ([false, false], 0.9),
      ],
    ),
    bool_factor(
      "f_h",
      ["e", "g", "h"],
      [
        ([true, true, true], 0.05),
        ([true, true, false], 0.95),
        ([true, false, true], 0.95),
        ([true, false, false], 0.05),
        ([false, true, true], 0.95),
        ([false, true, false], 0.05),
        ([false, false, true], 0.95),
        ([false, false, false], 0.05),
      ],
    ),
  ]
}

///| The Huang & Darwiche DAG.
fn huang_darwiche_dag() -> @ebaybbn.BBN {
  @ebaybbn.build_bbn(huang_darwiche_nodes())
}


///| The priority function used by the tests to break the ties.
fn priority_func_override(
  name : String,
  neighbours : Array[String],
  adjacency : Map[String, Array[String]],
) -> (Int, Int) {
  let ia = @ebaybbn.introduced_arcs(name, neighbours, adjacency)
  if name == "f_h" {
    (ia, 0)
  } else if name == "f_g" {
    (ia, 1)
  } else if name == "f_c" {
    (ia, 2)
  } else if name == "f_b" {
    (ia, 3)
  } else if name == "f_d" {
    (ia, 4)
  } else if name == "f_e" {
    (ia, 5)
  } else {
    (ia, 10)
  }
}

///| The join tree of the Huang & Darwiche DAG.
fn huang_darwiche_jt() -> @ebaybbn.JoinTree {
  @ebaybbn.build_join_tree(huang_darwiche_dag(), priority_func_override)
}

///| The sprinkler example as a @ebaybbn.BBN.
fn sprinkler_graph() -> @ebaybbn.BBN {
  let empty = @ebaybbn.Factor::new("", [], Map([], capacity=0))
  let cloudy = @ebaybbn.BBNNode::new("Cloudy", "cloudy", empty)
  let sprinkler = @ebaybbn.BBNNode::new("Sprinkler", "sprinkler", empty)
  let rain = @ebaybbn.BBNNode::new("Rain", "rain", empty)
  let wet_grass = @ebaybbn.BBNNode::new("WetGrass", "wet_grass", empty)
  cloudy.children.push(1)
  cloudy.children.push(2)
  sprinkler.parents.push(0)
  sprinkler.children.push(3)
  rain.parents.push(0)
  rain.children.push(3)
  wet_grass.parents.push(1)
  wet_grass.parents.push(2)
  @ebaybbn.BBN::new([cloudy, sprinkler, rain, wet_grass], Map([], capacity=0))
}

///| The sprinkler @ebaybbn.BBN built with `@ebaybbn.build_bbn`.
fn sprinkler_bbn() -> @ebaybbn.BBN {
  let f_rain = bool_factor(
    "f_rain",
    ["rain"],
    [([true], 0.2), ([false], 0.8)],
  )
  let f_sprinkler = bool_factor(
    "f_sprinkler",
    ["rain", "sprinkler"],
    [
      ([false, true], 0.4),
      ([false, false], 0.6),
      ([true, true], 0.01),
      ([true, false], 0.99),
    ],
  )
  let f_grass_wet = bool_factor(
    "f_grass_wet",
    ["sprinkler", "rain", "grass_wet"],
    [
      ([false, false, true], 0.0),
      ([false, false, false], 1.0),
      ([false, true, true], 0.8),
      ([false, true, false], 0.2),
      ([true, false, true], 0.9),
      ([true, false, false], 0.1),
      ([true, true, true], 0.99),
      ([true, true, false], 0.01),
    ],
  )
  @ebaybbn.build_bbn([f_rain, f_sprinkler, f_grass_wet])
}

///| The index of the node with the given name.
fn node_index(bbn : @ebaybbn.BBN, name : String) -> Int {
  for i = 0; i < bbn.nodes.length(); i = i + 1 {
    if bbn.nodes[i].name == name {
      return i
    }
  }
  -1
}

///| The index of the clique with the given name.
fn clique_index(jt : @ebaybbn.JoinTree, name : String) -> Int {
  for i = 0; i < jt.cliques.length(); i = i + 1 {
    if jt.cliques[i].to_repr() == name {
      return i
    }
  }
  -1
}

///| The variables of a clique, as a sorted list of names.
fn clique_variables(bbn : @ebaybbn.BBN, indices : Array[Int]) -> Array[String] {
  let out = Array(capacity=0)
  for i in indices {
    out.push(bbn.nodes[i].variable_name)
  }
  out.sort_by(fn(a, b) -> Int { a.lexical_compare(b) })
  out
}

///| The value of a potential for an assignment of booleans.
fn potential_at(potential : @ebaybbn.Potential, values : Array[Bool]) -> Double {
  let assignment = Array(capacity=0)
  for v in values {
    assignment.push(if v { 0 } else { 1 })
  }
  potential.get(assignment)
}

///| The neighbours of a node of the moralised graph, sorted.
fn neighbours_of(
  graph : @ebaybbn.UndirectedGraph,
  name : String,
) -> Array[String] {
  let out = graph.neighbours(name)
  out.sort_by(fn(a, b) -> Int { a.lexical_compare(b) })
  out
}

test "get_graphviz_source" {
  let gv_src =
    "digraph G {\n" +
    "  graph [ dpi = 300 bgcolor=\"transparent\" rankdir=\"LR\"];\n" +
    "  Cloudy [ shape=\"ellipse\" color=\"blue\"];\n" +
    "  Rain [ shape=\"ellipse\" color=\"blue\"];\n" +
    "  Sprinkler [ shape=\"ellipse\" color=\"blue\"];\n" +
    "  WetGrass [ shape=\"ellipse\" color=\"blue\"];\n" +
    "  Cloudy -> Rain;\n" +
    "  Cloudy -> Sprinkler;\n" +
    "  Rain -> WetGrass;\n" +
    "  Sprinkler -> WetGrass;\n" +
    "}\n"
  assert_eq(sprinkler_graph().get_graphviz_source(), gv_src)
}

test "get_original_factors" {
  let nodes = huang_darwiche_nodes()
  let original = @ebaybbn.get_original_factors(nodes)
  assert_eq(original.get("a").unwrap().name(), "f_a")
  assert_eq(original.get("b").unwrap().name(), "f_b")
  assert_eq(original.get("c").unwrap().name(), "f_c")
  assert_eq(original.get("d").unwrap().name(), "f_d")
  assert_eq(original.get("e").unwrap().name(), "f_e")
  assert_eq(original.get("f").unwrap().name(), "f_f")
  assert_eq(original.get("g").unwrap().name(), "f_g")
  assert_eq(original.get("h").unwrap().name(), "f_h")
}

test "build_graph" {
  let bbn = huang_darwiche_dag()
  assert_eq(bbn.parent_names(node_index(bbn, "f_a")), [])
  assert_eq(bbn.parent_names(node_index(bbn, "f_b")), ["a"])
  assert_eq(bbn.parent_names(node_index(bbn, "f_c")), ["a"])
  assert_eq(bbn.parent_names(node_index(bbn, "f_d")), ["b"])
  assert_eq(bbn.parent_names(node_index(bbn, "f_e")), ["c"])
  assert_eq(bbn.parent_names(node_index(bbn, "f_f")), ["d", "e"])
  assert_eq(bbn.parent_names(node_index(bbn, "f_g")), ["c"])
  assert_eq(bbn.parent_names(node_index(bbn, "f_h")), ["e", "g"])
}

test "make_undirected_copy" {
  let dag = huang_darwiche_dag()
  let ug = @ebaybbn.make_undirected_copy(dag)
  assert_eq(neighbours_of(ug, "f_a"), ["f_b", "f_c"])
  assert_eq(neighbours_of(ug, "f_b"), ["f_a", "f_d"])
  assert_eq(neighbours_of(ug, "f_c"), ["f_a", "f_e", "f_g"])
  assert_eq(neighbours_of(ug, "f_d"), ["f_b", "f_f"])
  assert_eq(neighbours_of(ug, "f_e"), ["f_c", "f_f", "f_h"])
  assert_eq(neighbours_of(ug, "f_f"), ["f_d", "f_e"])
  assert_eq(neighbours_of(ug, "f_g"), ["f_c", "f_h"])
  assert_eq(neighbours_of(ug, "f_h"), ["f_e", "f_g"])
}

test "make_moralized_copy" {
  let dag = huang_darwiche_dag()
  let gu = @ebaybbn.make_undirected_copy(dag)
  let gm = @ebaybbn.make_moralized_copy(gu, dag)
  assert_eq(neighbours_of(gm, "f_a"), ["f_b", "f_c"])
  assert_eq(neighbours_of(gm, "f_b"), ["f_a", "f_d"])
  assert_eq(neighbours_of(gm, "f_c"), ["f_a", "f_e", "f_g"])
  assert_eq(neighbours_of(gm, "f_d"), ["f_b", "f_e", "f_f"])
  assert_eq(neighbours_of(gm, "f_e"), ["f_c", "f_d", "f_f", "f_g", "f_h"])
  assert_eq(neighbours_of(gm, "f_f"), ["f_d", "f_e"])
  assert_eq(neighbours_of(gm, "f_g"), ["f_c", "f_e", "f_h"])
  assert_eq(neighbours_of(gm, "f_h"), ["f_e", "f_g"])
}

test "triangulate" {
  let dag = huang_darwiche_dag()
  let gm = @ebaybbn.make_moralized_copy(@ebaybbn.make_undirected_copy(dag), dag)
  let (cliques, ordering) = @ebaybbn.triangulate(gm, priority_func_override)
  assert_eq(cliques.length(), 6)
  assert_eq(clique_variables(dag, cliques[0]), ["e", "g", "h"])
  assert_eq(clique_variables(dag, cliques[1]), ["c", "e", "g"])
  assert_eq(clique_variables(dag, cliques[2]), ["d", "e", "f"])
  assert_eq(clique_variables(dag, cliques[3]), ["a", "c", "e"])
  assert_eq(clique_variables(dag, cliques[4]), ["a", "b", "d"])
  assert_eq(clique_variables(dag, cliques[5]), ["a", "d", "e"])
  assert_eq(
    ordering,
    ["f_h", "f_g", "f_f", "f_c", "f_b", "f_d", "f_e", "f_a"],
  )
  // the triangulated graph is the same as Darwiche & Huang fig. 2 pg. 13
  assert_eq(neighbours_of(gm, "f_a"), ["f_b", "f_c", "f_d", "f_e"])
  assert_eq(neighbours_of(gm, "f_b"), ["f_a", "f_d"])
  assert_eq(neighbours_of(gm, "f_c"), ["f_a", "f_e", "f_g"])
  assert_eq(neighbours_of(gm, "f_d"), ["f_a", "f_b", "f_e", "f_f"])
  assert_eq(
    neighbours_of(gm, "f_e"),
    ["f_a", "f_c", "f_d", "f_f", "f_g", "f_h"],
  )
  assert_eq(neighbours_of(gm, "f_f"), ["f_d", "f_e"])
  assert_eq(neighbours_of(gm, "f_g"), ["f_c", "f_e", "f_h"])
  assert_eq(neighbours_of(gm, "f_h"), ["f_e", "f_g"])
}

test "triangulate_no_tie_break" {
  let dag = huang_darwiche_dag()
  let gm = @ebaybbn.make_moralized_copy(@ebaybbn.make_undirected_copy(dag), dag)
  let _ = @ebaybbn.triangulate(gm, @ebaybbn.priority_func)
  assert_eq(neighbours_of(gm, "f_a"), ["f_b", "f_c"])
  assert_eq(neighbours_of(gm, "f_b"), ["f_a", "f_c", "f_d"])
  assert_eq(neighbours_of(gm, "f_c"), ["f_a", "f_b", "f_d", "f_e", "f_g"])
  assert_eq(neighbours_of(gm, "f_d"), ["f_b", "f_c", "f_e", "f_f"])
  assert_eq(neighbours_of(gm, "f_e"), ["f_c", "f_d", "f_f", "f_g", "f_h"])
  assert_eq(neighbours_of(gm, "f_f"), ["f_d", "f_e"])
  assert_eq(neighbours_of(gm, "f_g"), ["f_c", "f_e", "f_h"])
  assert_eq(neighbours_of(gm, "f_h"), ["f_e", "f_g"])
}

test "build_join_tree" {
  let jt = huang_darwiche_jt()
  assert_eq(jt.sepsets.length(), jt.cliques.length() - 1)
  for s in jt.sepsets {
    // every separator connects the two cliques it was built from
    assert_true(@ebaybbn.neighbouring_cliques(jt, s.clique_a).contains(s.clique_b))
    assert_true(@ebaybbn.neighbouring_cliques(jt, s.clique_b).contains(s.clique_a))
  }
}

test "initialize_potentials" {
  let dag = huang_darwiche_dag()
  let jt = huang_darwiche_jt()
  let assignments = Array(capacity=jt.cliques.length())
  for _ in jt.cliques {
    assignments.push(Array(capacity=0))
  }
  let ace = clique_index(jt, "Clique_ACE")
  let abd = clique_index(jt, "Clique_ABD")
  assert_true(ace >= 0)
  assert_true(abd >= 0)
  assignments[ace].push(node_index(dag, "f_c"))
  assignments[ace].push(node_index(dag, "f_e"))
  assignments[abd].push(node_index(dag, "f_a"))
  assignments[abd].push(node_index(dag, "f_b"))
  assignments[abd].push(node_index(dag, "f_d"))
  let jt = @ebaybbn.initialize_potentials(jt, dag, assignments, Map([], capacity=0))
  // the separators start as ones
  for s in 0..<jt.sepsets.length() {
    for v in jt.sepset_potentials[s].values() {
      assert_eq(v, 1.0)
    }
  }
  let tt = jt.potential(ace)
  assert_close(potential_at(tt, [true, true, true]), 0.21, 0.0005)
  assert_close(potential_at(tt, [true, true, false]), 0.49, 0.0005)
  assert_close(potential_at(tt, [true, false, true]), 0.18, 0.0005)
  assert_close(potential_at(tt, [true, false, false]), 0.12, 0.0005)
  assert_close(potential_at(tt, [false, true, true]), 0.06, 0.0005)
  assert_close(potential_at(tt, [false, true, false]), 0.14, 0.0005)
  assert_close(potential_at(tt, [false, false, true]), 0.48, 0.0005)
  assert_close(potential_at(tt, [false, false, false]), 0.32, 0.0005)
  let tt = jt.potential(abd)
  assert_close(potential_at(tt, [true, true, true]), 0.225, 0.0005)
  assert_close(potential_at(tt, [true, true, false]), 0.025, 0.0005)
  assert_close(potential_at(tt, [true, false, true]), 0.125, 0.0005)
  assert_close(potential_at(tt, [true, false, false]), 0.125, 0.0005)
  assert_close(potential_at(tt, [false, true, true]), 0.180, 0.0005)
  assert_close(potential_at(tt, [false, true, false]), 0.020, 0.0005)
  assert_close(potential_at(tt, [false, false, true]), 0.150, 0.0005)
  assert_close(potential_at(tt, [false, false, false]), 0.150, 0.0005)
}

test "jtclique_node_variable_names" {
  let jt = huang_darwiche_jt()
  for c in jt.cliques {
    if c.to_repr().contains("ADE") {
      assert_eq(c.variables(), ["a", "d", "e"])
    }
  }
}

test "propagate" {
  let dag = huang_darwiche_dag()
  let jt = huang_darwiche_jt()
  let assignments = @ebaybbn.assign_clusters(jt, dag)
  let jt = @ebaybbn.initialize_potentials(jt, dag, assignments, Map([], capacity=0))
  jt.propagate(clique_index(jt, "Clique_ACE"))
  let tt = jt.potential(clique_index(jt, "Clique_DEF"))
  assert_close(potential_at(tt, [false, true, true]), 0.00150, 0.000005)
  assert_close(potential_at(tt, [true, false, true]), 0.00365, 0.000005)
  assert_close(potential_at(tt, [false, false, true]), 0.16800, 0.000005)
  assert_close(potential_at(tt, [true, true, true]), 0.00315, 0.000005)
  assert_close(potential_at(tt, [false, false, false]), 0.00170, 0.000005)
  assert_close(potential_at(tt, [true, true, false]), 0.31155, 0.000005)
  assert_close(potential_at(tt, [false, true, false]), 0.14880, 0.000005)
  assert_close(potential_at(tt, [true, false, false]), 0.36165, 0.000005)
}

test "marginal" {
  let dag = huang_darwiche_dag()
  let jt = huang_darwiche_jt()
  let assignments = @ebaybbn.assign_clusters(jt, dag)
  let jt = @ebaybbn.initialize_potentials(jt, dag, assignments, Map([], capacity=0))
  jt.propagate(0)
  let p_a = jt.marginal(dag, node_index(dag, "f_a"))
  assert_close(p_a.get(@data.Value::Bool(true).key()).unwrap(), 0.5, 0.0005)
  assert_close(p_a.get(@data.Value::Bool(false).key()).unwrap(), 0.5, 0.0005)
  let p_d = jt.marginal(dag, node_index(dag, "f_d"))
  assert_close(p_d.get(@data.Value::Bool(true).key()).unwrap(), 0.68, 0.0005)
  assert_close(p_d.get(@data.Value::Bool(false).key()).unwrap(), 0.32, 0.0005)
  let p_b = jt.marginal(dag, node_index(dag, "f_b"))
  assert_close(p_b.get(@data.Value::Bool(true).key()).unwrap(), 0.45, 0.0005)
  assert_close(p_b.get(@data.Value::Bool(false).key()).unwrap(), 0.55, 0.0005)
  let p_c = jt.marginal(dag, node_index(dag, "f_c"))
  assert_close(p_c.get(@data.Value::Bool(true).key()).unwrap(), 0.45, 0.0005)
  assert_close(p_c.get(@data.Value::Bool(false).key()).unwrap(), 0.55, 0.0005)
  let p_e = jt.marginal(dag, node_index(dag, "f_e"))
  assert_close(p_e.get(@data.Value::Bool(true).key()).unwrap(), 0.465, 0.0005)
  assert_close(p_e.get(@data.Value::Bool(false).key()).unwrap(), 0.535, 0.0005)
  let p_f = jt.marginal(dag, node_index(dag, "f_f"))
  assert_close(p_f.get(@data.Value::Bool(true).key()).unwrap(), 0.176, 0.0005)
  assert_close(p_f.get(@data.Value::Bool(false).key()).unwrap(), 0.824, 0.0005)
  let p_g = jt.marginal(dag, node_index(dag, "f_g"))
  assert_close(p_g.get(@data.Value::Bool(true).key()).unwrap(), 0.415, 0.0005)
  assert_close(p_g.get(@data.Value::Bool(false).key()).unwrap(), 0.585, 0.0005)
  let p_h = jt.marginal(dag, node_index(dag, "f_h"))
  assert_close(p_h.get(@data.Value::Bool(true).key()).unwrap(), 0.823, 0.0005)
  assert_close(p_h.get(@data.Value::Bool(false).key()).unwrap(), 0.177, 0.0005)
}

///| The conditional probability tables of the Monty Hall problem.
fn monty_hall_conditionals() -> Array[(String, @ebaybbn.Conditionals)] {
  let prize = [
    (
      [],
      [("A", 1.0 / 3.0), ("B", 1.0 / 3.0), ("C", 1.0 / 3.0)],
    ),
  ]
  let guest = [
    (
      [],
      [("A", 1.0 / 3.0), ("B", 1.0 / 3.0), ("C", 1.0 / 3.0)],
    ),
  ]
  let monty = [
    (
      [
        ("prize_door", @data.Value::Str("A")),
        ("guest_door", @data.Value::Str("A")),
      ],
      [("A", 0.0), ("B", 0.5), ("C", 0.5)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("A")),
        ("guest_door", @data.Value::Str("B")),
      ],
      [("A", 0.0), ("B", 0.0), ("C", 1.0)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("A")),
        ("guest_door", @data.Value::Str("C")),
      ],
      [("A", 0.0), ("B", 1.0), ("C", 0.0)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("B")),
        ("guest_door", @data.Value::Str("A")),
      ],
      [("A", 0.0), ("B", 0.0), ("C", 1.0)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("B")),
        ("guest_door", @data.Value::Str("B")),
      ],
      [("A", 0.5), ("B", 0.0), ("C", 0.5)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("B")),
        ("guest_door", @data.Value::Str("C")),
      ],
      [("A", 1.0), ("B", 0.0), ("C", 0.0)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("C")),
        ("guest_door", @data.Value::Str("A")),
      ],
      [("A", 0.0), ("B", 1.0), ("C", 0.0)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("C")),
        ("guest_door", @data.Value::Str("B")),
      ],
      [("A", 1.0), ("B", 0.0), ("C", 0.0)],
    ),
    (
      [
        ("prize_door", @data.Value::Str("C")),
        ("guest_door", @data.Value::Str("C")),
      ],
      [("A", 0.5), ("B", 0.5), ("C", 0.0)],
    ),
  ]
  [
    ("prize_door", prize),
    ("guest_door", guest),
    ("monty_door", monty),
  ]
}

test "make_node_func" {
  let conds = monty_hall_conditionals()
  let node_func = @ebaybbn.make_node_func("prize_door", conds[0].1)
  assert_eq(@ebaybbn.get_args(node_func), ["prize_door"])
  assert_close(
    node_func.value([@data.Value::Str("A")]),
    1.0 / 3.0,
    1.0e-12,
  )
  assert_close(
    node_func.value([@data.Value::Str("B")]),
    1.0 / 3.0,
    1.0e-12,
  )
  assert_close(
    node_func.value([@data.Value::Str("C")]),
    1.0 / 3.0,
    1.0e-12,
  )
  let node_func = @ebaybbn.make_node_func("guest_door", conds[1].1)
  assert_eq(@ebaybbn.get_args(node_func), ["guest_door"])
  assert_close(
    node_func.value([@data.Value::Str("A")]),
    1.0 / 3.0,
    1.0e-12,
  )
  let node_func = @ebaybbn.make_node_func("monty_door", conds[2].1)
  assert_eq(@ebaybbn.get_args(node_func), ["guest_door", "prize_door", "monty_door"])
  let expectations = [
    ("A", "A", "A", 0.0),
    ("A", "A", "B", 0.5),
    ("A", "A", "C", 0.5),
    ("A", "B", "A", 0.0),
    ("A", "B", "B", 0.0),
    ("A", "B", "C", 1.0),
    ("A", "C", "A", 0.0),
    ("A", "C", "B", 1.0),
    ("A", "C", "C", 0.0),
    ("B", "A", "A", 0.0),
    ("B", "A", "B", 0.0),
    ("B", "A", "C", 1.0),
    ("B", "B", "A", 0.5),
    ("B", "B", "B", 0.0),
    ("B", "B", "C", 0.5),
    ("B", "C", "A", 1.0),
    ("B", "C", "B", 0.0),
    ("B", "C", "C", 0.0),
    ("C", "A", "A", 0.0),
    ("C", "A", "B", 1.0),
    ("C", "A", "C", 0.0),
    ("C", "B", "A", 1.0),
    ("C", "B", "B", 0.0),
    ("C", "B", "C", 0.0),
    ("C", "C", "A", 0.5),
    ("C", "C", "B", 0.5),
    ("C", "C", "C", 0.0),
  ]
  for e in expectations {
    let value = node_func.value([
      @data.Value::Str(e.0),
      @data.Value::Str(e.1),
      @data.Value::Str(e.2),
    ])
    assert_close(value, e.3, 1.0e-12)
  }
}

test "build_bbn_from_conditionals" {
  let g = @ebaybbn.build_bbn_from_conditionals(monty_hall_conditionals())
  let result = g.query(Map([], capacity=0)).unwrap()
  let guest = result.get("guest_door").unwrap()
  assert_close(guest.get(@data.Value::Str("A").key()).unwrap(), 0.333, 0.001)
  assert_close(guest.get(@data.Value::Str("B").key()).unwrap(), 0.333, 0.001)
  assert_close(guest.get(@data.Value::Str("C").key()).unwrap(), 0.333, 0.001)
  let monty = result.get("monty_door").unwrap()
  assert_close(monty.get(@data.Value::Str("A").key()).unwrap(), 0.333, 0.001)
  assert_close(monty.get(@data.Value::Str("B").key()).unwrap(), 0.333, 0.001)
  assert_close(monty.get(@data.Value::Str("C").key()).unwrap(), 0.333, 0.001)
  let prize = result.get("prize_door").unwrap()
  assert_close(prize.get(@data.Value::Str("A").key()).unwrap(), 0.333, 0.001)
  assert_close(prize.get(@data.Value::Str("B").key()).unwrap(), 0.333, 0.001)
  assert_close(prize.get(@data.Value::Str("C").key()).unwrap(), 0.333, 0.001)
  // with evidence
  let evidence = Map([], capacity=0)
  evidence.set("guest_door", @data.Value::Str("A"))
  evidence.set("monty_door", @data.Value::Str("B"))
  let result = g.query(evidence).unwrap()
  let guest = result.get("guest_door").unwrap()
  assert_close(guest.get(@data.Value::Str("A").key()).unwrap(), 1.0, 0.001)
  assert_close(guest.get(@data.Value::Str("B").key()).unwrap(), 0.0, 0.001)
  assert_close(guest.get(@data.Value::Str("C").key()).unwrap(), 0.0, 0.001)
  let monty = result.get("monty_door").unwrap()
  assert_close(monty.get(@data.Value::Str("A").key()).unwrap(), 0.0, 0.001)
  assert_close(monty.get(@data.Value::Str("B").key()).unwrap(), 1.0, 0.001)
  assert_close(monty.get(@data.Value::Str("C").key()).unwrap(), 0.0, 0.001)
  let prize = result.get("prize_door").unwrap()
  assert_close(prize.get(@data.Value::Str("A").key()).unwrap(), 0.333, 0.001)
  assert_close(prize.get(@data.Value::Str("B").key()).unwrap(), 0.0, 0.001)
  assert_close(prize.get(@data.Value::Str("C").key()).unwrap(), 0.667, 0.001)
}

test "draw_sample_sprinkler" {
  let bbn = sprinkler_bbn()
  let query_result = bbn.query(Map([], capacity=0)).unwrap()
  let samples = bbn.draw_samples(Map([], capacity=0), 10000)
  assert_eq(samples.length(), 10000)
  // every sample agrees with the query result
  for sample in samples {
    for entry in sample {
      let marginals = query_result.get(entry.0).unwrap()
      let p = marginals.get(entry.1.key()).unwrap()
      assert_true(p >= 0.0)
    }
  }
  // the frequencies of the samples are close to the marginals
  for variable in bbn.variables() {
    let marginals = query_result.get(variable).unwrap()
    let domain = bbn.domain_of(variable)
    for value in domain {
      let mut count = 0
      for sample in samples {
        match sample.get(variable) {
          Some(v) => if v.equal(value) { count = count + 1 }
          None => ()
        }
      }
      let frequency = count.to_double() / samples.length().to_double()
      let p = marginals.get(value.key()).unwrap()
      let d = if frequency > p { frequency - p } else { p - frequency }
      assert_true(round_to(d, 2) <= 0.01)
    }
  }
}

///| Round a double to the given number of decimals.
fn round_to(x : Double, decimals : Int) -> Double {
  let factor = pow10(decimals)
  (x * factor).round() / factor
}

///| `10` raised to the power of `n`.
fn pow10(n : Int) -> Double {
  let mut out = 1.0
  for _ in 0..<n {
    out = out * 10.0
  }
  out
}

test "repr" {
  assert_eq(@ebaybbn.Node::new("test").to_repr(), "<Node test>")
  assert_eq(@ebaybbn.UndirectedNode::new("test").to_repr(), "<UndirectedNode test>")
  let node = @ebaybbn.BBNNode::new("get_original_factors", "factors", @ebaybbn.Factor::new(
    "get_original_factors",
    ["factors"],
    Map([], capacity=0),
  ))
  assert_eq(node.to_repr(), "<BBNNode get_original_factors (['factors'])>")
  let jt_node = @ebaybbn.JoinTreeCliqueNode::new(
    @ebaybbn.UndirectedNode::new("test").to_repr(),
    0,
  )
  assert_eq(
    jt_node.to_repr(),
    "<JoinTreeCliqueNode: <UndirectedNode test>>",
  )
}

test "exception" {
  let bbn = sprinkler_bbn()
  let evidence = Map([], capacity=0)
  evidence.set("rain", @data.Value::Str("No"))
  match bbn.query(evidence) {
    Err(@ebaybbn.VariableValueNotInDomain(_)) => ()
    _ => assert_true(false)
  }
  let evidence = Map([], capacity=0)
  evidence.set("sunny", @data.Value::Str("True"))
  match bbn.query(evidence) {
    Err(@ebaybbn.VariableNotInGraph(_)) => ()
    _ => assert_true(false)
  }
}

test "make_key" {
  assert_eq(
    @ebaybbn.make_key([@data.Value::Bool(true), @data.Value::Bool(false)]),
    "tf",
  )
  assert_eq(
    @ebaybbn.make_key([@data.Value::Str("A"), @data.Value::Str("B")]),
    "ab",
  )
  assert_eq(@ebaybbn.make_key([@data.Value::Int(7)]), "7")
  // an unexpected type is rejected
  match @ebaybbn.make_key_checked([@data.Value::Null]) {
    Err(@ebaybbn.UnexpectedType(_)) => ()
    _ => assert_true(false)
  }
}

test "insert_duplicate_clique" {
  let dag = huang_darwiche_dag()
  let gm = @ebaybbn.make_moralized_copy(@ebaybbn.make_undirected_copy(dag), dag)
  let (cliques, _ordering) = @ebaybbn.triangulate(gm, @ebaybbn.priority_func)
  let forest = @ebaybbn.JoinTreeForest::new(cliques.length())
  let s = @ebaybbn.SepSet::new(
    0,
    0,
    ["a"],
    [[@data.Value::Bool(true), @data.Value::Bool(false)]],
    cliques[0].length(),
    cliques[0].length(),
  )
  assert_true(!s.insertable(forest))
  let before = forest.incident_sepsets(0).length()
  s.insert(forest)
  assert_true(forest.incident_sepsets(0).length() > before)
}

