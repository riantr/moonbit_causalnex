///| Regression test that `successors` and `predecessors` hand out copies: the
///| adjacency list aliasing bug let a caller that pushed into them silently
///| change the graph.

test "successors_hands_out_a_copy_of_the_internal_list" {
  let g = @graph.StructureModel::from_edges(
    [
      ("b", "a"),
      ("b", "c"),
      ("d", "a"),
      ("d", "c"),
      ("d", "b"),
      ("e", "c"),
      ("e", "b"),
    ],
    @graph.EdgeOrigin::Unknown,
  )
  let children = g.successors("b")
  children.push("hacked")
  assert_eq(g.successors("b").length(), 2)
  assert_eq(g.successors("d").length(), 3)
  assert_eq(g.successors("e").length(), 2)
  let parents = g.predecessors("b")
  parents.push("hacked")
  assert_eq(g.predecessors("b").length(), 2)
}
