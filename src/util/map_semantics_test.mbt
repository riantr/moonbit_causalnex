// Regression test for the map semantics of the port: a `Map` hands out the
// stored value, so a caller that mutates it changes the map.

test "map_get_unwrap_or_does_not_alias" {
  let m = Map([], capacity=0)
  let a = m.get("x").unwrap_or([])
  a.push("1")
  let b = m.get("y").unwrap_or([])
  b.push("2")
  assert_eq(a.length(), 1)
  assert_eq(b.length(), 1)
  assert_eq(a[0], "1")
  assert_eq(b[0], "2")
}

test "map_get_returns_the_stored_array" {
  let m = Map([], capacity=0)
  let first = m.get("k").unwrap_or([])
  first.push("v")
  m.set("k", first)
  let second = m.get("k").unwrap_or([])
  second.push("w")
  assert_eq(second.length(), 2)
}
