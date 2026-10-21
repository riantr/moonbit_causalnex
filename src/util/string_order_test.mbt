// Regression test for the string ordering difference of the port: MoonBit
// compares strings in *shortlex* order (shorter strings first), while Python
// compares them lexicographically. The port therefore has to use
// `lexical_compare` wherever the order of a string matters.

test "strings_are_compared_lexicographically_not_in_shortlex_order" {
  // Python: "aa" < "b" is true, because "a" sorts before "b".
  assert_true("aa".lexical_compare("b") < 0)
  assert_true("b".lexical_compare("aa") > 0)
  // The operators of the language use the shortlex order instead.
  assert_true("b" < "aa")
  assert_true("aa".compare("b") > 0)
  // Strings of the same length are ordered the same way by both.
  assert_true("abc".lexical_compare("abd") < 0)
  assert_true("abc".lexical_compare("abc") == 0)
}
