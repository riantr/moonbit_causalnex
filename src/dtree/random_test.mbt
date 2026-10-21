///| The random generators have to agree with numpy and scikit-learn bit for
///| bit, otherwise the trees would pick different features on a tie.

test "MT19937 draws the same words as numpy" {
  assert_eq(@dtree.mt19937_next(@dtree.mt19937_init(0)), 2357136044)
  assert_eq(@dtree.mt19937_next(@dtree.mt19937_init(1)), 1791095845)
  assert_eq(@dtree.mt19937_next(@dtree.mt19937_init(2)), 1872583848)
  assert_eq(@dtree.mt19937_next(@dtree.mt19937_init(42)), 1608637542)
  assert_eq(@dtree.mt19937_next(@dtree.mt19937_init(2020)), 4236026720)
  assert_eq(@dtree.mt19937_next(@dtree.mt19937_init(2021)), 2602656884)
}

test "numpy randint matches numpy's RandomState" {
  assert_eq(@dtree.numpy_randint(0, 0, 2147483647), 209652396)
  assert_eq(@dtree.numpy_randint(1, 0, 2147483647), 1791095845)
  assert_eq(@dtree.numpy_randint(2, 0, 2147483647), 1872583848)
  assert_eq(@dtree.numpy_randint(42, 0, 2147483647), 1608637542)
  assert_eq(@dtree.numpy_randint(2020, 0, 2147483647), 2088543072)
  assert_eq(@dtree.numpy_randint(2021, 0, 2147483647), 455173236)
}

test "@dtree.our_rand_r follows scikit-learn's xorshift" {
  // scikit-learn's _our_rand_r_py(1) is 270369, the well known first value of
  // the xorshift generator.
  assert_eq(@dtree.our_rand_r_value(1), 270369)
  assert_eq(@dtree.our_rand_r_value(270369), 67634689)
  // A zero seed is replaced by the default seed.
  assert_eq(@dtree.our_rand_r_value(0), @dtree.our_rand_r_value(1))
}
