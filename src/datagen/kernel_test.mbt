///| A non-positive chunk size cannot batch the input; it must fall back to
///| a single unconditional sample instead of dividing by zero.
test "gp_index treats non-positive max_chunk_size as no chunking" {
  let x : Array[Array[Double]] = [[0.0], [1.0], [2.0]]
  let kernel = @datagen.Kernel::rbf(1.0)
  let expected = @datagen.gp_index(@datagen.Rng::new(7), kernel, x)
  let zero = @datagen.gp_index(
    @datagen.Rng::new(7),
    kernel,
    x,
    max_chunk_size=0,
  )
  let negative = @datagen.gp_index(
    @datagen.Rng::new(7),
    kernel,
    x,
    max_chunk_size=-3,
  )
  assert_eq(zero.length(), expected.length())
  assert_eq(negative.length(), expected.length())
  for i in 0..<expected.length() {
    assert_true(zero[i] == expected[i])
    assert_true(negative[i] == expected[i])
  }
}

///| A positive chunk size smaller than the input still takes the batch path.
test "gp_index keeps the batch path for a positive max_chunk_size" {
  let x : Array[Array[Double]] = [[0.0], [1.0], [2.0]]
  let y = @datagen.gp_index(
    @datagen.Rng::new(7),
    @datagen.Kernel::rbf(1.0),
    x,
    max_chunk_size=1,
  )
  assert_eq(y.length(), x.length())
}
