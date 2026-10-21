// Small shared helpers used across the causalnex port.

///| An array of `n` elements all set to `v`.
pub fn[T] filled(n : Int, v : T) -> Array[T] {
  if n <= 0 {
    return []
  }
  let a : Array[T] = Array(capacity=n)
  a.resize(n, v)
  a
}

///| An array of `n` zeros.
pub fn zeros(n : Int) -> Array[Double] {
  filled(n, 0.0)
}

///| An array of `n` zero integers.
pub fn zeros_int(n : Int) -> Array[Int] {
  filled(n, 0)
}

///| `[0, 1, ..., n-1]`.
pub fn iota(n : Int) -> Array[Int] {
  let a = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    a.push(i)
  }
  a
}

///| `[start, start+1, ..., start+n-1]`.
pub fn range(start : Int, n : Int) -> Array[Int] {
  let a = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    a.push(start + i)
  }
  a
}

///| A list of `n` copies of `v`.
pub fn[T] repeat_value(n : Int, v : T) -> Array[T] {
  filled(n, v)
}

///| Sum of an array of doubles.
pub fn sum(xs : Array[Double]) -> Double {
  let mut acc = 0.0
  for x in xs {
    acc = acc + x
  }
  acc
}

///| Mean of an array of doubles; `0.0` for an empty array.
pub fn mean(xs : Array[Double]) -> Double {
  if xs.length() == 0 {
    return 0.0
  }
  sum(xs) / xs.length().to_double()
}
