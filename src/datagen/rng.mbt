// A deterministic random number generator.
//
// The data generators need a reproducible stream of random numbers. MoonBit's
// `moonbitlang/core/random` provides the ChaCha8 generator, this module wraps
// it in the small API that the ported causalnex code needs.

///| A seeded random number generator.
///
/// The generator is reproducible: the same seed always produces the same
/// sequence of numbers.
pub struct Rng {
  rand : @random.Rand
}

///| A generator seeded with `seed`.
pub fn Rng::new(seed : Int) -> Rng {
  Rng::from_bytes(seed_bytes(seed))
}

///| A generator seeded with an explicit 32 byte key.
pub fn Rng::from_bytes(seed : Bytes) -> Rng {
  { rand: @random.Rand::chacha8(seed=seed) }
}

///| The 32 byte key derived from an integer seed.
fn seed_bytes(seed : Int) -> Bytes {
  let parts = @util.filled(8, 0)
  let mut x = seed
  for i in 0..<8 {
    parts[i] = x & 0xFF
    x = x >> 8
  }
  Bytes::makei(32, fn(i) -> Byte { parts[i % 8].to_byte() })
}

///| A uniform sample from `[lo, hi)`.
pub fn Rng::uniform(self : Rng, lo : Double, hi : Double) -> Double {
  if lo == hi {
    return lo
  }
  if hi < lo {
    return self.uniform(hi, lo)
  }
  self.rand.double(min=lo, max=hi)
}

///| A normal sample with the given mean and standard deviation.
pub fn Rng::normal(self : Rng, loc : Double, scale : Double) -> Double {
  let u1 = self.rand.double()
  let u2 = self.rand.double()
  let safe_u1 = if u1 > 0.0 { u1 } else { 1.0e-300 }
  let radius = (-2.0 * @math.ln(safe_u1)).sqrt()
  loc + scale * radius * @math.cos(2.0 * @math.PI * u2)
}

///| A standard Student-t sample with `df` degrees of freedom.
pub fn Rng::standard_t(self : Rng, df : Double) -> Double {
  let z = self.normal(0.0, 1.0)
  let mut chi_square = 0.0
  let n = df.to_int()
  for _ in 0..<n {
    let u = self.normal(0.0, 1.0)
    chi_square = chi_square + u * u
  }
  z / (chi_square / df).sqrt()
}

///| A Gumbel sample with the given location and scale.
pub fn Rng::gumbel(self : Rng, loc : Double, scale : Double) -> Double {
  let u = self.rand.double()
  let safe_u = if u > 0.0 { u } else { 1.0e-300 }
  loc - scale * @math.ln(-@math.ln(safe_u))
}

///| An exponential sample with the given scale.
pub fn Rng::exponential(self : Rng, scale : Double) -> Double {
  let u = self.rand.double()
  let safe_u = if u > 0.0 { u } else { 1.0e-300 }
  -scale * @math.ln(safe_u)
}

///| A logistic sample with the given location and scale.
pub fn Rng::logistic(self : Rng, loc : Double, scale : Double) -> Double {
  let u = self.rand.double()
  let safe_u = if u > 0.0 { u } else { 1.0e-300 }
  loc + scale * @math.ln(safe_u / (1.0 - safe_u))
}

///| A uniform integer in `[0, n)`.
pub fn Rng::rand_int(self : Rng, n : Int) -> Int {
  if n <= 0 {
    return 0
  }
  self.rand.int(limit=n)
}

///| Shuffle the array in place, using the Fisher-Yates algorithm.
pub fn Rng::shuffle(self : Rng, values : Array[Int]) -> Unit {
  self.rand.shuffle(values.length(), fn(i : Int, j : Int) -> Unit {
    let t = values[i]
    values[i] = values[j]
    values[j] = t
  })
}

///| A random permutation of `[0, n)`.
pub fn Rng::permutation(self : Rng, n : Int) -> Array[Int] {
  let out = @util.iota(n)
  self.shuffle(out)
  out
}
