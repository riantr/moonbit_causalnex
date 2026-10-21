///| Random number generation compatible with the tools causalnex depends on.
///
/// Two generators are needed to reproduce scikit-learn's decision trees bit for
/// bit:
///
/// * numpy's legacy `RandomState` (MT19937) — scikit-learn seeds its internal
///   xorshift generator with `RandomState(random_state).randint(0, 2**31 - 1)`.
/// * scikit-learn's own `our_rand_r` xorshift, used to draw the feature
///   permutation at every node.
///
/// Both are implemented here so that the ported trees match the Python
/// reference exactly instead of merely agreeing on the final thresholds.

///| The number of state words of MT19937.
const MT_N : Int = 624

///| The recurrence offset of MT19937.
const MT_M : Int = 397

///| The MT19937 tempering mask `0x9d2c5680`.
const MT_MASK_A : Int64 = 0x9d2c5680

///| The MT19937 tempering mask `0xefc60000`.
const MT_MASK_B : Int64 = 0xefc60000

///| The MT19937 "upper" bit mask.
const MT_UPPER : Int64 = 0x80000000

///| The MT19937 "lower" bit mask.
const MT_LOWER : Int64 = 0x7fffffff

///| The MT19937 twist matrix constant.
const MT_MATRIX_A : Int64 = 0x9908b0df

///| Masks a 64 bit value down to 32 unsigned bits.
fn u32(x : Int64) -> Int64 {
  x & 0xFFFFFFFF
}

///| Initialise an MT19937 state exactly like numpy's `init_genrand`.
///
/// The state is an array of `624 + 1` words: the first 624 hold the generator
/// state, the last one holds the current draw index.
pub fn mt19937_init(seed : Int64) -> Array[Int64] {
  let state = Array(capacity=MT_N + 1)
  state.push(u32(seed))
  for i = 1; i < MT_N; i = i + 1 {
    let prev = state[i - 1]
    let next = u32(1812433253 * u32(prev ^ (prev >> 30)) + i.to_int64())
    state.push(next)
  }
  state.push(MT_N.to_int64())
  state
}

///| Draw the next 32 bit word of an MT19937 stream.
pub fn mt19937_next(state : Array[Int64]) -> Int64 {
  let mut index = state[MT_N].to_int()
  if index >= MT_N {
    let mag0 : Int64 = 0
    let mag1 : Int64 = MT_MATRIX_A
    for kk = 0; kk < MT_N - MT_M; kk = kk + 1 {
      let y = u32((state[kk] & MT_UPPER) | (state[kk + 1] & MT_LOWER))
      let mag = if (y & 1) == 1 { mag1 } else { mag0 }
      state[kk] = u32(state[kk + MT_M] ^ (y >> 1) ^ mag)
    }
    for kk = MT_N - MT_M; kk < MT_N - 1; kk = kk + 1 {
      let y = u32((state[kk] & MT_UPPER) | (state[kk + 1] & MT_LOWER))
      let mag = if (y & 1) == 1 { mag1 } else { mag0 }
      state[kk] = u32(state[kk + (MT_M - MT_N)] ^ (y >> 1) ^ mag)
    }
    let y = u32((state[MT_N - 1] & MT_UPPER) | (state[0] & MT_LOWER))
    let mag = if (y & 1) == 1 { mag1 } else { mag0 }
    state[MT_N - 1] = u32(state[MT_M - 1] ^ (y >> 1) ^ mag)
    index = 0
  }
  state[MT_N] = index.to_int64() + 1
  let mut y = state[index]
  y = y ^ (y >> 11)
  y = y ^ ((y << 7) & MT_MASK_A)
  y = y ^ ((y << 15) & MT_MASK_B)
  y = y ^ (y >> 18)
  u32(y)
}

///| Draw a bounded integer, rejecting the words that fall outside the range.
fn numpy_randint_loop(
  state : Array[Int64],
  low : Int64,
  range : Int64,
  mask : Int64,
) -> Int64 {
  let value = mt19937_next(state) & mask
  if value <= range {
    low + value
  } else {
    numpy_randint_loop(state, low, range, mask)
  }
}

///| Reproduce `numpy.random.RandomState(seed).randint(low, high)`.
///
/// numpy draws a 32 bit word and masks it down to the requested range, using
/// rejection sampling when the masked word is out of range. `high` is
/// exclusive, as in numpy.
pub fn numpy_randint(seed : Int64, low : Int64, high : Int64) -> Int64 {
  let state = mt19937_init(seed)
  let range = high - low - 1
  if range < 0 {
    return low
  }
  if range == 0xFFFFFFFF {
    return low + mt19937_next(state)
  }
  let mut mask = u32(range)
  mask = mask | (mask >> 1)
  mask = mask | (mask >> 2)
  mask = mask | (mask >> 4)
  mask = mask | (mask >> 8)
  mask = mask | (mask >> 16)
  numpy_randint_loop(state, low, range, mask)
}

///| The maximum value of scikit-learn's `our_rand_r` generator.
///
/// scikit-learn keeps the result inside the signed 32 bit range so that the
/// value can be used as a C `int`.
const RAND_R_MAX : Int64 = 2147483647

///| Advance scikit-learn's `our_rand_r` xorshift generator and return the new
///| state.
///
/// This is the `our_rand_r` implementation of `sklearn/utils/_random.pxd`.
pub fn our_rand_r(state : Int64) -> Int64 {
  let mut s = u32(state)
  if s == 0 {
    s = 1
  }
  s = s ^ u32(s << 13)
  s = s ^ (s >> 17)
  s = s ^ u32(s << 5)
  u32(s)
}

///| The value produced by `our_rand_r` for a given state.
pub fn our_rand_r_value(state : Int64) -> Int64 {
  our_rand_r(state) % (RAND_R_MAX + 1)
}

///| Draw an integer in `[low, high)` the way scikit-learn's splitter does.
///
/// Returns the advanced generator state together with the drawn value.
pub fn rand_int(state : Int64, low : Int, high : Int) -> (Int64, Int) {
  let next = our_rand_r(state)
  let value = low + (next % (RAND_R_MAX + 1)).to_int() % (high - low)
  (next, value)
}

///| A uniform value in `[0, 1)`, drawn from an MT19937 stream.
///
/// The value is built the way numpy's `random_sample` builds it: two 32 bit
/// words of the stream give the 53 bits of the mantissa.
pub fn mt19937_uniform01(state : Array[Int64]) -> Double {
  let a = mt19937_next(state)
  let b = mt19937_next(state)
  let x = (a >> 5).to_double() * 67108864.0 + (b >> 6).to_double()
  x * (1.0 / 9007199254740992.0)
}

///| A sample of the standard normal distribution.
///
/// The sample is drawn with the Box and Muller transform from an MT19937
/// stream, so it is reproducible for a given seed. The ported tests of the
/// discretiser need a normal sample: the Python tests draw one with the
/// global numpy random state, which cannot be reproduced.
pub fn normal_sample(n : Int, seed : Int64) -> Array[Double] {
  let state = mt19937_init(seed)
  let out = Array(capacity=n)
  while out.length() < n {
    let u1 = mt19937_uniform01(state)
    let u2 = mt19937_uniform01(state)
    if u1 > 0.0 {
      let radius = (-2.0 * @math.ln(u1)).sqrt()
      let theta = 2.0 * @math.PI * u2
      out.push(radius * @math.cos(theta))
      if out.length() < n {
        out.push(radius * @math.sin(theta))
      }
    }
  }
  out
}
