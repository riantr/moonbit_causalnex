// A deterministic pseudo random number generator.
//
// The Python reference seeds numpy's legacy `RandomState` (MT19937) and draws
// the initial EM parameters with `np.random.random`. Reproducing that exact
// stream keeps the port numerically comparable with the reference
// implementation instead of merely statistically similar.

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
