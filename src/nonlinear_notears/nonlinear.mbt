///| A deterministic pseudo random number generator.
///
/// The Python implementation draws the weights of the locally connected
/// layers from `torch.nn.init.uniform_`, whose stream cannot be reproduced
/// exactly. The port uses a seeded ChaCha8 generator, so that a run is
/// reproducible for a given seed; the *structure* that NOTEARS learns does
/// not depend on the particular draw, only the exact weights do.
pub struct Rng {
  rand : @random.Rand
}

///| The 32 byte key derived from an integer seed.
fn seed_bytes(seed : Int) -> Bytes {
  let parts = @util.filled(8, 0)
  let mut x = seed
  for i in 0..<8 {
    parts[i] = x & 0xFF
    x = x >> 8
  }
  Bytes::makei(32, fn(i) { parts[i % 8].to_byte() })
}

///| A generator seeded with `seed`.
pub fn Rng::new(seed : Int) -> Rng {
  { rand: @random.Rand::chacha8(seed=seed_bytes(seed)) }
}

///| A uniform value in `[-bound, bound]`.
pub fn Rng::uniform_bounded(self : Rng, bound : Double) -> Double {
  self.rand.double(min=-bound, max=bound)
}

///| A local linear layer: the port of `LocallyConnected` in
///| `causalnex/structure/pytorch/nonlinear.py`.
///
/// The layer holds `num_linear` independent linear maps, one per group of the
/// input: the output of group `j` only depends on the input of group `j`.
pub struct LocallyConnected {
  num_linear : Int
  input_features : Int
  output_features : Int
  has_bias : Bool
  weight : Array[Double]
  bias : Array[Double]
}

///| Create a locally connected layer.
///
/// The weight is stored as a `num_linear x (input_features *
/// output_features)` matrix: the row `j` holds the flattened weights of the
/// group `j`, in the order of the Python implementation. The bias is stored
/// as a `num_linear x output_features` matrix.
pub fn LocallyConnected::new(
  num_linear : Int,
  input_features : Int,
  output_features : Int,
  has_bias : Bool,
  rng : Rng,
) -> LocallyConnected {
  let bound = (1.0 / input_features.to_double()).sqrt()
  let weight = @util.filled(
    num_linear * input_features * output_features,
    0.0,
  )
  for i in 0..<weight.length() {
    weight[i] = rng.uniform_bounded(bound)
  }
  let bias = @util.filled(num_linear * output_features, 0.0)
  if has_bias {
    for i in 0..<bias.length() {
      bias[i] = rng.uniform_bounded(bound)
    }
  }
  {
    num_linear,
    input_features,
    output_features,
    has_bias,
    weight,
    bias,
  }
}

///| The number of parameters of the layer.
pub fn LocallyConnected::num_parameters(self : LocallyConnected) -> Int {
  let mut n = self.weight.length()
  if self.has_bias {
    n = n + self.bias.length()
  }
  n
}
