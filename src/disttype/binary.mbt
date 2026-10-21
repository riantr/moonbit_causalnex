// The binary distribution type.
//
// Port of `causalnex/structure/pytorch/dist_type/binary.py`.

///| The average logit binary cross entropy loss.
///
/// Mirrors `torch.nn.functional.binary_cross_entropy_with_logits` with
/// `reduction="mean"`.
pub fn DistTypeBinary::loss(
  self : DistTypeBinary,
  data : Array[Array[Double]],
  reconstruction : Array[Array[Double]],
) -> Double {
  let n = data.length()
  if n == 0 {
    return 0.0
  }
  let mut acc = 0.0
  for i in 0..<n {
    let z = reconstruction[i][self.idx]
    let t = data[i][self.idx]
    // `max(z, 0) - z * t + log(1 + exp(-|z|))` is the numerically stable
    // form of the binary cross entropy with logits.
    let stable = if z > 0.0 { z } else { 0.0 }
    acc = acc + stable - z * t + log1p(@math.exp(-z.abs()))
  }
  acc / n.to_double()
}

///| The inverse-logit (sigmoid) inverse link function for binary data.
pub fn DistTypeBinary::inverse_link_function(
  self : DistTypeBinary,
  reconstruction : Array[Array[Double]],
) -> Array[Array[Double]] {
  let out = copy_matrix(reconstruction)
  for row in out {
    row[self.idx] = sigmoid(row[self.idx])
  }
  out
}
