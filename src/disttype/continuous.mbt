// The continuous distribution type.
//
// Port of `causalnex/structure/pytorch/dist_type/continuous.py`.

///| The average gaussian loss.
pub fn DistTypeContinuous::loss(
  self : DistTypeContinuous,
  data : Array[Array[Double]],
  reconstruction : Array[Array[Double]],
) -> Double {
  let n = data.length()
  if n == 0 {
    return 0.0
  }
  let mut acc = 0.0
  for i in 0..<n {
    let d = reconstruction[i][self.idx] - data[i][self.idx]
    acc = acc + d * d
  }
  (0.5 / n.to_double()) * acc
}

///| The identity inverse link function for continuous data.
pub fn DistTypeContinuous::inverse_link_function(
  self : DistTypeContinuous,
  reconstruction : Array[Array[Double]],
) -> Array[Array[Double]] {
  ignore(self)
  reconstruction
}
