// The count (Poisson) distribution type.
//
// Port of `causalnex/structure/pytorch/dist_type/poisson.py`.

///| Perform the positivity check.
pub fn DistTypePoisson::preprocess_x(
  self : DistTypePoisson,
  data : Array[Array[Double]],
) -> Result[Array[Array[Double]], String] {
  for row in data {
    if row[self.idx] < 0.0 {
      return Err("All data must be positive for Poisson.")
    }
  }
  Ok(data)
}

///| The elementwise Poisson negative log likelihood loss.
///
/// Mirrors `torch.nn.functional.poisson_nll_loss` with `log_input=True` and
/// `full=False`, which evaluates `exp(input) - target * input`.
pub fn DistTypePoisson::loss(
  self : DistTypePoisson,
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
    acc = acc + (@math.exp(z) - t * z)
  }
  acc / n.to_double()
}

///| The exponential inverse link function for count data.
pub fn DistTypePoisson::inverse_link_function(
  self : DistTypePoisson,
  reconstruction : Array[Array[Double]],
) -> Array[Array[Double]] {
  let out = copy_matrix(reconstruction)
  for row in out {
    row[self.idx] = @math.exp(row[self.idx])
  }
  out
}
