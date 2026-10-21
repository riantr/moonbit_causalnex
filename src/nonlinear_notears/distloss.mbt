///| The differentiable reconstruction losses of the distribution types.
///
/// The values mirror the losses of the `@disttype` package, which are the
/// port of `causalnex/structure/pytorch/dist_type`. The difference is that
/// here the loss is an expression of the autodiff tensors, so that the
/// gradient of the objective can be obtained from the autodiff engine.

///| The differentiable reconstruction loss of a distribution type.
fn dist_loss(
  spec : DistSpec,
  recon : @autodiff.Tensor,
  data : @autodiff.Tensor,
  n : Int,
  graph : @autodiff.Graph,
) -> @autodiff.Tensor {
  let idx = spec.dist.idx()
  if spec.kind == "bin" {
    // The binary cross entropy with logits, `softplus(z) - z * t`.
    let z = recon.slice(0, n, idx, idx + 1)
    let t = data.slice(0, n, idx, idx + 1)
    z.softplus().sub(z.hadamard(t)).sum_last().sum().scale(1.0 / n.to_double())
  } else if spec.kind == "poiss" {
    // The Poisson negative log likelihood, `exp(z) - t * z`.
    let z = recon.slice(0, n, idx, idx + 1)
    let t = data.slice(0, n, idx, idx + 1)
    z.exp().sub(z.hadamard(t)).sum_last().sum().scale(1.0 / n.to_double())
  } else if spec.kind == "cat" {
    categorical_loss(spec, recon, data, n, graph)
  } else if spec.kind == "ord" {
    ordinal_loss(spec, recon, data, n, graph)
  } else {
    // The average gaussian loss of the continuous distribution type.
    let r = recon.slice(0, n, idx, idx + 1)
    let t = data.slice(0, n, idx, idx + 1)
    r.sub(t).sum_squares().scale(0.5 / n.to_double())
  }
}

///| The mean row wise cross entropy loss of a group of categorical columns.
fn categorical_loss(
  spec : DistSpec,
  recon : @autodiff.Tensor,
  data : @autodiff.Tensor,
  n : Int,
  graph : @autodiff.Graph,
) -> @autodiff.Tensor {
  let group = spec.dist.idx_group()
  let k = group.length()
  let cols = Array(capacity=k)
  for ix in group {
    cols.push(recon.slice(0, n, ix, ix + 1))
  }
  let logits = @autodiff.concat_cols(cols)
  // The shift of the log-sum-exp. It is a constant, so the gradient of the
  // log-sum-exp is unaffected by it.
  let mut shift = -1.0e300
  for v in logits.to_flat() {
    if v > shift {
      shift = v
    }
  }
  let lse = logits.add_scalar(-shift).exp().sum_last().log().add_scalar(shift)
  // The one-hot encoding of the target of every row.
  let mask = @util.filled(n * k, 0.0)
  for i in 0..<n {
    let mut best = 0
    let mut best_value = -1.0e300
    for j in 0..<k {
      let v = data.get(i, group[j])
      if v > best_value {
        best_value = v
        best = j
      }
    }
    mask[i * k + best] = 1.0
  }
  let mask_tensor = graph.leaf(n, k, mask)
  let target = logits.hadamard(mask_tensor).sum_last()
  lse.sub(target).sum_last().sum().scale(1.0 / n.to_double())
}

///| The negative log likelihood of the cumulative link model.
fn ordinal_loss(
  spec : DistSpec,
  recon : @autodiff.Tensor,
  data : @autodiff.Tensor,
  n : Int,
  graph : @autodiff.Graph,
) -> @autodiff.Tensor {
  let idx = spec.dist.idx()
  let log_cum_odds = ordinal_log_cum_odds(data, idx, n)
  let n_cum = log_cum_odds.length()
  let z = recon.slice(0, n, idx, idx + 1)
  let cums = Array(capacity=n_cum)
  for j in 0..<n_cum {
    cums.push(z.scale(-1.0).add_scalar(log_cum_odds[j]).sigmoid())
  }
  // The probability of every class: the cumulative probabilities are turned
  // into the probabilities of the individual classes.
  let pcols = Array(capacity=n_cum + 1)
  pcols.push(cums[0])
  for j in 1..<n_cum {
    pcols.push(cums[j].sub(cums[j - 1]))
  }
  pcols.push(cums[n_cum - 1].scale(-1.0).add_scalar(1.0))
  let probs = @autodiff.concat_cols(pcols)
  let mask = @util.filled(n * (n_cum + 1), 0.0)
  for i in 0..<n {
    let t = data.get(i, idx).to_int()
    mask[i * (n_cum + 1) + t] = 1.0
  }
  let mask_tensor = graph.leaf(n, n_cum + 1, mask)
  let predicted = probs.hadamard(mask_tensor).sum_last()
  predicted.log().scale(-1.0).sum_last().sum().scale(1.0 / n.to_double())
}

///| The log cumulative odds of an ordinal column.
///
/// The column is label encoded, so the classes are the distinct values of the
/// encoded column.
fn ordinal_log_cum_odds(
  data : @autodiff.Tensor,
  idx : Int,
  n : Int,
) -> Array[Double] {
  let sorted = Array(capacity=n)
  for i in 0..<n {
    sorted.push(data.get(i, idx))
  }
  sorted.sort_by(fn(a : Double, b : Double) -> Int {
    if a < b {
      -1
    } else if a > b {
      1
    } else {
      0
    }
  })
  let counts = Array(capacity=0)
  let mut i = 0
  while i < sorted.length() {
    let mut j = i
    while j < sorted.length() && sorted[j] == sorted[i] {
      j = j + 1
    }
    counts.push(j - i)
    i = j
  }
  let total = n.to_double()
  let cum = Array(capacity=0)
  let mut running = 0.0
  for c in counts {
    running = running + c.to_double() / total
    cum.push(running)
  }
  // The last value is guaranteed to be one, it is removed to prevent a
  // division by zero.
  let cum = cum[0 : cum.length() - 1]
  let out = Array(capacity=cum.length())
  for p in cum {
    out.push(@math.ln(p / (1.0 - p)))
  }
  out
}
