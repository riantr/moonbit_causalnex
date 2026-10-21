// The ordinal distribution type.
//
// Port of `causalnex/structure/pytorch/dist_type/ordinal.py`.

///| Ordinal transform the data.
///
/// The column is label encoded and the log cumulative odds of the original
/// distribution are calculated.
pub fn DistTypeOrdinal::preprocess_x(
  self : DistTypeOrdinal,
  data : Array[Array[Double]],
) -> Result[Array[Array[Double]], String] {
  let out = copy_matrix(data)
  let column = Array(capacity=out.length())
  for row in out {
    column.push(row[self.idx])
  }
  let categories = unique_sorted(column)

  // Ordinal encode the column.
  for i in 0..<out.length() {
    let mut encoded = 0.0
    for c in categories {
      if c == column[i] {
        break
      }
      encoded = encoded + 1.0
    }
    out[i][self.idx] = encoded
  }

  // Calculate the cumulative probability across each category.
  let counts = Array(capacity=categories.length())
  for c in categories {
    let mut count = 0
    for v in column {
      if v == c {
        count = count + 1
      }
    }
    counts.push(count)
  }
  let total = counts.fold(init=0, fn(acc : Int, c : Int) -> Int { acc + c })
  let cum = Array(capacity=0)
  let mut running = 0.0
  for c in counts {
    running = running + c.to_double() / total.to_double()
    cum.push(running)
  }
  // The last value is guaranteed to be 1.0, remove it to prevent a division
  // by zero.
  let cum = cum[0:cum.length() - 1]

  // Store the log cumulative odds across all categories.
  let log_cum_odds = Array(capacity=cum.length())
  for p in cum {
    log_cum_odds.push(@math.ln(p / (1.0 - p)))
  }
  self.log_cum_odds = log_cum_odds
  Ok(out)
}

///| Shift and convert the original cumulative probabilities to probabilities.
pub fn DistTypeOrdinal::get_probs(
  self : DistTypeOrdinal,
  reconstruction : Array[Array[Double]],
) -> Array[Array[Double]] {
  let n = reconstruction.length()
  let n_cum = self.log_cum_odds.length()
  let probs = Array(capacity=n)
  for i in 0..<n {
    let row = Array(capacity=n_cum + 1)
    row.resize(n_cum + 1, 0.0)
    if n_cum > 0 {
      // Shift the log probs by the NEGATIVE of the regression coefficient.
      let cum_prob = Array(capacity=n_cum)
      for j in 0..<n_cum {
        cum_prob.push(sigmoid(self.log_cum_odds[j] - reconstruction[i][self.idx]))
      }
      row[0] = cum_prob[0]
      row[n_cum] = 1.0 - cum_prob[n_cum - 1]
      for j in 1..<n_cum {
        row[j] = cum_prob[j] - cum_prob[j - 1]
      }
    }
    probs.push(row)
  }
  probs
}

///| The negative log likelihood of the cumulative link model.
pub fn DistTypeOrdinal::loss(
  self : DistTypeOrdinal,
  data : Array[Array[Double]],
  reconstruction : Array[Array[Double]],
) -> Double {
  let n = data.length()
  if n == 0 {
    return 0.0
  }
  let probs = self.get_probs(reconstruction)
  let mut acc = 0.0
  for i in 0..<n {
    let target = data[i][self.idx].to_int()
    let p = if target >= 0 && target < probs[i].length() {
      probs[i][target]
    } else {
      0.0
    }
    acc = acc + -@math.ln(p)
  }
  acc / n.to_double()
}

///| The inverse cumulative link returns the probability of each category.
pub fn DistTypeOrdinal::inverse_link_function(
  self : DistTypeOrdinal,
  reconstruction : Array[Array[Double]],
) -> Array[Array[Double]] {
  self.get_probs(reconstruction)
}
