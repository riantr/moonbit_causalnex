// Tabular conditional probability distributions.
//
// The Python implementation stores every CPD as a pandas `DataFrame` whose
// index holds the states of the node and whose columns hold the (sorted)
// parent states. `pgmpy` then turns that table into a `TabularCPD`, a
// multidimensional array whose last axis varies fastest. The types below
// mirror that layout: the values live in a flat, row major array whose column
// index is a mixed radix number over the parent states, the last parent
// varying fastest.

///| A conditional probability distribution of a discrete node.
pub struct Cpd {
  node : String
  var_states : Array[@data.Value]
  evidence : Array[String]
  evidence_states : Array[Array[@data.Value]]
  values : Array[Double]
}

///| Sort a list of values with the total order of `@data.Value`.
pub fn sorted_values(values : Array[@data.Value]) -> Array[@data.Value] {
  let out = values.copy()
  out.sort_by(fn(a, b) -> Int { a.compare(b) })
  out
}

///| The position of `v` inside `states`, or `-1` when it is absent.
pub fn value_index(states : Array[@data.Value], v : @data.Value) -> Int {
  for i = 0; i < states.length(); i = i + 1 {
    if states[i].compare(v) == 0 {
      return i
    }
  }
  -1
}

///| The product of a list of cardinalities.
pub fn card_product(cards : Array[Int]) -> Int {
  let mut total = 1
  for c in cards {
    total = total * c
  }
  total
}

///| The product of the cardinalities from `start` onwards.
fn card_product_from(cards : Array[Int], start : Int) -> Int {
  let mut total = 1
  for i = start; i < cards.length(); i = i + 1 {
    total = total * cards[i]
  }
  total
}

///| The position of `name` inside `names`, or `-1` when it is absent.
fn name_index(names : Array[String], name : String) -> Int {
  for i = 0; i < names.length(); i = i + 1 {
    if names[i] == name {
      return i
    }
  }
  -1
}

///| Build a CPD from its parts.
pub fn Cpd::new(
  node : String,
  var_states : Array[@data.Value],
  evidence : Array[String],
  evidence_states : Array[Array[@data.Value]],
  values : Array[Double],
) -> Cpd {
  Cpd::{ node, var_states, evidence, evidence_states, values }
}

///| The number of states of the node.
pub fn Cpd::n_rows(self : Cpd) -> Int {
  self.var_states.length()
}

///| The number of parent configurations.
pub fn Cpd::n_cols(self : Cpd) -> Int {
  let cards = Array(capacity=self.evidence_states.length())
  for states in self.evidence_states {
    cards.push(states.length())
  }
  card_product(cards)
}

///| The value stored for a state of the node and a parent configuration.
pub fn Cpd::get(self : Cpd, row : Int, col : Int) -> Double {
  self.values[row * self.n_cols() + col]
}

///| Overwrite the value stored for a state of the node and a parent configuration.
pub fn Cpd::set(self : Cpd, row : Int, col : Int, value : Double) -> Unit {
  self.values[row * self.n_cols() + col] = value
}

///| A copy of the CPD.
pub fn Cpd::copy(self : Cpd) -> Cpd {
  Cpd::{
    node: self.node,
    var_states: self.var_states.copy(),
    evidence: self.evidence.copy(),
    evidence_states: self.evidence_states.copy(),
    values: self.values.copy(),
  }
}

///| The column index of a parent configuration.
///
/// The parent states are given in the order of `evidence`; the last parent
/// varies fastest, exactly like the `MultiIndex` of the Python tables.
pub fn Cpd::column_index(self : Cpd, states : Array[@data.Value]) -> Int {
  let mut index = 0
  for i = 0; i < self.evidence_states.length(); i = i + 1 {
    let card = self.evidence_states[i].length()
    let pos = value_index(self.evidence_states[i], states[i])
    index = index * card + (if pos < 0 { 0 } else { pos })
  }
  index
}

///| The row index of a state of the node.
pub fn Cpd::row_index(self : Cpd, state : @data.Value) -> Int {
  let pos = value_index(self.var_states, state)
  if pos < 0 { 0 } else { pos }
}

///| Normalise every column of the table.
///
/// Mirrors `EMSingleLatentVariable._normalise`: each column is divided by its
/// sum and a column that sums to zero becomes uniform.
pub fn Cpd::normalise(self : Cpd) -> Cpd {
  let n_cols = self.n_cols()
  let n_rows = self.n_rows()
  let sums = Array(capacity=n_cols)
  for _ in 0..<n_cols {
    sums.push(0.0)
  }
  for row = 0; row < n_rows; row = row + 1 {
    for col = 0; col < n_cols; col = col + 1 {
      sums[col] = sums[col] + self.get(row, col)
    }
  }
  let out = self.copy()
  for row = 0; row < n_rows; row = row + 1 {
    for col = 0; col < n_cols; col = col + 1 {
      let q = self.get(row, col) / sums[col]
      out.set(row, col, if q != q { 1.0 / n_rows.to_double() } else { q })
    }
  }
  out
}

///| Clip every value of the table into the `[min, max]` bounds.
///
/// Mirrors the `where` calls of `apply_box_constraints`: the upper bound is
/// applied first, then the lower one.
pub fn Cpd::clip(self : Cpd, min : Cpd?, max : Cpd?) -> Cpd {
  let out = self.copy()
  for row = 0; row < self.n_rows(); row = row + 1 {
    for col = 0; col < self.n_cols(); col = col + 1 {
      let mut v = self.get(row, col)
      match max {
        Some(m) => {
          let bound = m.get(row, col)
          if !(v < bound) {
            v = bound
          }
        }
        None => ()
      }
      match min {
        Some(m) => {
          let bound = m.get(row, col)
          if !(v > bound) {
            v = bound
          }
        }
        None => ()
      }
      out.set(row, col, v)
    }
  }
  out
}

///| A discrete factor over a set of variables.
pub struct Factor {
  variables : Array[String]
  cards : Array[Int]
  states : Map[String, Array[@data.Value]]
  values : Array[Double]
}

///| The cardinality of a variable of the factor.
pub fn Factor::card_of(self : Factor, name : String) -> Int {
  self.cards[name_index(self.variables, name)]
}

///| The states of a variable of the factor.
pub fn Factor::states_of(self : Factor, name : String) -> Array[@data.Value] {
  self.states.get(name).unwrap_or([])
}

///| Turn a CPD into the equivalent factor.
pub fn cpd_to_factor(cpd : Cpd) -> Factor {
  let variables = Array(capacity=cpd.evidence.length() + 1)
  variables.push(cpd.node)
  for e in cpd.evidence {
    variables.push(e)
  }
  let cards = Array(capacity=variables.length())
  cards.push(cpd.n_rows())
  for states in cpd.evidence_states {
    cards.push(states.length())
  }
  let states = Map([], capacity=variables.length())
  states.set(cpd.node, cpd.var_states.copy())
  for i = 0; i < cpd.evidence.length(); i = i + 1 {
    states.set(cpd.evidence[i], cpd.evidence_states[i].copy())
  }
  Factor::{ variables, cards, states, values: cpd.values.copy() }
}

///| Split a flat index into the per variable indices of a factor.
fn decompose(index : Int, cards : Array[Int]) -> Array[Int] {
  let idx = Array(capacity=cards.length())
  for _ in 0..<cards.length() {
    idx.push(0)
  }
  let mut rest = index
  let mut i = cards.length() - 1
  while i >= 0 {
    let card = cards[i]
    if card > 0 {
      idx[i] = rest % card
      rest = rest / card
    }
    i = i - 1
  }
  idx
}

///| The strides of the variables of a factor, the last one varying fastest.
///
/// The stride of a variable is the number of configurations of the variables
/// that follow it.
fn strides(cards : Array[Int]) -> Array[Int] {
  let out = Array(capacity=cards.length())
  for _ in 0..<cards.length() {
    out.push(0)
  }
  let mut acc = 1
  let mut i = cards.length() - 1
  while i >= 0 {
    out[i] = acc
    acc = acc * cards[i]
    i = i - 1
  }
  out
}

///| The product of two factors, as `pgmpy.factors.factor_product` computes it.
pub fn factor_product(a : Factor, b : Factor) -> Factor {
  let variables = Array(capacity=a.variables.length() + b.variables.length())
  for v in a.variables {
    variables.push(v)
  }
  for v in b.variables {
    if name_index(variables, v) < 0 {
      variables.push(v)
    }
  }
  let cards = Array(capacity=variables.length())
  let states = Map([], capacity=variables.length())
  for v in variables {
    if name_index(a.variables, v) >= 0 {
      cards.push(a.card_of(v))
      states.set(v, a.states_of(v))
    } else {
      cards.push(b.card_of(v))
      states.set(v, b.states_of(v))
    }
  }
  let a_stride = strides(a.cards)
  let b_stride = strides(b.cards)
  let a_pos = Array(capacity=a.variables.length())
  for i = 0; i < a.variables.length(); i = i + 1 {
    a_pos.push(name_index(variables, a.variables[i]))
  }
  let b_pos = Array(capacity=b.variables.length())
  for i = 0; i < b.variables.length(); i = i + 1 {
    b_pos.push(name_index(variables, b.variables[i]))
  }
  let total = card_product(cards)
  let values = Array(capacity=total)
  for f = 0; f < total; f = f + 1 {
    let idx = decompose(f, cards)
    let mut ai = 0
    for i = 0; i < a.variables.length(); i = i + 1 {
      ai = ai + idx[a_pos[i]] * a_stride[i]
    }
    let mut bi = 0
    for i = 0; i < b.variables.length(); i = i + 1 {
      bi = bi + idx[b_pos[i]] * b_stride[i]
    }
    values.push(a.values[ai] * b.values[bi])
  }
  Factor::{ variables, cards, states, values }
}

///| The product of a list of factors.
pub fn factor_product_all(factors : Array[Factor]) -> Factor {
  let mut out = factors[0]
  for i = 1; i < factors.length(); i = i + 1 {
    out = factor_product(out, factors[i])
  }
  out
}

///| Normalise a factor over its first variable.
///
/// Mirrors `pgmpy`'s `TabularCPD.normalize`, which divides every column by the
/// sum over the first axis.
pub fn factor_normalize(f : Factor) -> Factor {
  let s0 = card_product_from(f.cards, 1)
  let sums = Array(capacity=s0)
  for _ in 0..<s0 {
    sums.push(0.0)
  }
  let total = f.values.length()
  for i = 0; i < total; i = i + 1 {
    sums[i % s0] = sums[i % s0] + f.values[i]
  }
  let values = Array(capacity=total)
  for i = 0; i < total; i = i + 1 {
    values.push(f.values[i] / sums[i % s0])
  }
  Factor::{
    variables: f.variables.copy(),
    cards: f.cards.copy(),
    states: f.states,
    values,
  }
}

///| The sum of the factor over its first variable, one entry per configuration
///| of the remaining variables.
pub fn factor_sum_over_first(f : Factor) -> Array[Double] {
  let s0 = card_product_from(f.cards, 1)
  let sums = Array(capacity=s0)
  for _ in 0..<s0 {
    sums.push(0.0)
  }
  let total = f.values.length()
  for i = 0; i < total; i = i + 1 {
    sums[i % s0] = sums[i % s0] + f.values[i]
  }
  sums
}

///| The index of a configuration of the variables other than the first one.
pub fn factor_evidence_index(f : Factor, states : Array[@data.Value]) -> Int {
  let mut index = 0
  for i = 1; i < f.variables.length(); i = i + 1 {
    let card = f.cards[i]
    let pos = value_index(f.states_of(f.variables[i]), states[i - 1])
    index = index * card + (if pos < 0 { 0 } else { pos })
  }
  index
}

///| The number of configurations of the variables other than the first one.
///
/// This is the stride of the first variable inside the flat value array.
pub fn factor_evidence_count(f : Factor) -> Int {
  card_product_from(f.cards, 1)
}

///| The values of the first variable for a fixed configuration of the others.
pub fn factor_first_axis(f : Factor, evidence_index : Int) -> Array[Double] {
  let s0 = card_product_from(f.cards, 1)
  let out = Array(capacity=f.cards[0])
  for i = 0; i < f.cards[0]; i = i + 1 {
    out.push(f.values[evidence_index + i * s0])
  }
  out
}
