///| The helper functions of `causalnex/utils/pgmpy_utils.py`.
///
///| The pandas original reads the parents of a CPD from the MultiIndex of the
///| columns of a dataframe and writes them back into a MultiIndex. The
///| MoonBit port keeps the labels of the rows and of the columns in a
///| `CpdTable` and encodes the parent configuration in the name of the
///| column of a dataframe.

///| Convert a conditional probability table into a tabular CPD.
pub fn pd_to_tabular_cpd(table : CpdTable) -> TabularCPD {
  let state_names = Map([], capacity=0)
  state_names.set(table.variable, table.states.copy())
  for i = 0; i < table.parents.length(); i = i + 1 {
    state_names.set(table.parents[i], table.parent_states[i].copy())
  }
  let parent_cards = Array(capacity=0)
  for states in table.parent_states {
    parent_cards.push(states.length())
  }
  TabularCPD::new(
    table.variable,
    table.states.length(),
    table.values.copy(),
    table.parents.copy(),
    parent_cards,
    state_names,
  )
}

///| Convert a tabular CPD into a conditional probability table.
pub fn tabular_cpd_to_pd(cpd : TabularCPD) -> CpdTable {
  let states = cpd.state_names.get(cpd.variable).unwrap_or([])
  let parent_states = Array(capacity=0)
  for parent in cpd.evidence {
    parent_states.push(cpd.state_names.get(parent).unwrap_or([]))
  }
  CpdTable::new(
    cpd.variable,
    states,
    cpd.evidence.copy(),
    parent_states,
    cpd.values.copy(),
  )
}

///| The variables of a conditional probability table: the variable and its
///| parents.
fn table_variables(table : CpdTable) -> Array[String] {
  let out = Array(capacity=0)
  out.push(table.variable)
  for p in table.parents {
    out.push(p)
  }
  out
}

///| The cardinality of every variable of a conditional probability table.
fn table_cards(table : CpdTable) -> Array[Int] {
  let out = Array(capacity=0)
  out.push(table.states.length())
  for states in table.parent_states {
    out.push(states.length())
  }
  out
}

///| The index of a configuration, the last variable varying fastest.
///
///| This is the layout of the numpy arrays of pgmpy: the last dimension of
///| the shape of a factor varies fastest.
fn assignment_index(cards : Array[Int], assignment : Array[Int]) -> Int {
  let mut index = 0
  let mut stride = 1
  let mut k = cards.length() - 1
  while k >= 0 {
    index = index + assignment[k] * stride
    stride = stride * cards[k]
    k = k - 1
  }
  index
}

///| The assignment of the index of a factor.
fn index_assignment(cards : Array[Int], index : Int) -> Array[Int] {
  let out = Array(capacity=0)
  for _ in cards {
    out.push(0)
  }
  let mut rest = index
  let mut k = cards.length() - 1
  while k >= 0 {
    out[k] = rest % cards[k]
    rest = rest / cards[k]
    k = k - 1
  }
  out
}

///| The index of a cell of a table.
///
///| The rows of the table are the states of the variable and the columns the
///| configurations of the parents, the last parent varying fastest.
fn table_value_index(
  table : CpdTable,
  variable_state : Int,
  parent_states : Array[Int],
) -> Int {
  let cards = Array(capacity=0)
  for states in table.parent_states {
    cards.push(states.length())
  }
  variable_state * table.n_cols() + assignment_index(cards, parent_states)
}

///| The states of the parents of a table for an assignment of the variables.
fn table_parent_states(
  table : CpdTable,
  vars : Array[String],
  assignment : Array[Int],
) -> Array[Int] {
  let out = Array(capacity=0)
  for parent in table.parents {
    out.push(assignment[index_of(vars, parent)])
  }
  out
}

///| Multiply two conditional probability tables.
///
///| The result keeps the variable of the first table; the parents of both
///| tables become the columns of the result.
pub fn cpd_product(a : CpdTable, b : CpdTable) -> CpdTable {
  let a_vars = table_variables(a)
  let a_cards = table_cards(a)
  let b_vars = table_variables(b)
  let b_cards = table_cards(b)
  let vars = a_vars.copy()
  let cards = a_cards.copy()
  for i = 0; i < b_vars.length(); i = i + 1 {
    if !vars.contains(b_vars[i]) {
      vars.push(b_vars[i])
      cards.push(b_cards[i])
    }
  }
  let mut total = 1
  for c in cards {
    total = total * c
  }
  let values = @util.filled(total, 0.0)
  for index = 0; index < total; index = index + 1 {
    let assignment = index_assignment(cards, index)
    let a_state = assignment[index_of(vars, a.variable)]
    let b_state = assignment[index_of(vars, b.variable)]
    let a_value = a.values[
      table_value_index(
        a,
        a_state,
        table_parent_states(a, vars, assignment),
      )
    ]
    let b_value = b.values[
      table_value_index(
        b,
        b_state,
        table_parent_states(b, vars, assignment),
      )
    ]
    values[index] = a_value * b_value
  }
  // the labels of the result
  let states = a.states.copy()
  let parents = Array(capacity=0)
  let parent_states = Array(capacity=0)
  for i = 0; i < vars.length(); i = i + 1 {
    if i == 0 {
      continue
    }
    parents.push(vars[i])
    if i < a_vars.length() {
      parent_states.push(a.parent_states[i - 1])
    } else {
      parent_states.push(
        if vars[i] == b.variable {
          b.states.copy()
        } else {
          b.parent_states[index_of(b_vars, vars[i]) - 1].copy()
        },
      )
    }
  }
  CpdTable::new(a.variable, states, parents, parent_states, values)
}

///| The index of a name in a list.
fn index_of(names : Array[String], name : String) -> Int {
  for i = 0; i < names.length(); i = i + 1 {
    if names[i] == name {
      return i
    }
  }
  -1
}

///| Multiply CPDs represented as conditional probability tables.
///
///| The result is a CPD whose rows are the rows of the first table.
pub fn cpd_multiplication(
  cpds : Array[CpdTable],
  normalize : Bool,
) -> CpdTable {
  if cpds.length() == 0 {
    return CpdTable::new("", [], [], [], [])
  }
  let mut product = cpds[0]
  for i = 1; i < cpds.length(); i = i + 1 {
    product = cpd_product(product, cpds[i])
  }
  if normalize {
    let n_cols = product.n_cols()
    for c = 0; c < n_cols; c = c + 1 {
      let mut total = 0.0
      for s = 0; s < product.states.length(); s = s + 1 {
        total = total + product.get(s, c)
      }
      // like pgmpy, a column that sums to zero is divided by zero and
      // becomes `NaN`
      for s = 0; s < product.states.length(); s = s + 1 {
        product.values[s * n_cols + c] = product.get(s, c) / total
      }
    }
  }
  product
}
