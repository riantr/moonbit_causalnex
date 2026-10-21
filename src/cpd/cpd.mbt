///| Conditional probability distributions.
///
///| The port of the pgmpy `TabularCPD`: a table whose rows are the states of
///| a variable and whose columns are the Cartesian product of the states of
///| its parents. The last parent varies fastest, exactly like the numpy
///| layout of pgmpy.

///| A conditional probability distribution of a node given its parents.
pub struct TabularCPD {
  variable : String
  variable_card : Int
  ///| The values, row major: `values[state * n_cols + column]`.
  values : Array[Double]
  ///| The parents of the variable, sorted.
  evidence : Array[String]
  ///| The cardinality of every parent.
  evidence_card : Array[Int]
  ///| The labels of the states of every variable.
  state_names : Map[String, Array[String]]
}

///| Create a conditional probability distribution.
pub fn TabularCPD::new(
  variable : String,
  variable_card : Int,
  values : Array[Double],
  evidence : Array[String],
  evidence_card : Array[Int],
  state_names : Map[String, Array[String]],
) -> TabularCPD {
  {
    variable,
    variable_card,
    values: values.copy(),
    evidence: evidence.copy(),
    evidence_card: evidence_card.copy(),
    state_names,
  }
}

///| The name of the variable.
pub fn TabularCPD::variable(self : TabularCPD) -> String {
  self.variable
}

///| The number of states of the variable.
pub fn TabularCPD::variable_card(self : TabularCPD) -> Int {
  self.variable_card
}

///| The parents of the variable, sorted.
pub fn TabularCPD::evidence(self : TabularCPD) -> Array[String] {
  self.evidence.copy()
}

///| The cardinality of every parent.
pub fn TabularCPD::evidence_card(self : TabularCPD) -> Array[Int] {
  self.evidence_card.copy()
}

///| The labels of the states of every variable.
pub fn TabularCPD::state_names(self : TabularCPD) -> Map[String, Array[String]] {
  self.state_names
}

///| The number of columns of the table.
pub fn TabularCPD::n_cols(self : TabularCPD) -> Int {
  let mut total = 1
  for c in self.evidence_card {
    total = total * c
  }
  total
}

///| The value of a cell of the table.
pub fn TabularCPD::get(self : TabularCPD, state : Int, column : Int) -> Double {
  self.values[state * self.n_cols() + column]
}

///| Set the value of a cell of the table.
pub fn TabularCPD::set(
  self : TabularCPD,
  state : Int,
  column : Int,
  value : Double,
) -> Unit {
  self.values[state * self.n_cols() + column] = value
}

///| The values of the table, row major.
pub fn TabularCPD::values(self : TabularCPD) -> Array[Double] {
  self.values.copy()
}

///| The rows of the table.
pub fn TabularCPD::rows(self : TabularCPD) -> Array[Array[Double]] {
  let out = Array(capacity=self.variable_card)
  for s = 0; s < self.variable_card; s = s + 1 {
    let row = Array(capacity=self.n_cols())
    for c = 0; c < self.n_cols(); c = c + 1 {
      row.push(self.get(s, c))
    }
    out.push(row)
  }
  out
}

///| Normalise the table: every column sums to one.
pub fn TabularCPD::normalize(self : TabularCPD) -> Unit {
  let n_cols = self.n_cols()
  for c = 0; c < n_cols; c = c + 1 {
    let mut total = 0.0
    for s = 0; s < self.variable_card; s = s + 1 {
      total = total + self.get(s, c)
    }
    if total != 0.0 {
      for s = 0; s < self.variable_card; s = s + 1 {
        self.set(s, c, self.get(s, c) / total)
      }
    }
  }
}

///| True when every column of the table sums to one.
pub fn TabularCPD::is_normalized(self : TabularCPD) -> Bool {
  let n_cols = self.n_cols()
  for c = 0; c < n_cols; c = c + 1 {
    let mut total = 0.0
    for s = 0; s < self.variable_card; s = s + 1 {
      total = total + self.get(s, c)
    }
    if (total - 1.0).abs() > 1.0e-6 {
      return false
    }
  }
  true
}

///| The index of the column of a parent configuration.
///
///| The states are given in the order of the parents and the last parent
///| varies fastest, exactly like the numpy layout of pgmpy.
pub fn TabularCPD::column_index(
  self : TabularCPD,
  parent_states : Array[Int],
) -> Int {
  let mut index = 0
  let mut stride = 1
  let mut k = self.evidence.length() - 1
  while k >= 0 {
    index = index + parent_states[k] * stride
    stride = stride * self.evidence_card[k]
    k = k - 1
  }
  index
}

///| A conditional probability table with the labels of its rows and columns.
///
///| The pandas original stores the row index in the index of the dataframe
///| and the column index in a MultiIndex. The MoonBit port keeps the labels
///| in the table itself.
pub struct CpdTable {
  variable : String
  ///| The labels of the rows: the states of the variable.
  states : Array[String]
  ///| The names of the parents, in the order used by the columns.
  parents : Array[String]
  ///| The labels of the states of every parent.
  parent_states : Array[Array[String]]
  ///| The values, row major: `values[state * n_cols + column]`.
  values : Array[Double]
}

///| Create a conditional probability table.
pub fn CpdTable::new(
  variable : String,
  states : Array[String],
  parents : Array[String],
  parent_states : Array[Array[String]],
  values : Array[Double],
) -> CpdTable {
  {
    variable,
    states: states.copy(),
    parents: parents.copy(),
    parent_states: parent_states.copy(),
    values: values.copy(),
  }
}

///| The name of the variable.
pub fn CpdTable::variable(self : CpdTable) -> String {
  self.variable
}

///| The labels of the rows.
pub fn CpdTable::states(self : CpdTable) -> Array[String] {
  self.states.copy()
}

///| The names of the parents.
pub fn CpdTable::parents(self : CpdTable) -> Array[String] {
  self.parents.copy()
}

///| The labels of the states of every parent.
pub fn CpdTable::parent_states(self : CpdTable) -> Array[Array[String]] {
  self.parent_states.copy()
}

///| The values of the table, row major.
pub fn CpdTable::values(self : CpdTable) -> Array[Double] {
  self.values.copy()
}

///| The number of columns of the table.
pub fn CpdTable::n_cols(self : CpdTable) -> Int {
  let mut total = 1
  for states in self.parent_states {
    total = total * states.length()
  }
  total
}

///| The value of a cell of the table.
pub fn CpdTable::get(self : CpdTable, state : Int, column : Int) -> Double {
  self.values[state * self.n_cols() + column]
}

///| The parent configuration of every column of the table.
///
///| The columns follow the order of the `MultiIndex` of the pandas original:
///| the Cartesian product of the states of the parents, the last parent
///| varying fastest.
pub fn CpdTable::column_configs(self : CpdTable) -> Array[Array[String]] {
  let out = Array(capacity=0)
  let n_cols = self.n_cols()
  let cards = Array(capacity=0)
  for states in self.parent_states {
    cards.push(states.length())
  }
  for c = 0; c < n_cols; c = c + 1 {
    let indices = @util.filled(cards.length(), 0)
    let mut rest = c
    let mut k = cards.length() - 1
    while k >= 0 {
      indices[k] = rest % cards[k]
      rest = rest / cards[k]
      k = k - 1
    }
    let config = Array(capacity=0)
    for k = 0; k < cards.length(); k = k + 1 {
      config.push(self.parent_states[k][indices[k]])
    }
    out.push(config)
  }
  out
}

///| The name of the column of a parent configuration.
///
///| The columns of a dataframe cannot hold a MultiIndex in MoonBit, so the
///| parent configuration is encoded in the name of the column.
pub fn CpdTable::column_name(
  parents : Array[String],
  config : Array[String],
) -> String {
  if parents.length() == 0 {
    return ""
  }
  let buf = StringBuilder()
  for i = 0; i < parents.length(); i = i + 1 {
    if i > 0 {
      buf.write_string("|")
    }
    buf.write_string(parents[i])
    buf.write_string("=")
    buf.write_string(config[i])
  }
  buf.to_string()
}

///| The names of the columns of the table.
pub fn CpdTable::column_names(self : CpdTable) -> Array[String] {
  let out = Array(capacity=0)
  for config in self.column_configs() {
    out.push(CpdTable::column_name(self.parents, config))
  }
  out
}

///| The table as a dataframe.
///
///| The dataframe of the port has no row index, so the labels of the rows are
///| lost; they are kept in the table itself.
pub fn CpdTable::to_dataframe(self : CpdTable) -> @data.DataFrame {
  let columns = Map([], capacity=0)
  let names = self.column_names()
  for c = 0; c < names.length(); c = c + 1 {
    let column = Array(capacity=0)
    for s = 0; s < self.states.length(); s = s + 1 {
      column.push(@data.Value::Float(self.get(s, c)))
    }
    columns.set(names[c], column)
  }
  @data.DataFrame::from_columns(columns)
}
