// A generated data table.
//
// The data package's `DataFrame` cannot be filled with numeric values from
// another package: the constructors of its `Value` enum (`Null`, `Float`,
// ...) shadow the built-in type names, so they cannot be resolved from
// outside the package that defines them. The generators therefore return
// this small table type, which carries the same information as the pandas
// data frame: the column names and the numeric values.

///| A table of named numeric columns.
pub struct Table {
  columns : Array[String]
  data : Array[Array[Double]]
}

///| A table of the given columns and rows.
pub fn Table::new(
  columns : Array[String],
  data : Array[Array[Double]],
) -> Table {
  { columns, data }
}

///| The column names, in column order.
pub fn Table::columns(self : Table) -> Array[String] {
  self.columns.copy()
}

///| The number of rows.
pub fn Table::n_rows(self : Table) -> Int {
  self.data.length()
}

///| The number of columns.
pub fn Table::n_cols(self : Table) -> Int {
  self.columns.length()
}

///| The values of one row.
pub fn Table::row(self : Table, i : Int) -> Array[Double] {
  if i < 0 || i >= self.data.length() {
    return []
  }
  self.data[i].copy()
}

///| The table as a dense numeric matrix, row oriented.
pub fn Table::to_matrix(self : Table) -> Array[Array[Double]] {
  let out = Array(capacity=self.data.length())
  for row in self.data {
    out.push(row.copy())
  }
  out
}

///| The index of a column, or `-1` when it is absent.
pub fn Table::column_index(self : Table, name : String) -> Int {
  for i in 0..<self.columns.length() {
    if self.columns[i] == name {
      return i
    }
  }
  -1
}

///| True when the column exists.
pub fn Table::has_column(self : Table, name : String) -> Bool {
  self.column_index(name) >= 0
}

///| The values of a column, or `None` when the column is absent.
pub fn Table::column(self : Table, name : String) -> Array[Double]? {
  let ix = self.column_index(name)
  if ix < 0 {
    return None
  }
  let out = Array(capacity=self.data.length())
  for row in self.data {
    out.push(if ix < row.length() { row[ix] } else { 0.0 })
  }
  Some(out)
}

///| The number of distinct values of a column.
pub fn Table::nunique(self : Table, name : String) -> Int {
  match self.column(name) {
    None => 0
    Some(values) => {
      let seen = Array(capacity=values.length())
      for v in values {
        let mut found = false
        for s in seen {
          if s == v {
            found = true
            break
          }
        }
        if !found {
          seen.push(v)
        }
      }
      seen.length()
    }
  }
}

///| The mean of a column.
pub fn Table::mean(self : Table, name : String) -> Double {
  match self.column(name) {
    None => 0.0
    Some(values) => {
      if values.is_empty() {
        return 0.0
      }
      let mut total = 0.0
      for v in values {
        total = total + v
      }
      total / values.length().to_double()
    }
  }
}

///| The smallest value of a column.
pub fn Table::min(self : Table, name : String) -> Double {
  match self.column(name) {
    None => 0.0
    Some(values) => {
      if values.is_empty() {
        return 0.0
      }
      let mut acc = values[0]
      for v in values {
        if v < acc {
          acc = v
        }
      }
      acc
    }
  }
}

///| The largest value of a column.
pub fn Table::max(self : Table, name : String) -> Double {
  match self.column(name) {
    None => 0.0
    Some(values) => {
      if values.is_empty() {
        return 0.0
      }
      let mut acc = values[0]
      for v in values {
        if v > acc {
          acc = v
        }
      }
      acc
    }
  }
}

///| The columns at the given indices, in order.
pub fn Table::select(self : Table, names : Array[String]) -> Table {
  let data = Array(capacity=self.data.length())
  for row in self.data {
    let selected = Array(capacity=names.length())
    for name in names {
      let ix = self.column_index(name)
      selected.push(if ix >= 0 && ix < row.length() { row[ix] } else { 0.0 })
    }
    data.push(selected)
  }
  Table::new(names.copy(), data)
}

///| The rows in the given range, `from` inclusive and `to` exclusive.
pub fn Table::slice_rows(self : Table, from : Int, to : Int) -> Table {
  let start = if from < 0 { 0 } else { from }
  let end = if to > self.data.length() { self.data.length() } else { to }
  let data = Array(capacity=0)
  let mut i = start
  while i < end {
    data.push(self.data[i].copy())
    i = i + 1
  }
  Table::new(self.columns.copy(), data)
}

///| True when both tables have the same columns and the same values.
pub fn Table::equals(self : Table, other : Table) -> Bool {
  if self.columns.length() != other.columns.length() {
    return false
  }
  for i in 0..<self.columns.length() {
    if self.columns[i] != other.columns[i] {
      return false
    }
  }
  if self.n_rows() != other.n_rows() {
    return false
  }
  for i in 0..<self.data.length() {
    let a = self.data[i]
    let b = other.data[i]
    if a.length() != b.length() {
      return false
    }
    for j in 0..<a.length() {
      if a[j] != b[j] {
        return false
      }
    }
  }
  true
}
