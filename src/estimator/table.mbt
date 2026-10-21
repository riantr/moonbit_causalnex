// A tabular container that carries rows.
//
// The estimator and the evaluation metrics work on this small table. It
// mirrors the parts of the pandas `DataFrame` API that the ported code needs,
// so that swapping it for `@data.DataFrame` is a rename once the two have
// grown the same set of operations.

///| A table of named columns.
pub struct Table {
  columns : Array[String]
  data : Map[String, Array[@data.Value]]
}

///| An empty table.
pub fn Table::new() -> Table {
  Table::{ columns: [], data: Map([], capacity=0) }
}

///| A table built from a map of column name to values.
pub fn Table::from_columns(
  cols : Map[String, Array[@data.Value]],
) -> Table {
  let t = Table::new()
  for k in cols.keys() {
    t.assign(k, cols.get(k).unwrap_or([]))
  }
  t
}

///| A table built from a list of records.
pub fn Table::from_records(
  records : Array[Array[@data.Value]],
  columns : Array[String],
) -> Table {
  let t = Table::new()
  for c in columns {
    let vals = Array(capacity=records.length())
    for i in 0..<records.length() {
      let row = records[i]
      let j = t.columns.length()
      vals.push(if j < row.length() { row[j] } else { @data.Value::Null })
    }
    t.assign(c, vals)
  }
  t
}

///| A table built from the rows of a shared `@data` frame.
pub fn Table::from_data_frame(df : @data.DataFrame) -> Table {
  let t = Table::new()
  for c in df.columns() {
    t.assign(c, df.get_column(c).to_values())
  }
  t
}

///| The number of rows.
pub fn Table::n_rows(self : Table) -> Int {
  if self.columns.length() == 0 {
    return 0
  }
  self.data.get(self.columns[0]).unwrap_or([]).length()
}

///| The column names, in insertion order.
pub fn Table::columns(self : Table) -> Array[String] {
  self.columns.copy()
}

///| The values of a column.
pub fn Table::column(self : Table, name : String) -> Array[@data.Value] {
  self.data.get(name).unwrap_or([]).copy()
}

///| Whether the table has a column of that name.
pub fn Table::has_column(self : Table, name : String) -> Bool {
  self.data.contains(name)
}

///| Add or replace a column, growing the table when needed.
pub fn Table::assign(
  self : Table,
  name : String,
  values : Array[@data.Value],
) -> Unit {
  let mut n = values.length()
  if self.columns.length() > 0 {
    let current = self.n_rows()
    if current > n {
      n = current
    }
  }
  // Keep the table rectangular.
  for c in self.columns {
    let existing = self.data.get(c).unwrap_or([])
    if existing.length() < n {
      let padded = @util.filled(n, @data.Value::Null)
      for i in 0..<existing.length() {
        padded[i] = existing[i]
      }
      self.data.set(c, padded)
    }
  }
  let vals = @util.filled(n, @data.Value::Null)
  for i in 0..<n {
    vals[i] = if i < values.length() { values[i] } else { @data.Value::Null }
  }
  if !self.data.contains(name) {
    self.columns.push(name)
  }
  self.data.set(name, vals)
}

///| A new table with a subset of the columns.
pub fn Table::select(self : Table, cols : Array[String]) -> Table {
  let out = Table::new()
  for c in cols {
    out.assign(c, self.column(c))
  }
  out
}

///| A deep copy of the table.
pub fn Table::copy(self : Table) -> Table {
  let out = Table::new()
  for c in self.columns {
    out.assign(c, self.column(c))
  }
  out
}

///| The rows of the table.
pub fn Table::rows(self : Table) -> Array[Array[@data.Value]] {
  let n = self.n_rows()
  let out = Array(capacity=n)
  for i in 0..<n {
    let row = Array(capacity=self.columns.length())
    for c in self.columns {
      row.push(self.data.get(c).unwrap_or([])[i])
    }
    out.push(row)
  }
  out
}

///| A mask of the missing entries of a column.
pub fn Table::is_null(self : Table, name : String) -> Array[Bool] {
  let values = self.column(name)
  let out = @util.filled(values.length(), false)
  for i in 0..<values.length() {
    out[i] = values[i].is_null()
  }
  out
}

///| Group the rows by the given columns and sum the numeric columns.
///
/// The grouping columns come first in the result, in the requested order.
pub fn Table::group_by_sum(self : Table, keys : Array[String]) -> Table {
  let groups = Map([], capacity=16)
  let order = Array(capacity=0)
  let n = self.n_rows()
  for i in 0..<n {
    let parts = Array(capacity=keys.length())
    for k in keys {
      parts.push(self.data.get(k).unwrap_or([])[i].key())
    }
    let gk = parts.join("|")
    if !groups.contains(gk) {
      groups.set(gk, Array(capacity=0))
      order.push(gk)
    }
    groups.get(gk).unwrap_or([]).push(i)
  }
  let out = Table::new()
  let key_values = Map([], capacity=16)
  let sum_values = Map([], capacity=16)
  for gk in order {
    let indices = groups.get(gk).unwrap_or([])
    for j in 0..<keys.length() {
      let cell = self.data.get(keys[j]).unwrap_or([])[indices[0]]
      let existing = key_values.get(keys[j]).unwrap_or([])
      existing.push(cell)
      key_values.set(keys[j], existing)
    }
    for c in self.columns {
      if keys.contains(c) {
        continue
      }
      let src = self.data.get(c).unwrap_or([])
      let mut numeric = true
      for v in src {
        if !v.is_numeric() {
          numeric = false
          break
        }
      }
      if !numeric {
        continue
      }
      let mut acc = 0.0
      for idx in indices {
        acc = acc + src[idx].as_float()
      }
      let existing = sum_values.get(c).unwrap_or([])
      existing.push(@data.Value::Float(acc))
      sum_values.set(c, existing)
    }
  }
  for j in 0..<keys.length() {
    out.assign(keys[j], key_values.get(keys[j]).unwrap_or([]))
  }
  for c in self.columns {
    if keys.contains(c) {
      continue
    }
    if sum_values.contains(c) {
      out.assign(c, sum_values.get(c).unwrap_or([]))
    }
  }
  out
}
