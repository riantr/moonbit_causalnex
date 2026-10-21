///| A table of named columns — the MoonBit counterpart of a pandas `DataFrame`.
///|
///| The implementation is deliberately small and explicit: causalnex only
///| needs column selection, row slicing, masking and conversion to dense
///| numeric matrices.
pub struct DataFrame {
  columns : Map[String, Series]
  order : Array[String]
}

///| Create an empty data frame.
pub fn DataFrame::new() -> DataFrame {
  { columns: Map([], capacity=0), order: [] }
}

///| Create a data frame from an ordered map of column name to column values.
pub fn DataFrame::from_columns(cols : Map[String, Array[Value]]) -> DataFrame {
  let df = DataFrame::new()
  for k in cols.keys() {
    df.assign(k, cols.get(k).unwrap_or([]))
  }
  df
}

///| Create a data frame from a list of records (rows) and a column order.
pub fn DataFrame::from_records(
  records : Array[Array[Value]],
  columns : Array[String],
) -> DataFrame {
  let df = DataFrame::new()
  for c in columns {
    let vals = @util.filled(records.length(), Value::Null)
    for i = 0; i < records.length(); i = i + 1 {
      let row = records[i]
      let j = df.order.length()
      vals[i] = if j < row.length() { row[j] } else { Value::Null }
    }
    df.assign(c, vals)
  }
  df
}

///| Number of rows.
pub fn DataFrame::n_rows(self : DataFrame) -> Int {
  if self.order.length() == 0 {
    return 0
  }
  self.columns.get(self.order[0]).map(fn(s) { s.len() }).unwrap_or(0)
}

///| Number of columns.
pub fn DataFrame::n_cols(self : DataFrame) -> Int {
  self.order.length()
}

///| Column names, in insertion order.
pub fn DataFrame::columns(self : DataFrame) -> Array[String] {
  self.order.copy()
}

///| Index of a column, or `-1` when absent.
pub fn DataFrame::column_index(self : DataFrame, name : String) -> Int {
  for i = 0; i < self.order.length(); i = i + 1 {
    if self.order[i] == name {
      return i
    }
  }
  -1
}

///| True when the column exists.
pub fn DataFrame::has_column(self : DataFrame, name : String) -> Bool {
  self.columns.contains(name)
}

///| Fetch a column.
pub fn DataFrame::get_column(self : DataFrame, name : String) -> Series {
  self.columns.get(name).unwrap_or(Series::new([]))
}

///| Fetch a column, or `None` when absent.
pub fn DataFrame::column(self : DataFrame, name : String) -> Series? {
  self.columns.get(name)
}

///| Replace (or add) a column. Values are padded or truncated to the current
///| row count so that the table stays rectangular. Assigning the first column
///| of an empty frame takes the given values as the row count.
pub fn DataFrame::assign(
  self : DataFrame,
  name : String,
  values : Array[Value],
) -> Unit {
  let n = self.n_rows()
  let vals = if n == 0 || values.length() == n {
    values
  } else {
    let padded = @util.filled(n, Value::Null)
    for i = 0; i < n; i = i + 1 {
      padded[i] = if i < values.length() { values[i] } else { Value::Null }
    }
    padded
  }
  if !self.columns.contains(name) {
    self.order.push(name)
  }
  self.columns.set(name, Series::named(name, vals))
}

///| Add a column given as a series.
pub fn DataFrame::assign_series(self : DataFrame, s : Series) -> Unit {
  let name = if s.name == "" {
    "col" + self.order.length().to_string()
  } else {
    s.name
  }
  self.assign(name, s.to_values())
}

///| Select a subset of columns, preserving the requested order.
pub fn DataFrame::select(self : DataFrame, cols : Array[String]) -> DataFrame {
  let out = DataFrame::new()
  for c in cols {
    match self.columns.get(c) {
      Some(s) => out.assign(c, s.to_values())
      None => ()
    }
  }
  out
}

///| Drop the given columns.
pub fn DataFrame::drop(self : DataFrame, cols : Array[String]) -> DataFrame {
  let drop_set = Map([], capacity=0)
  for c in cols {
    drop_set.set(c, true)
  }
  let out = DataFrame::new()
  for c in self.order {
    if !drop_set.contains(c) {
      out.assign(c, self.columns.get(c).map(fn(s) { s.to_values() }).unwrap_or([]))
    }
  }
  out
}

///| Select rows by positional index.
pub fn DataFrame::iloc(self : DataFrame, indices : Array[Int]) -> DataFrame {
  let out = DataFrame::new()
  for c in self.order {
    let src = self.columns.get(c).unwrap_or(Series::new([]))
    let vals = @util.filled(indices.length(), Value::Null)
    for i = 0; i < indices.length(); i = i + 1 {
      let idx = indices[i]
      vals[i] = if idx >= 0 && idx < src.len() {
        src.get(idx)
      } else {
        Value::Null
      }
    }
    out.assign(c, vals)
  }
  out
}

///| Keep the rows whose mask entry is true.
pub fn DataFrame::filter_mask(self : DataFrame, mask : Array[Bool]) -> DataFrame {
  let out = DataFrame::new()
  for c in self.order {
    let s = self.columns.get(c).unwrap_or(Series::new([]))
    out.assign(c, s.filter(mask).to_values())
  }
  out
}

///| Keep the rows for which `pred` returns true. The predicate receives the
///| row index and the data frame.
pub fn DataFrame::filter_rows(
  self : DataFrame,
  pred : (Int, DataFrame) -> Bool,
) -> DataFrame {
  let n = self.n_rows()
  let mask = @util.filled(n, false)
  for i = 0; i < n; i = i + 1 {
    mask[i] = pred(i, self)
  }
  self.filter_mask(mask)
}

///| First `n` rows.
pub fn DataFrame::head(self : DataFrame, n : Int) -> DataFrame {
  let total = self.n_rows()
  let k = if n < total { n } else { total }
  let idx = @util.range(0, k)
  self.iloc(idx)
}

///| Last `n` rows.
pub fn DataFrame::tail(self : DataFrame, n : Int) -> DataFrame {
  let total = self.n_rows()
  let k = if n < total { n } else { total }
  let idx = @util.range(total - k, k)
  self.iloc(idx)
}

///| A row as a list of values, in column order.
pub fn DataFrame::row(self : DataFrame, i : Int) -> Array[Value] {
  let out = @util.filled(self.order.length(), Value::Null)
  for c = 0; c < self.order.length(); c = c + 1 {
    out[c] = self.columns.get(self.order[c]).map(fn(s) { s.get(i) }).unwrap_or(Value::Null)
  }
  out
}

///| All rows as a list of value lists.
pub fn DataFrame::to_records(self : DataFrame) -> Array[Array[Value]] {
  let out = Array(capacity=0)
  for i = 0; i < self.n_rows(); i = i + 1 {
    out.push(self.row(i))
  }
  out
}

///| The frame as a dense numeric matrix, row oriented.
pub fn DataFrame::to_matrix(self : DataFrame) -> Array[Array[Double]] {
  let n = self.n_rows()
  let d = self.order.length()
  let out = Array(capacity=0)
  for i = 0; i < n; i = i + 1 {
    out.push(@util.filled(d, 0.0))
  }
  for c = 0; c < d; c = c + 1 {
    let s = self.columns.get(self.order[c]).unwrap_or(Series::new([]))
    for i = 0; i < n; i = i + 1 {
      out[i][c] = s.get(i).as_float()
    }
  }
  out
}

///| Names of the columns that hold numeric data.
pub fn DataFrame::numeric_columns(self : DataFrame) -> Array[String] {
  let out = Array(capacity=0)
  for c in self.order {
    if self.columns.get(c).map(fn(s) { s.is_numeric() }).unwrap_or(false) {
      out.push(c)
    }
  }
  out
}

///| Names of the columns that hold non-numeric data.
pub fn DataFrame::non_numeric_columns(self : DataFrame) -> Array[String] {
  let out = Array(capacity=0)
  for c in self.order {
    if !self.columns.get(c).map(fn(s) { s.is_numeric() }).unwrap_or(false) {
      out.push(c)
    }
  }
  out
}

///| A frame containing only the numeric columns.
pub fn DataFrame::select_numeric(self : DataFrame) -> DataFrame {
  self.select(self.numeric_columns())
}

///| Structural equality: same column order, same length, same values.
pub fn DataFrame::equals(self : DataFrame, other : DataFrame) -> Bool {
  if self.order.length() != other.order.length() {
    return false
  }
  for i = 0; i < self.order.length(); i = i + 1 {
    if self.order[i] != other.order[i] {
      return false
    }
  }
  if self.n_rows() != other.n_rows() {
    return false
  }
  for c in self.order {
    let a = self.columns.get(c).unwrap_or(Series::new([]))
    let b = other.columns.get(c).unwrap_or(Series::new([]))
    if !a.equals(b) {
      return false
    }
  }
  true
}

///| A deep copy.
pub fn DataFrame::copy(self : DataFrame) -> DataFrame {
  let out = DataFrame::new()
  for c in self.order {
    out.assign(c, self.columns.get(c).map(fn(s) { s.to_values() }).unwrap_or([]))
  }
  out
}

///| Sort the rows by the values of one column, using the total `Value` order.
pub fn DataFrame::sort_by_column(self : DataFrame, name : String) -> DataFrame {
  let n = self.n_rows()
  let values = self.get_column(name).to_values()
  let idx = @util.iota(n)
  idx.sort_by(fn(a, b) -> Int { values[a].compare(values[b]) })
  self.iloc(idx)
}

///| Concatenate two frames with the same columns.
pub fn DataFrame::concat(a : DataFrame, b : DataFrame) -> DataFrame {
  let out = DataFrame::new()
  for c in a.columns() {
    let va = a.get_column(c).to_values()
    let vb = b.get_column(c).to_values()
    let merged = @util.filled(va.length() + vb.length(), Value::Null)
    for i = 0; i < va.length(); i = i + 1 {
      merged[i] = va[i]
    }
    for i = 0; i < vb.length(); i = i + 1 {
      merged[va.length() + i] = vb[i]
    }
    out.assign(c, merged)
  }
  out
}

///| Replace every null entry with `value`.
pub fn DataFrame::fillna(self : DataFrame, value : Value) -> DataFrame {
  let out = DataFrame::new()
  for c in self.order {
    let src = self.get_column(c)
    let vals = @util.filled(src.len(), Value::Null)
    for i = 0; i < src.len(); i = i + 1 {
      let v = src.get(i)
      vals[i] = if v.is_null() { value } else { v }
    }
    out.assign(c, vals)
  }
  out
}

///| A boolean mask marking the null entries of a column.
pub fn DataFrame::isnull(self : DataFrame, name : String) -> Array[Bool] {
  let src = self.get_column(name)
  let out = @util.filled(src.len(), false)
  for i = 0; i < src.len(); i = i + 1 {
    out[i] = src.get(i).is_null()
  }
  out
}

///| Apply `f` to every row; the result columns are named `col0`, `col1`, ...
///| when the function returns a list of values.
pub fn DataFrame::apply_rows(
  self : DataFrame,
  f : (Array[Value]) -> Array[Value],
) -> DataFrame {
  let n = self.n_rows()
  let results = Array(capacity=0)
  for i = 0; i < n; i = i + 1 {
    results.push(f(self.row(i)))
  }
  let width = if results.length() == 0 { 0 } else { results[0].length() }
  let out = DataFrame::new()
  for j = 0; j < width; j = j + 1 {
    let vals = @util.filled(n, Value::Null)
    for i = 0; i < n; i = i + 1 {
      vals[i] = results[i][j]
    }
    out.assign("col" + j.to_string(), vals)
  }
  out
}

///| Apply `f` to one column, returning the transformed column.
pub fn DataFrame::apply_column(
  self : DataFrame,
  name : String,
  f : (Value) -> Value,
) -> Series {
  self.get_column(name).map_values(f)
}

///| A dictionary of column name -> list of values.
pub fn DataFrame::to_dict(self : DataFrame) -> Map[String, Array[Value]] {
  let out = Map([], capacity=self.order.length())
  for c in self.order {
    out.set(c, self.get_column(c).to_values())
  }
  out
}

///| A one-hot encoding of a categorical column. The dummy column names are
///| the string representations of the distinct states, sorted.
pub fn DataFrame::get_dummies(self : DataFrame, name : String) -> DataFrame {
  let states = self.get_column(name).unique_sorted()
  let out = DataFrame::new()
  for s in states {
    let vals = @util.filled(self.n_rows(), Value::Int(0))
    let src = self.get_column(name)
    for i = 0; i < src.len(); i = i + 1 {
      vals[i] = if src.get(i).equal(s) { Value::Int(1) } else { Value::Int(0) }
    }
    out.assign(s.to_repr(), vals)
  }
  out
}

///| Group the rows by the given columns and sum the numeric columns.
///| The grouping columns come first in the result, in the requested order.
pub fn DataFrame::group_by_sum(
  self : DataFrame,
  keys : Array[String],
) -> DataFrame {
  let groups = Map([], capacity=16)
  let order = Array(capacity=0)
  for i = 0; i < self.n_rows(); i = i + 1 {
    let row = self.row(i)
    let parts = Array(capacity=0)
    for k in keys {
      parts.push(row[self.column_index(k)].key())
    }
    let gk = parts.join("|")
    if !groups.contains(gk) {
      groups.set(gk, Array(capacity=0))
      order.push(gk)
    }
    groups.get(gk).unwrap_or([]).push(i)
  }
  let out = DataFrame::new()
  // Accumulate the key columns and the summed numeric columns group by group.
  let key_values = Map([], capacity=16)
  let sum_values = Map([], capacity=16)
  for gk in order {
    let indices = groups.get(gk).unwrap_or([])
    for j = 0; j < keys.length(); j = j + 1 {
      let cell = self.row(indices[0])[self.column_index(keys[j])]
      let existing = key_values.get(keys[j]).unwrap_or([])
      existing.push(cell)
      key_values.set(keys[j], existing)
    }
    for c in self.order {
      if keys.contains(c) {
        continue
      }
      let src = self.get_column(c)
      if !src.is_numeric() {
        continue
      }
      let mut acc = 0.0
      for idx in indices {
        acc = acc + src.get(idx).as_float()
      }
      let existing = sum_values.get(c).unwrap_or([])
      existing.push(Value::Float(acc))
      sum_values.set(c, existing)
    }
  }
  for j = 0; j < keys.length(); j = j + 1 {
    out.assign(keys[j], key_values.get(keys[j]).unwrap_or([]))
  }
  for c in self.order {
    if keys.contains(c) {
      continue
    }
    if sum_values.contains(c) {
      out.assign(c, sum_values.get(c).unwrap_or([]))
    }
  }
  out
}

///| Build a frame from a single column of strings.
pub fn DataFrame::from_column(name : String, values : Array[String]) -> DataFrame {
  let df = DataFrame::new()
  let vals = @util.filled(values.length(), Value::Null)
  for i = 0; i < values.length(); i = i + 1 {
    vals[i] = Value::Str(values[i])
  }
  df.assign(name, vals)
  df
}
