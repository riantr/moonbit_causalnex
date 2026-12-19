///| Collection of sklearn style transformers designed to assist with causal
///| structure learning.
///
///| Port of `causalnex/structure/transformers.py`.
///
///| The Python implementation works on pandas data frames. The MoonBit port
///| works on a [`TimeSeries`], which holds the numeric values of a frame
///| together with the time index of every observation; a data frame can be
///| turned into a time series with [`TimeSeries::from_dataframe`].

///| The time index of a time series.
///
///| Pandas distinguishes an integer index from a floating point one, and the
///| transformer only accepts the former.
pub enum TimeIndex {
  Integer(Array[Int])
  Real(Array[Double])
}

///| An integer time index.
pub fn TimeIndex::integer(values : Array[Int]) -> TimeIndex {
  Integer(values)
}

///| A floating point time index.
pub fn TimeIndex::real(values : Array[Double]) -> TimeIndex {
  Real(values)
}

///| A time series: the variables observed at each time stamp, together with
///| the time index of every observation.
///
///| The columns hold the values of the variables, one row per time stamp. The
///| `dtypes` name the type of every column, `int`, `float`, `str` or `bool`,
///| exactly like the dtypes of a pandas data frame.
pub struct TimeSeries {
  index : TimeIndex
  columns : Array[String]
  values : Array[Array[Double]]
  dtypes : Array[String]
}

///| A time series of numeric columns.
pub fn TimeSeries::new(
  index : TimeIndex,
  columns : Array[String],
  values : Array[Array[Double]],
) -> TimeSeries {
  let dtypes = Array(capacity=columns.length())
  for _ in columns {
    dtypes.push("float")
  }
  { index, columns, values, dtypes }
}

///| A time series with explicit column types.
pub fn TimeSeries::with_dtypes(
  index : TimeIndex,
  columns : Array[String],
  values : Array[Array[Double]],
  dtypes : Array[String],
) -> TimeSeries {
  { index, columns, values, dtypes }
}

///| A time series built from a data frame, whose index gives the time stamp
///| of every row.
pub fn TimeSeries::from_dataframe(
  index : TimeIndex,
  frame : @data.DataFrame,
) -> Result[TimeSeries, String] {
  let columns = frame.columns()
  let non_numeric = frame.non_numeric_columns()
  if non_numeric.length() > 0 {
    return Err(
      "All columns must have numeric data. Consider mapping the following columns to int: " +
      format_string_list(non_numeric),
    )
  }
  let dtypes = Array(capacity=columns.length())
  for c in columns {
    let s = frame.get_column(c)
    if s.is_bool() {
      dtypes.push("bool")
    } else if s.is_numeric() {
      dtypes.push("float")
    } else {
      dtypes.push("str")
    }
  }
  Ok({ index, columns, values: frame.to_matrix(), dtypes })
}

///| The values of the time index.
fn index_values(index : TimeIndex) -> Array[Double] {
  match index {
    Integer(vals) => {
      let out = Array(capacity=vals.length())
      for v in vals {
        out.push(v.to_double())
      }
      out
    }
    Real(vals) => vals.copy()
  }
}

///| True when the time index is in increasing order.
fn index_is_sorted(index : TimeIndex) -> Bool {
  let vals = index_values(index)
  for i = 1; i < vals.length(); i = i + 1 {
    if vals[i] < vals[i - 1] {
      return false
    }
  }
  true
}

///| True when the time index has an integer type.
fn index_is_integer(index : TimeIndex) -> Bool {
  match index {
    Integer(_) => true
    Real(_) => false
  }
}

///| The names of the columns that do not hold numeric data.
fn non_numeric_columns(t : TimeSeries) -> Array[String] {
  let out = Array(capacity=0)
  for i = 0; i < t.columns.length(); i = i + 1 {
    let dtype = t.dtypes.get(i).unwrap_or("float")
    if dtype != "int" && dtype != "float" {
      out.push(t.columns[i])
    }
  }
  out
}

///| True when the two time series have the same columns and the same types.
fn same_columns_and_types(a : TimeSeries, b : TimeSeries) -> Bool {
  if a.columns.length() != b.columns.length() {
    return false
  }
  for i = 0; i < a.columns.length(); i = i + 1 {
    if a.columns[i] != b.columns[i] {
      return false
    }
    if a.dtypes.get(i).unwrap_or("float") != b.dtypes.get(i).unwrap_or("float") {
      return false
    }
  }
  true
}

///| The columns of `wanted` that `t` does not hold.
fn missing_columns(wanted : Array[String], t : TimeSeries) -> Array[String] {
  let out = Array(capacity=0)
  for c in wanted {
    if !t.columns.contains(c) {
      out.push(c)
    }
  }
  out
}

///| Python's `repr` of a list of strings.
fn format_string_list(items : Array[String]) -> String {
  let parts = Array(capacity=items.length())
  for i in items {
    parts.push("'" + i + "'")
  }
  "[" + join(parts, ", ") + "]"
}

///| Join the parts with the separator.
fn join(parts : Array[String], sep : String) -> String {
  let mut out = ""
  for i = 0; i < parts.length(); i = i + 1 {
    if i > 0 {
      out = out + sep
    }
    out = out + parts[i]
  }
  out
}

///| A table of named numeric columns.
pub struct DynamicFrame {
  columns : Array[String]
  rows : Array[Array[Double]]
}

///| The column names.
pub fn DynamicFrame::columns(self : DynamicFrame) -> Array[String] {
  self.columns.copy()
}

///| The number of rows.
pub fn DynamicFrame::n_rows(self : DynamicFrame) -> Int {
  self.rows.length()
}

///| The values, row oriented.
pub fn DynamicFrame::to_matrix(self : DynamicFrame) -> Array[Array[Double]] {
  self.rows.copy()
}

///| The result of a transformation.
///
///| The Python implementation returns a data frame when `return_df` is true
///| and the tuple `(X, Xlags)` otherwise.
pub enum DynamicDataOutput {
  Frame(DynamicFrame)
  Arrays(Array[Array[Double]], Array[Array[Double]])
}

///| Format a time series for the structure learning algorithms of the
///| `DYNOTEARS` paper.
///
///| Example of utilisation:
///| ```
///| let ddt = DynamicDataTransformer::new(p=3).fit_transform(time_series)
///| ```
pub struct DynamicDataTransformer {
  p : Int
  columns : Array[String]?
  return_df : Bool
}

///| Initialise the transformer.
///
///| `p` is the number of past interactions the model may create: the state of
///| a variable at time `t` is affected by the variables at the time stamp and
///| by the variables at `t-1`, `t-2`, ... `t-p`.
pub fn DynamicDataTransformer::new(p : Int) -> DynamicDataTransformer {
  { p, columns: None, return_df: true }
}

///| The number of past interactions.
pub fn DynamicDataTransformer::p(self : DynamicDataTransformer) -> Int {
  self.p
}

///| Fit the time series.
///
///| This memorises the column names and the column positions, and whether a
///| frame or a tuple of arrays should be returned by `transform`.
pub fn DynamicDataTransformer::fit(
  self : DynamicDataTransformer,
  time_series : Array[TimeSeries],
  return_df? : Bool = true,
) -> Result[DynamicDataTransformer, String] {
  if self.p < 0 {
    return Err("p must be non-negative")
  }
  match check_input(time_series, self.columns) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let columns = time_series[0].columns.copy()
  Ok({ p: self.p, columns: Some(columns), return_df })
}

///| Apply the transformation to format the time series properly.
///
///| When `return_df` is true the result holds a frame whose columns are
///| `{var}_lag0`, `{var}_lag1`, ... `{var}_lag{p}`, where `lag0` denotes the
///| current state of a variable and `lagk` its state `k` time stamps in the
///| past. Otherwise the result holds the two arrays `X` and `Xlags`.
pub fn DynamicDataTransformer::transform(
  self : DynamicDataTransformer,
  time_series : Array[TimeSeries],
) -> Result[DynamicDataOutput, String] {
  if self.p < 0 {
    return Err("p must be non-negative")
  }
  let columns = match self.columns {
    Some(c) => c
    None =>
      return Err(
        "This DynamicDataTransformer is not fitted yet. Call `fit` before using this method",
      )
  }
  match check_input(time_series, self.columns) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let selected = Array(capacity=time_series.length())
  for t in time_series {
    selected.push(select_columns(t, columns))
  }
  let realisations = cut_on_discontinuity_points(selected)
  let (x, xlags) = convert_realisations(realisations, self.p)
  if self.return_df {
    Ok(DynamicDataOutput::Frame(concat_lags(x, xlags, columns, self.p)))
  } else {
    Ok(DynamicDataOutput::Arrays(x, xlags))
  }
}

///| Fit the time series and apply the transformation.
pub fn DynamicDataTransformer::fit_transform(
  self : DynamicDataTransformer,
  time_series : Array[TimeSeries],
  return_df? : Bool = true,
) -> Result[DynamicDataOutput, String] {
  match self.fit(time_series, return_df=return_df) {
    Ok(fitted) => fitted.transform(time_series)
    Err(e) => Err(e)
  }
}

///| Check that the input of the transformation is valid.
///
///| Raises an error when the list of time series is empty, when a time series
///| holds non numeric columns, when the time series do not have the same
///| columns and types, when the time index is not in increasing order, when
///| the time index is not an integer, or when a fitted column is missing.
fn check_input(
  time_series : Array[TimeSeries],
  columns : Array[String]?,
) -> Result[Unit, String] {
  if time_series.length() == 0 {
    return Err(
      "Provided empty list of time_series. At least one DataFrame must be provided",
    )
  }
  let first = time_series[0]
  for t in time_series {
    let non_numeric = non_numeric_columns(t)
    if non_numeric.length() > 0 {
      return Err(
        "All columns must have numeric data. Consider mapping the following columns to int: " +
        format_string_list(non_numeric),
      )
    }
    if !same_columns_and_types(first, t) {
      return Err("All inputs must have the same columns and same types")
    }
    if !index_is_sorted(t.index) {
      return Err("Index for dataframe must be provided in increasing order")
    }
    if !index_is_integer(t.index) {
      return Err("Index must be integers")
    }
    match columns {
      Some(cols) => {
        let missing = missing_columns(cols, t)
        if missing.length() > 0 {
          return Err(
            "We should provide all necessary columns in the time series. Columns not provided: " +
            format_string_list(missing),
          )
        }
      }
      None => ()
    }
  }
  Ok(())
}

///| The position of a name in a list, or `-1` when it is absent.
fn index_of(items : Array[String], name : String) -> Int {
  for i = 0; i < items.length(); i = i + 1 {
    if items[i] == name {
      return i
    }
  }
  -1
}

///| The time series with the columns of `wanted`, in that order.
fn select_columns(t : TimeSeries, wanted : Array[String]) -> TimeSeries {
  let columns = Array(capacity=wanted.length())
  let dtypes = Array(capacity=wanted.length())
  let values = Array(capacity=t.values.length())
  for row in t.values {
    let out = Array(capacity=wanted.length())
    for c in wanted {
      let idx = index_of(t.columns, c)
      if idx < 0 {
        out.push(0.0)
        dtypes.push("float")
      } else {
        out.push(row.get(idx).unwrap_or(0.0))
        dtypes.push(t.dtypes.get(idx).unwrap_or("float"))
      }
    }
    values.push(out)
  }
  for c in wanted {
    columns.push(c)
  }
  { index: t.index, columns, values, dtypes }
}

///| Cut the time series on the points of discontinuity.
///
///| A discontinuity is a gap in the time index. Every piece of the time
///| series becomes a realisation of the same process.
fn cut_on_discontinuity_points(
  time_series : Array[TimeSeries],
) -> Array[Array[Array[Double]]] {
  let out = Array(capacity=0)
  for t in time_series {
    let index = index_values(t.index)
    let cutting_points = Array(capacity=0)
    cutting_points.push(0)
    for i = 1; i < index.length(); i = i + 1 {
      if index[i] - index[i - 1] > 1.0 {
        cutting_points.push(i)
      }
    }
    cutting_points.push(index.length())
    for k = 0; k + 1 < cutting_points.length(); k = k + 1 {
      let start = cutting_points[k]
      let end = cutting_points[k + 1]
      out.push(slice_rows(t.values, start, end))
    }
  }
  out
}

///| The rows `start .. end` of the values.
fn slice_rows(
  values : Array[Array[Double]],
  start : Int,
  end : Int,
) -> Array[Array[Double]] {
  let out = Array(capacity=0)
  let mut i = start
  while i < end && i < values.length() {
    out.push(values[i])
    i = i + 1
  }
  out
}

///| Convert the realisations of a time series into the format the
///| `DYNOTEARS` algorithm expects.
///
///| `X` holds the current state of every variable, `Xlags` the concatenated
///| lagged states `[X(t-1) | X(t-2) | ... | X(t-p)]`.
fn convert_realisations(
  realisations : Array[Array[Array[Double]]],
  p : Int,
) -> (Array[Array[Double]], Array[Array[Double]]) {
  let x = Array(capacity=0)
  let xlags = Array(capacity=0)
  for realisation in realisations {
    let rows = realisation.length()
    let cols = if rows == 0 { 0 } else { realisation[0].length() }
    // The current state of the variables.
    let mut i = p
    while i < rows {
      x.push(realisation[i])
      i = i + 1
    }
    // The lagged states of the variables.
    let mut r = 0
    while r < rows - p {
      let row = Array(capacity=cols * p)
      for lag = 0; lag < p; lag = lag + 1 {
        let source = p - lag - 1 + r
        for c = 0; c < cols; c = c + 1 {
          row.push(realisation[source][c])
        }
      }
      xlags.push(row)
      r = r + 1
    }
  }
  (x, xlags)
}

///| Concatenate the current state and the lagged states into a single frame.
fn concat_lags(
  x : Array[Array[Double]],
  xlags : Array[Array[Double]],
  columns : Array[String],
  p : Int,
) -> DynamicFrame {
  let names = Array(capacity=0)
  for c in columns {
    names.push(c + "_lag0")
  }
  for lag = 1; lag <= p; lag = lag + 1 {
    for c in columns {
      names.push(c + "_lag" + lag.to_string())
    }
  }
  let rows = Array(capacity=x.length())
  for i = 0; i < x.length(); i = i + 1 {
    let row = Array(capacity=0)
    for v in x[i] {
      row.push(v)
    }
    if i < xlags.length() {
      for v in xlags[i] {
        row.push(v)
      }
    }
    rows.push(row)
  }
  { columns: names, rows }
}
