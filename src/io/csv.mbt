// CSV interchange: turn CSV text into a data frame and back again.
//
// The port keeps every data frame in memory, so this package only has to
// deal with the text format: a header line with the column names, then one
// line per record.

///| The errors raised by the interchange helpers.
///
/// The type is a `suberror` because MoonBit only lets a subtype of `Error`
/// be raised; the variants are the ones the interface promises.
pub(all) suberror IoError {
  IoFailure(String)
  FormatError(String)
}

///| The message of the error.
pub impl Show for IoError with fn output(self, logger) {
  match self {
    IoFailure(message) => logger.write_string(message)
    FormatError(message) => logger.write_string(message)
  }
}

///| The message of the error, as a regular method.
pub extend IoError with Show::{to_string, output}

///| Parse CSV text into a data frame. The first line holds the column names.
pub fn parse_csv(text : String) -> @data.DataFrame raise IoError {
  let records = split_csv_records(strip_bom(text))
  if records.length() == 0 {
    return @data.DataFrame::new()
  }
  let header = records[0]
  let rows : Array[Array[@data.Value]] = []
  for i = 1; i < records.length(); i = i + 1 {
    let record = records[i]
    let values : Array[@data.Value] = []
    for j = 0; j < record.length(); j = j + 1 {
      values.push(infer_value(record[j]))
    }
    rows.push(values)
  }
  @data.DataFrame::from_records(rows, header)
}

///| Render a data frame as CSV text.
pub fn render_csv(df : @data.DataFrame) -> String {
  let columns = df.columns()
  if columns.length() == 0 {
    return ""
  }
  let out = StringBuilder()
  for i = 0; i < columns.length(); i = i + 1 {
    if i > 0 {
      out.write_string(",")
    }
    out.write_string(quote_field(columns[i]))
  }
  out.write_string("\n")
  for r = 0; r < df.n_rows(); r = r + 1 {
    let row = df.row(r)
    for c = 0; c < columns.length(); c = c + 1 {
      if c > 0 {
        out.write_string(",")
      }
      out.write_string(quote_field(render_value(row[c])))
    }
    out.write_string("\n")
  }
  out.to_string()
}

///| Read a CSV file into a data frame.
pub fn read_csv(path : String) -> @data.DataFrame raise IoError {
  let text = @fs.read_file_to_string(path) catch {
    e => raise IoError::IoFailure(fs_error_message(e))
  }
  parse_csv(text)
}

///| Write a data frame to a CSV file.
pub fn write_csv(path : String, df : @data.DataFrame) -> Unit raise IoError {
  let text = render_csv(df)
  @fs.write_string_to_file(path, text) catch {
    e => raise IoError::IoFailure(fs_error_message(e))
  }
}

///| The message of an `x/fs` error.
fn fs_error_message(e : @fs.IOError) -> String {
  match e {
    @fs.IOError(message) => message
  }
}

///| Drop the byte order mark that some tools put in front of a CSV file.
fn strip_bom(text : String) -> String {
  let units = text.code_units()
  if units.length() > 0 && units[0] == 0xFEFF {
    return text[1:].to_owned()
  }
  text
}

///| Split CSV text into the records it holds, one list of raw fields per
///| record.
///
/// A field may be wrapped in double quotes; inside a quoted field a doubled
/// double quote is a literal double quote and the field may hold commas and
/// newlines. A quoted field that is followed by anything else is malformed.
fn split_csv_records(text : String) -> Array[Array[String]] raise IoError {
  let chars = text.to_array()
  let n = chars.length()
  let records : Array[Array[String]] = []
  let mut i = 0
  while i < n {
    let record : Array[String] = []
    let mut done = false
    while !done {
      let field = StringBuilder()
      if chars[i] == '"' {
        i = i + 1
        let mut closed = false
        while i < n {
          let c = chars[i]
          if c == '"' {
            if i + 1 < n && chars[i + 1] == '"' {
              field.write_char('"')
              i = i + 2
            } else {
              i = i + 1
              closed = true
              break
            }
          } else {
            field.write_char(c)
            i = i + 1
          }
        }
        if !closed {
          raise IoError::FormatError("the CSV text ends inside a quoted field")
        }
        if i < n && chars[i] != ',' && chars[i] != '\n' {
          raise IoError::FormatError(
            "a quoted field must be followed by a comma or the end of the line",
          )
        }
      } else {
        while i < n && chars[i] != ',' && chars[i] != '\n' {
          field.write_char(chars[i])
          i = i + 1
        }
      }
      record.push(field.to_string())
      if i >= n {
        done = true
      } else if chars[i] == ',' {
        i = i + 1
        if i >= n {
          record.push("")
          done = true
        }
      } else {
        i = i + 1
        done = true
      }
    }
    records.push(record)
  }
  records
}

///| The type of a cell: null, bool, int, float or text.
///
/// The empty text is a null, `true` and `false` are booleans whatever their
/// case, a literal with a dot or an exponent is a float and a literal with
/// only digits is an int. Everything else stays text.
fn infer_value(text : String) -> @data.Value raise IoError {
  if text.is_empty() {
    return @data.Value::Null
  }
  let lowered = text.to_lower()
  if lowered == "true" {
    return @data.Value::Bool(true)
  }
  if lowered == "false" {
    return @data.Value::Bool(false)
  }
  let chars = text.to_array()
  let n = chars.length()
  let mut i = 0
  let mut negative = false
  if chars[0] == '-' {
    negative = true
    i = 1
  }
  let int_start = i
  while i < n && is_digit(chars[i]) {
    i = i + 1
  }
  let int_len = i - int_start
  if int_len == 0 {
    return @data.Value::Str(text)
  }
  let mut frac_start = i
  let mut frac_len = 0
  let mut has_dot = false
  if i < n && chars[i] == '.' {
    has_dot = true
    i = i + 1
    frac_start = i
    while i < n && is_digit(chars[i]) {
      i = i + 1
    }
    frac_len = i - frac_start
  }
  let mut exponent_start = i
  let mut has_exponent = false
  if i < n && (chars[i] == 'e' || chars[i] == 'E') {
    exponent_start = i
    i = i + 1
    if i < n && (chars[i] == '+' || chars[i] == '-') {
      i = i + 1
    }
    let digits_start = i
    while i < n && is_digit(chars[i]) {
      i = i + 1
    }
    if i == digits_start {
      return @data.Value::Str(text)
    }
    has_exponent = true
  }
  if i != n {
    return @data.Value::Str(text)
  }
  if !has_dot && !has_exponent {
    let mut value = 0
    let mut k = int_start
    while k < int_start + int_len {
      value = value * 10 + (chars[k].to_int() - 48)
      k = k + 1
    }
    return @data.Value::Int(if negative { -value } else { value })
  }
  let number = parse_float(
    chars,
    negative,
    int_start,
    int_len,
    frac_start,
    frac_len,
    exponent_start,
    i,
  )
  @data.Value::Float(number)
}

///| True when the character is a decimal digit.
fn is_digit(c : Char) -> Bool {
  match c {
    '0'..='9' => true
    _ => false
  }
}

///| Convert a float literal into a double.
///
/// The literal is normalised into a JSON number and handed to the JSON
/// lexer, which rounds it the same way Python's `float()` does.
fn parse_float(
  chars : Array[Char],
  negative : Bool,
  int_start : Int,
  int_len : Int,
  frac_start : Int,
  frac_len : Int,
  exponent_start : Int,
  exponent_end : Int,
) -> Double raise IoError {
  let out = StringBuilder()
  if negative {
    out.write_string("-")
  }
  // The integer part without its leading zeros, as JSON wants it.
  let mut first = int_start
  while first < int_start + int_len && chars[first] == '0' {
    first = first + 1
  }
  if first == int_start + int_len {
    out.write_string("0")
  } else {
    let mut k = first
    while k < int_start + int_len {
      out.write_char(chars[k])
      k = k + 1
    }
  }
  out.write_string(".")
  if frac_len == 0 {
    out.write_string("0")
  } else {
    let mut k = frac_start
    while k < frac_start + frac_len {
      out.write_char(chars[k])
      k = k + 1
    }
  }
  if exponent_end > exponent_start {
    for k in exponent_start..<exponent_end {
      out.write_char(chars[k])
    }
  }
  let json = @json.parse(out.to_string().to_string_view()) catch {
    _ => raise IoError::FormatError("the number " + out.to_string() + " is malformed")
  }
  match json {
    Json::Number(value, ..) => value
    _ => raise IoError::FormatError("the number " + out.to_string() + " is malformed")
  }
}

///| The text of a cell, as the CSV format writes it.
fn render_value(value : @data.Value) -> String {
  match value {
    @data.Value::Null => ""
    @data.Value::Str(text) => text
    @data.Value::Float(number) => render_float(number)
    @data.Value::Bool(_) => value.to_repr()
    @data.Value::Int(_) => value.to_repr()
    @data.Value::Int64(_) => value.to_repr()
  }
}

///| The text of a float.
///
/// A float always carries a decimal point or an exponent, so that reading the
/// text back gives a float again and not an int.
fn render_float(number : Double) -> String {
  let text = number.to_string()
  if text.contains_char('.') || text.contains_char('e') || text.contains_char('E') {
    return text
  }
  text + ".0"
}

///| Quote a field when it holds a character that would break the format.
fn quote_field(text : String) -> String {
  if !needs_quoting(text) {
    return text
  }
  let out = StringBuilder()
  out.write_string("\"")
  for c in text {
    if c == '"' {
      out.write_string("\"\"")
    } else {
      out.write_char(c)
    }
  }
  out.write_string("\"")
  out.to_string()
}

///| True when a field has to be wrapped in double quotes.
fn needs_quoting(text : String) -> Bool {
  if text.is_empty() {
    return false
  }
  let chars = text.to_array()
  if chars[0] == ' ' || chars[chars.length() - 1] == ' ' {
    return true
  }
  for c in text {
    if c == ',' || c == '"' || c == '\n' {
      return true
    }
  }
  false
}
