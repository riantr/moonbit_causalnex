///| A named, one dimensional column of `Value`s — the MoonBit counterpart of
///| a pandas `Series`.
pub struct Series {
  values : Array[Value]
  name : String
}

///| Create a series from raw values.
pub fn Series::new(values : Array[Value]) -> Series {
  { values, name: "" }
}

///| Create a series from raw values with a name.
pub fn Series::named(name : String, values : Array[Value]) -> Series {
  { values, name }
}

///| Number of elements.
pub fn Series::len(self : Series) -> Int {
  self.values.length()
}

///| Element at `i`.
pub fn Series::get(self : Series, i : Int) -> Value {
  self.values[i]
}

///| Set element at `i`.
pub fn Series::set(self : Series, i : Int, v : Value) -> Unit {
  self.values[i] = v
}

///| Copy of the underlying values.
pub fn Series::to_values(self : Series) -> Array[Value] {
  self.values.copy()
}

///| Copy of the series, including its name.
pub fn Series::copy(self : Series) -> Series {
  { values: self.values.copy(), name: self.name }
}

///| True when every element is numeric.
pub fn Series::is_numeric(self : Series) -> Bool {
  for v in self.values {
    if !v.is_numeric() {
      return false
    }
  }
  true
}

///| True when the series holds only booleans.
pub fn Series::is_bool(self : Series) -> Bool {
  for v in self.values {
    if !v.is_bool() {
      return false
    }
  }
  true
}

///| Convert to a dense array of doubles, replacing non-numeric entries with 0.
pub fn Series::to_float_array(self : Series) -> Array[Double] {
  let out = @util.filled(self.values.length(), 0.0)
  for i = 0; i < self.values.length(); i = i + 1 {
    out[i] = self.values[i].as_float()
  }
  out
}

///| Convert to a dense array of ints, replacing non-numeric entries with 0.
pub fn Series::to_int_array(self : Series) -> Array[Int] {
  let out = @util.filled(self.values.length(), 0)
  for i = 0; i < self.values.length(); i = i + 1 {
    out[i] = self.values[i].as_int()
  }
  out
}

///| Distinct values, in order of first appearance (like `pandas.unique`).
pub fn Series::unique(self : Series) -> Array[Value] {
  let seen = Map([], capacity=0)
  let out = Array(capacity=0)
  for v in self.values {
    let k = v.key()
    if !seen.contains(k) {
      seen.set(k, true)
      out.push(v)
    }
  }
  out
}

///| Distinct values sorted with the total `Value` order.
pub fn Series::unique_sorted(self : Series) -> Array[Value] {
  let u = self.unique()
  u.sort_by(fn(a, b) -> Int { a.compare(b) })
  u
}

///| Count occurrences of each distinct value, sorted by descending count and
///| then by value order (like `pandas.Series.value_counts`).
pub fn Series::value_counts(self : Series) -> Array[(Value, Int)] {
  let counts = Map([], capacity=0)
  let order = Array(capacity=0)
  for v in self.values {
    let k = v.key()
    match counts.get(k) {
      Some(n) => counts.set(k, n + 1)
      None => {
        counts.set(k, 1)
        order.push(v)
      }
    }
  }
  let out = Array(capacity=0)
  for v in order {
    out.push((v, counts.get(v.key()).unwrap_or(0)))
  }
  out.sort_by(fn(a, b) -> Int {
    if a.1 != b.1 {
      if a.1 > b.1 { -1 } else { 1 }
    } else {
      a.0.compare(b.0)
    }
  })
  out
}

///| Element-wise mapping.
pub fn Series::map_values(self : Series, f : (Value) -> Value) -> Series {
  let out = @util.filled(self.values.length(), Value::Null)
  for i = 0; i < self.values.length(); i = i + 1 {
    out[i] = f(self.values[i])
  }
  { values: out, name: self.name }
}

///| Keep only the elements whose mask entry is true.
pub fn Series::filter(self : Series, mask : Array[Bool]) -> Series {
  let out = Array(capacity=0)
  for i = 0; i < self.values.length(); i = i + 1 {
    if mask[i] {
      out.push(self.values[i])
    }
  }
  { values: out, name: self.name }
}

///| Sort the values with the total `Value` order.
pub fn Series::sort_values(self : Series) -> Series {
  let out = self.values.copy()
  out.sort_by(fn(a, b) -> Int { a.compare(b) })
  { values: out, name: self.name }
}

///| Structural equality of two series.
pub fn Series::equals(self : Series, other : Series) -> Bool {
  if self.values.length() != other.values.length() {
    return false
  }
  for i = 0; i < self.values.length(); i = i + 1 {
    if !self.values[i].equal(other.values[i]) {
      return false
    }
  }
  true
}

///| Render the series as a list of Python-like reprs.
pub fn Series::to_repr_list(self : Series) -> Array[String] {
  let out = Array(capacity=0)
  for v in self.values {
    out.push(v.to_repr())
  }
  out
}
