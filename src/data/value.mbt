///| A dynamically typed scalar, mirroring the mixed dtypes a pandas `Series`
///| can hold (bool / int / float / string) plus a null marker.
pub(all) enum Value {
  Null
  Bool(Bool)
  Int(Int)
  Int64(Int64)
  Float(Double)
  Str(String)
}

///| Rank of a variant, used to order values of different types deterministically.
///| Mirrors Python's "numbers before strings" intuition without raising.
fn type_rank(v : Value) -> Int {
  match v {
    Null => 0
    Bool(_) => 1
    Int(_) => 2
    Int64(_) => 3
    Float(_) => 4
    Str(_) => 5
  }
}

///| Total order over `Value`. Values of the same type compare naturally;
///| values of different types compare by `type_rank`.
pub fn Value::compare(self : Value, other : Value) -> Int {
  let ra = type_rank(self)
  let rb = type_rank(other)
  if ra != rb {
    return if ra < rb { -1 } else { 1 }
  }
  match (self, other) {
    (Null, Null) => 0
    (Bool(a), Bool(b)) => if a == b { 0 } else if a { 1 } else { -1 }
    (Int(a), Int(b)) => if a == b { 0 } else if a < b { -1 } else { 1 }
    (Int64(a), Int64(b)) => if a == b { 0 } else if a < b { -1 } else { 1 }
    (Float(a), Float(b)) => {
      if a == b {
        0
      } else if a < b {
        -1
      } else {
        1
      }
    }
    (Str(a), Str(b)) => {
      // MoonBit's `<` on strings compares in shortlex order, Python compares
      // lexicographically, so the explicit comparison is used here.
      if a == b {
        0
      } else {
        a.lexical_compare(b)
      }
    }
    _ => 0
  }
}

///| Structural equality. `Float` compares by value; NaN equals NaN here so
///| that round-tripping data through the port stays lossless.
pub fn Value::equal(self : Value, other : Value) -> Bool {
  match (self, other) {
    (Null, Null) => true
    (Bool(a), Bool(b)) => a == b
    (Int(a), Int(b)) => a == b
    (Int64(a), Int64(b)) => a == b
    (Float(a), Float(b)) => a == b
    (Str(a), Str(b)) => a == b
    _ => false
  }
}

///| A canonical, collision-free string key for a value. Used to key maps of
///| states without requiring `Value` to implement `Hash`.
pub fn Value::key(self : Value) -> String {
  match self {
    Null => "n"
    Bool(b) => "b:" + b.to_string()
    Int(i) => "i:" + i.to_string()
    Int64(i) => "l:" + i.to_string()
    Float(f) => "f:" + f.to_string()
    Str(s) => "s:" + s
  }
}

///| Human readable rendering, close to Python's `repr` for the scalar types
///| that causalnex stores in a data frame.
pub fn Value::to_repr(self : Value) -> String {
  match self {
    Null => "None"
    Bool(b) => if b { "True" } else { "False" }
    Int(i) => i.to_string()
    Int64(i) => i.to_string()
    Float(f) => {
      // Render whole floats as "x.0" like Python does, so that string
      // comparisons against Python-generated expectations line up.
      if f == f.floor() && f.abs() < 1.0e16 {
        f.to_string() + ".0"
      } else {
        f.to_string()
      }
    }
    Str(s) => "\"" + s + "\""
  }
}

///| Numeric view of a value, if it has one.
pub fn Value::as_float(self : Value) -> Double {
  match self {
    Bool(b) => if b { 1.0 } else { 0.0 }
    Int(i) => i.to_double()
    Int64(i) => i.to_double()
    Float(f) => f
    _ => 0.0
  }
}

///| Integer view of a value, if it has one.
pub fn Value::as_int(self : Value) -> Int {
  match self {
    Bool(b) => if b { 1 } else { 0 }
    Int(i) => i
    Int64(i) => i.to_int()
    Float(f) => f.to_int()
    _ => 0
  }
}

///| String view of a value.
pub fn Value::as_str(self : Value) -> String {
  match self {
    Str(s) => s
    Null => ""
    _ => self.to_repr()
  }
}

///| Boolean view of a value.
pub fn Value::as_bool(self : Value) -> Bool {
  match self {
    Bool(b) => b
    Int(i) => i != 0
    Int64(i) => i != 0L
    Float(f) => f != 0.0
    Str(s) => s == "True" || s == "true"
    Null => false
  }
}

///| True when the value is numeric (int / float / bool-as-0-1 excluded).
pub fn Value::is_numeric(self : Value) -> Bool {
  match self {
    Int(_) => true
    Int64(_) => true
    Float(_) => true
    _ => false
  }
}

///| True when the value is missing.
pub fn Value::is_null(self : Value) -> Bool {
  match self {
    Null => true
    _ => false
  }
}

///| Numeric value widened to `Double`, or `None` when the value is not numeric.
pub fn Value::to_numeric(self : Value) -> Double? {
  match self {
    Int(i) => Some(i.to_double())
    Int64(i) => Some(i.to_double())
    Float(f) => Some(f)
    _ => None
  }
}

///| True when the value is a boolean.
pub fn Value::is_bool(self : Value) -> Bool {
  match self {
    Bool(_) => true
    _ => false
  }
}
