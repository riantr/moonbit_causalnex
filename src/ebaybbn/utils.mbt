///| Some useful helper functions of the Bayesian Belief Network framework.

///| Compare two strings the way Python does: character by character.
///
///| MoonBit compares strings in shortlex order (the shorter string comes
///| first), Python compares them lexicographically. The two only differ for
///| strings of different length.
pub fn compare_strings(a : String, b : String) -> Int {
  a.lexical_compare(b)
}

///| Sort the strings of an array the way Python does.
pub fn sort_strings(values : Array[String]) -> Unit {
  values.sort_by(fn(a, b) -> Int { compare_strings(a, b) })
}

///| The argument names of a factor.
///
///| The Python original inspects the callable; the MoonBit port keeps the
///| argument names on the factor itself.
pub fn get_args(factor : Factor) -> Array[String] {
  factor.args.copy()
}

///| A handy short key for truth table lookups.
///
///| `[true, false]` becomes `"tf"`, `["A", "B"]` becomes `"ab"`. This mirrors
///| the Python helper, which uses the first character of the lower cased
///| string representation of every argument.
pub fn make_key(args : Array[@data.Value]) -> String {
  let buf = StringBuilder()
  for a in args {
    buf.write_string(key_char(a))
  }
  buf.to_string()
}

///| A handy short key for truth table lookups, rejecting values that have no
///| canonical representation.
///
///| The Python original raises `ValueError("Unexpected type")` for objects
///| that are not plain scalars. MoonBit values are a closed enumeration, so
///| `Null` is the only value without a canonical scalar representation and it
///| is rejected here.
pub fn make_key_checked(args : Array[@data.Value]) -> Result[String, BbnError] {
  for a in args {
    if a.is_null() {
      return Err(UnexpectedType("Unexpected type"))
    }
  }
  Ok(make_key(args))
}

///| The first character of the lower cased representation of a value.
fn key_char(a : @data.Value) -> String {
  match a {
    @data.Value::Bool(b) => if b { "t" } else { "f" }
    @data.Value::Str(s) => first_char(s.to_lower())
    @data.Value::Int(i) => first_char(i.to_string())
    @data.Value::Int64(i) => first_char(i.to_string())
    @data.Value::Float(f) => first_char(f.to_string())
    @data.Value::Null => "n"
  }
}

///| The first character of a string, or the empty string.
fn first_char(s : String) -> String {
  match s.get_char(0) {
    Some(c) => c.to_string()
    None => ""
  }
}

///| The factor that introduces each variable, in introduction order.
///
///| A factor introduces the single argument that no other factor has
///| introduced yet.
pub fn get_original_factors_ordered(
  factors : Array[Factor],
) -> Array[(String, Int)] {
  let introduced = Array(capacity=0)
  let mut progress = true
  while introduced.length() < factors.length() && progress {
    progress = false
    for i = 0; i < factors.length(); i = i + 1 {
      let unaccounted = Array(capacity=0)
      for a in factors[i].args {
        if lookup_introduced(introduced, a) is None {
          unaccounted.push(a)
        }
      }
      if unaccounted.length() == 1 {
        introduced.push((unaccounted[0], i))
        progress = true
      }
    }
  }
  introduced
}

///| The factor that introduces each variable.
pub fn get_original_factors(factors : Array[Factor]) -> Map[String, Factor] {
  let out = Map([], capacity=0)
  for entry in get_original_factors_ordered(factors) {
    out.set(entry.0, factors[entry.1])
  }
  out
}

///| The index of the factor introducing `name`, if any.
pub fn lookup_introduced(
  introduced : Array[(String, Int)],
  name : String,
) -> Int? {
  for entry in introduced {
    if entry.0 == name {
      return Some(entry.1)
    }
  }
  None
}
