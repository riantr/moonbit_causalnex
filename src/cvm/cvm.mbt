// Categorical variable mapping.
//
// Port of `causalnex/structure/categorical_variable_mapper.py`.
//
// While the statistical dependencies are defined on the node level,
// categorical variables require an expansion to "one-hot" encoding for
// numeric analysis.

///| A schema maps a variable name to its declared data type. The array keeps
///| the insertion order of the original Python `dict`, which is what the
///| feature list ordering depends on.
pub type Schema = Array[(String, String)]

///| The data types a variable may declare in a schema.
pub fn permissible_types() -> Array[String] {
  ["binary", "categorical", "continuous", "count"]
}

///| The type that is expanded into one-hot features.
pub fn expandable_type() -> String {
  "categorical"
}

///| The order in which the per-type variable groups are laid out. It matches
///| the order of the feature list: binary, continuous, count, categorical.
fn type_order() -> Array[String] {
  ["binary", "continuous", "count", "categorical"]
}

///| Python's `needle in haystack` for strings, i.e. a substring test.
fn contains_substring(haystack : String, needle : String) -> Bool {
  haystack.contains(needle)
}

///| Python's `repr` of a list of strings.
fn repr_list(items : Array[String]) -> String {
  let parts = Array(capacity=items.length())
  for i in items {
    parts.push("'" + i + "'")
  }
  "[" + parts.join(", ") + "]"
}

const MISSING_CARDINALITY : String = "Missing cardinality for categorical variable, specify the data type as `categorical:3` for a 3-class categorical feature."

///| The cardinality declared by a `categorical:<n>` type string.
///
/// Mirrors `int(v.split(":")[1])`: the text after the first colon has to be a
/// non-empty run of digits.
fn parse_cardinality(v : String) -> Result[Int, String] {
  match v.find(":") {
    None => Err(MISSING_CARDINALITY)
    Some(colon) => {
      let rest = v[colon + 1:].to_owned()
      let head = match rest.find(":") {
        None => rest
        Some(c2) => rest[0:c2].to_owned()
      }
      if head.is_empty() {
        return Err(MISSING_CARDINALITY)
      }
      let mut acc = 0
      for ch in head.iter() {
        if ch < '0' || ch > '9' {
          return Err(MISSING_CARDINALITY)
        }
        acc = acc * 10 + (ch.to_int() - 48)
      }
      Ok(acc)
    }
  }
}

///| True when the type string carries a usable cardinality.
///
/// Mirrors the regular expression `^categorical:[1-9]+[0-9]*`: the colon has
/// to directly follow `categorical` and the first digit may not be zero.
fn has_valid_cardinality(v : String) -> Bool {
  let prefix = "categorical:"
  if !v.has_prefix(prefix) {
    return false
  }
  match v.get_char(prefix.length()) {
    Some(c) => c >= '1' && c <= '9'
    None => false
  }
}

///| Tracks the 1:m mapping between collapsed (variable) and expanded
///| (one-hot feature) columns.
pub struct VariableFeatureMapper {
  schema : Schema
  variable_type_dict : Map[String, Array[String]]
  feature_list : Array[String]
  fte_index_dict : Map[String, Int]
  var_indices_dict : Map[String, Array[Int]]
  cat_fte_var_dict : Array[(String, String)]
}

///| Build a mapper for a validated schema.
pub fn VariableFeatureMapper::new(
  schema : Schema,
) -> Result[VariableFeatureMapper, String] {
  let variable_type_dict = Map([], capacity=8)
  for t in type_order() {
    let vars = Array(capacity=0)
    for kv in schema {
      if contains_substring(kv.1, t) {
        vars.push(kv.0)
      }
    }
    variable_type_dict.set(t, vars)
  }

  // Split every categorical variable into its one-hot features.
  let cat_fte_var_dict = Array(capacity=0)
  for kv in schema {
    if contains_substring(kv.1, expandable_type()) {
      match parse_cardinality(kv.1) {
        Ok(card) => {
          for i in 0..<card {
            cat_fte_var_dict.push((kv.0 + "_" + i.to_string(), kv.0))
          }
        }
        Err(e) => return Err(e)
      }
    }
  }

  // Binary, continuous and count variables are features in their own right.
  let feature_list = Array(capacity=0)
  for t in ["binary", "continuous", "count"] {
    for v in variable_type_dict.get(t).unwrap_or([]) {
      feature_list.push(v)
    }
  }
  for f in cat_fte_var_dict {
    feature_list.push(f.0)
  }

  let fte_index_dict = Map([], capacity=feature_list.length())
  for i in 0..<feature_list.length() {
    fte_index_dict.set(feature_list[i], i)
  }

  // Map a variable to the indices of all of its (expanded) features.
  let var_indices_dict = Map([], capacity=feature_list.length())
  for t in ["continuous", "binary", "count"] {
    for v in variable_type_dict.get(t).unwrap_or([]) {
      var_indices_dict.set(v, [fte_index_dict.get(v).unwrap_or(0)])
    }
  }
  for v in variable_type_dict.get(expandable_type()).unwrap_or([]) {
    let indices = Array(capacity=0)
    for f in cat_fte_var_dict {
      if f.1 == v {
        indices.push(fte_index_dict.get(f.0).unwrap_or(0))
      }
    }
    var_indices_dict.set(v, indices)
  }

  Ok({
    schema,
    variable_type_dict,
    feature_list,
    fte_index_dict,
    var_indices_dict,
    cat_fte_var_dict,
  })
}

///| The schema the mapper was built from.
pub fn VariableFeatureMapper::schema(self : VariableFeatureMapper) -> Schema {
  self.schema
}

///| The per-type variable groups, keyed by data type.
pub fn VariableFeatureMapper::variable_type_dict(
  self : VariableFeatureMapper,
) -> Map[String, Array[String]] {
  self.variable_type_dict
}

///| All feature names, in column order.
pub fn VariableFeatureMapper::feature_list(
  self : VariableFeatureMapper,
) -> Array[String] {
  self.feature_list.copy()
}

///| The index of every feature, keyed by feature name.
pub fn VariableFeatureMapper::feature_index_dict(
  self : VariableFeatureMapper,
) -> Map[String, Int] {
  self.fte_index_dict
}

///| The feature indices of every variable, keyed by variable name.
pub fn VariableFeatureMapper::var_indices_dict(
  self : VariableFeatureMapper,
) -> Map[String, Array[Int]] {
  self.var_indices_dict
}

///| The one-hot feature to variable mapping, in order.
pub fn VariableFeatureMapper::cat_fte_var_dict(
  self : VariableFeatureMapper,
) -> Array[(String, String)] {
  self.cat_fte_var_dict.copy()
}

///| All variables/nodes.
pub fn VariableFeatureMapper::variable_list(
  self : VariableFeatureMapper,
) -> Array[String] {
  let out = Array(capacity=0)
  for t in type_order() {
    for v in self.variable_type_dict.get(t).unwrap_or([]) {
      out.push(v)
    }
  }
  out
}

///| All variables/nodes corresponding to the provided data type.
pub fn VariableFeatureMapper::get_var_of_type(
  self : VariableFeatureMapper,
  data_type : String,
) -> Result[Array[String], String] {
  match self.variable_type_dict.get(data_type) {
    Some(vars) => Ok(vars)
    None =>
      Err(
        "Unsupported variable type " +
        data_type +
        ", supported data types are: " +
        permissible_types().join(", "),
      )
  }
}

///| Whether the variable/node is of the provided data type.
pub fn VariableFeatureMapper::is_var_of_type(
  self : VariableFeatureMapper,
  variable : String,
  data_type : String,
) -> Result[Bool, String] {
  match self.get_var_of_type(data_type) {
    Ok(vars) => Ok(vars.contains(variable))
    Err(e) => Err(e)
  }
}

///| The indices of all categorical feature groups, one list per categorical
///| variable.
pub fn VariableFeatureMapper::get_categorical_indices(
  self : VariableFeatureMapper,
) -> Array[Array[Int]] {
  let out = Array(capacity=0)
  for v in self.variable_type_dict.get(expandable_type()).unwrap_or([]) {
    out.push(self.var_indices_dict.get(v).unwrap_or([]))
  }
  out
}

///| The indices of a variable. For binary, continuous and count variables
///| this is a list of length one, for categorical variables it holds every
///| one-hot column.
pub fn VariableFeatureMapper::get_indices(
  self : VariableFeatureMapper,
  variable : String,
) -> Result[Array[Int], String] {
  match self.var_indices_dict.get(variable) {
    Some(indices) => Ok(indices)
    None =>
      Err(
        "Provide a valid variable name, a set/list/Iterator of variable names. Other iterables are not supported.",
      )
  }
}

///| The indices of a list of variables, concatenated in order.
pub fn VariableFeatureMapper::get_indices_list(
  self : VariableFeatureMapper,
  vars : Array[String],
) -> Result[Array[Int], String] {
  let out = Array(capacity=0)
  for v in vars {
    match self.get_indices(v) {
      Ok(indices) => {
        for ix in indices {
          out.push(ix)
        }
      }
      Err(e) => return Err(e)
    }
  }
  Ok(out)
}

///| The index of a variable, squeezed out of its list.
///
/// Binary, continuous and count variables have a single index. Categorical
/// variables span several one-hot columns and therefore have no single
/// index; use `get_indices` for those.
pub fn VariableFeatureMapper::get_indices_squeeze(
  self : VariableFeatureMapper,
  variable : String,
) -> Result[Int, String] {
  if self.variable_type_dict.get(expandable_type()).unwrap_or([]).contains(variable) {
    return Err(
      "Categorical variable " +
      variable +
      " has no single index, use get_indices to get all of its feature indices.",
    )
  }
  match self.get_indices(variable) {
    Ok(indices) => {
      if indices.is_empty() {
        return Err(
          "Provide a valid variable name, a set/list/Iterator of variable names. Other iterables are not supported.",
        )
      }
      Ok(indices[0])
    }
    Err(e) => Err(e)
  }
}

///| The index of a feature.
pub fn VariableFeatureMapper::get_feature_index(
  self : VariableFeatureMapper,
  feature : String,
) -> Result[Int, String] {
  if self.variable_list().contains(feature) && !self.feature_list.contains(feature) {
    return Err(
      "Input is not a feature, use ``get_indices`` to get the indices associated for a variable/node.",
    )
  }
  match self.fte_index_dict.get(feature) {
    Some(ix) => Ok(ix)
    None => Err("Unknown feature " + feature + ".")
  }
}

///| All feature names.
pub fn VariableFeatureMapper::get_feature_names(
  self : VariableFeatureMapper,
) -> Array[String] {
  self.feature_list.copy()
}

///| The feature name(s) corresponding to a variable. Binary, continuous and
///| count variables are their own feature, categorical variables expand to
///| their one-hot column names.
pub fn VariableFeatureMapper::get_feature_names_of(
  self : VariableFeatureMapper,
  variable : String,
) -> Array[String] {
  if !self.variable_type_dict.get(expandable_type()).unwrap_or([]).contains(variable) {
    return [variable]
  }
  let out = Array(capacity=0)
  for f in self.cat_fte_var_dict {
    if f.1 == variable {
      out.push(f.0)
    }
  }
  out
}

///| The number of variables.
pub fn VariableFeatureMapper::n_variables(
  self : VariableFeatureMapper,
) -> Int {
  self.variable_list().length()
}

///| The number of features. When the schema only holds binary and
///| continuous variables this is equal to `n_variables`.
pub fn VariableFeatureMapper::n_features(self : VariableFeatureMapper) -> Int {
  self.feature_list.length()
}

///| Verifies the category type and uses the default data type for the
///| variables that are not specified.
///
/// Variables in the schema but not in the node list are ignored, the `nodes`
///| list is taken as the ground truth for the variables to process.
pub fn validate_schema(
  nodes : Array[String],
  default_type : String,
  schema : Schema,
) -> Result[Schema, String] {
  let perms = permissible_types()
  let has_type = fn(t : String) -> Bool { contains_substring(default_type, t) }
  if !perms.iter().any(has_type) {
    return Err(
      "Unknown default data type. Supported data types are " + perms.join(", "),
    )
  }

  let lookup = Map([], capacity=schema.length())
  for kv in schema {
    lookup.set(kv.0, kv.1)
  }

  // Add the default data type to the missing nodes.
  let out = Array(capacity=nodes.length())
  for n in nodes {
    out.push((n, lookup.get(n).unwrap_or(default_type)))
  }

  // Verify that the data type is supported.
  let unknown = Array(capacity=0)
  for kv in out {
    let known = perms.iter().any(fn(t) { contains_substring(kv.1, t) })
    if !known {
      unknown.push(kv.0)
    }
  }
  if unknown.length() > 0 {
    return Err(
      "Unknown data type for variable(s) " +
      repr_list(unknown) +
      ", Supported data types are " +
      perms.join(", "),
    )
  }

  let missing = Array(capacity=0)
  for kv in out {
    if contains_substring(kv.1, expandable_type()) && !has_valid_cardinality(kv.1) {
      missing.push(kv.0)
    }
  }
  if missing.length() > 0 {
    return Err(
      "Missing cardinality for categorical variable(s) " +
      repr_list(missing) +
      " For example, specify the data type as `categorical:3` for a 3-class categorical feature. Leading zeros are not allowed.",
    )
  }
  Ok(out)
}
