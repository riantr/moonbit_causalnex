///| The base class of the advanced discretisation methods, the port of
///| `causalnex/discretiser/abstract_discretiser.py`.
///
/// The Python class holds the thresholds it learned per feature and the names
/// of the features it discretises, and it turns a column into bins with
/// `numpy.digitize`. A column without learned thresholds is left unchanged.

///| The result of a `transform` call: the discretised columns and the
///| warnings the Python implementation logs.
pub struct TransformResult {
  values : Array[Array[Double]]
  warnings : Array[String]
}

///| The discretised columns.
pub fn TransformResult::values(self : TransformResult) -> Array[Array[Double]] {
  self.values
}

///| The warnings of the transformation.
pub fn TransformResult::warnings(self : TransformResult) -> Array[String] {
  self.warnings
}

///| Discretise the columns of `data` with the learned thresholds.
///
/// The columns are named by `col_names`, one name per column. A column
/// without learned thresholds is returned unchanged; when its name is not one
/// of the `feat_names` the Python implementation logs a warning, which is
/// returned here.
pub fn transform_columns(
  map_thresholds : Map[String, Array[Double]],
  feat_names : Array[String],
  col_names : Array[String],
  data : Array[Array[Double]],
) -> TransformResult {
  let warnings = Array(capacity=0)
  let out = Array(capacity=data.length())
  for i = 0; i < data.length(); i = i + 1 {
    let name = if i < col_names.length() { col_names[i] } else { "" }
    let values = data[i]
    let transformed = match map_thresholds.get(name) {
      Some(split_points) => digitize_double(values, split_points)
      None => {
        if !feat_names.contains(name) {
          warnings.push(name + " is not in feat_names. The column is left unchanged")
        }
        values
      }
    }
    out.push(transformed)
  }
  TransformResult::{ values: out, warnings }
}

///| The abstract base class of the supervised discretisation methods.
///
/// The Python class cannot be used directly: its `fit` and its
/// `fit_transform` raise a `NotImplementedError`. The port returns the same
/// messages as an error instead.
pub struct AbstractSupervisedDiscretiserMethod {
  map_thresholds : Map[String, Array[Double]]
  feat_names : Array[String]
}

///| Create the abstract method.
pub fn AbstractSupervisedDiscretiserMethod::new(
) -> AbstractSupervisedDiscretiserMethod {
  { map_thresholds: Map([], capacity=0), feat_names: [] }
}

///| The thresholds that were learned for every feature.
pub fn AbstractSupervisedDiscretiserMethod::map_thresholds(
  self : AbstractSupervisedDiscretiserMethod,
) -> Map[String, Array[Double]] {
  self.map_thresholds
}

///| The names of the features that are discretised.
pub fn AbstractSupervisedDiscretiserMethod::feat_names(
  self : AbstractSupervisedDiscretiserMethod,
) -> Array[String] {
  self.feat_names
}

///| The abstract `fit` of the Python base class.
pub fn AbstractSupervisedDiscretiserMethod::fit(
  self : AbstractSupervisedDiscretiserMethod,
  _feat_names : Array[String],
  _data : Array[Array[Double]],
  _target : Array[Double],
  _target_continuous : Bool,
) -> Result[AbstractSupervisedDiscretiserMethod, String] {
  let _ = self
  Err("The method is not implemented")
}

///| The abstract `fit_transform` of the Python base class.
pub fn AbstractSupervisedDiscretiserMethod::fit_transform(
  self : AbstractSupervisedDiscretiserMethod,
  _feat_names : Array[String],
  _data : Array[Array[Double]],
  _target : Array[Double],
  _target_continuous : Bool,
) -> Result[Array[Array[Double]], String] {
  let _ = self
  Err(
    "fit_transform is not implemented. Please use .fit() and .transform() separately",
  )
}

///| Discretise the columns of `data`.
pub fn AbstractSupervisedDiscretiserMethod::transform(
  self : AbstractSupervisedDiscretiserMethod,
  col_names : Array[String],
  data : Array[Array[Double]],
) -> TransformResult {
  transform_columns(self.map_thresholds, self.feat_names, col_names, data)
}
