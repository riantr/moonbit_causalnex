///| The supervised discretisation methods, the port of
///| `causalnex/discretiser/discretiser_strategy.py`.
///
/// The methods learn the split thresholds of a feature from the data and
/// then turn the values of the feature into bins. A decision tree provides
/// the thresholds of the decision tree strategy, the MDLP algorithm the ones
/// of the MDLP strategy.

///| The mode of a `DecisionTreeSupervisedDiscretiserMethod`.
pub(all) enum DiscretiserMode {
  Single
  Multi
}

///| The name of a mode, the way the Python class spells it.
pub fn DiscretiserMode::name(self : DiscretiserMode) -> String {
  match self {
    Single => "single"
    Multi => "multi"
  }
}

///| The mode of a mode name, or `None` when the name is unknown.
pub fn DiscretiserMode::from_string(name : String) -> DiscretiserMode? {
  if name == "single" {
    Some(DiscretiserMode::Single)
  } else if name == "multi" {
    Some(DiscretiserMode::Multi)
  } else {
    None
  }
}

///| The class labels of a target, the way a classifier expects them.
fn int_labels(target : Array[Double]) -> Array[Int] {
  let out = Array(capacity=target.length())
  for v in target {
    out.push(v.to_int())
  }
  out
}

///| One column of a feature matrix.
///
/// The feature matrix of the discretiser is column major: `data[f]` holds the
/// values of the `f`-th feature. The decision tree of scikit-learn expects
/// the matrix the other way round, one row per sample, so the column is
/// transposed here.
fn single_column(data : Array[Array[Double]], f : Int) -> Array[Array[Double]] {
  let values = if f >= 0 && f < data.length() { data[f] } else { [] }
  let out = Array(capacity=values.length())
  for v in values {
    out.push([v])
  }
  out
}

///| The feature matrix in the row major layout scikit-learn expects.
fn to_rows(columns : Array[Array[Double]]) -> Array[Array[Double]] {
  let n_columns = columns.length()
  let n_rows = if n_columns == 0 { 0 } else { columns[0].length() }
  let out = Array(capacity=n_rows)
  for i in 0..<n_rows {
    let row = Array(capacity=n_columns)
    for j in 0..<n_columns {
      row.push(if i < columns[j].length() { columns[j][i] } else { 0.0 })
    }
    out.push(row)
  }
  out
}

///| The columns of a data frame, in the requested order.
fn columns_of(
  dataframe : @data.DataFrame,
  names : Array[String],
) -> Array[Array[Double]] {
  let out = Array(capacity=names.length())
  for name in names {
    let column = match dataframe.column(name) {
      Some(series) => series.to_float_array()
      None => []
    }
    out.push(column)
  }
  out
}

///| The target column of a data frame.
fn target_of(
  dataframe : @data.DataFrame,
  target : String,
) -> Result[Array[Double], String] {
  match dataframe.column(target) {
    Some(series) => Ok(series.to_float_array())
    None => Err("target column '" + target + "' is not in the dataframe")
  }
}

///| Discretise the features with the split thresholds of a decision tree.
///
/// In the `single` mode one decision tree is trained for every feature, in
/// the `multi` mode one decision tree is trained over all of them. The
/// thresholds of the tree become the split points of the features.
pub struct DecisionTreeSupervisedDiscretiserMethod {
  mode : DiscretiserMode
  split_unselected_feat : Bool
  tree_params : @dtree.TreeParams
  feat_names : Array[String]
  map_thresholds : Map[String, Array[Double]]
  warnings : Array[String]
}

///| The default parameters of the decision tree, the `{"max_depth": 2}` of the
///| Python implementation.
pub fn default_tree_params() -> @dtree.TreeParams {
  @dtree.TreeParams::new(Some(2), None, 2, 1, @dtree.Criterion::Gini)
}

///| Create the method, the port of the constructor of the Python class.
///
/// The mode is given by its name, so that an unknown mode is rejected the
/// way Python rejects it. The default arguments are the ones of the Python
/// class: the `single` mode, no split of the unselected features and a
/// decision tree of depth two.
pub fn DecisionTreeSupervisedDiscretiserMethod::new(
  mode? : String = "single",
  split_unselected_feat? : Bool = false,
  tree_params? : @dtree.TreeParams = default_tree_params(),
) -> Result[DecisionTreeSupervisedDiscretiserMethod, String] {
  let parsed = DiscretiserMode::from_string(mode)
  match parsed {
    Some(m) => {
      let created = {
        mode: m,
        split_unselected_feat,
        tree_params,
        feat_names: [],
        map_thresholds: Map([], capacity=0),
        warnings: [],
      }
      Ok(created)
    }
    None =>
      Err(
        "mode, `" + mode + "` is not valid, please choose in ['single', 'multi']",
      )
  }
}

///| The mode of the method.
pub fn DecisionTreeSupervisedDiscretiserMethod::mode(
  self : DecisionTreeSupervisedDiscretiserMethod,
) -> DiscretiserMode {
  self.mode
}

///| The parameters of the decision tree.
pub fn DecisionTreeSupervisedDiscretiserMethod::tree_params(
  self : DecisionTreeSupervisedDiscretiserMethod,
) -> @dtree.TreeParams {
  self.tree_params
}

///| The thresholds that were learned for every feature.
pub fn DecisionTreeSupervisedDiscretiserMethod::map_thresholds(
  self : DecisionTreeSupervisedDiscretiserMethod,
) -> Map[String, Array[Double]] {
  self.map_thresholds
}

///| The names of the features that are discretised.
pub fn DecisionTreeSupervisedDiscretiserMethod::feat_names(
  self : DecisionTreeSupervisedDiscretiserMethod,
) -> Array[String] {
  self.feat_names
}

///| The warnings of the last `fit`.
pub fn DecisionTreeSupervisedDiscretiserMethod::warnings(
  self : DecisionTreeSupervisedDiscretiserMethod,
) -> Array[String] {
  self.warnings
}

///| The thresholds of a single feature, learned by a tree of its own.
fn single_feature_thresholds(
  tree_params : @dtree.TreeParams,
  column : Array[Array[Double]],
  target : Array[Double],
  target_continuous : Bool,
) -> Array[Double] {
  if target_continuous {
    let model = @dtree.DecisionTreeRegressor::new(tree_params).fit(
      column,
      target,
    )
    @dtree.extract_thresholds_from_regressor(model, 1)[0]
  } else {
    let model = @dtree.DecisionTreeClassifier::new(tree_params).fit(
      column,
      int_labels(target),
    )
    @dtree.extract_thresholds_from_classifier(model, 1)[0]
  }
}

///| Learn the split thresholds from the data, the port of `fit`.
///
/// The `data` holds one column per feature, in the order of `feat_names`,
/// and the `target` holds the value of the target variable. A continuous
/// target is learned with a regressor, a discrete one with a classifier.
pub fn DecisionTreeSupervisedDiscretiserMethod::fit(
  self : DecisionTreeSupervisedDiscretiserMethod,
  feat_names : Array[String],
  data : Array[Array[Double]],
  target : Array[Double],
  target_continuous : Bool,
) -> Result[DecisionTreeSupervisedDiscretiserMethod, String] {
  let mut thresholds = Map([], capacity=feat_names.length())
  let warnings = Array(capacity=0)
  match self.mode {
    Single => {
      for f = 0; f < feat_names.length(); f = f + 1 {
        let points = single_feature_thresholds(
          self.tree_params,
          single_column(data, f),
          target,
          target_continuous,
        )
        thresholds.set(feat_names[f], points)
      }
    }
    Multi => {
      let rows = to_rows(data)
      let per_feature = if target_continuous {
        let model = @dtree.DecisionTreeRegressor::new(self.tree_params).fit(
          rows,
          target,
        )
        @dtree.extract_thresholds_from_regressor(model, feat_names.length())
      } else {
        let model = @dtree.DecisionTreeClassifier::new(self.tree_params).fit(
          rows,
          int_labels(target),
        )
        @dtree.extract_thresholds_from_classifier(model, feat_names.length())
      }
      for f = 0; f < feat_names.length(); f = f + 1 {
        thresholds.set(feat_names[f], per_feature[f])
      }
      if self.split_unselected_feat {
        // The features the tree did not select are discretised with a tree of
        // their own, as the Python implementation does.
        for f = 0; f < feat_names.length(); f = f + 1 {
          let points = match thresholds.get(feat_names[f]) {
            Some(p) => p
            None => []
          }
          if points.length() == 0 {
            let learned = single_feature_thresholds(
              self.tree_params,
              single_column(data, f),
              target,
              target_continuous,
            )
            thresholds.set(feat_names[f], learned)
          }
        }
      } else {
        // The features the tree did not select keep their raw values.
        let unselected = Array(capacity=0)
        for f = 0; f < feat_names.length(); f = f + 1 {
          let points = match thresholds.get(feat_names[f]) {
            Some(p) => p
            None => []
          }
          if points.length() == 0 {
            unselected.push(feat_names[f])
          }
        }
        let kept = Map([], capacity=feat_names.length())
        for f = 0; f < feat_names.length(); f = f + 1 {
          let points = match thresholds.get(feat_names[f]) {
            Some(p) => p
            None => []
          }
          if points.length() > 0 {
            kept.set(feat_names[f], points)
          }
        }
        thresholds = kept
        if unselected.length() > 0 {
          warnings.push(
            unselected.join(", ") +
            " not selected by the decision tree. No discretisation thresholds were " +
            "learned. Consider setting split_unselected_feat = True or discretise " +
            "them using single mode",
          )
        }
      }
    }
  }
  Ok({
    mode: self.mode,
    split_unselected_feat: self.split_unselected_feat,
    tree_params: self.tree_params,
    feat_names,
    map_thresholds: thresholds,
    warnings,
  })
}

///| Learn the split thresholds from the columns of a data frame.
pub fn DecisionTreeSupervisedDiscretiserMethod::fit_dataframe(
  self : DecisionTreeSupervisedDiscretiserMethod,
  dataframe : @data.DataFrame,
  feat_names : Array[String],
  target : String,
  target_continuous : Bool,
) -> Result[DecisionTreeSupervisedDiscretiserMethod, String] {
  let target_values = match target_of(dataframe, target) {
    Ok(values) => values
    Err(message) => return Err(message)
  }
  self.fit(
    feat_names,
    columns_of(dataframe, feat_names),
    target_values,
    target_continuous,
  )
}

///| Discretise the columns of `data`.
pub fn DecisionTreeSupervisedDiscretiserMethod::transform(
  self : DecisionTreeSupervisedDiscretiserMethod,
  col_names : Array[String],
  data : Array[Array[Double]],
) -> TransformResult {
  transform_columns(self.map_thresholds, self.feat_names, col_names, data)
}

///| The arguments of the MDLP discretiser, the counterpart of `mdlp_args`.
pub struct MDLPArgs {
  min_depth : Int
  min_split : Double
  dtype : @mdlp.MDLPDtype
  random_state : Int?
}

///| Create the arguments of the MDLP discretiser.
pub fn MDLPArgs::new(
  min_depth : Int,
  min_split : Double,
  dtype : @mdlp.MDLPDtype,
  random_state : Int?,
) -> MDLPArgs {
  { min_depth, min_split, dtype, random_state }
}

///| The default arguments of the MDLP discretiser, the ones the Python class
///| uses when none are given.
pub fn MDLPArgs::default() -> MDLPArgs {
  MDLPArgs::new(0, 1.0e-3, @mdlp.MDLPDtype::Int, None)
}

///| The minimum depth of the interval splitting.
pub fn MDLPArgs::min_depth(self : MDLPArgs) -> Int {
  self.min_depth
}

///| The minimum size of a bin.
pub fn MDLPArgs::min_split(self : MDLPArgs) -> Double {
  self.min_split
}

///| The type of the discretised values.
pub fn MDLPArgs::dtype(self : MDLPArgs) -> @mdlp.MDLPDtype {
  self.dtype
}

///| The seed of the reference implementation.
///
/// The port of the MDLP algorithm keeps the samples in their original order,
/// so the seed does not change the result. It is kept for the sake of the
/// API.
pub fn MDLPArgs::random_state(self : MDLPArgs) -> Int? {
  self.random_state
}

///| Discretise the features with the MDLP algorithm.
///
/// The target of an MDLP discretisation cannot be continuous.
pub struct MDLPSupervisedDiscretiserMethod {
  mdlp_args : MDLPArgs
  feat_names : Array[String]
  map_thresholds : Map[String, Array[Double]]
}

///| Create the method, the port of the constructor of the Python class.
pub fn MDLPSupervisedDiscretiserMethod::new(
  mdlp_args : MDLPArgs,
) -> MDLPSupervisedDiscretiserMethod {
  {
    mdlp_args,
    feat_names: [],
    map_thresholds: Map([], capacity=0),
  }
}

///| The arguments of the MDLP discretiser.
pub fn MDLPSupervisedDiscretiserMethod::mdlp_args(
  self : MDLPSupervisedDiscretiserMethod,
) -> MDLPArgs {
  self.mdlp_args
}

///| The thresholds that were learned for every feature.
pub fn MDLPSupervisedDiscretiserMethod::map_thresholds(
  self : MDLPSupervisedDiscretiserMethod,
) -> Map[String, Array[Double]] {
  self.map_thresholds
}

///| The names of the features that are discretised.
pub fn MDLPSupervisedDiscretiserMethod::feat_names(
  self : MDLPSupervisedDiscretiserMethod,
) -> Array[String] {
  self.feat_names
}

///| Learn the split thresholds from the data, the port of `fit`.
///
/// The `data` holds one column per feature, in the order of `feat_names`,
/// and the `target` holds the value of the target variable. A continuous
/// target is rejected.
pub fn MDLPSupervisedDiscretiserMethod::fit(
  self : MDLPSupervisedDiscretiserMethod,
  feat_names : Array[String],
  data : Array[Array[Double]],
  target : Array[Double],
  target_continuous : Bool,
) -> Result[MDLPSupervisedDiscretiserMethod, String] {
  if target_continuous {
    return Err("Target variable should not be continuous when using MDLP.")
  }
  let labels = int_labels(target)
  let mdlp = @mdlp.MDLP::new(
    self.mdlp_args.min_depth,
    self.mdlp_args.min_split,
    self.mdlp_args.dtype,
  )
  let thresholds = Map([], capacity=feat_names.length())
  for f = 0; f < feat_names.length(); f = f + 1 {
    let fitted = mdlp.fit(single_column(data, f), labels)
    thresholds.set(feat_names[f], fitted.cut_points()[0])
  }
  Ok({
    mdlp_args: self.mdlp_args,
    feat_names,
    map_thresholds: thresholds,
  })
}

///| Learn the split thresholds from the columns of a data frame.
pub fn MDLPSupervisedDiscretiserMethod::fit_dataframe(
  self : MDLPSupervisedDiscretiserMethod,
  dataframe : @data.DataFrame,
  feat_names : Array[String],
  target : String,
  target_continuous : Bool,
) -> Result[MDLPSupervisedDiscretiserMethod, String] {
  let target_values = match target_of(dataframe, target) {
    Ok(values) => values
    Err(message) => return Err(message)
  }
  self.fit(
    feat_names,
    columns_of(dataframe, feat_names),
    target_values,
    target_continuous,
  )
}

///| Discretise the columns of `data`.
pub fn MDLPSupervisedDiscretiserMethod::transform(
  self : MDLPSupervisedDiscretiserMethod,
  col_names : Array[String],
  data : Array[Array[Double]],
) -> TransformResult {
  transform_columns(self.map_thresholds, self.feat_names, col_names, data)
}
