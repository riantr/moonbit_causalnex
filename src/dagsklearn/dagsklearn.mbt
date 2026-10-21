///| The scikit-learn style wrappers of the NOTEARS structure model.
///
/// Port of `causalnex/structure/pytorch/sklearn/_base.py`,
/// `causalnex/structure/pytorch/sklearn/clf.py` and
/// `causalnex/structure/pytorch/sklearn/reg.py`.
///
/// The estimators are immutable: `fit` returns a new, fitted estimator, just
/// like the decision tree estimators of the `dtree` package do.

///| The name of the target column when the target series has no name.
const DEFAULT_TARGET : String = "__target"

///| The distribution types supported by the classifier.
fn classifier_types() -> Array[String] {
  ["ord", "bin", "cat"]
}

///| The distribution types supported by the regressor.
fn regressor_types() -> Array[String] {
  ["cont", "poiss"]
}

///| The parameters of the DAG estimators.
///
/// The names mirror the keyword arguments of the Python `DAGBase`.
pub struct DAGParams {
  dist_type_schema : Map[String, String]
  alpha : Double
  beta : Double
  fit_intercept : Bool
  hidden_layer_units : Array[Int]
  threshold : Double
  tabu_edges : Array[(String, String)]
  tabu_parent_nodes : Array[String]
  tabu_child_nodes : Array[String]
  dependent_target : Bool
  enforce_dag : Bool
  standardize : Bool
  target_dist_type : String?
}

///| Create the parameters of the DAG estimators.
///
/// `dist_type_schema` maps the name of a column of the data to the alias of
/// its distribution type (`cont`, `bin`, `cat`, `ord` or `poiss`). An empty
/// schema assumes that all the columns are continuous.
pub fn DAGParams::new(
  dist_type_schema? : Map[String, String] = Map([], capacity=0),
  alpha? : Double = 0.0,
  beta? : Double = 0.0,
  fit_intercept? : Bool = true,
  hidden_layer_units? : Array[Int] = [],
  threshold? : Double = 0.0,
  tabu_edges? : Array[(String, String)] = [],
  tabu_parent_nodes? : Array[String] = [],
  tabu_child_nodes? : Array[String] = [],
  dependent_target? : Bool = true,
  enforce_dag? : Bool = false,
  standardize? : Bool = false,
  target_dist_type? : String? = None,
) -> DAGParams {
  {
    dist_type_schema,
    alpha,
    beta,
    fit_intercept,
    hidden_layer_units,
    threshold,
    tabu_edges,
    tabu_parent_nodes,
    tabu_child_nodes,
    dependent_target,
    enforce_dag,
    standardize,
    target_dist_type,
  }
}

///| The default parameters of the DAG estimators.
pub fn DAGParams::default() -> DAGParams {
  DAGParams::new()
}

///| The l1 loss weighting.
pub fn DAGParams::alpha(self : DAGParams) -> Double {
  self.alpha
}

///| The l2 loss weighting.
pub fn DAGParams::beta(self : DAGParams) -> Double {
  self.beta
}

///| Whether an intercept is fitted.
pub fn DAGParams::fit_intercept(self : DAGParams) -> Bool {
  self.fit_intercept
}

///| The number of units of the hidden layers.
pub fn DAGParams::hidden_layer_units(self : DAGParams) -> Array[Int] {
  self.hidden_layer_units
}

///| The threshold of the edge weights.
pub fn DAGParams::threshold(self : DAGParams) -> Double {
  self.threshold
}

///| Whether the target is constrained to have no children.
pub fn DAGParams::dependent_target(self : DAGParams) -> Bool {
  self.dependent_target
}

///| Whether the graph is thresholded until it is a DAG.
pub fn DAGParams::enforce_dag(self : DAGParams) -> Bool {
  self.enforce_dag
}

///| Whether the data is standardised before the fit.
pub fn DAGParams::standardize(self : DAGParams) -> Bool {
  self.standardize
}

///| The distribution type of the target.
pub fn DAGParams::target_dist_type(self : DAGParams) -> String? {
  self.target_dist_type
}

///| The distribution type schema.
pub fn DAGParams::dist_type_schema(self : DAGParams) -> Map[String, String] {
  self.dist_type_schema
}

///| The tabu edges.
pub fn DAGParams::tabu_edges(self : DAGParams) -> Array[(String, String)] {
  self.tabu_edges
}

///| The tabu parent nodes.
pub fn DAGParams::tabu_parent_nodes(self : DAGParams) -> Array[String] {
  self.tabu_parent_nodes
}

///| The tabu child nodes.
pub fn DAGParams::tabu_child_nodes(self : DAGParams) -> Array[String] {
  self.tabu_child_nodes
}

///| Update the parameters, keeping the ones that are `None`.
///
/// This is the counterpart of the partial update of `set_params` in Python.
pub fn DAGParams::update(
  self : DAGParams,
  dist_type_schema? : Map[String, String]? = None,
  alpha? : Double? = None,
  beta? : Double? = None,
  fit_intercept? : Bool? = None,
  hidden_layer_units? : Array[Int]? = None,
  threshold? : Double? = None,
  tabu_edges? : Array[(String, String)]? = None,
  tabu_parent_nodes? : Array[String]? = None,
  tabu_child_nodes? : Array[String]? = None,
  dependent_target? : Bool? = None,
  enforce_dag? : Bool? = None,
  standardize? : Bool? = None,
  target_dist_type? : String? = None,
) -> DAGParams {
  DAGParams::new(
    dist_type_schema=match dist_type_schema {
      Some(v) => v
      None => self.dist_type_schema
    },
    alpha=match alpha {
      Some(v) => v
      None => self.alpha
    },
    beta=match beta {
      Some(v) => v
      None => self.beta
    },
    fit_intercept=match fit_intercept {
      Some(v) => v
      None => self.fit_intercept
    },
    hidden_layer_units=match hidden_layer_units {
      Some(v) => v
      None => self.hidden_layer_units
    },
    threshold=match threshold {
      Some(v) => v
      None => self.threshold
    },
    tabu_edges=match tabu_edges {
      Some(v) => v
      None => self.tabu_edges
    },
    tabu_parent_nodes=match tabu_parent_nodes {
      Some(v) => v
      None => self.tabu_parent_nodes
    },
    tabu_child_nodes=match tabu_child_nodes {
      Some(v) => v
      None => self.tabu_child_nodes
    },
    dependent_target=match dependent_target {
      Some(v) => v
      None => self.dependent_target
    },
    enforce_dag=match enforce_dag {
      Some(v) => v
      None => self.enforce_dag
    },
    standardize=match standardize {
      Some(v) => v
      None => self.standardize
    },
    target_dist_type=match target_dist_type {
      Some(v) => Some(v)
      None => self.target_dist_type
    },
  )
}

///| The fitted state of a DAG estimator.
pub struct DAGState {
  fitted : Bool
  graph : @graph.StructureModel
  outcome : @nonlinear_notears.FitOutcome
  features : Array[String]
  target : String
  target_dist_type : String
  classes : Array[@data.Value]
  continuous_col_idxs : Array[Int]
  x_mean : Array[Double]
  x_scale : Array[Double]
  y_mean : Double
  y_scale : Double
}

///| The state of an estimator that has not been fitted yet.
fn empty_state() -> DAGState {
  {
    fitted: false,
    graph: @graph.StructureModel::new(),
    outcome: @nonlinear_notears.FitOutcome::empty(),
    features: [],
    target: DEFAULT_TARGET,
    target_dist_type: "cont",
    classes: [],
    continuous_col_idxs: [],
    x_mean: [],
    x_scale: [],
    y_mean: 0.0,
    y_scale: 1.0,
  }
}

///| The name of a series, or an empty string when the series is unnamed.
///
/// The `Series` of the foundation does not expose its name, so the series is
/// assigned to a probe frame: `assign_series` names an unnamed series
/// `col<n>`, where `n` is the number of columns of the frame.
fn series_name(s : @data.Series) -> String {
  let probe = @data.DataFrame::new()
  probe.assign("__probe__", [@data.Value::Int(0)])
  probe.assign_series(s)
  let cols = probe.columns()
  let name = cols[cols.length() - 1]
  if name == "col1" { "" } else { name }
}

///| The index of a value in an array, or `-1`.
fn index_of(values : Array[@data.Value], value : @data.Value) -> Int {
  for i in 0..<values.length() {
    if values[i].equal(value) {
      return i
    }
  }
  -1
}

///| The index of a name in an array, or `-1`.
fn index_of_name(values : Array[String], name : String) -> Int {
  for i in 0..<values.length() {
    if values[i] == name {
      return i
    }
  }
  -1
}

///| The mean and the standard deviation of a column.
///
/// The standard deviation is the population standard deviation, as in
/// scikit-learn's `StandardScaler`. A constant column has a scale of one.
fn column_stats(values : Array[Double]) -> (Double, Double) {
  let n = values.length()
  if n == 0 {
    return (0.0, 1.0)
  }
  let mut sum = 0.0
  for v in values {
    sum = sum + v
  }
  let mean = sum / n.to_double()
  let mut acc = 0.0
  for v in values {
    let d = v - mean
    acc = acc + d * d
  }
  let variance = acc / n.to_double()
  let scale = variance.sqrt()
  if scale == 0.0 { (mean, 1.0) } else { (mean, scale) }
}

///| The values of a column, standardised.
fn standardized_values(
  values : Array[@data.Value],
  mean : Double,
  scale : Double,
) -> Array[@data.Value] {
  let out = values.copy()
  for i in 0..<out.length() {
    match out[i].to_numeric() {
      Some(v) => out[i] = @data.Value::Float((v - mean) / scale)
      None => ()
    }
  }
  out
}

///| A copy of the frame with the continuous columns standardised.
fn standardize_frame(
  x : @data.DataFrame,
  continuous_col_idxs : Array[Int],
  mean : Array[Double],
  scale : Array[Double],
) -> @data.DataFrame {
  let out = @data.DataFrame::new()
  for name in x.columns() {
    out.assign(name, x.get_column(name).to_values().copy())
  }
  for k in 0..<continuous_col_idxs.length() {
    let name = x.columns()[continuous_col_idxs[k]]
    out.assign(
      name,
      standardized_values(
        x.get_column(name).to_values(),
        mean[k],
        scale[k],
      ),
    )
  }
  out
}

///| The error of an estimator that has not been fitted.
fn not_fitted(name : String) -> String {
  "This " +
  name +
  " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator."
}

///| The error of an unsupported distribution type of the target.
fn unsupported_type(name : String, types : Array[String]) -> String {
  "Currently only implements [" + types.join(", ") + "] dist types for the " + name + "."
}

///| Fit the NOTEARS model to the concatenation of `x` and `y`.
///
/// The target is added as the last column of the frame, its name is `target`.
fn fit_model(
  params : DAGParams,
  x : @data.DataFrame,
  y : @data.Series,
  target : String,
  target_dist_type : String,
  classes : Array[@data.Value],
) -> Result[DAGState, String] {
  if x.n_rows() != y.len() {
    return Err(
      "Found input variables with inconsistent numbers of samples: [" +
      x.n_rows().to_string() +
      ", " +
      y.len().to_string() +
      "]",
    )
  }
  if x.n_rows() == 0 {
    return Err("Found array with 0 sample(s) (array=[]).")
  }
  let non_numeric = x.non_numeric_columns()
  if non_numeric.length() > 0 {
    return Err("All columns must have numeric data.")
  }
  // The distribution type schema of the features.
  let schema = Map([], capacity=0)
  if params.dist_type_schema.is_empty() {
    for col in x.columns() {
      schema.set(col, "cont")
    }
  } else {
    for kv in params.dist_type_schema {
      schema.set(kv.0, kv.1)
    }
  }
  // The continuous columns of the features. They are only standardised when
  // the `standardize` flag is set.
  let continuous_col_idxs = Array(capacity=0)
  if params.standardize {
    for i in 0..<x.n_cols() {
      let kind = schema.get(x.columns()[i]).unwrap_or("cont")
      if kind == "cont" {
        continuous_col_idxs.push(i)
      }
    }
  }
  // The standardisation of the features.
  let x_mean = Array(capacity=0)
  let x_scale = Array(capacity=0)
  let mut x_data = x
  let mut y_data = y
  let mut y_mean = 0.0
  let mut y_scale = 1.0
  if params.standardize {
    for idx in continuous_col_idxs {
      let values = x.get_column(x.columns()[idx]).to_float_array()
      let (m, s) = column_stats(values)
      x_mean.push(m)
      x_scale.push(s)
    }
    x_data = standardize_frame(x, continuous_col_idxs, x_mean, x_scale)
    if target_dist_type == "cont" {
      let (m, s) = column_stats(y.to_float_array())
      y_mean = m
      y_scale = s
      y_data = @data.Series::named(
        target,
        standardized_values(y.to_values(), y_mean, y_scale),
      )
    }
  }
  // The target is added to the schema after the standardisation.
  schema.set(target, target_dist_type)
  // The concatenation of the features and the target.
  let combined = x_data.copy()
  combined.assign_series(@data.Series::named(target, y_data.to_values().copy()))
  // The target is not allowed to have children when it is dependent.
  let tabu_parent_nodes = params.tabu_parent_nodes.copy()
  if params.dependent_target && !tabu_parent_nodes.contains(target) {
    tabu_parent_nodes.push(target)
  }
  let outcome = match @nonlinear_notears.from_pandas_detailed(
    combined,
    dist_type_schema=schema,
    lasso_beta=params.alpha,
    ridge_beta=params.beta,
    hidden_layer_units=params.hidden_layer_units,
    w_threshold=params.threshold,
    tabu_edges=params.tabu_edges,
    tabu_parent_nodes=tabu_parent_nodes,
    tabu_child_nodes=params.tabu_child_nodes,
    use_bias=params.fit_intercept,
  ) {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  let graph = outcome.structure()
  if params.enforce_dag {
    graph.threshold_till_dag()
  }
  Ok({
    fitted: true,
    graph,
    outcome,
    features: x.columns(),
    target,
    target_dist_type,
    classes,
    continuous_col_idxs,
    x_mean,
    x_scale,
    y_mean,
    y_scale,
  })
}

///| The reconstruction of the target of the fitted model.
fn predict_target(
  state : DAGState,
  x : @data.DataFrame,
) -> Result[Array[Array[Double]], String] {
  if !state.fitted {
    return Err(not_fitted("DAG estimator"))
  }
  let mut x_data = x
  if state.continuous_col_idxs.length() > 0 {
    x_data = standardize_frame(
      x,
      state.continuous_col_idxs,
      state.x_mean,
      state.x_scale,
    )
  }
  let n = x_data.n_rows()
  let combined = x_data.copy()
  combined.assign(state.target, @util.filled(n, @data.Value::Float(0.0)))
  let reconstructed = @nonlinear_notears.reconstruct_data(
    state.outcome,
    combined.to_matrix(),
  )
  // The distribution type of the target.
  let target_idx = state.features.length()
  let mut dist = @disttype.DistType::continuous(target_idx)
  for spec in state.outcome.dist_types() {
    if spec.dist().idx() == target_idx {
      dist = spec.dist()
    }
  }
  Ok(dist.get_columns(reconstructed))
}

///| The weights of the edges that lead into a node.
///
/// The `mean_effect` flag selects the signed mean effect of the edges instead
/// of their absolute weight.
fn edges_to_node(
  state : DAGState,
  name : String,
  mean_effect : Bool,
) -> Array[Double] {
  let out = Array(capacity=state.features.length())
  for _ in 0..<state.features.length() {
    out.push(0.0)
  }
  for e in state.graph.weighted_edges() {
    if e.1 == name {
      let idx = index_of_name(state.features, e.0)
      if idx >= 0 {
        let value = if mean_effect {
          state.outcome.mean_effect_of(e.0, e.1)
        } else {
          e.2
        }
        out[idx] = value
      }
    }
  }
  out
}

///| The names of the nodes of the expanded target.
///
/// The first node keeps the name of the target, the remaining ones are the
/// categories of a categorical target.
fn target_node_names(state : DAGState) -> Array[String] {
  if state.target_dist_type == "cat" {
    let names = Array(capacity=state.classes.length())
    for i in 0..<state.classes.length() {
      names.push(
        @disttype.DistTypeCategorical::make_node_name(state.target, i),
      )
    }
    names
  } else {
    [state.target]
  }
}

///| The bias of a node of the fitted model.
fn node_bias(state : DAGState, name : String) -> Double {
  match state.outcome.bias_of(name) {
    Some(b) => b
    None => 0.0
  }
}

///| A regressor wrapping the NOTEARS structure model.
///
/// Port of `causalnex.structure.pytorch.sklearn.DAGRegressor`.
pub struct DAGRegressor {
  params : DAGParams
  state : DAGState
}

///| Create a regressor.
pub fn DAGRegressor::new(params : DAGParams) -> DAGRegressor {
  { params, state: empty_state() }
}

///| The parameters of the regressor, the counterpart of `get_params()`.
pub fn DAGRegressor::get_params(self : DAGRegressor) -> DAGParams {
  self.params
}

///| Replace the parameters of the regressor.
pub fn DAGRegressor::set_params(
  self : DAGRegressor,
  params : DAGParams,
) -> DAGRegressor {
  { params, state: self.state }
}

///| The learned structure.
pub fn DAGRegressor::edges(self : DAGRegressor) -> Array[(String, String)] {
  self.state.graph.edges()
}

///| The names of the features.
pub fn DAGRegressor::features(self : DAGRegressor) -> Array[String] {
  self.state.features
}

///| The learned structure.
pub fn DAGRegressor::graph_(self : DAGRegressor) -> @graph.StructureModel {
  self.state.graph
}

///| Fit the regressor to `x` and `y`.
///
/// The target is the last column of the fitted frame, its name is the name of
/// the series `y`, or `"__target"` when the series has no name.
pub fn DAGRegressor::fit(
  self : DAGRegressor,
  x : @data.DataFrame,
  y : @data.Series,
) -> Result[DAGRegressor, String] {
  let target_dist_type = match self.params.target_dist_type {
    Some(t) => t
    None => "cont"
  }
  if !regressor_types().contains(target_dist_type) {
    return Err(unsupported_type("regressor", regressor_types()))
  }
  let name = series_name(y)
  let target = if name.is_empty() { DEFAULT_TARGET } else { name }
  let state = match fit_model(
    self.params,
    x,
    y,
    target,
    target_dist_type,
    [],
  ) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  Ok({ params: self.params, state })
}

///| Predict the target of every row of `x`.
pub fn DAGRegressor::predict(
  self : DAGRegressor,
  x : @data.DataFrame,
) -> Result[Array[Double], String] {
  let values = match predict_target(self.state, x) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let out = Array(capacity=values.length())
  for row in values {
    out.push(if row.is_empty() { 0.0 } else { row[0] })
  }
  if self.params.standardize && self.state.target_dist_type == "cont" {
    for i in 0..<out.length() {
      out[i] = out[i] * self.state.y_scale + self.state.y_mean
    }
  }
  Ok(out)
}

///| The coefficient of determination of the prediction.
pub fn DAGRegressor::score(
  self : DAGRegressor,
  x : @data.DataFrame,
  y : @data.Series,
) -> Result[Double, String] {
  let predicted = match self.predict(x) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  let actual = y.to_float_array()
  let n = actual.length()
  if n == 0 {
    return Ok(0.0)
  }
  let mut sum = 0.0
  for v in actual {
    sum = sum + v
  }
  let mean = sum / n.to_double()
  let mut ss_tot = 0.0
  let mut ss_res = 0.0
  for i in 0..<n {
    let d = actual[i] - mean
    ss_tot = ss_tot + d * d
    let e = actual[i] - predicted[i]
    ss_res = ss_res + e * e
  }
  if ss_tot == 0.0 {
    Ok(0.0)
  } else {
    Ok(1.0 - ss_res / ss_tot)
  }
}

///| The unsigned importances of the features with respect to the target.
pub fn DAGRegressor::feature_importances_(
  self : DAGRegressor,
) -> Array[Double] {
  edges_to_node(self.state, self.state.target, false)
}

///| The signed relationship between the features and the target.
pub fn DAGRegressor::coef_(self : DAGRegressor) -> Array[Double] {
  edges_to_node(self.state, self.state.target, true)
}

///| The bias of the target node.
pub fn DAGRegressor::intercept_(self : DAGRegressor) -> Double {
  node_bias(self.state, self.state.target)
}

///| A classifier wrapping the NOTEARS structure model.
///
/// Port of `causalnex.structure.pytorch.sklearn.DAGClassifier`.
pub struct DAGClassifier {
  params : DAGParams
  state : DAGState
}

///| Create a classifier.
pub fn DAGClassifier::new(params : DAGParams) -> DAGClassifier {
  { params, state: empty_state() }
}

///| The parameters of the classifier, the counterpart of `get_params()`.
pub fn DAGClassifier::get_params(self : DAGClassifier) -> DAGParams {
  self.params
}

///| Replace the parameters of the classifier.
pub fn DAGClassifier::set_params(
  self : DAGClassifier,
  params : DAGParams,
) -> DAGClassifier {
  { params, state: self.state }
}

///| The learned structure.
pub fn DAGClassifier::edges(self : DAGClassifier) -> Array[(String, String)] {
  self.state.graph.edges()
}

///| The names of the features.
pub fn DAGClassifier::features(self : DAGClassifier) -> Array[String] {
  self.state.features
}

///| The learned structure.
pub fn DAGClassifier::graph_(self : DAGClassifier) -> @graph.StructureModel {
  self.state.graph
}

///| The classes of the target, in the order of the label encoding.
pub fn DAGClassifier::classes_(self : DAGClassifier) -> Array[@data.Value] {
  self.state.classes
}

///| Fit the classifier to `x` and `y`.
///
/// The classes of the target are label encoded, exactly like the
/// `LabelEncoder` of scikit-learn.
pub fn DAGClassifier::fit(
  self : DAGClassifier,
  x : @data.DataFrame,
  y : @data.Series,
) -> Result[DAGClassifier, String] {
  let classes = y.unique_sorted()
  let n_classes = classes.length()
  if n_classes < 2 {
    let only = if classes.is_empty() {
      ""
    } else {
      classes[0].to_repr()
    }
    return Err(
      "This solver needs samples of at least 2 classes in the data, but the data contains only one class: " +
      only,
    )
  }
  let target_dist_type = match self.params.target_dist_type {
    Some(t) => t
    None => if n_classes > 2 { "cat" } else { "bin" }
  }
  if !classifier_types().contains(target_dist_type) {
    return Err(unsupported_type("classifier", classifier_types()))
  }
  let name = series_name(y)
  let target = if name.is_empty() { DEFAULT_TARGET } else { name }
  // The label encoding of the target.
  let values = y.to_values().copy()
  let encoded = Array(capacity=values.length())
  for v in values {
    let idx = index_of(classes, v)
    encoded.push(@data.Value::Float(if idx < 0 { 0.0 } else { idx.to_double() }))
  }
  let encoded_y = @data.Series::named(target, encoded)
  let state = match fit_model(
    self.params,
    x,
    encoded_y,
    target,
    target_dist_type,
    classes,
  ) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  Ok({ params: self.params, state })
}

///| The class probabilities of every row of `x`.
pub fn DAGClassifier::predict_proba(
  self : DAGClassifier,
  x : @data.DataFrame,
) -> Result[Array[Array[Double]], String] {
  let values = match predict_target(self.state, x) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let out = Array(capacity=values.length())
  for row in values {
    if row.length() == 1 {
      // The binary target: the single column is the probability of the
      // positive class.
      out.push([1.0 - row[0], row[0]])
    } else {
      out.push(row)
    }
  }
  Ok(out)
}

///| The predicted class of every row of `x`.
pub fn DAGClassifier::predict(
  self : DAGClassifier,
  x : @data.DataFrame,
) -> Result[Array[@data.Value], String] {
  let probabilities = match self.predict_proba(x) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  let out = Array(capacity=probabilities.length())
  for row in probabilities {
    let mut best = 0
    for i in 1..<row.length() {
      if row[i] > row[best] {
        best = i
      }
    }
    if best < self.state.classes.length() {
      out.push(self.state.classes[best])
    } else {
      out.push(@data.Value::Int(best))
    }
  }
  Ok(out)
}

///| The accuracy of the prediction.
pub fn DAGClassifier::score(
  self : DAGClassifier,
  x : @data.DataFrame,
  y : @data.Series,
) -> Result[Double, String] {
  let predicted = match self.predict(x) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  let actual = y.to_values()
  let n = actual.length()
  if n == 0 {
    return Ok(0.0)
  }
  let mut correct = 0
  for i in 0..<n {
    if predicted[i].equal(actual[i]) {
      correct = correct + 1
    }
  }
  Ok(correct.to_double() / n.to_double())
}

///| The unsigned importances of the features with respect to the target.
///
/// The shape is `(1, n_features)` for a binary target and
/// `(n_classes, n_features)` for a categorical target.
pub fn DAGClassifier::feature_importances_(
  self : DAGClassifier,
) -> Array[Array[Double]] {
  let names = target_node_names(self.state)
  let out = Array(capacity=names.length())
  for name in names {
    out.push(edges_to_node(self.state, name, false))
  }
  out
}

///| The signed relationship between the features and the target.
///
/// The shape is `(1, n_features)` for a binary target and
/// `(n_classes, n_features)` for a categorical target.
pub fn DAGClassifier::coef_(self : DAGClassifier) -> Array[Array[Double]] {
  let names = target_node_names(self.state)
  let out = Array(capacity=names.length())
  for name in names {
    out.push(edges_to_node(self.state, name, true))
  }
  out
}

///| The bias of the target node.
///
/// The shape is `(1,)` for a binary target and `(n_classes,)` for a
/// categorical target.
pub fn DAGClassifier::intercept_(self : DAGClassifier) -> Array[Double] {
  let names = target_node_names(self.state)
  let out = Array(capacity=names.length())
  for name in names {
    out.push(node_bias(self.state, name))
  }
  out
}
