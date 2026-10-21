///| A CART decision tree that mirrors scikit-learn's `DecisionTreeClassifier`
///| and `DecisionTreeRegressor`.
///
/// The port reproduces scikit-learn's behaviour exactly for the parameters
/// causalnex uses (`max_depth`, `random_state`, `criterion`,
/// `min_samples_split`, `min_samples_leaf`):
///
/// * the feature matrix is converted to 32 bit floats, as scikit-learn does;
/// * a split threshold is the midpoint of two consecutive distinct feature
///   values, computed as `low / 2 + high / 2`;
/// * the split criterion is the Gini impurity for the classifier and the
///   variance reduction for the regressor;
/// * the features are examined in the order scikit-learn draws them, so that
///   the `random_state` seed decides which feature wins a tie.
///
/// The `random_state` only influences the order in which the features are
/// examined (scikit-learn draws a random permutation of the features at every
/// node). The port reproduces that draw with the very same generators, so the
/// trees agree with scikit-learn node for node. When `random_state` is `None`
/// the port falls back to the seed `0`, which keeps the port deterministic.

///| The split criterion of a decision tree.
pub(all) enum Criterion {
  Gini
  Entropy
  SquaredError
}

///| Parse a criterion name the way scikit-learn spells it: `"gini"`,
///| `"entropy"` or `"squared_error"`.
pub fn Criterion::from_string(name : String) -> Criterion {
  if name == "entropy" {
    Criterion::Entropy
  } else if name == "squared_error" {
    Criterion::SquaredError
  } else {
    Criterion::Gini
  }
}

///| scikit-learn's `EPSILON`, used to decide whether a node is pure.
const EPSILON : Double = 2.220446049250313e-16

///| scikit-learn's `FEATURE_THRESHOLD`: a feature whose spread is below this
///| value is considered constant.
const FEATURE_THRESHOLD : Float = 1.0e-7

///| The parameters of a decision tree.
pub struct TreeParams {
  max_depth : Int?
  random_state : Int?
  min_samples_split : Int
  min_samples_leaf : Int
  criterion : Criterion
}

///| Create tree parameters. `max_depth` of `None` means "no limit" and
///| `random_state` of `None` means the deterministic default seed `0`.
pub fn TreeParams::new(
  max_depth : Int?,
  random_state : Int?,
  min_samples_split : Int,
  min_samples_leaf : Int,
  criterion : Criterion,
) -> TreeParams {
  { max_depth, random_state, min_samples_split, min_samples_leaf, criterion }
}

///| The default parameters: unlimited depth, seed `0`, `min_samples_split` 2,
///| `min_samples_leaf` 1 and the Gini impurity.
pub fn TreeParams::default() -> TreeParams {
  TreeParams::new(None, None, 2, 1, Criterion::Gini)
}

///| The maximum depth of the tree, `None` meaning "no limit".
pub fn TreeParams::max_depth(self : TreeParams) -> Int? {
  self.max_depth
}

///| The seed of the tree, `None` meaning the deterministic default seed `0`.
pub fn TreeParams::random_state(self : TreeParams) -> Int? {
  self.random_state
}

///| The minimum number of samples a node has to hold to be split.
pub fn TreeParams::min_samples_split(self : TreeParams) -> Int {
  self.min_samples_split
}

///| The minimum number of samples a leaf has to hold.
pub fn TreeParams::min_samples_leaf(self : TreeParams) -> Int {
  self.min_samples_leaf
}

///| The split criterion of the tree.
pub fn TreeParams::criterion(self : TreeParams) -> Criterion {
  self.criterion
}

///| One node of a fitted tree. Leaves have `feature` equal to `-2`.
pub struct TreeNode {
  feature : Int
  threshold : Double
  children_left : Int
  children_right : Int
  value : Array[Double]
  n_node_samples : Int
  impurity : Double
}

///| A fitted decision tree, stored the way scikit-learn stores `tree_`.
pub struct Tree {
  feature : Array[Int]
  threshold : Array[Double]
  children_left : Array[Int]
  children_right : Array[Int]
  value : Array[Array[Double]]
  n_node_samples : Array[Int]
  impurity : Array[Double]
  n_features : Int
  n_classes : Int
  classes : Array[Int]
}

///| Number of nodes of the tree.
pub fn Tree::node_count(self : Tree) -> Int {
  self.feature.length()
}

///| The node at `i`.
pub fn Tree::node(self : Tree, i : Int) -> TreeNode {
  TreeNode::{
    feature: self.feature[i],
    threshold: self.threshold[i],
    children_left: self.children_left[i],
    children_right: self.children_right[i],
    value: self.value[i],
    n_node_samples: self.n_node_samples[i],
    impurity: self.impurity[i],
  }
}

///| The feature used by every node (`-2` for leaves), as `tree_.feature`.
pub fn Tree::feature(self : Tree) -> Array[Int] {
  self.feature.copy()
}

///| The threshold of every node, as `tree_.threshold`.
pub fn Tree::threshold(self : Tree) -> Array[Double] {
  self.threshold.copy()
}

///| The left child of every node, as `tree_.children_left`.
pub fn Tree::children_left(self : Tree) -> Array[Int] {
  self.children_left.copy()
}

///| The right child of every node, as `tree_.children_right`.
pub fn Tree::children_right(self : Tree) -> Array[Int] {
  self.children_right.copy()
}

///| The value of every node, as `tree_.value`.
///
/// For a classifier the value holds the class proportions of the node, for a
/// regressor the mean of the target inside the node.
pub fn Tree::value(self : Tree) -> Array[Array[Double]] {
  let out = Array(capacity=self.value.length())
  for v in self.value {
    out.push(v.copy())
  }
  out
}

///| The class labels of a classifier tree.
pub fn Tree::classes(self : Tree) -> Array[Int] {
  self.classes.copy()
}

///| The split found for one node.
priv struct SplitCandidate {
  feature : Int
  threshold : Double
  n_constants : Int
}

///| Mutable state shared by the recursive tree builder.
priv struct Builder {
  x : Array[Array[Float]]
  y_class : Array[Int]
  y_value : Array[Double]
  is_classifier : Bool
  n_classes : Int
  n_features : Int
  params : TreeParams
  features : Array[Int]
  rand_state : Array[Int64]
  feature : Array[Int]
  threshold : Array[Double]
  children_left : Array[Int]
  children_right : Array[Int]
  value : Array[Array[Double]]
  n_node_samples : Array[Int]
  impurity : Array[Double]
}

///| An array of `n` zeros.
fn zeros(n : Int) -> Array[Int] {
  let out = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    out.push(0)
  }
  out
}

///| The impurity of a node of a classifier (Gini or entropy).
fn classifier_impurity(
  y : Array[Int],
  samples : Array[Int],
  n_classes : Int,
  criterion : Criterion,
) -> Double {
  let counts = zeros(n_classes)
  for s in samples {
    counts[y[s]] = counts[y[s]] + 1
  }
  let n = samples.length().to_double()
  match criterion {
    SquaredError => 0.0
    Gini => {
      let mut sq = 0.0
      for c in counts {
        let d = c.to_double()
        sq = sq + d * d
      }
      1.0 - sq / (n * n)
    }
    Entropy => {
      let mut h = 0.0
      for c in counts {
        if c > 0 {
          let p = c.to_double() / n
          h = h - p * @math.ln(p)
        }
      }
      h
    }
  }
}

///| The impurity of a node of a regressor (the variance of the target).
fn regressor_impurity(y : Array[Double], samples : Array[Int]) -> Double {
  let n = samples.length().to_double()
  let mut sum = 0.0
  let mut sq = 0.0
  for s in samples {
    let v = y[s]
    sum = sum + v
    sq = sq + v * v
  }
  sq / n - (sum / n) * (sum / n)
}

///| The proxy impurity improvement of a classifier split, as scikit-learn's
///| Gini criterion computes it.
fn classifier_proxy(
  left_counts : Array[Int],
  total_counts : Array[Int],
  n_left : Int,
  n_right : Int,
) -> Double {
  let mut sq_left = 0.0
  let mut sq_right = 0.0
  for k = 0; k < left_counts.length(); k = k + 1 {
    let l = left_counts[k].to_double()
    let r = (total_counts[k] - left_counts[k]).to_double()
    sq_left = sq_left + l * l
    sq_right = sq_right + r * r
  }
  let nl = n_left.to_double()
  let nr = n_right.to_double()
  let gini_left = 1.0 - sq_left / (nl * nl)
  let gini_right = 1.0 - sq_right / (nr * nr)
  -(nr * gini_right + nl * gini_left)
}

///| The proxy impurity improvement of a regressor split.
fn regressor_proxy(
  sum_left : Double,
  sum_total : Double,
  n_left : Int,
  n_right : Int,
) -> Double {
  let nl = n_left.to_double()
  let nr = n_right.to_double()
  let sum_right = sum_total - sum_left
  sum_left * sum_left / nl + sum_right * sum_right / nr
}

///| Order the samples of a node by the value of one feature.
///
/// The order inside a group of equal values does not influence the result, so
/// the sample index is used as a tie breaker to stay deterministic.
fn sort_by_feature(
  x : Array[Array[Float]],
  samples : Array[Int],
  feature : Int,
) -> Array[Int] {
  let order = samples.copy()
  order.sort_by(fn(a, b) -> Int {
    let va = x[a][feature]
    let vb = x[b][feature]
    if va < vb {
      -1
    } else if va > vb {
      1
    } else if a < b {
      -1
    } else if a > b {
      1
    } else {
      0
    }
  })
  order
}

///| Find the best split of a node, reproducing scikit-learn's splitter.
fn find_best_split(
  b : Builder,
  samples : Array[Int],
  n_known_constants : Int,
) -> SplitCandidate? {
  let n = samples.length()
  let n_features = b.n_features
  let mut f_i = n_features
  let mut n_found_constants = 0
  let mut n_drawn_constants = 0
  let mut n_total_constants = n_known_constants
  let mut n_visited = 0
  let mut best_feature = -1
  let mut best_threshold = 0.0
  let mut best_proxy = 0.0
  let mut have_best = false
  while f_i > n_total_constants &&
        (n_visited < n_features ||
         n_visited <= n_found_constants + n_drawn_constants) {
    n_visited = n_visited + 1
    let (next_state, f_j) = rand_int(
      b.rand_state[0],
      n_drawn_constants,
      f_i - n_found_constants,
    )
    b.rand_state[0] = next_state
    if f_j < n_known_constants {
      let tmp = b.features[n_drawn_constants]
      b.features[n_drawn_constants] = b.features[f_j]
      b.features[f_j] = tmp
      n_drawn_constants = n_drawn_constants + 1
      continue
    }
    let f_j = f_j + n_found_constants
    let feature = b.features[f_j]
    let order = sort_by_feature(b.x, samples, feature)
    let min_value = b.x[order[0]][feature]
    let max_value = b.x[order[n - 1]][feature]
    if max_value <= min_value + FEATURE_THRESHOLD {
      let tmp = b.features[f_j]
      b.features[f_j] = b.features[n_total_constants]
      b.features[n_total_constants] = tmp
      n_found_constants = n_found_constants + 1
      n_total_constants = n_total_constants + 1
      continue
    }
    f_i = f_i - 1
    let tmp = b.features[f_i]
    b.features[f_i] = b.features[f_j]
    b.features[f_j] = tmp
    // Evaluate every candidate split of this feature.
    let total_counts = zeros(b.n_classes)
    let mut sum_total = 0.0
    if b.is_classifier {
      for s in samples {
        total_counts[b.y_class[s]] = total_counts[b.y_class[s]] + 1
      }
    } else {
      for s in samples {
        sum_total = sum_total + b.y_value[s]
      }
    }
    let left_counts = zeros(b.n_classes)
    let mut sum_left = 0.0
    let mut p = 1
    while p < n {
      // Move the sample at position p - 1 to the left side.
      let s = order[p - 1]
      if b.is_classifier {
        left_counts[b.y_class[s]] = left_counts[b.y_class[s]] + 1
      } else {
        sum_left = sum_left + b.y_value[s]
      }
      let low = b.x[order[p - 1]][feature]
      let high = b.x[order[p]][feature]
      if low != high {
        let n_left = p
        let n_right = n - p
        if n_left >= b.params.min_samples_leaf && n_right >= b.params.min_samples_leaf {
          let proxy = if b.is_classifier {
            classifier_proxy(left_counts, total_counts, n_left, n_right)
          } else {
            regressor_proxy(sum_left, sum_total, n_left, n_right)
          }
          if !have_best || proxy > best_proxy {
            have_best = true
            best_proxy = proxy
            best_feature = feature
            best_threshold = low.to_double() / 2.0 + high.to_double() / 2.0
          }
        }
      }
      p = p + 1
    }
  }
  if !have_best {
    return None
  }
  Some(
    SplitCandidate::{
      feature: best_feature,
      threshold: best_threshold,
      n_constants: n_total_constants,
    },
  )
}

///| Recursively build the tree, returning the id of the node that was created.
fn build_node(
  b : Builder,
  samples : Array[Int],
  depth : Int,
  n_known_constants : Int,
) -> Int {
  let node_id = b.feature.length()
  let n = samples.length()
  let impurity = if b.is_classifier {
    classifier_impurity(b.y_class, samples, b.n_classes, b.params.criterion)
  } else {
    regressor_impurity(b.y_value, samples)
  }
  let value = if b.is_classifier {
    let counts = zeros(b.n_classes)
    for s in samples {
      counts[b.y_class[s]] = counts[b.y_class[s]] + 1
    }
    let out = Array(capacity=b.n_classes)
    let total = n.to_double()
    for c in counts {
      out.push(c.to_double() / total)
    }
    out
  } else {
    let mut sum = 0.0
    for s in samples {
      sum = sum + b.y_value[s]
    }
    let out = Array(capacity=1)
    out.push(if n == 0 { 0.0 } else { sum / n.to_double() })
    out
  }
  let max_depth = match b.params.max_depth {
    Some(d) => d
    None => -1
  }
  let too_deep = max_depth >= 0 && depth >= max_depth
  let is_leaf = too_deep ||
    n < b.params.min_samples_split ||
    n < 2 * b.params.min_samples_leaf ||
    impurity <= EPSILON
  b.feature.push(-2)
  b.threshold.push(-2.0)
  b.children_left.push(-1)
  b.children_right.push(-1)
  b.value.push(value)
  b.n_node_samples.push(n)
  b.impurity.push(impurity)
  if is_leaf {
    return node_id
  }
  match find_best_split(b, samples, n_known_constants) {
    Some(split) => {
      let feature = split.feature
      let threshold = split.threshold
      let left = Array(capacity=0)
      let right = Array(capacity=0)
      for s in samples {
        if b.x[s][feature].to_double() <= threshold {
          left.push(s)
        } else {
          right.push(s)
        }
      }
      b.feature[node_id] = feature
      b.threshold[node_id] = threshold
      let left_id = build_node(b, left, depth + 1, split.n_constants)
      let right_id = build_node(b, right, depth + 1, split.n_constants)
      b.children_left[node_id] = left_id
      b.children_right[node_id] = right_id
      node_id
    }
    None => node_id
  }
}

///| Convert the feature matrix to 32 bit floats, as scikit-learn does.
fn to_float32(x : Array[Array[Double]]) -> Array[Array[Float]] {
  let out = Array(capacity=x.length())
  for row in x {
    let r = Array(capacity=row.length())
    for v in row {
      r.push(Float::from_double(v))
    }
    out.push(r)
  }
  out
}

///| The sorted unique class labels of `y`.
fn unique_classes(y : Array[Int]) -> Array[Int] {
  let out = Array(capacity=0)
  for v in y {
    if !out.contains(v) {
      out.push(v)
    }
  }
  out.sort_by(fn(a, b) -> Int { if a < b { -1 } else if a > b { 1 } else { 0 } })
  out
}

///| The number of columns of the feature matrix.
fn n_columns(x : Array[Array[Double]]) -> Int {
  if x.length() == 0 { 0 } else { x[0].length() }
}

///| Build a classifier tree.
fn build_classifier_tree(
  x : Array[Array[Double]],
  y : Array[Int],
  params : TreeParams,
) -> Tree {
  let n = y.length()
  let classes = unique_classes(y)
  let y_class = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    let mut index = 0
    while classes[index] != y[i] {
      index = index + 1
    }
    y_class.push(index)
  }
  let n_features = n_columns(x)
  let features = Array(capacity=n_features)
  for f = 0; f < n_features; f = f + 1 {
    features.push(f)
  }
  let seed = match params.random_state {
    Some(s) => s.to_int64()
    None => 0
  }
  let b = Builder::{
    x: to_float32(x),
    y_class,
    y_value: Array(capacity=0),
    is_classifier: true,
    n_classes: classes.length(),
    n_features,
    params,
    features,
    rand_state: [our_rand_r(numpy_randint(seed, 0, 2147483647))],
    feature: Array(capacity=0),
    threshold: Array(capacity=0),
    children_left: Array(capacity=0),
    children_right: Array(capacity=0),
    value: Array(capacity=0),
    n_node_samples: Array(capacity=0),
    impurity: Array(capacity=0),
  }
  let samples = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    samples.push(i)
  }
  let _ = build_node(b, samples, 0, 0)
  Tree::{
    feature: b.feature,
    threshold: b.threshold,
    children_left: b.children_left,
    children_right: b.children_right,
    value: b.value,
    n_node_samples: b.n_node_samples,
    impurity: b.impurity,
    n_features,
    n_classes: classes.length(),
    classes,
  }
}

///| Build a regressor tree.
fn build_regressor_tree(
  x : Array[Array[Double]],
  y : Array[Double],
  params : TreeParams,
) -> Tree {
  let n = y.length()
  let n_features = n_columns(x)
  let features = Array(capacity=n_features)
  for f = 0; f < n_features; f = f + 1 {
    features.push(f)
  }
  let seed = match params.random_state {
    Some(s) => s.to_int64()
    None => 0
  }
  let b = Builder::{
    x: to_float32(x),
    y_class: Array(capacity=0),
    y_value: y,
    is_classifier: false,
    n_classes: 1,
    n_features,
    params,
    features,
    rand_state: [our_rand_r(numpy_randint(seed, 0, 2147483647))],
    feature: Array(capacity=0),
    threshold: Array(capacity=0),
    children_left: Array(capacity=0),
    children_right: Array(capacity=0),
    value: Array(capacity=0),
    n_node_samples: Array(capacity=0),
    impurity: Array(capacity=0),
  }
  let samples = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    samples.push(i)
  }
  let _ = build_node(b, samples, 0, 0)
  Tree::{
    feature: b.feature,
    threshold: b.threshold,
    children_left: b.children_left,
    children_right: b.children_right,
    value: b.value,
    n_node_samples: b.n_node_samples,
    impurity: b.impurity,
    n_features,
    n_classes: 1,
    classes: Array(capacity=0),
  }
}

///| An empty tree, used before a model is fitted.
fn empty_tree() -> Tree {
  Tree::{
    feature: Array(capacity=0),
    threshold: Array(capacity=0),
    children_left: Array(capacity=0),
    children_right: Array(capacity=0),
    value: Array(capacity=0),
    n_node_samples: Array(capacity=0),
    impurity: Array(capacity=0),
    n_features: 0,
    n_classes: 0,
    classes: Array(capacity=0),
  }
}

///| A decision tree classifier, the port of `sklearn.tree.DecisionTreeClassifier`.
pub struct DecisionTreeClassifier {
  params : TreeParams
  tree : Tree
}

///| Create a decision tree classifier.
pub fn DecisionTreeClassifier::new(params : TreeParams) -> DecisionTreeClassifier {
  { params, tree: empty_tree() }
}

///| The parameters of the tree, the counterpart of `get_params()`.
pub fn DecisionTreeClassifier::get_params(self : DecisionTreeClassifier) -> TreeParams {
  self.params
}

///| The fitted tree.
pub fn DecisionTreeClassifier::tree_(self : DecisionTreeClassifier) -> Tree {
  self.tree
}

///| Fit the classifier to `x` and `y`.
pub fn DecisionTreeClassifier::fit(
  self : DecisionTreeClassifier,
  x : Array[Array[Double]],
  y : Array[Int],
) -> DecisionTreeClassifier {
  { params: self.params, tree: build_classifier_tree(x, y, self.params) }
}

///| Predict the class of every row of `x`.
pub fn DecisionTreeClassifier::predict(
  self : DecisionTreeClassifier,
  x : Array[Array[Double]],
) -> Array[Int] {
  let out = Array(capacity=x.length())
  for row in x {
    let mut node = 0
    while self.tree.children_left[node] != -1 {
      let feature = self.tree.feature[node]
      let threshold = self.tree.threshold[node]
      let value = Float::from_double(row[feature])
      node = if value.to_double() <= threshold {
        self.tree.children_left[node]
      } else {
        self.tree.children_right[node]
      }
    }
    let v = self.tree.value[node]
    let mut best = 0
    for i = 1; i < v.length(); i = i + 1 {
      if v[i] > v[best] {
        best = i
      }
    }
    out.push(self.tree.classes[best])
  }
  out
}

///| A decision tree regressor, the port of `sklearn.tree.DecisionTreeRegressor`.
pub struct DecisionTreeRegressor {
  params : TreeParams
  tree : Tree
}

///| Create a decision tree regressor.
pub fn DecisionTreeRegressor::new(params : TreeParams) -> DecisionTreeRegressor {
  { params, tree: empty_tree() }
}

///| The parameters of the tree, the counterpart of `get_params()`.
pub fn DecisionTreeRegressor::get_params(self : DecisionTreeRegressor) -> TreeParams {
  self.params
}

///| The fitted tree.
pub fn DecisionTreeRegressor::tree_(self : DecisionTreeRegressor) -> Tree {
  self.tree
}

///| Fit the regressor to `x` and `y`.
pub fn DecisionTreeRegressor::fit(
  self : DecisionTreeRegressor,
  x : Array[Array[Double]],
  y : Array[Double],
) -> DecisionTreeRegressor {
  { params: self.params, tree: build_regressor_tree(x, y, self.params) }
}

///| Predict the target of every row of `x`.
pub fn DecisionTreeRegressor::predict(
  self : DecisionTreeRegressor,
  x : Array[Array[Double]],
) -> Array[Double] {
  let out = Array(capacity=x.length())
  for row in x {
    let mut node = 0
    while self.tree.children_left[node] != -1 {
      let feature = self.tree.feature[node]
      let threshold = self.tree.threshold[node]
      let value = Float::from_double(row[feature])
      node = if value.to_double() <= threshold {
        self.tree.children_left[node]
      } else {
        self.tree.children_right[node]
      }
    }
    out.push(self.tree.value[node][0])
  }
  out
}
