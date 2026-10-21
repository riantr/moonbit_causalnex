///| Helper functions for advanced discretisations, the port of
///| `causalnex/utils/decision_tree_tools.py`.

///| Extract the split thresholds a decision tree uses, one list per feature.
///
/// The result mirrors `causalnex.utils.decision_tree_tools.extract_thresholds_from_dtree`:
/// for every feature the sorted list of the distinct thresholds at which the
/// tree splits on that feature. Features the tree never splits on get an empty
/// list.
pub fn extract_thresholds_from_dtree(tree : Tree, length_df : Int) -> Array[Array[Double]] {
  let feature = tree.feature()
  let threshold = tree.threshold()
  let out = Array(capacity=length_df)
  for feat = 0; feat < length_df; feat = feat + 1 {
    let values = Array(capacity=0)
    for i = 0; i < feature.length(); i = i + 1 {
      if feature[i] == feat {
        values.push(threshold[i])
      }
    }
    out.push(sorted_unique(values))
  }
  out
}

///| The thresholds of a fitted classifier.
pub fn extract_thresholds_from_classifier(
  dtree : DecisionTreeClassifier,
  length_df : Int,
) -> Array[Array[Double]] {
  extract_thresholds_from_dtree(dtree.tree_(), length_df)
}

///| The thresholds of a fitted regressor.
pub fn extract_thresholds_from_regressor(
  dtree : DecisionTreeRegressor,
  length_df : Int,
) -> Array[Array[Double]] {
  extract_thresholds_from_dtree(dtree.tree_(), length_df)
}

///| The sorted distinct values of an array.
fn sorted_unique(values : Array[Double]) -> Array[Double] {
  let out = values.copy()
  out.sort_by(fn(a, b) -> Int { if a < b { -1 } else if a > b { 1 } else { 0 } })
  let unique = Array(capacity=0)
  for v in out {
    if unique.length() == 0 || unique[unique.length() - 1] != v {
      unique.push(v)
    }
  }
  unique
}
