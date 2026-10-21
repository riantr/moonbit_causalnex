// Evaluation metrics for causal models.
//
// Port of `causalnex/evaluation/evaluation.py`.

///| The classification report of a node.
///
/// The report holds the precision, the recall, the F1 score and the support of
/// every class of the node, together with the micro, macro and weighted
/// averages. When the micro average is the accuracy of the predictions,
/// scikit-learn reports it as `accuracy` instead of `micro avg`; the report
/// keeps the accuracy in the `accuracy` field as well.
pub struct ClassificationReport {
  entries : Map[String, Scores]
  accuracy : Double?
}

///| The metrics of a class or of an average of a classification report.
pub fn ClassificationReport::get(
  self : ClassificationReport,
  name : String,
) -> Scores? {
  self.entries.get(name)
}

///| The names of the classes and of the averages of the report.
pub fn ClassificationReport::keys(
  self : ClassificationReport,
) -> Array[String] {
  let out = Array(capacity=self.entries.length())
  for k in self.entries.keys() {
    out.push(k)
  }
  out
}

///| The metrics of every class and average of the report.
pub fn ClassificationReport::items(
  self : ClassificationReport,
) -> Map[String, Scores] {
  self.entries
}

///| The accuracy of the predictions, when the report holds one.
pub fn ClassificationReport::accuracy(
  self : ClassificationReport,
) -> Double? {
  self.accuracy
}

///| The columns of the ground truth of a node.
///
/// The columns cover every state of the node, even the states that do not
/// occur in the data, and they are sorted by the name of the state.
fn ground_truth_states(
  states : Array[@data.Value],
  values : Array[@data.Value],
) -> Array[@data.Value] {
  let keys = Array(capacity=states.length() + values.length())
  let out = Array(capacity=states.length() + values.length())
  for v in states {
    if !keys.contains(v.key()) {
      keys.push(v.key())
      out.push(v)
    }
  }
  for v in values {
    if !keys.contains(v.key()) {
      keys.push(v.key())
      out.push(v)
    }
  }
  out.sort_by(fn(a, b) -> Int {
    let ra = a.to_repr()
    let rb = b.to_repr()
    if ra < rb {
      -1
    } else if ra > rb {
      1
    } else {
      0
    }
  })
  out
}

///| The one hot encoding of the ground truth of a node.
fn build_ground_truth(
  states : Array[@data.Value],
  values : Array[@data.Value],
) -> Array[Array[Int]] {
  let out = Array(capacity=values.length())
  for v in values {
    let row = @util.filled(states.length(), 0)
    for j in 0..<states.length() {
      if states[j].compare(v) == 0 {
        row[j] = 1
      }
    }
    out.push(row)
  }
  out
}

///| Remove the leading characters of a string that belong to a set.
///
/// Mirrors Python's `str.lstrip(chars)`, which removes every leading character
/// that appears in `chars`.
fn lstrip_chars(s : String, chars : String) -> String {
  let set = Array(capacity=chars.length())
  for ch in chars.iter() {
    set.push(ch)
  }
  let all = s.to_array()
  let mut start = 0
  while start < all.length() && set.contains(all[start]) {
    start = start + 1
  }
  if start == 0 {
    s
  } else {
    s[start:].to_owned()
  }
}

///| The numeric view of a column of predictions.
fn to_doubles(values : Array[@data.Value]) -> Array[Double] {
  let out = Array(capacity=values.length())
  for v in values {
    out.push(v.as_float())
  }
  out
}

///| The predicted probabilities of a node, with the columns sorted by name.
///
/// The columns of the prediction are named `{node}_{state}`; the prefix is
/// removed so that the columns match the ground truth.
fn prediction_columns(predictions : Table, node : String) -> Array[Array[Double]] {
  let all = predictions.columns()
  let names = Array(capacity=all.length())
  for c in all {
    names.push(lstrip_chars(c, node + "_"))
  }
  let order = Array(capacity=names.length())
  for i in 0..<names.length() {
    order.push(i)
  }
  order.sort_by(fn(a, b) -> Int {
    let na = names[a]
    let nb = names[b]
    if na < nb {
      -1
    } else if na > nb {
      1
    } else {
      0
    }
  })
  let out = Array(capacity=order.length())
  for o in order {
    out.push(to_doubles(predictions.column(all[o])))
  }
  out
}

///| Build a report of the micro-average Receiver-Operating Characteristics.
///
/// The micro-average computes the ROC over all the predictions of all the
/// states of the node.
///
/// Returns the list of `(fpr, tpr)` observations and the area under the curve.
pub fn[T : BayesianNetworkLike] roc_auc(bn : T, data : Table, node : String) -> (Array[(Double, Double)], Double) {
  let states = bn.node_states().get(node).unwrap_or([])
  let columns = ground_truth_states(states, data.column(node))
  let ground_truth = build_ground_truth(columns, data.column(node))
  let predictions = prediction_columns(bn.predict_probability(data, node), node)
  let y_true = Array(capacity=0)
  let y_score = Array(capacity=0)
  for i in 0..<ground_truth.length() {
    for j in 0..<ground_truth[i].length() {
      y_true.push(ground_truth[i][j])
      // `predictions` holds one column per state, so the score of the state
      // `j` of the row `i` is `predictions[j][i]`.
      y_score.push(predictions[j][i])
    }
  }
  let (fpr, tpr, _) = roc_curve(y_true, y_score)
  let roc = Array(capacity=fpr.length())
  for i in 0..<fpr.length() {
    roc.push((fpr[i], tpr[i]))
  }
  (roc, auc(fpr, tpr))
}

///| Build a report showing the main classification metrics.
///
/// The report holds the precision, the recall, the F1 score and the support of
/// every class of the node, together with the micro, macro and weighted
/// averages. When the micro average is the accuracy of the predictions, it is
/// reported as `accuracy`, exactly like scikit-learn does.
pub fn[T : BayesianNetworkLike] classification_report(bn : T, data : Table, node : String) -> ClassificationReport {
  let predictions = bn.predict(data, node)
  let states = bn.node_states().get(node).unwrap_or([])
  let labels = states.copy()
  labels.sort_by(fn(a, b) -> Int { a.compare(b) })
  let y_true = data.column(node)
  let y_pred = predictions.column(node + "_prediction")
  let (precisions, recalls, f_scores, supports) = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels,
    Average::PerClass,
  )
  let entries = Map([], capacity=labels.length() + 3)
  for i in 0..<labels.length() {
    entries.set(
      node + "_" + labels[i].to_repr(),
      Scores::new(precisions[i], recalls[i], f_scores[i], supports[i]),
    )
  }
  // The micro average is the accuracy when every class of the network is
  // covered by the data, as in scikit-learn.
  let all_labels = unique_labels(y_true, y_pred)
  let mut covered = all_labels.length() == labels.length()
  for i in 0..<all_labels.length() {
    if value_index_of(labels, all_labels[i]) < 0 {
      covered = false
    }
  }
  let (micro_p, micro_r, micro_f, micro_s) = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels,
    Average::Micro,
  )
  let mut accuracy = None
  if covered {
    accuracy = Some(micro_p[0])
    entries.set(
      "accuracy",
      Scores::new(micro_p[0], micro_r[0], micro_f[0], micro_s[0]),
    )
  } else {
    entries.set(
      "micro avg",
      Scores::new(micro_p[0], micro_r[0], micro_f[0], micro_s[0]),
    )
  }
  let (macro_p, macro_r, macro_f, macro_s) = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels,
    Average::Macro,
  )
  entries.set(
    "macro avg",
    Scores::new(macro_p[0], macro_r[0], macro_f[0], macro_s[0]),
  )
  let (weighted_p, weighted_r, weighted_f, weighted_s) = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels,
    Average::Weighted,
  )
  entries.set(
    "weighted avg",
    Scores::new(weighted_p[0], weighted_r[0], weighted_f[0], weighted_s[0]),
  )
  ClassificationReport::{ entries, accuracy }
}

///| The position of a value inside a list of values, or `-1` when absent.
fn value_index_of(values : Array[@data.Value], v : @data.Value) -> Int {
  for i = 0; i < values.length(); i = i + 1 {
    if values[i].compare(v) == 0 {
      return i
    }
  }
  -1
}
