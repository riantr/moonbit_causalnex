// Classification and ranking metrics.
//
// The Python implementation delegates to scikit-learn. This module
// reimplements the definitions the ported code needs: the receiver operating
// characteristic curve, the area under that curve, and the precision, recall,
// F1 score and support of every class together with the micro, macro and
// weighted averages.

///| The averaging method of a precision/recall report.
///
/// `PerClass` returns the scores of every label, like the `average=None` of
/// scikit-learn.
pub(all) enum Average {
  PerClass
  Micro
  Macro
  Weighted
}

///| The precision, recall, F1 score and support of a class or of an average.
pub struct Scores {
  precision : Double
  recall : Double
  f1_score : Double
  support : Int
}

///| The precision, recall, F1 score and support of a class or of an average.
pub fn Scores::new(
  precision : Double,
  recall : Double,
  f1_score : Double,
  support : Int,
) -> Scores {
  Scores::{ precision, recall, f1_score, support }
}

///| Divide, reporting zero when the denominator is zero.
///
/// Mirrors scikit-learn's `_prf_divide` with `zero_division="warn"`.
fn prf_divide(numerator : Double, denominator : Double) -> Double {
  if denominator == 0.0 {
    0.0
  } else {
    numerator / denominator
  }
}

///| The F1 score of a precision/recall pair.
fn f_score(precision : Double, recall : Double) -> Double {
  let denom = precision + recall
  if denom == 0.0 {
    0.0
  } else {
    2.0 * precision * recall / denom
  }
}

///| The sorted distinct values of two arrays.
fn unique_labels(
  y_true : Array[@data.Value],
  y_pred : Array[@data.Value],
) -> Array[@data.Value] {
  let seen = Map([], capacity=16)
  for v in y_true {
    seen.set(v.key(), v)
  }
  for v in y_pred {
    seen.set(v.key(), v)
  }
  let out = Array(capacity=seen.length())
  for v in seen.values() {
    out.push(v)
  }
  out.sort_by(fn(a, b) -> Int { a.compare(b) })
  out
}

///| Compute the receiver operating characteristic curve.
///
/// Returns the false positive rates, the true positive rates and the
/// thresholds. The curve starts at `(0, 0)` and ends at `(1, 1)`; the
/// intermediate points that cannot appear on a plotted curve are dropped, as
/// scikit-learn does with `drop_intermediate=True`.
pub fn roc_curve(
  y_true : Array[Int],
  y_score : Array[Double],
) -> (Array[Double], Array[Double], Array[Double]) {
  let n = y_true.length()
  // Sort the scores in decreasing order; tied scores keep the reverse of the
  // original order, like `numpy.argsort(kind="mergesort")[::-1]`.
  let order = @util.iota(n)
  order.sort_by(fn(a, b) -> Int {
    if y_score[a] < y_score[b] {
      1
    } else if y_score[a] > y_score[b] {
      -1
    } else {
      b - a
    }
  })
  let sorted_score = Array(capacity=n)
  let sorted_true = Array(capacity=n)
  for i in 0..<n {
    sorted_score.push(y_score[order[i]])
    sorted_true.push(y_true[order[i]])
  }
  // The index of the last sample of every group of tied scores.
  let threshold_idxs = Array(capacity=0)
  for i in 0..<(n - 1) {
    if sorted_score[i] != sorted_score[i + 1] {
      threshold_idxs.push(i)
    }
  }
  threshold_idxs.push(n - 1)
  // The cumulative number of positive samples.
  let cumulative = Array(capacity=n)
  let mut acc = 0
  for i in 0..<n {
    acc = acc + sorted_true[i]
    cumulative.push(acc)
  }
  let mut fps = Array(capacity=threshold_idxs.length())
  let mut tps = Array(capacity=threshold_idxs.length())
  for i in 0..<threshold_idxs.length() {
    let t = threshold_idxs[i]
    let tp = cumulative[t]
    tps.push(tp)
    fps.push(t + 1 - tp)
  }
  // Drop the points that are collinear with their neighbours.
  if fps.length() > 2 {
    let keep = Array(capacity=0)
    for i in 0..<fps.length() {
      if i == 0 || i == fps.length() - 1 {
        keep.push(i)
      } else if fps[i + 1] != fps[i - 1] || tps[i + 1] != tps[i - 1] {
        keep.push(i)
      }
    }
    let kept_fps = Array(capacity=keep.length())
    let kept_tps = Array(capacity=keep.length())
    for i in 0..<keep.length() {
      kept_fps.push(fps[keep[i]])
      kept_tps.push(tps[keep[i]])
    }
    fps = kept_fps
    tps = kept_tps
  }
  // The curve starts at (0, 0).
  let final_fps = Array(capacity=fps.length() + 1)
  let final_tps = Array(capacity=tps.length() + 1)
  final_fps.push(0)
  final_tps.push(0)
  for i in 0..<fps.length() {
    final_fps.push(fps[i])
    final_tps.push(tps[i])
  }
  let fpr = Array(capacity=final_fps.length())
  let tpr = Array(capacity=final_tps.length())
  let thresholds = Array(capacity=final_fps.length())
  let last_fps = final_fps[final_fps.length() - 1].to_double()
  let last_tps = final_tps[final_tps.length() - 1].to_double()
  for i in 0..<final_fps.length() {
    fpr.push(final_fps[i].to_double() / last_fps)
    tpr.push(final_tps[i].to_double() / last_tps)
    thresholds.push(if i == 0 { 0.0 } else { sorted_score[threshold_idxs[i - 1]] })
  }
  (fpr, tpr, thresholds)
}

///| The area under a curve, computed with the trapezoidal rule.
///
/// Mirrors `sklearn.metrics.auc`.
pub fn auc(x : Array[Double], y : Array[Double]) -> Double {
  let mut area = 0.0
  for i in 0..<(x.length() - 1) {
    area = area + (x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2.0
  }
  area
}

///| The precision, recall, F1 score and support of every label.
///
/// With `average = None` the scores of every label are returned, otherwise the
/// scores of the requested average are returned.
pub fn precision_recall_fscore_support(
  y_true : Array[@data.Value],
  y_pred : Array[@data.Value],
  labels : Array[@data.Value],
  average : Average,
) -> (Array[Double], Array[Double], Array[Double], Array[Int]) {
  let precisions = Array(capacity=labels.length())
  let recalls = Array(capacity=labels.length())
  let f_scores = Array(capacity=labels.length())
  let supports = Array(capacity=labels.length())
  let mut total_tp = 0
  let mut total_pred = 0
  let mut total_true = 0
  for label in labels {
    let mut tp = 0
    let mut pred_sum = 0
    let mut true_sum = 0
    for i in 0..<y_true.length() {
      let is_true = y_true[i].compare(label) == 0
      let is_pred = y_pred[i].compare(label) == 0
      if is_pred {
        pred_sum = pred_sum + 1
      }
      if is_true {
        true_sum = true_sum + 1
      }
      if is_true && is_pred {
        tp = tp + 1
      }
    }
    let precision = prf_divide(tp.to_double(), pred_sum.to_double())
    let recall = prf_divide(tp.to_double(), true_sum.to_double())
    precisions.push(precision)
    recalls.push(recall)
    f_scores.push(f_score(precision, recall))
    supports.push(true_sum)
    total_tp = total_tp + tp
    total_pred = total_pred + pred_sum
    total_true = total_true + true_sum
  }
  match average {
    PerClass => (precisions, recalls, f_scores, supports)
    Micro => {
      let precision = prf_divide(total_tp.to_double(), total_pred.to_double())
      let recall = prf_divide(total_tp.to_double(), total_true.to_double())
      let mut total_support = 0
      for s in supports {
        total_support = total_support + s
      }
      (
        [precision],
        [recall],
        [f_score(precision, recall)],
        [total_support],
      )
    }
    Macro => {
      let mut total_support = 0
      for s in supports {
        total_support = total_support + s
      }
      (
        [mean_of(precisions)],
        [mean_of(recalls)],
        [mean_of(f_scores)],
        [total_support],
      )
    }
    Weighted => {
      let mut total_support = 0
      for s in supports {
        total_support = total_support + s
      }
      let mut precision = 0.0
      let mut recall = 0.0
      let mut f = 0.0
      if total_support > 0 {
        for i in 0..<supports.length() {
          let w = supports[i].to_double()
          precision = precision + w * precisions[i]
          recall = recall + w * recalls[i]
          f = f + w * f_scores[i]
        }
        precision = precision / total_support.to_double()
        recall = recall / total_support.to_double()
        f = f / total_support.to_double()
      }
      ([precision], [recall], [f], [total_support])
    }
  }
}

///| The mean of an array of doubles.
fn mean_of(values : Array[Double]) -> Double {
  if values.length() == 0 {
    return 0.0
  }
  let mut total = 0.0
  for v in values {
    total = total + v
  }
  total / values.length().to_double()
}
