///| Root facade of the causalnex MoonBit port.
///|
///| The port mirrors the Python package layout one to one. The modules below
///| are the stable public entry points; the `src/<name>` packages hold the
///| implementation.
///|
///| See `docs/FOUNDATION_API.md` for the foundation API and `AGENTS.md` for
///| the project conventions.

///| Build a structure model from a list of `(from, to)` edges.
pub fn structure_model(
  edges : Array[(String, String)],
) -> @graph.StructureModel {
  @graph.StructureModel::from_edges(edges, @graph.EdgeOrigin::Unknown)
}

///| Build a structure model from a list of `(from, to)` edges, marking the
///| origin of every edge.
pub fn structure_model_with_origin(
  edges : Array[(String, String)],
  origin : @graph.EdgeOrigin,
) -> @graph.StructureModel {
  @graph.StructureModel::from_edges(edges, origin)
}

///| Build a data frame from a map of column name to string values.
pub fn dataframe_from_strings(
  columns : Map[String, Array[String]],
) -> @data.DataFrame {
  let df = @data.DataFrame::new()
  for name in columns.keys() {
    df.assign(name, @data.DataFrame::from_column(name, columns.get(name).unwrap_or([])).get_column(name).to_values())
  }
  df
}

///| The `n x n` identity matrix.
pub fn identity_matrix(n : Int) -> @linalg.Matrix {
  @linalg.Matrix::identity(n)
}

///| Minimise `f` over `x0` with box constraints, using L-BFGS-B.
pub fn minimize(
  x0 : Array[Double],
  bounds : Array[@optim.Bound],
  f : (Array[Double]) -> Double,
  grad : (Array[Double]) -> Array[Double],
  max_iter : Int,
) -> @optim.OptResult {
  @optim.lbfgsb(x0, bounds, f, grad, max_iter, 1.0e-9, 1.0e-9)
}

///| Plot a structure model.
pub fn plot_structure(
  sm : @graph.StructureModel,
) -> @plots.PlotGraph {
  @plots.plot_structure(
    sm,
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
    Map([], capacity=0),
  )
}
