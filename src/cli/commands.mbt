///| The `learn` command: learn a structure from a CSV file.
fn cmd_learn(matches : @argparse.Matches) -> Int {
  let input = option_or(matches, "input", "")
  let threshold = match double_option(matches, "threshold") {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  let lasso = match double_option(matches, "lasso") {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  let frame = try {
    @io.read_csv(input)
  } catch {
    err => {
      eprintln("cannot read " + input + ": " + err.to_string())
      return EXIT_FAILURE
    }
  }
  let columns = frame.numeric_columns()
  if columns.length() == 0 {
    eprintln("the file " + input + " has no numeric column")
    return EXIT_FAILURE
  }
  let data = frame.select(columns)
  let learned = if lasso > 0.0 {
    @notears.from_pandas_lasso(data, lasso, w_threshold=threshold)
  } else {
    @notears.from_pandas(data, w_threshold=threshold)
  }
  let structure = match learned {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_FAILURE
    }
  }
  // The optimiser can leave a few very small edges behind, and a cycle of
  // such edges is not a structure the inference engine can use.
  structure.threshold_till_dag()
  emit(@io.structure_to_json(structure), option_value(matches, "output"))
}

///| The `infer` command: query or intervene on a learned structure.
fn cmd_infer(matches : @argparse.Matches) -> Int {
  let input = option_or(matches, "input", "")
  let graph_path = option_or(matches, "graph", "")
  let frame = try {
    @io.read_csv(input)
  } catch {
    err => {
      eprintln("cannot read " + input + ": " + err.to_string())
      return EXIT_FAILURE
    }
  }
  let text = try {
    @fs.read_file_to_string(graph_path)
  } catch {
    err => {
      eprintln("cannot read " + graph_path + ": " + fs_message(err))
      return EXIT_FAILURE
    }
  }
  let structure = try {
    @io.structure_from_json(text)
  } catch {
    err => {
      eprintln("cannot read the structure: " + err.to_string())
      return EXIT_FAILURE
    }
  }
  let nodes = structure.nodes()
  let available = frame.columns()
  for node in nodes {
    if !available.contains(node) {
      eprintln("the file " + input + " has no column named " + node)
      return EXIT_FAILURE
    }
  }
  let data = frame.select(nodes)
  let network = match @network.BayesianNetwork::new(structure) {
    Ok(value) => value
    Err(err) => {
      eprintln(err.message())
      return EXIT_FAILURE
    }
  }
  let fitted = match network.fit_node_states_and_cpds(
    data,
    "MaximumLikelihoodEstimator",
    "",
    0.0,
  ) {
    Ok(value) => value
    Err(err) => {
      eprintln(err.message())
      return EXIT_FAILURE
    }
  }
  let mut engine = match @inference.InferenceEngine::new(fitted) {
    Ok(value) => value
    Err(err) => {
      eprintln(err.message())
      return EXIT_FAILURE
    }
  }
  match option_value(matches, "intervene") {
    Some(spec) => {
      let pair = match split_pair(spec) {
        Some(value) => value
        None => {
          eprintln("the intervention must look like NODE=STATE")
          return EXIT_USAGE
        }
      }
      let result = engine.do_intervention(pair.0, @data.Value::Str(pair.1))
      match result {
        Ok(value) => engine = value
        Err(err) => {
          eprintln(err.message())
          return EXIT_FAILURE
        }
      }
    }
    None => ()
  }
  let observations : Map[String, @data.Value] = Map([], capacity=0)
  match option_value(matches, "evidence") {
    Some(spec) => {
      for item in split_list(spec) {
        let pair = match split_pair(item) {
          Some(value) => value
          None => {
            eprintln("the evidence must look like NODE=STATE")
            return EXIT_USAGE
          }
        }
        observations.set(pair.0, @data.Value::Str(pair.1))
      }
    }
    None => ()
  }
  let marginals = match engine.query(observations) {
    Ok(value) => value
    Err(err) => {
      eprintln(err.message())
      return EXIT_FAILURE
    }
  }
  let wanted = match option_value(matches, "query") {
    Some(spec) => split_list(spec)
    None => nodes
  }
  for node in wanted {
    if !nodes.contains(node) {
      eprintln("the structure has no node named " + node)
      return EXIT_USAGE
    }
  }
  emit(marginals_json(marginals, wanted), option_value(matches, "output"))
}

///| The `discretise` command: bin the continuous columns of a CSV file.
fn cmd_discretise(matches : @argparse.Matches) -> Int {
  let input = option_or(matches, "input", "")
  let method_name = option_or(matches, "method", "quantile")
  let buckets = match int_option(matches, "buckets") {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  let percentile = match double_option(matches, "outlier-percentile") {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  let split_points = match option_value(matches, "split-points") {
    Some(text) =>
      match double_list(text) {
        Ok(values) => Some(values)
        Err(message) => {
          eprintln(message)
          return EXIT_USAGE
        }
      }
    None => None
  }
  let percentiles = match option_value(matches, "percentiles") {
    Some(text) =>
      match double_list(text) {
        Ok(values) => Some(values)
        Err(message) => {
          eprintln(message)
          return EXIT_USAGE
        }
      }
    None => None
  }
  let frame = try {
    @io.read_csv(input)
  } catch {
    err => {
      eprintln("cannot read " + input + ": " + err.to_string())
      return EXIT_FAILURE
    }
  }
  let columns = frame.numeric_columns()
  if columns.length() == 0 {
    eprintln("the file " + input + " has no numeric column")
    return EXIT_FAILURE
  }
  let discretiser = match @discretiser.Discretiser::new(
    method_name,
    Some(buckets),
    Some(percentile),
    split_points,
    percentiles,
  ) {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  let result = frame.copy()
  for column in columns {
    let values = frame.get_column(column).to_float_array()
    let bins = match discretiser.fit_transform(values) {
      Ok(value) => value
      Err(message) => {
        eprintln(message)
        return EXIT_FAILURE
      }
    }
    let cells = Array(capacity=0)
    for bin in bins {
      cells.push(@data.Value::Int(bin))
    }
    result.assign_series(@data.Series::named(column, cells))
  }
  emit(@io.render_csv(result), option_value(matches, "output"))
}

///| The `generate` command: write synthetic causal data to a CSV file.
fn cmd_generate(matches : @argparse.Matches) -> Int {
  let rows = match int_option(matches, "rows") {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  let columns_count = match int_option(matches, "cols") {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  let seed = match int_option(matches, "seed") {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_USAGE
    }
  }
  if rows < 1 {
    eprintln("rows must be at least 1")
    return EXIT_USAGE
  }
  if columns_count < 2 {
    eprintln("cols must be at least 2")
    return EXIT_USAGE
  }
  let structure = random_structure(columns_count, seed)
  let table = match @datagen.generate_continuous_dataframe(
    structure,
    rows,
    seed=seed,
  ) {
    Ok(value) => value
    Err(message) => {
      eprintln(message)
      return EXIT_FAILURE
    }
  }
  let names = table.columns()
  let matrix = table.to_matrix()
  let records = Array(capacity=0)
  for row in matrix {
    let cells = Array(capacity=0)
    for value in row {
      cells.push(@data.Value::Float(value))
    }
    records.push(cells)
  }
  let frame = @data.DataFrame::from_records(records, names)
  emit(@io.render_csv(frame), option_value(matches, "output"))
}

///| A random acyclic structure with the given number of nodes.
///
/// The structure only depends on the seed, so the same seed always gives the
/// same graph.
fn random_structure(n_nodes : Int, seed : Int) -> @graph.StructureModel {
  let structure = @graph.StructureModel::new()
  let mut index = 0
  while index < n_nodes {
    structure.add_node("x" + index.to_string())
    index = index + 1
  }
  let mut state = seed % 65537
  if state <= 0 {
    state = 1
  }
  let mut target = 1
  while target < n_nodes {
    let mut source = 0
    while source < target {
      state = next_random(state)
      if state % 100 < 40 {
        let weight = (state % 200 - 100).to_double() / 100.0
        structure.add_weighted_edge(
          "x" + source.to_string(),
          "x" + target.to_string(),
          weight,
          @graph.EdgeOrigin::Unknown,
        )
      }
      source = source + 1
    }
    target = target + 1
  }
  structure
}

///| The next value of the generator that builds the structure.
///
/// This is the Lehmer generator with the multiplier 75 and the modulus
/// 65537; the values stay small enough for every target.
fn next_random(state : Int) -> Int {
  (state * 75 + 74) % 65537
}

///| Render the marginals as a JSON document.
fn marginals_json(
  marginals : @inference.Marginals,
  wanted : Array[String],
) -> String {
  let out = StringBuilder()
  out.write_string("{\"marginals\":{")
  let mut first = true
  for node in wanted {
    match marginals.get(node) {
      Some(distribution) => {
        if !first {
          out.write_string(",")
        }
        first = false
        out.write_string(json_string(node))
        out.write_string(":{")
        let states = Array(capacity=0)
        for entry in distribution {
          states.push(entry.0)
        }
        states.sort_by(fn(a, b) -> Int { a.lexical_compare(b) })
        let mut inner_first = true
        for state in states {
          if !inner_first {
            out.write_string(",")
          }
          inner_first = false
          out.write_string(json_string(state))
          out.write_string(":")
          out.write_string(distribution.get(state).unwrap_or(0.0).to_string())
        }
        out.write_string("}")
      }
      None => ()
    }
  }
  out.write_string("}}")
  out.to_string()
}

///| Render a string as a JSON value.
fn json_string(text : String) -> String {
  let out = StringBuilder()
  out.write_char('"')
  for ch in text {
    match ch {
      '"' => out.write_string("\\\"")
      '\\' => out.write_string("\\\\")
      '\n' => out.write_string("\\n")
      '\r' => out.write_string("\\r")
      '\t' => out.write_string("\\t")
      _ => out.write_char(ch)
    }
  }
  out.write_char('"')
  out.to_string()
}
