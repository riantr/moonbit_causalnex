///| The fixtures of `tests/conftest.py` used by the inference tests.
///
///| The chain network of the Python fixture is built from random data; the
///| port uses a deterministic dataset with the same shape. The assertions of
///| the test only depend on the structure of the network, not on the values.

///| The data of the chain network: 50 samples of five binary variables.
pub fn chain_data() -> @data.DataFrame {
  let records = Array(capacity=0)
  let mut seed = 12345
  for _ in 0..<50 {
    let row = Array(capacity=0)
    for _ in 0..<5 {
      seed = (seed * 1103515245 + 12345) % 1073741824
      let value = if seed % 10 > 6 { 1 } else { 0 }
      row.push(@data.Value::Int(value))
    }
    records.push(row)
  }
  @data.DataFrame::from_records(records, ["a", "b", "c", "d", "e"])
}

///| The chain network: a → b → c → d → e.
///
///| The network is used to test the interventions that split the graph into
///| sub graphs.
pub fn chain_network() -> @network.BayesianNetwork {
  let model = @graph.StructureModel::new()
  model.add_edges_from(
    [
      ("a", "b"),
      ("b", "c"),
      ("c", "d"),
      ("d", "e"),
    ],
    @graph.EdgeOrigin::Unknown,
  )
  let bn = @network.BayesianNetwork::new(model).unwrap()
  let bn = bn.fit_node_states(chain_data()).unwrap()
  bn.fit_cpds(chain_data(), "BayesianEstimator", "K2", 0.0).unwrap()
}

///| The structure of the training data with the invalid variable name.
pub fn bad_name_model() -> @graph.StructureModel {
  let model = @graph.StructureModel::new()
  model.add_edges_from(
    [
      ("b", "$a"),
      ("b", "c"),
      ("d", "$a"),
      ("d", "b"),
      ("d", "c"),
      ("e", "b"),
      ("e", "c"),
    ],
    @graph.EdgeOrigin::Unknown,
  )
  model
}

///| The training data in integer index form, with the invalid variable name.
pub fn bad_name_data() -> @data.DataFrame {
  let records = @network.train_data_idx().to_records()
  @data.DataFrame::from_records(records, ["$a", "b", "c", "d", "e"])
}
