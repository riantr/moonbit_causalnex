// JSON interchange for the structure model.
//
// A structure is written as the nodes it holds and the edges between them:
//
// ```json
// {"nodes": ["a", "b"], "edges": [{"from": "b", "to": "a", "weight": 0.5}]}
// ```

///| Serialize a structure model into a JSON document.
pub fn structure_to_json(g : @graph.StructureModel) -> String {
  let nodes : Array[Json] = Array(capacity=0)
  for name in g.nodes() {
    nodes.push(Json::string(name))
  }
  let edges : Array[Json] = Array(capacity=0)
  for edge in g.weighted_edges() {
    edges.push(
      Json::object({
        "from": Json::string(edge.0),
        "to": Json::string(edge.1),
        "weight": Json::number(edge.2),
      }),
    )
  }
  Json::object({
    "nodes": Json::array(nodes),
    "edges": Json::array(edges),
  }).stringify()
}

///| Parse a structure model from a JSON document.
pub fn structure_from_json(text : String) -> @graph.StructureModel raise IoError {
  let json = @json.parse(text.to_string_view()) catch {
    e => raise IoError::FormatError("the document is not valid JSON: " + e.to_string())
  }
  let members = match json {
    Json::Object(fields) => fields
    _ =>
      raise IoError::FormatError(
        "the document must be an object with a \"nodes\" and an \"edges\" array",
      )
  }
  let nodes = match members.get("nodes") {
    Some(Json::Array(items)) => items
    Some(_) => raise IoError::FormatError("\"nodes\" must be an array of strings")
    None => raise IoError::FormatError("the document has no \"nodes\" array")
  }
  let edges = match members.get("edges") {
    Some(Json::Array(items)) => items
    Some(_) => raise IoError::FormatError("\"edges\" must be an array of edge objects")
    None => raise IoError::FormatError("the document has no \"edges\" array")
  }
  let structure = @graph.StructureModel::new()
  for node in nodes {
    match node {
      Json::String(name) => structure.add_node(name)
      _ => raise IoError::FormatError("\"nodes\" must be an array of strings")
    }
  }
  for edge in edges {
    match edge {
      Json::Object(fields) => {
        let from = match fields.get("from") {
          Some(Json::String(name)) => name
          _ => raise IoError::FormatError("an edge has no \"from\" name")
        }
        let to = match fields.get("to") {
          Some(Json::String(name)) => name
          _ => raise IoError::FormatError("an edge has no \"to\" name")
        }
        let weight = match fields.get("weight") {
          Some(Json::Number(value, ..)) => value
          _ => raise IoError::FormatError("an edge has no numeric \"weight\"")
        }
        structure.add_weighted_edge(from, to, weight, @graph.EdgeOrigin::Unknown)
      }
      _ => raise IoError::FormatError("\"edges\" must be an array of edge objects")
    }
  }
  structure
}
