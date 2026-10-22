// Tests of the CSV and JSON interchange layer.

///| Assert that two doubles are close enough.
fn assert_close(a : Double, b : Double, tol : Double) -> Unit raise {
  let d = if a > b { a - b } else { b - a }
  assert_true(d <= tol)
}

///| The value of a cell of a frame, as the frame stores it.
fn cell(df : @data.DataFrame, row : Int, column : String) -> @data.Value {
  df.get_column(column).get(row)
}

///| The path of the file the file tests write to.
fn test_file(name : String) -> String {
  "src/io/" + name
}

///| Run an action that has to fail and return the error it raised.
fn expected_failure(action : () -> Unit raise @io.IoError) -> @io.IoError? {
  let mut outcome : @io.IoError? = None
  try {
    action()
  } catch {
    e => outcome = Some(e)
  }
  outcome
}

test "parse_csv reads the header and the rows" {
  let df = @io.parse_csv("name,age\nalice,30\nbob,41\n")
  assert_eq(df.columns(), ["name", "age"])
  assert_eq(df.n_cols(), 2)
  assert_eq(df.n_rows(), 2)
  assert_true(cell(df, 0, "name").equal(@data.Value::Str("alice")))
  assert_true(cell(df, 0, "age").equal(@data.Value::Int(30)))
  assert_true(cell(df, 1, "name").equal(@data.Value::Str("bob")))
  assert_true(cell(df, 1, "age").equal(@data.Value::Int(41)))
}

test "parse_csv keeps a quoted field that holds a comma" {
  let df = @io.parse_csv("name,note\nplain,\"alice, the first\"\n")
  assert_eq(df.n_rows(), 1)
  assert_true(cell(df, 0, "note").equal(@data.Value::Str("alice, the first")))
  assert_true(cell(df, 0, "name").equal(@data.Value::Str("plain")))
}

test "parse_csv unescapes a doubled quote inside a quoted field" {
  let df = @io.parse_csv("name,note\nplain,\"say \"\"hello\"\"\"\n")
  assert_eq(df.n_rows(), 1)
  assert_true(cell(df, 0, "note").equal(@data.Value::Str("say \"hello\"")))
  assert_true(cell(df, 0, "name").equal(@data.Value::Str("plain")))
}

test "parse_csv keeps a quoted field that holds a newline" {
  let df = @io.parse_csv("name,note\nplain,\"two\nlines\"\n")
  assert_eq(df.n_rows(), 1)
  assert_true(cell(df, 0, "note").equal(@data.Value::Str("two\nlines")))
  assert_true(cell(df, 0, "name").equal(@data.Value::Str("plain")))
}

test "parse_csv rejects a quoted field that is followed by other characters" {
  match expected_failure(() => { let _ = @io.parse_csv("\"a\"x,b\n") }) {
    Some(@io.IoError::FormatError(message)) => assert_true(message.length() > 0)
    _ => fail("expected a format error")
  }
}

test "parse_csv infers the type of every cell" {
  let df = @io.parse_csv("a,b,c,d,e,f\n,TRUE,-3,1.5,text,0\n")
  assert_eq(df.n_rows(), 1)
  assert_true(cell(df, 0, "a").equal(@data.Value::Null))
  assert_true(cell(df, 0, "b").equal(@data.Value::Bool(true)))
  assert_true(cell(df, 0, "c").equal(@data.Value::Int(-3)))
  assert_true(cell(df, 0, "d").equal(@data.Value::Float(1.5)))
  assert_true(cell(df, 0, "e").equal(@data.Value::Str("text")))
  assert_true(cell(df, 0, "f").equal(@data.Value::Int(0)))
}

test "parse_csv pads a short row and ignores the extra fields of a long row" {
  let df = @io.parse_csv("a,b,c\n1\n1,2,3,4,5\n")
  assert_eq(df.n_rows(), 2)
  assert_true(cell(df, 0, "a").equal(@data.Value::Int(1)))
  assert_true(cell(df, 0, "b").equal(@data.Value::Null))
  assert_true(cell(df, 0, "c").equal(@data.Value::Null))
  assert_true(cell(df, 1, "a").equal(@data.Value::Int(1)))
  assert_true(cell(df, 1, "b").equal(@data.Value::Int(2)))
  assert_true(cell(df, 1, "c").equal(@data.Value::Int(3)))
  assert_eq(df.n_cols(), 3)
}

test "parse_csv strips a leading byte order mark" {
  let df = @io.parse_csv("\u{FEFF}name,age\nalice,30\n")
  assert_eq(df.columns(), ["name", "age"])
  assert_eq(df.n_rows(), 1)
  assert_true(cell(df, 0, "name").equal(@data.Value::Str("alice")))
}

test "parse_csv turns an empty line into a row of nulls and drops the last one" {
  let df = @io.parse_csv("a,b\n1,2\n\n3,4\n")
  assert_eq(df.n_rows(), 3)
  assert_true(cell(df, 1, "a").equal(@data.Value::Null))
  assert_true(cell(df, 1, "b").equal(@data.Value::Null))
  assert_true(cell(df, 2, "a").equal(@data.Value::Int(3)))
}

test "render_csv writes the header and one line per row" {
  let df = @io.parse_csv("name,age\nalice,30\nbob,41\n")
  assert_eq(@io.render_csv(df), "name,age\nalice,30\nbob,41\n")
}

test "render_csv quotes the fields that need it" {
  let df = @data.DataFrame::from_records(
    [[
      @data.Value::Str("a,b"),
      @data.Value::Str("say \"hi\""),
      @data.Value::Str("two\nlines"),
      @data.Value::Str(" padded "),
      @data.Value::Str("plain"),
    ]],
    ["one", "two", "three", "four", "five"],
  )
  assert_eq(
    @io.render_csv(df),
    "one,two,three,four,five\n\"a,b\",\"say \"\"hi\"\"\",\"two\nlines\",\" padded \",plain\n",
  )
}

test "render_csv and parse_csv round trip" {
  let text = "name,age,score\nalice,30,1.5\nbob,41,2\n"
  let df = @io.parse_csv(text)
  assert_eq(@io.render_csv(df), text)
  assert_true(@io.parse_csv(@io.render_csv(df)).equals(df))
}

test "read_csv and write_csv round trip through a file" {
  let path = test_file("_io_test_roundtrip.csv")
  let df = @io.parse_csv("name,age,score\nalice,30,1.5\nbob,41,2\n")
  @io.write_csv(path, df) catch {
    e => fail(e.to_string())
  }
  let back = @io.read_csv(path) catch {
    e => fail(e.to_string())
  }
  @fs.remove_file(path) catch {
    _ => ()
  }
  assert_true(back.equals(df))
  assert_eq(back.n_rows(), 2)
  assert_eq(back.columns(), ["name", "age", "score"])
}

test "read_csv reports a missing file as an IO failure" {
  match expected_failure(() => { let _ = @io.read_csv(test_file("_io_test_absent.csv")) }) {
    Some(@io.IoError::IoFailure(message)) => assert_true(message.length() > 0)
    _ => fail("expected an IO failure")
  }
}

test "structure_to_json writes the nodes and the edges" {
  let structure = @graph.StructureModel::new()
  structure.add_node("a")
  structure.add_node("b")
  structure.add_weighted_edge("b", "a", 0.5, @graph.EdgeOrigin::Unknown)
  let text = @io.structure_to_json(structure)
  assert_true(text.contains("\"nodes\""))
  assert_true(text.contains("\"edges\""))
  assert_true(text.contains("\"a\""))
  assert_true(text.contains("\"from\":\"b\""))
  assert_true(text.contains("\"to\":\"a\""))
  assert_true(text.contains("\"weight\":0.5"))
}

test "structure_from_json rebuilds the structure" {
  let structure = @io.structure_from_json(
    "{\"nodes\":[\"a\",\"b\"],\"edges\":[{\"from\":\"b\",\"to\":\"a\",\"weight\":0.5}]}",
  )
  assert_eq(structure.nodes(), ["a", "b"])
  assert_eq(structure.edges(), [("b", "a")])
  match structure.edge_weight("b", "a") {
    Some(weight) => assert_close(weight, 0.5, 1.0e-12)
    None => fail("the edge has no weight")
  }
}

test "structure_to_json and structure_from_json round trip" {
  let structure = @graph.StructureModel::new()
  structure.add_node("a")
  structure.add_node("b")
  structure.add_node("isolated")
  structure.add_weighted_edge("b", "a", 0.0, @graph.EdgeOrigin::Unknown)
  structure.add_weighted_edge("a", "b", -1.5, @graph.EdgeOrigin::Unknown)
  let back = @io.structure_from_json(@io.structure_to_json(structure))
  assert_eq(back.nodes(), structure.nodes())
  assert_eq(back.edges(), structure.edges())
  assert_eq(back.weighted_edges().length(), 2)
  match back.edge_weight("b", "a") {
    Some(weight) => assert_close(weight, 0.0, 1.0e-12)
    None => fail("the edge has no weight")
  }
  match back.edge_weight("a", "b") {
    Some(weight) => assert_close(weight, -1.5, 1.0e-12)
    None => fail("the edge has no weight")
  }
  assert_true(back.has_node("isolated"))
}

test "structure_from_json rejects a malformed document" {
  match expected_failure(() => { let _ = @io.structure_from_json("not json at all") }) {
    Some(@io.IoError::FormatError(message)) => assert_true(message.length() > 0)
    _ => fail("expected a format error")
  }
  match expected_failure(() => { let _ = @io.structure_from_json("{\"edges\":[]}") }) {
    Some(@io.IoError::FormatError(_)) => ()
    _ => fail("expected a format error")
  }
  match
    expected_failure(() => {
      let _ = @io.structure_from_json(
        "{\"nodes\":[\"a\"],\"edges\":[{\"to\":\"a\",\"weight\":1.0}]}",
      )
    }) {
    Some(@io.IoError::FormatError(_)) => ()
    _ => fail("expected a format error")
  }
  match
    expected_failure(() => {
      let _ = @io.structure_from_json(
        "{\"nodes\":[\"a\"],\"edges\":[{\"from\":\"a\",\"to\":\"b\",\"weight\":\"x\"}]}",
      )
    }) {
    Some(@io.IoError::FormatError(_)) => ()
    _ => fail("expected a format error")
  }
}
