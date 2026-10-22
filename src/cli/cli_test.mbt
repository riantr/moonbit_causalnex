// Tests of the command line interface of the port.

///| The directory the test files live in.
fn work_dir() -> String {
  @env.current_dir().unwrap_or(".")
}

///| Write a text to a file of the working directory and return its path.
fn write_file(name : String, text : String) -> String raise {
  let path = work_dir() + "/" + name
  @fs.write_string_to_file(path, text)
  path
}

///| Read a file of the working directory.
fn read_file(name : String) -> String raise {
  @fs.read_file_to_string(work_dir() + "/" + name)
}

///| Remove a file of the working directory.
fn remove_file(name : String) -> Unit raise {
  @fs.remove_file(work_dir() + "/" + name)
}

///| A small linear data set with the columns x, y and z.
fn sample_csv() -> String {
  let out = StringBuilder()
  out.write_string("x,y,z\n")
  let mut index = 0
  while index < 60 {
    let x = index.to_double() * 0.5
    let y = 2.0 * x + (index % 3).to_double() * 0.1
    let z = -1.5 * y + (index % 5).to_double() * 0.2
    out.write_string(x.to_string() + "," + y.to_string() + "," + z.to_string() + "\n")
    index = index + 1
  }
  out.to_string()
}

///| A structure with the chain x -> y -> z.
fn sample_graph() -> String {
  "{\"nodes\":[\"x\",\"y\",\"z\"],\"edges\":[" +
  "{\"from\":\"x\",\"to\":\"y\",\"weight\":2.0}," +
  "{\"from\":\"y\",\"to\":\"z\",\"weight\":-1.5}]}"
}

test "no argument is a usage error" {
  assert_eq(@cli.run([]), @cli.EXIT_USAGE)
}

test "the version is printed and the run succeeds" {
  assert_eq(@cli.run(["--version"]), @cli.EXIT_OK)
}

test "an unknown command is a usage error" {
  assert_eq(@cli.run(["nosuchcommand"]), @cli.EXIT_USAGE)
}

test "a missing required option is a usage error" {
  assert_eq(@cli.run(["learn"]), @cli.EXIT_USAGE)
}

test "an unknown option is a usage error" {
  assert_eq(@cli.run(["learn", "--nope"]), @cli.EXIT_USAGE)
}

test "the help of a command succeeds" {
  assert_eq(@cli.run(["learn", "--help"]), @cli.EXIT_OK)
}

test "a missing input file is a failure" {
  let path = work_dir() + "/_cli_test_absent.csv"
  assert_eq(
    @cli.run(["learn", "--input", path]),
    @cli.EXIT_FAILURE,
  )
}

test "a threshold that is not a number is a usage error" {
  let path = write_file("_cli_test_data.csv", sample_csv())
  assert_eq(
    @cli.run(["learn", "--input", path, "--threshold", "abc"]),
    @cli.EXIT_USAGE,
  )
  remove_file("_cli_test_data.csv")
}

test "learn writes a structure with the nodes and the edges" {
  let path = write_file("_cli_test_data.csv", sample_csv())
  let graph = work_dir() + "/_cli_test_graph.json"
  assert_eq(
    @cli.run(["learn", "--input", path, "--output", graph]),
    @cli.EXIT_OK,
  )
  let text = read_file("_cli_test_graph.json")
  assert_true(text.contains("\"nodes\""))
  assert_true(text.contains("\"edges\""))
  remove_file("_cli_test_data.csv")
  remove_file("_cli_test_graph.json")
}

test "learn fails when the file has no numeric column" {
  let path = write_file("_cli_test_text.csv", "name\nalpha\nbeta\n")
  assert_eq(
    @cli.run(["learn", "--input", path]),
    @cli.EXIT_FAILURE,
  )
  remove_file("_cli_test_text.csv")
}

test "infer reports the marginals of the structure" {
  let path = write_file("_cli_test_data.csv", sample_csv())
  let graph = write_file("_cli_test_graph.json", sample_graph())
  let out = work_dir() + "/_cli_test_marginals.json"
  assert_eq(
    @cli.run(["infer", "--input", path, "--graph", graph, "--output", out]),
    @cli.EXIT_OK,
  )
  let text = read_file("_cli_test_marginals.json")
  assert_true(text.contains("\"marginals\""))
  assert_true(text.contains("\"x\""))
  assert_true(text.contains("\"y\""))
  remove_file("_cli_test_data.csv")
  remove_file("_cli_test_graph.json")
  remove_file("_cli_test_marginals.json")
}

test "infer reports only the variables of the query" {
  let path = write_file("_cli_test_data.csv", sample_csv())
  let graph = write_file("_cli_test_graph.json", sample_graph())
  let out = work_dir() + "/_cli_test_marginals.json"
  assert_eq(
    @cli.run([
      "infer",
      "--input",
      path,
      "--graph",
      graph,
      "--query",
      "y",
      "--output",
      out,
    ]),
    @cli.EXIT_OK,
  )
  let text = read_file("_cli_test_marginals.json")
  assert_true(text.contains("\"y\""))
  assert_true(!text.contains("\"x\""))
  remove_file("_cli_test_data.csv")
  remove_file("_cli_test_graph.json")
  remove_file("_cli_test_marginals.json")
}

test "infer fails when a column of the structure is missing" {
  let path = write_file("_cli_test_data.csv", "x,y\n1.0,2.0\n")
  let graph = write_file("_cli_test_graph.json", sample_graph())
  assert_eq(
    @cli.run(["infer", "--input", path, "--graph", graph]),
    @cli.EXIT_FAILURE,
  )
  remove_file("_cli_test_data.csv")
  remove_file("_cli_test_graph.json")
}

test "infer fails when the query names a node of no structure" {
  let path = write_file("_cli_test_data.csv", sample_csv())
  let graph = write_file("_cli_test_graph.json", sample_graph())
  assert_eq(
    @cli.run(["infer", "--input", path, "--graph", graph, "--query", "nosuchnode"]),
    @cli.EXIT_USAGE,
  )
  remove_file("_cli_test_data.csv")
  remove_file("_cli_test_graph.json")
}

test "infer fails when the structure cannot be read" {  let path = write_file("_cli_test_data.csv", sample_csv())
  let graph = write_file("_cli_test_graph.json", "not json at all")
  assert_eq(
    @cli.run(["infer", "--input", path, "--graph", graph]),
    @cli.EXIT_FAILURE,
  )
  remove_file("_cli_test_data.csv")
  remove_file("_cli_test_graph.json")
}

test "discretise bins the numeric columns" {
  let path = write_file("_cli_test_data.csv", sample_csv())
  let out = work_dir() + "/_cli_test_binned.csv"
  assert_eq(
    @cli.run([
      "discretise",
      "--input",
      path,
      "--method",
      "quantile",
      "--buckets",
      "3",
      "--output",
      out,
    ]),
    @cli.EXIT_OK,
  )
  let text = read_file("_cli_test_binned.csv")
  assert_true(text.contains("x,y,z"))
  assert_true(!text.contains("0.5,"))
  remove_file("_cli_test_data.csv")
  remove_file("_cli_test_binned.csv")
}

test "discretise fails on an unknown method" {
  let path = write_file("_cli_test_data.csv", sample_csv())
  assert_eq(
    @cli.run(["discretise", "--input", path, "--method", "nosuchmethod"]),
    @cli.EXIT_USAGE,
  )
  remove_file("_cli_test_data.csv")
}

test "generate writes the requested number of rows" {
  let out = work_dir() + "/_cli_test_generated.csv"
  assert_eq(
    @cli.run([
      "generate",
      "--rows",
      "20",
      "--cols",
      "4",
      "--seed",
      "7",
      "--output",
      out,
    ]),
    @cli.EXIT_OK,
  )
  let text = read_file("_cli_test_generated.csv")
  let lines = text.split("\n")
  assert_eq(lines.count(), 22)
  remove_file("_cli_test_generated.csv")
}

test "generate rejects a row count that is not positive" {
  assert_eq(
    @cli.run(["generate", "--rows", "0"]),
    @cli.EXIT_USAGE,
  )
}
