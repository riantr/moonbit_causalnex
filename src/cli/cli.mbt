///| The root command of the interface.
fn cli() -> @argparse.Command {
  @argparse.Command(
    "causalnex",
    about="MoonBit port of the causalnex causal inference library",
    disable_help_flag=true,
    disable_version_flag=true,
    disable_help_subcommand=true,
    flags=[
      @argparse.FlagArg("help", short='h', about="Show help information.", global=true),
      @argparse.FlagArg(
        "version",
        short='V',
        about="Show version information.",
        global=true,
      ),
    ],
    subcommands=subcommands().map(fn(entry) { entry.1 }),
  )
}

///| The subcommands of the interface.
fn subcommands() -> Array[(String, @argparse.Command)] {
  [
    ("learn", learn_command()),
    ("infer", infer_command()),
    ("discretise", discretise_command()),
    ("generate", generate_command()),
    ("help", help_command()),
  ]
}

///| The help text of a subcommand, or of the interface itself.
fn help_for(name : String) -> String {
  for entry in subcommands() {
    if entry.0 == name {
      return entry.1.render_help()
    }
  }
  cli().render_help()
}

///| The `learn` command: learn a structure from a CSV file.
fn learn_command() -> @argparse.Command {
  @argparse.Command(
    "learn",
    about="Learn a causal structure from a CSV file.",
    options=[
      @argparse.OptionArg(
        "input",
        about="The CSV file with the observations.",
        required=true,
      ),
      @argparse.OptionArg(
        "output",
        about="Where to write the structure; the standard output when absent.",
      ),
      @argparse.OptionArg(
        "threshold",
        about="Drop the edges whose weight is below this value.",
        default_values=["0.3"],
      ),
      @argparse.OptionArg(
        "lasso",
        about="The weight of the lasso penalty; zero turns the penalty off.",
        default_values=["0.0"],
      ),
    ],
  )
}

///| The `infer` command: query or intervene on a learned structure.
fn infer_command() -> @argparse.Command {
  @argparse.Command(
    "infer",
    about="Query or intervene on a learned structure.",
    options=[
      @argparse.OptionArg(
        "input",
        about="The CSV file with the observations.",
        required=true,
      ),
      @argparse.OptionArg(
        "graph",
        about="The JSON file with the structure.",
        required=true,
      ),
      @argparse.OptionArg(
        "query",
        about="The comma separated variables to report; every variable when absent.",
      ),
      @argparse.OptionArg(
        "evidence",
        about="The comma separated NODE=STATE observations to condition on.",
      ),
      @argparse.OptionArg(
        "intervene",
        about="The NODE=STATE intervention to apply before the query.",
      ),
      @argparse.OptionArg(
        "output",
        about="Where to write the result; the standard output when absent.",
      ),
    ],
  )
}

///| The `discretise` command: bin the continuous columns of a CSV file.
fn discretise_command() -> @argparse.Command {
  @argparse.Command(
    "discretise",
    about="Discretise the continuous columns of a CSV file.",
    options=[
      @argparse.OptionArg(
        "input",
        about="The CSV file with the observations.",
        required=true,
      ),
      @argparse.OptionArg(
        "output",
        about="Where to write the result; the standard output when absent.",
      ),
      @argparse.OptionArg(
        "method",
        about="The method: uniform, quantile, outlier, fixed or percentiles.",
        default_values=["quantile"],
      ),
      @argparse.OptionArg(
        "buckets",
        about="The number of buckets of the uniform and quantile methods.",
        default_values=["4"],
      ),
      @argparse.OptionArg(
        "outlier-percentile",
        about="The percentile of the outlier method, between 0 and 0.5.",
        default_values=["0.05"],
      ),
      @argparse.OptionArg(
        "split-points",
        about="The comma separated split points of the fixed method.",
      ),
      @argparse.OptionArg(
        "percentiles",
        about="The comma separated percentiles of the percentiles method.",
      ),
    ],
  )
}

///| The `generate` command: write synthetic causal data to a CSV file.
fn generate_command() -> @argparse.Command {
  @argparse.Command(
    "generate",
    about="Generate synthetic causal data.",
    options=[
      @argparse.OptionArg(
        "rows",
        about="The number of rows to generate.",
        default_values=["100"],
      ),
      @argparse.OptionArg(
        "cols",
        about="The number of columns of the generated structure.",
        default_values=["5"],
      ),
      @argparse.OptionArg(
        "seed",
        about="The seed of the generator.",
        default_values=["0"],
      ),
      @argparse.OptionArg(
        "output",
        about="Where to write the data; the standard output when absent.",
      ),
    ],
  )
}

///| The `help` command: show the help of the interface.
fn help_command() -> @argparse.Command {
  @argparse.Command("help", about="Show this message and exit.")
}
