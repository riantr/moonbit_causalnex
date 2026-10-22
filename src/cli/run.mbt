///| The version of the interface.
pub const VERSION : String = "0.1.0"

///| The exit code of a successful run.
pub const EXIT_OK : Int = 0

///| The exit code of a run that failed.
pub const EXIT_FAILURE : Int = 1

///| The exit code of a usage error.
pub const EXIT_USAGE : Int = 2

///| Run the interface with the given user arguments.
///
/// The arguments are the ones of the user, without the program path. The
/// return value is the exit code of the process.
pub fn run(args : Array[String]) -> Int {
  if args.length() == 0 {
    println(cli().render_help())
    return EXIT_USAGE
  }
  match help_request(args) {
    Some(name) => {
      println(help_for(name))
      return EXIT_OK
    }
    None => ()
  }
  match version_request(args) {
    true => {
      println("causalnex " + VERSION)
      return EXIT_OK
    }
    false => ()
  }
  let command = cli()
  let matches = try {
    command.parse(argv=args, env=@env.get_env_vars())
  } catch {
    err => {
      eprintln(err.to_string())
      return EXIT_USAGE
    }
  }
  dispatch(matches)
}

///| The command whose help was asked for, if any.
///
/// The help is answered before the arguments are parsed, so that the answer
/// does not depend on the arguments being well formed.
fn help_request(args : Array[String]) -> String? {
  let mut command = ""
  for arg in args {
    if arg == "-h" || arg == "--help" {
      return Some(command)
    }
    if command == "" && is_command(arg) {
      command = arg
    }
  }
  None
}

///| Whether the version was asked for.
fn version_request(args : Array[String]) -> Bool {
  for arg in args {
    if arg == "-V" || arg == "--version" {
      return true
    }
  }
  false
}

///| Whether a name is one of the subcommands.
fn is_command(name : String) -> Bool {
  for entry in subcommands() {
    if entry.0 == name {
      return true
    }
  }
  false
}

///| The arguments of the process, without the program path.
///
/// The JavaScript target runs the program through node, so the script path
/// comes before the user arguments there; the native target only has the
/// executable.
#cfg(target="js")
pub fn user_args() -> Array[String] {
  drop_program_path(@env.args(), 2)
}

///| The arguments of the process, without the program path.
#cfg(not(target="js"))
pub fn user_args() -> Array[String] {
  drop_program_path(@env.args(), 1)
}

///| Drop the first `count` elements of an argument list.
fn drop_program_path(args : Array[String], count : Int) -> Array[String] {
  let out = Array(capacity=0)
  let mut index = count
  while index < args.length() {
    out.push(args[index])
    index = index + 1
  }
  out
}

///| Run the command that the matches selected.
fn dispatch(matches : @argparse.Matches) -> Int {
  if matches.flags.get("version").unwrap_or(false) {
    println("causalnex " + VERSION)
    return EXIT_OK
  }
  let selected = match matches.subcommand {
    Some(pair) => pair
    None => {
      println(cli().render_help())
      return EXIT_USAGE
    }
  }
  if matches.flags.get("help").unwrap_or(false) {
    println(help_for(selected.0))
    return EXIT_OK
  }
  match selected.0 {
    "learn" => cmd_learn(selected.1)
    "infer" => cmd_infer(selected.1)
    "discretise" => cmd_discretise(selected.1)
    "generate" => cmd_generate(selected.1)
    "help" => {
      println(cli().render_help())
      EXIT_OK
    }
    _ => {
      eprintln("unknown command: " + selected.0)
      EXIT_USAGE
    }
  }
}

///| The value of an option, or `None` when it was not given.
fn option_value(matches : @argparse.Matches, name : String) -> String? {
  match matches.values.get(name) {
    Some(values) => if values.length() > 0 { Some(values[0]) } else { None }
    None => None
  }
}

///| The value of an option, or the given fallback.
fn option_or(matches : @argparse.Matches, name : String, fallback : String) -> String {
  match option_value(matches, name) {
    Some(value) => value
    None => fallback
  }
}

///| A floating point option, or a message naming the problem.
fn double_option(matches : @argparse.Matches, name : String) -> Result[Double, String] {
  let text = option_or(matches, name, "")
  try {
    Ok(@string.parse_double(text))
  } catch {
    _ => Err(name + " must be a number, got '" + text + "'")
  }
}

///| An integer option, or a message naming the problem.
fn int_option(matches : @argparse.Matches, name : String) -> Result[Int, String] {
  let text = option_or(matches, name, "")
  try {
    Ok(@string.parse_int(text))
  } catch {
    _ => Err(name + " must be an integer, got '" + text + "'")
  }
}

///| A list of floating point values, or a message naming the problem.
fn double_list(text : String) -> Result[Array[Double], String] {
  let out = Array(capacity=0)
  for part in split_list(text) {
    try {
      out.push(@string.parse_double(part))
    } catch {
      _ => return Err("'" + part + "' is not a number")
    }
  }
  Ok(out)
}

///| Split a comma separated list, dropping the empty parts.
fn split_list(spec : String) -> Array[String] {
  let out = Array(capacity=0)
  for part in spec.split(",") {
    let text = part.to_owned().trim().to_owned()
    if text.length() > 0 {
      out.push(text)
    }
  }
  out
}

///| Split a `NAME=VALUE` specification.
fn split_pair(spec : String) -> (String, String)? {
  match spec.split_once("=") {
    Some(pair) =>
      Some((pair.0.to_owned().trim().to_owned(), pair.1.to_owned().trim().to_owned()))
    None => None
  }
}

///| Write a text to a file, or to the standard output.
fn emit(text : String, path : String?) -> Int {
  match path {
    Some(target) => {
      let outcome = try {
        @fs.write_string_to_file(target, text)
        Ok(())
      } catch {
        err => Err(fs_message(err))
      }
      match outcome {
        Ok(_) => EXIT_OK
        Err(message) => {
          eprintln("cannot write " + target + ": " + message)
          EXIT_FAILURE
        }
      }
    }
    None => {
      println(text)
      EXIT_OK
    }
  }
}

///| The message of a file system error.
fn fs_message(err : @fs.IOError) -> String {
  match err {
    @fs.IOError(text) => text
  }
}
