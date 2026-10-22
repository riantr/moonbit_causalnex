///| The entry point of the causalnex command line interface.
///
/// The interface itself lives in the `src/cli` package, so that it can be
/// tested without going through a process.
fn main {
  @sys.exit(@cli.run(@cli.user_args()))
}
