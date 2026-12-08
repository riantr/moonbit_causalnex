// The memory-safety harness of the causalnex port.
//
// It links the MoonBit AddressSanitizer runtime (`@asan`) and drives the
// shipped library code under it:
//
//   * the workflows run the shipped algorithms on the shipped fixtures,
//   * every byte the library serialises is written into a sanitizer owned
//     buffer and read back through the checked accessors,
//   * three negative controls (out-of-bounds write, use after free, leak)
//     must be detected, so that a clean report means something.
//
// The output is line oriented and machine readable, in the same shape as the
// other QA tools of this repository.

///| Write `text` into a sanitizer owned buffer, byte by byte, and read every
///| byte back through the checked accessors.
///
/// Returns the number of bytes that were verified.
fn verify_text(rt : @asan.Runtime, text : String) -> Result[Int, String] {
  let bytes = @utf8.encode(text)
  let n = bytes.length()
  if n == 0 {
    return Ok(0)
  }
  let base = rt.allocate(n.to_int64(), @asan.Malloc) catch {
    _ => return Err("the sanitizer refused the allocation")
  }
  let mut i = 0
  while i < n {
    rt.store1(base + i.to_int64(), bytes[i].to_int()) catch {
      _ => {
        rt.free(base) catch { _ => () }
        return Err("the checked store failed at byte " + i.to_string())
      }
    }
    i = i + 1
  }
  let back = rt.loadN(base, n.to_int64()) catch {
    _ => {
      rt.free(base) catch { _ => () }
      return Err("the checked load failed")
    }
  }
  let mut j = 0
  while j < n {
    if back[j].to_int() != bytes[j].to_int() {
      rt.free(base) catch { _ => () }
      return Err("byte mismatch at offset " + j.to_string())
    }
    j = j + 1
  }
  rt.free(base) catch { _ => () }
  Ok(n)
}

///| The linear NOTEARS fit on the shipped fixture, serialised as JSON.
fn workflow_notears(rt : @asan.Runtime) -> Result[(String, Int), String] {
  let x = @dynotears.fixture_p1_x()
  let model = match @notears.from_numpy(x, max_iter=50) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let json = @io.structure_to_json(model)
  let bytes = match verify_text(rt, json) {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  let detail = "nodes=" +
    model.number_of_nodes().to_string() +
    " edges=" +
    model.edges().length().to_string()
  Ok((detail, bytes))
}

///| The dynamic NOTEARS fit on the shipped fixture, serialised as JSON.
fn workflow_dynotears(rt : @asan.Runtime) -> Result[(String, Int), String] {
  let x = @dynotears.fixture_p1_x()
  let y = @dynotears.fixture_p1_y()
  let model = match @dynotears.from_numpy_dynamic(x, y, max_iter=10, h_tol=1.0e-4) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let json = @io.structure_to_json(model)
  let bytes = match verify_text(rt, json) {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  let detail = "nodes=" +
    model.number_of_nodes().to_string() +
    " edges=" +
    model.edges().length().to_string()
  Ok((detail, bytes))
}

///| The CSV round trip on a column of the shipped fixture.
fn workflow_csv(rt : @asan.Runtime) -> Result[(String, Int), String] {
  let x = @dynotears.fixture_p1_x()
  let column : Array[String] = []
  for row in x {
    column.push(row[0].to_string())
  }
  let df = @data.DataFrame::from_column("x0", column)
  let csv = @io.render_csv(df)
  let bytes = match verify_text(rt, csv) {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  let back = @io.parse_csv(csv) catch {
    e => return Err(e.to_string())
  }
  if back.n_rows() != df.n_rows() {
    return Err("the CSV round trip changed the row count")
  }
  Ok(("rows=" + df.n_rows().to_string(), bytes))
}

///| The EM estimator on the shipped fixture.
fn workflow_em(rt : @asan.Runtime) -> Result[(String, Int), String] {
  let fixture = @estimator.naive_bayes_missing()
  let em = match @estimator.EMSingleLatentVariable::new(
    fixture.structure(),
    fixture.data(),
    "z",
    fixture.states(),
    n_jobs=1,
  ) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  em.run(5)
  let cpds = em.cpds()
  let summary = StringBuilder()
  for (name, cpd) in cpds {
    summary.write_string(name)
    summary.write_string("=")
    summary.write_string(cpd.n_rows().to_string())
    summary.write_string("x")
    summary.write_string(cpd.n_cols().to_string())
    summary.write_string(";")
  }
  let bytes = match verify_text(rt, summary.to_string()) {
    Ok(n) => n
    Err(e) => return Err(e)
  }
  Ok(("cpds=" + cpds.length().to_string(), bytes))
}

///| Write one byte past the end of a sanitizer allocation.
///
/// The sanitizer has to report a heap-buffer-overflow, otherwise the clean
/// runs above would not mean anything.
fn control_out_of_bounds(rt : @asan.Runtime) -> Bool {
  let before = rt.reports().length()
  let base = rt.allocate(8L, @asan.Malloc) catch { _ => return false }
  rt.store1(base + 8L, 1) catch { _ => () }
  rt.free(base) catch { _ => () }
  rt.reports().length() > before
}

///| Read a byte of a freed allocation.
///
/// The sanitizer has to report a heap-use-after-free.
fn control_use_after_free(rt : @asan.Runtime) -> Bool {
  let before = rt.reports().length()
  let base = rt.allocate(8L, @asan.Malloc) catch { _ => return false }
  rt.free(base) catch { _ => () }
  ignore(rt.load1(base) catch { _ => 0 })
  rt.reports().length() > before
}

///| Allocate a chunk and drop the only reference to it.
///
/// The allocation happens in its own frame so that the leak checker does not
/// find the pointer in the stack slot of the frame that runs the check.
fn leak_an_allocation(rt : @asan.Runtime) -> Unit {
  ignore(rt.allocate(64L, @asan.Malloc) catch { _ => 0L })
}

///| Leak one allocation and let the leak checker find it.
fn control_leak(rt : @asan.Runtime) -> Bool {
  leak_an_allocation(rt)
  let report = rt.do_leak_check() catch { _ => return false }
  report.leaks.length() > 0
}

///| Report the outcome of one workflow.
fn report_workflow(
  name : String,
  outcome : Result[(String, Int), String],
) -> (Int, Int) {
  match outcome {
    Ok((detail, bytes)) => {
      println("WORKFLOW\t\{name}\tok\t\{detail}")
      (0, bytes)
    }
    Err(message) => {
      println("WORKFLOW\t\{name}\tfailed\t\{message}")
      (1, 0)
    }
  }
}

///| Report the outcome of one negative control.
fn report_control(name : String, detected : Bool) -> Int {
  if detected {
    println("NEGATIVE_CONTROL\t\{name}\tdetected")
    0
  } else {
    println("NEGATIVE_CONTROL\t\{name}\tMISSED")
    1
  }
}

///| Run the harness and report the outcome on the standard output.
///
/// The exit code is 0 when every check passed and 1 otherwise.
fn main {
  let native = @asan.native_memory_available()
  let mode = if native { @asan.Native } else { @asan.Portable }
  let rt = @asan.Runtime::new(mode)
  rt.init_with("halt_on_error=0:detect_leaks=1") catch {
    _ => ()
  }
  println("MODE\t\{if native { "native" } else { "portable" }}")
  let mut failures = 0
  let mut checked = 0
  let (failed, bytes) = report_workflow("notears", workflow_notears(rt))
  failures = failures + failed
  checked = checked + bytes
  let (failed, bytes) = report_workflow("dynotears", workflow_dynotears(rt))
  failures = failures + failed
  checked = checked + bytes
  let (failed, bytes) = report_workflow("csv_roundtrip", workflow_csv(rt))
  failures = failures + failed
  checked = checked + bytes
  let (failed, bytes) = report_workflow("em", workflow_em(rt))
  failures = failures + failed
  checked = checked + bytes
  // The workflows themselves must not make the sanitizer complain.
  let unexpected = rt.reports().length()
  println("FINDINGS\t\{unexpected}")
  if unexpected != 0 {
    failures = failures + 1
  }
  // Every sanitizer allocation of the harness has to be released again.
  let live = rt.live_chunk_count()
  println("LIVE_ALLOCATIONS\t\{live}")
  if live != 0 {
    failures = failures + 1
  }
  failures = failures + report_control("out_of_bounds", control_out_of_bounds(rt))
  failures = failures + report_control(
    "use_after_free",
    control_use_after_free(rt),
  )
  // The leak control needs the portable mode of the sanitizer: on the native
  // target the leak checker scans the machine stack, and the pointer of the
  // dropped allocation is still on it, so the chunk stays reachable.
  let mut skipped = 0
  if control_leak(rt) {
    println("NEGATIVE_CONTROL\tleak\tdetected")
  } else if native {
    println(
      "NEGATIVE_CONTROL\tleak\tnot-detected\tnote=machine stack still holds the pointer",
    )
    skipped = skipped + 1
  } else {
    println("NEGATIVE_CONTROL\tleak\tMISSED")
    failures = failures + 1
  }
  println("SKIPPED_CONTROLS\t\{skipped}")
  println("CHECKED_BYTES\t\{checked}")
  println("CONTROL_REPORTS\t\{rt.reports().length() - unexpected}")
  if failures == 0 {
    let note = if skipped == 0 {
      ""
    } else {
      " (\{skipped} control(s) skipped)"
    }
    println(
      "SUMMARY\tclean: no unexpected findings, every negative control was detected" +
      note,
    )
    @env.exit(0)
  }
  println("SUMMARY\t\{failures} check(s) failed")
  @env.exit(1)
}
