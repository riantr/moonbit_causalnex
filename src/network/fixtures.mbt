///| The fixtures of `tests/conftest.py`.
///
///| The data is copied literally from the Python fixtures so that both
///| implementations see exactly the same input.

///| The structure of the training data.
///
///| Cause-only nodes: [d, e]; effect-only nodes: [a, c]; cause and effect
///| nodes: [b].
///
///| ```text
///        d
///      ↙  ↓  ↘
///     a ← b → c
///        ↑  ↗
///        e
/// ```
pub fn train_model() -> @graph.StructureModel {
  let model = @graph.StructureModel::new()
  model.add_edges_from(
    [
      ("b", "a"),
      ("b", "c"),
      ("d", "a"),
      ("d", "b"),
      ("d", "c"),
      ("e", "b"),
      ("e", "c"),
    ],
    @graph.EdgeOrigin::Unknown,
  )
  model
}

///| The columns of the training data.
pub fn train_columns() -> Array[String] {
  ["a", "b", "c", "d", "e"]
}

///| The rows of the training data.
fn train_rows() -> Array[Array[@data.Value]] {
  [
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(73.78658346945414),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(12.765853213346603),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(22.43657132589221),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(4.267744937038964),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(62.87087344904927),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(31.55295196889971),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(37.403388911083965),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(63.171968604247155),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(11.140539452118263),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(0.1555338799942385),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(9.269926225399187),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("z"),
      @data.Value::Float(75.38846241765208),
      @data.Value::Bool(true),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("z"),
      @data.Value::Float(33.10212378889936),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("z"),
      @data.Value::Float(57.04657630213301),
      @data.Value::Bool(true),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(72.03855905511072),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(5.106018765399956),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("z"),
      @data.Value::Float(5.802617702038839),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(17.22538330530506),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("y"),
      @data.Value::Float(87.05395007052729),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("y"),
      @data.Value::Float(19.09989481093348),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(4.313272835124353),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(13.660704178900938),
      @data.Value::Bool(true),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(7.693287813764131),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(32.791770073523246),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(12.039098492465282),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(51.97718339128754),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(8.393970656769238),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(0.3610815726384886),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("y"),
      @data.Value::Float(35.31788713900731),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(35.84702992379284),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(32.872350426703356),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(21.218746335586868),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("y"),
      @data.Value::Float(71.5495653029006),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(15.393846082097575),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("y"),
      @data.Value::Float(4.514559208625406),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(0.704928173400301),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(34.10829794112354),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(6.84602512195673),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("y"),
      @data.Value::Float(25.43743439885204),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(7.544831467091971),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(13.923699372025073),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(21.493005760070915),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(41.353977640369436),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("z"),
      @data.Value::Float(10.015835005248583),
      @data.Value::Bool(true),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("z"),
      @data.Value::Float(29.40115954319444),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(17.305145945035388),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(57.3687951851441),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(59.31395756039643),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(19.557939187075984),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("y"),
      @data.Value::Float(15.739556224725082),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(6.850626809845993),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(7.774579861173826),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(20.807136344297092),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("y"),
      @data.Value::Float(29.406207780312343),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(34.38851648220974),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(1.0951104244381218),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(37.27483338042188),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(15.745994603442064),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(17.78180189764816),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(17.067548428231493),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(26.857320012899727),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(41.0038510689549),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(0.2299684913699096),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(57.35885570158893),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(12.40118443712448),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(22.624550487374112),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(93.08587619178269),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("y"),
      @data.Value::Float(18.33030505634329),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("z"),
      @data.Value::Float(64.29945681859853),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(73.66024742961967),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(16.717397443478287),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(4.642615342125205),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(9.431345661106931),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(31.76238774237109),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("y"),
      @data.Value::Float(3.6961806894707965),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("y"),
      @data.Value::Float(2.298895066631253),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("y"),
      @data.Value::Float(13.222298172220462),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(28.301638775451153),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(7.702270580869413),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("y"),
      @data.Value::Float(41.38492280508702),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(13.047815503255656),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(22.14641490202623),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("z"),
      @data.Value::Float(43.13007970158368),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("x"),
      @data.Value::Float(60.09518672623882),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(79.6370082234198),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(16.60880504367762),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("z"),
      @data.Value::Float(22.88783470451029),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(33.66416643964188),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("y"),
      @data.Value::Float(69.91787304290465),
      @data.Value::Bool(true),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("c"),
      @data.Value::Str("x"),
      @data.Value::Float(31.941092922567663),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(16.739638908154518),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("z"),
      @data.Value::Float(11.129589373273108),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("y"),
      @data.Value::Float(4.96943558614434),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("y"),
      @data.Value::Float(6.585354730457387),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("d"),
      @data.Value::Str("x"),
      @data.Value::Float(9.859942318446954),
      @data.Value::Bool(false),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("b"),
      @data.Value::Str("z"),
      @data.Value::Float(18.541485302271496),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("x"),
      @data.Value::Float(87.53473074574995),
      @data.Value::Bool(true),
      @data.Value::Bool(false),
    ],
    [
      @data.Value::Str("a"),
      @data.Value::Str("z"),
      @data.Value::Float(59.61068083691302),
      @data.Value::Bool(false),
      @data.Value::Bool(true),
    ],
  ]
}

///| The training data: 98 samples with the columns a, b, c, d and e.
pub fn train_data() -> @data.DataFrame {
  @data.DataFrame::from_records(train_rows(), train_columns())
}

///| The training data in discretised form: the column c is mapped into five
///| buckets.
pub fn train_data_discrete() -> @data.DataFrame {
  let df = train_data()
  let rows = Array(capacity=0)
  for record in df.to_records() {
    let row = record.copy()
    let c = record[2].as_float()
    let bucket = if c < 20.0 {
      0
    } else if c < 40.0 {
      1
    } else if c < 60.0 {
      2
    } else if c < 80.0 {
      3
    } else {
      4
    }
    row[2] = @data.Value::Int(bucket)
    rows.push(row)
  }
  @data.DataFrame::from_records(rows, train_columns())
}

///| The training data in integer index form.
pub fn train_data_idx() -> @data.DataFrame {
  let df = train_data()
  let rows = Array(capacity=0)
  for record in df.to_records() {
    let row = record.copy()
    row[0] = @data.Value::Int(index_of_state("a", record[0]))
    row[1] = @data.Value::Int(index_of_state("b", record[1]))
    let c = record[2].as_float()
    row[2] = @data.Value::Int(
      if c < 20.0 {
        0
      } else if c < 40.0 {
        1
      } else if c < 60.0 {
        2
      } else if c < 80.0 {
        3
      } else {
        4
      },
    )
    row[3] = @data.Value::Int(if record[3].as_bool() { 1 } else { 0 })
    row[4] = @data.Value::Int(if record[4].as_bool() { 1 } else { 0 })
    rows.push(row)
  }
  @data.DataFrame::from_records(rows, train_columns())
}

///| The index of a state of the column `a` or `b`.
fn index_of_state(node : String, value : @data.Value) -> Int {
  if node == "a" {
    match value.as_str() {
      "a" => 0
      "b" => 1
      "c" => 2
      _ => 3
    }
  } else {
    match value.as_str() {
      "x" => 0
      "y" => 1
      _ => 2
    }
  }
}

///| The test data: the column c can be perfectly predicted from the
///| conditional probability distributions of the training data.
pub fn test_data_c() -> @data.DataFrame {
  let a = @data.Value::Str("a")
  let b = @data.Value::Str("b")
  let c = @data.Value::Str("c")
  let d = @data.Value::Str("d")
  let x = @data.Value::Str("x")
  let y = @data.Value::Str("y")
  let z = @data.Value::Str("z")
  let t = @data.Value::Bool(true)
  let f = @data.Value::Bool(false)
  let records = [
    [a, x, @data.Value::Int(1), f, f],
    [b, x, @data.Value::Int(2), f, t],
    [c, x, @data.Value::Int(3), t, f],
    [d, x, @data.Value::Int(4), t, t],
    [d, y, @data.Value::Int(1), f, f],
    [c, y, @data.Value::Int(2), f, t],
    [b, y, @data.Value::Int(23), t, f],
    [a, y, @data.Value::Int(64), t, t],
    [c, z, @data.Value::Int(1), f, f],
    [a, z, @data.Value::Int(2), f, t],
    [d, z, @data.Value::Int(3), t, f],
    [b, z, @data.Value::Int(0), t, t],
  ]
  @data.DataFrame::from_records(records, train_columns())
}

///| The test data in discretised form.
pub fn test_data_c_discrete() -> @data.DataFrame {
  let df = test_data_c()
  let rows = Array(capacity=0)
  for record in df.to_records() {
    let row = record.copy()
    let c = record[2].as_float()
    row[2] = @data.Value::Int(
      if c < 20.0 {
        0
      } else if c < 40.0 {
        1
      } else if c < 60.0 {
        2
      } else if c < 80.0 {
        3
      } else {
        4
      },
    )
    rows.push(row)
  }
  @data.DataFrame::from_records(rows, train_columns())
}
