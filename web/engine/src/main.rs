//! The website's engine: FrankenNumPy's own crates, compiled to a WASI command.
//! One JSON request on stdin, one JSON response on stdout.
//!
//! Every answer on the page that says "computed in your browser" comes from here,
//! and every op calls a published crate unchanged:
//! - `broadcast`, `promote`: fnp-ndarray (the Stride Calculus Engine) and fnp-dtype
//! - `rng`, `raw`: fnp-random, the generator and SeedSequence core
//! - `npy_save`, `npy_load`: fnp-io, the NPY/NPZ writer and reader (`npy_load` calls `load_auto`,
//!   and previews what it read with fnp-io's decoders and fnp-ufunc's reductions)
//! - `linalg`: fnp-linalg's determinant, inverse, solve, SVD, eigendecompositions, rank and condition number
//! - `fft`: fnp-ufunc's FFT (`UFuncArray::fft` / `rfft`) and its sample frequencies
//! - `sample`: fnp-random draws, then fnp-ufunc's histogram and reductions over all of them
//! - `ufunc_bench`: one fnp-ufunc kernel (sort, cumsum or isin) on data fnp-random draws, timed
//! - `batch`: many of the requests above in one run, each through the same dispatch
//! - `fingerprint`: up to a million fnp-random draws, their SHA-256 and a small picture of them
//! - `pca`: fnp-ufunc's mean, std, broadcasting and `cov`, then fnp-linalg's `eigh_nxn`, on a table
//! - `stft`: fnp-ufunc's Hann window, broadcasting, `rfft` and complex `abs`, frame by frame
//! - `binary`: one fnp-ufunc binary ufunc on two generated arrays, broadcast and promoted
//! - `svd_image`: fnp-linalg's `svd_mxn_full` of a small grayscale picture, and fnp-ufunc's
//!   matmul for its best rank-k approximations
//!
//! Some ops add glue around the crates: slicing frames and columns, ordering eigenvectors,
//! scaling to bytes for a picture, base64. Each says which parts are glue and which are crate
//! code; none of the glue computes a number that is compared with NumPy's.
//!
//! Floats travel as the hex of their IEEE-754 bits where the page compares them with
//! NumPy's bit for bit; elsewhere as JSON numbers, whose shortest form still names the exact
//! double, with "nan", "inf" and "-inf" as strings. Integers in draws travel as decimal
//! strings. Every request field is validated: a malformed or oversized request gets
//! `{"ok": false, "error": ...}`, never a panic.

#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::time::Instant;

use fnp_dtype::{ArrayStorage, DType, promote};
use fnp_io::{IOError, IOSupportedDType, LoadBytes, NpyHeader};
use fnp_linalg::LinAlgError;
use fnp_ndarray::{MemoryOrder, ShapeError, broadcast_shapes, broadcast_strides, contiguous_strides, element_count};
use fnp_random::{BitGenerator, BitGeneratorKind, Generator, RandomError, SeedSequence};
use fnp_ufunc::{BinaryOp, UFuncArray, UFuncError, take_float_error_events};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// The largest request read from stdin: a 64 MiB file as base64, with room for the JSON around it.
const MAX_REQUEST: u64 = 96 * 1024 * 1024;

fn main() {
    // The request text is dropped as soon as it is parsed, so a large file is held once, not twice.
    let parsed = {
        let mut input = String::new();
        match std::io::stdin().take(MAX_REQUEST + 1).read_to_string(&mut input) {
            Err(e) => Err(format!("request is not UTF-8 text: {e}")),
            Ok(n) if n as u64 > MAX_REQUEST => Err(format!("request is larger than {} MiB; npy_load reads files up to {} MiB", MAX_REQUEST >> 20, MAX_FILE >> 20)),
            Ok(_) => serde_json::from_str::<Value>(&input).map_err(|e| format!("request is not JSON: {e}")),
        }
    };
    let reply = match parsed {
        Err(message) => fail("request", &message),
        Ok(mut req) => dispatch(&mut req),
    };
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(reply.to_string().as_bytes());
    let _ = stdout.flush();
}

/// Runs one parsed request and names its op in the reply. `batch` runs each of its requests
/// through here too.
fn dispatch(req: &mut Value) -> Value {
    let op = req.get("op").and_then(Value::as_str).unwrap_or("").to_string();
    let mut out = match op.as_str() {
        "info" => info(),
        "broadcast" => broadcast(req),
        "promote" => promote_table(),
        "rng" => rng(req),
        "raw" => raw(req),
        "npy_save" => npy_save(req),
        "npy_load" => npy_load(req),
        "linalg" => linalg(req),
        "fft" => fft(req),
        "sample" => sample(req),
        "ufunc_bench" => ufunc_bench(req),
        "batch" => batch(req),
        "fingerprint" => fingerprint(req),
        "pca" => pca(req),
        "stft" => stft(req),
        "binary" => binary(req),
        "svd_image" => svd_image(req),
        other => fail("request", &format!("unknown op {other:?}")),
    };
    if let Value::Object(map) = &mut out {
        map.insert("op".into(), Value::String(op));
    }
    out
}

fn fail(kind: &str, message: &str) -> Value {
    json!({ "ok": false, "error": { "kind": kind, "message": message } })
}

fn info() -> Value {
    json!({
        "ok": true,
        "crates": ["fnp-dtype", "fnp-ndarray", "fnp-random", "fnp-random-core", "fnp-io", "fnp-linalg", "fnp-ufunc", "fnp-runtime"],
        "ops": ["broadcast", "promote", "rng", "raw", "npy_save", "npy_load", "linalg", "fft", "sample", "ufunc_bench"],
    })
}

/// A float as JSON: a number when finite (its shortest form names the exact double), else a string.
fn fnum(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else if x.is_nan() {
        json!("nan")
    } else if x > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn fnums(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|x| fnum(*x)).collect())
}

/// A row-major n×n matrix as a list of rows.
fn rows(values: &[f64], n: usize) -> Value {
    Value::Array(values.chunks(n.max(1)).map(fnums).collect())
}

fn bits(x: f64) -> Value {
    Value::String(format!("{:016x}", x.to_bits()))
}

fn ufunc_error(e: &UFuncError) -> Value {
    fail("UFuncError", &e.to_string())
}

/// The milliseconds since `t`, as the engine itself measured them.
fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// A whole-number request field within `lo..=hi`, or the default when absent.
fn field_count(req: &Value, key: &str, lo: u64, hi: u64, default: u64) -> Result<u64, Value> {
    match req.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|n| (lo..=hi).contains(n))
            .ok_or_else(|| fail("request", &format!("{key} must be a whole number from {lo} to {hi}"))),
    }
}

/// A list of finite numbers, at most `max` long.
fn finite_list(v: Option<&Value>, key: &str, max: usize) -> Result<Vec<f64>, Value> {
    let list = v
        .and_then(Value::as_array)
        .ok_or_else(|| fail("request", &format!("{key} must be a list of numbers")))?;
    if list.len() > max {
        return Err(fail("request", &format!("{key} holds {} values; the limit is {max}", list.len())));
    }
    list.iter()
        .map(|x| x.as_f64().filter(|f| f.is_finite()))
        .collect::<Option<Vec<f64>>>()
        .ok_or_else(|| fail("request", &format!("{key} must hold finite numbers only")))
}

/* ---------------- dtypes ---------------- */

/// NumPy's spelling of each dtype, the one `numpy.dtype(x).name` prints.
fn numpy_name(d: DType) -> &'static str {
    match d {
        DType::Bool => "bool",
        DType::I8 => "int8",
        DType::I16 => "int16",
        DType::I32 => "int32",
        DType::I64 => "int64",
        DType::U8 => "uint8",
        DType::U16 => "uint16",
        DType::U32 => "uint32",
        DType::U64 => "uint64",
        DType::F16 => "float16",
        DType::F32 => "float32",
        DType::F64 => "float64",
        DType::Complex64 => "complex64",
        DType::Complex128 => "complex128",
        DType::Str => "str",
        DType::DateTime64 => "datetime64",
        DType::TimeDelta64 => "timedelta64",
        DType::Structured => "void",
    }
}

const NUMERIC: [DType; 14] = [
    DType::Bool,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::U8,
    DType::U16,
    DType::U32,
    DType::U64,
    DType::F16,
    DType::F32,
    DType::F64,
    DType::Complex64,
    DType::Complex128,
];

/// The whole numeric promotion table, row by row, from `fnp_dtype::promote`.
fn promote_table() -> Value {
    let names: Vec<&str> = NUMERIC.iter().map(|d| numpy_name(*d)).collect();
    let table: Vec<Vec<&str>> = NUMERIC
        .iter()
        .map(|l| NUMERIC.iter().map(|r| numpy_name(promote(*l, *r))).collect())
        .collect();
    json!({ "ok": true, "dtypes": names, "table": table })
}

/* ---------------- shapes ---------------- */

/// Non-negative integers that fit this build's usize (32 bits in the browser).
fn usize_list(v: &Value) -> Option<Vec<usize>> {
    v.as_array()?
        .iter()
        .map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok()))
        .collect()
}

fn shape_error(e: &ShapeError) -> Value {
    let kind = match e {
        ShapeError::InvalidItemSize => "InvalidItemSize",
        ShapeError::InvalidDimension(_) => "InvalidDimension",
        ShapeError::MultipleUnknownDimensions => "MultipleUnknownDimensions",
        ShapeError::Overflow => "Overflow",
        ShapeError::RankMismatch { .. } => "RankMismatch",
        ShapeError::InvalidWindowDimension { .. } => "InvalidWindowDimension",
        ShapeError::OutOfBoundsView { .. } => "OutOfBoundsView",
        ShapeError::IncompatibleBroadcast { .. } => "IncompatibleBroadcast",
        ShapeError::IncompatibleElementCount { .. } => "IncompatibleElementCount",
    };
    json!({ "ok": false, "error": { "kind": format!("ShapeError::{kind}"), "message": e.to_string() } })
}

/// Broadcasts N operands the way a ufunc does: the output shape from
/// `broadcast_shapes`, the output dtype by folding `promote`, and each operand's
/// byte strides before and after broadcasting (0 on every axis it is repeated along).
/// A successful reply also carries `ms`, the engine's own time for all of this.
fn broadcast(req: &Value) -> Value {
    let t = Instant::now();
    let Some(shapes) = req.get("shapes").and_then(Value::as_array) else {
        return fail("request", "shapes must be a list of lists of non-negative integers");
    };
    let Some(shapes) = shapes.iter().map(usize_list).collect::<Option<Vec<_>>>() else {
        return fail("request", "shapes must be a list of lists of non-negative integers");
    };
    if shapes.is_empty() || shapes.len() > 8 || shapes.iter().any(|s| s.len() > 32) {
        return fail("request", "one to eight operands, each of rank 32 or less");
    }
    let dtype_names: Vec<&str> = req
        .get("dtypes")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut dtypes = Vec::with_capacity(shapes.len());
    for i in 0..shapes.len() {
        let name = dtype_names.get(i).copied().unwrap_or("float64");
        match DType::parse(name) {
            Some(d) => dtypes.push(d),
            None => return fail("dtype", &format!("unknown dtype {name:?}")),
        }
    }
    let result_dtype = dtypes
        .iter()
        .copied()
        .reduce(promote)
        .unwrap_or(DType::F64);

    let views: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let out_shape = match broadcast_shapes(&views) {
        Ok(s) => s,
        Err(e) => {
            let mut v = shape_error(&e);
            if let Value::Object(m) = &mut v {
                m.insert("dtype".into(), json!(numpy_name(result_dtype)));
            }
            return v;
        }
    };
    let count = match element_count(&out_shape) {
        Ok(n) => n,
        Err(e) => return shape_error(&e),
    };
    let mut operands = Vec::with_capacity(shapes.len());
    for (shape, dtype) in shapes.iter().zip(&dtypes) {
        let strides = match contiguous_strides(shape, dtype.item_size(), MemoryOrder::C) {
            Ok(s) => s,
            Err(e) => return shape_error(&e),
        };
        let stretched = match broadcast_strides(shape, &strides, &out_shape) {
            Ok(s) => s,
            Err(e) => return shape_error(&e),
        };
        let stored = match element_count(shape) {
            Ok(n) => n,
            Err(e) => return shape_error(&e),
        };
        operands.push(json!({
            "shape": shape,
            "dtype": numpy_name(*dtype),
            "itemsize": dtype.item_size(),
            "strides": strides,
            "broadcast_strides": stretched,
            "stored": stored,
        }));
    }
    json!({
        "ok": true,
        "shape": out_shape,
        "dtype": numpy_name(result_dtype),
        "itemsize": result_dtype.item_size(),
        "count": count,
        "operands": operands,
        "ms": ms_since(t),
    })
}

/* ---------------- random ---------------- */

fn kind_of(name: &str) -> Option<BitGeneratorKind> {
    Some(match name {
        "PCG64DXSM" => BitGeneratorKind::Pcg64Dxsm,
        "PCG64" => BitGeneratorKind::Pcg64,
        "MT19937" => BitGeneratorKind::Mt19937,
        "Philox" => BitGeneratorKind::Philox,
        "SFC64" => BitGeneratorKind::Sfc64,
        _ => return None,
    })
}

/// NumPy turns an integer seed into 32-bit words, least significant first
/// (`SeedSequence(seed)`), which is what `Generator(PCG64DXSM(seed))` does.
fn seed_words(req: &Value) -> Result<Vec<u32>, String> {
    // A JSON number above 2^53 is not exact, so large seeds travel as decimal strings.
    let text = match req.get("seed") {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Number(n)) if n.is_u64() => n.to_string(),
        _ => return Err("seed must be a non-negative integer, or a decimal string of one".into()),
    };
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err("seed must be written in decimal digits only".into());
    }
    let mut n: u128 = text
        .parse()
        .map_err(|_| "seed must be below 2^128".to_string())?;
    let mut words = vec![(n & 0xffff_ffff) as u32];
    n >>= 32;
    while n > 0 {
        words.push((n & 0xffff_ffff) as u32);
        n >>= 32;
    }
    Ok(words)
}

fn seeded(req: &Value) -> Result<(BitGeneratorKind, SeedSequence), Value> {
    let name = req.get("bitgen").and_then(Value::as_str).unwrap_or("PCG64DXSM");
    let kind = kind_of(name).ok_or_else(|| fail("request", &format!("unknown bit generator {name:?}")))?;
    let words = seed_words(req).map_err(|m| fail("seed", &m))?;
    let ss = SeedSequence::new(&words).map_err(|e| fail("seed", &format!("{e:?}")))?;
    Ok((kind, ss))
}

/// A distribution parameter: absent means the default; present must be a finite number.
fn num(req: &Value, key: &str, default: f64) -> Result<f64, Value> {
    match req.get("params").and_then(|p| p.get(key)) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| fail("request", &format!("parameter {key} must be a finite number"))),
    }
}

/// An integer parameter, exact in an f64: a whole number with |x| <= 2^53.
fn int(req: &Value, key: &str, default: i64) -> Result<i64, Value> {
    let x = num(req, key, default as f64)?;
    if x.fract() != 0.0 || x.abs() > 9_007_199_254_740_992.0 {
        return Err(fail("request", &format!("parameter {key} must be a whole number of magnitude at most 2^53")));
    }
    Ok(x as i64)
}

/// A count parameter: a whole number from 0 to 2^53.
fn count_param(req: &Value, key: &str, default: u64) -> Result<u64, Value> {
    let x = int(req, key, default as i64)?;
    u64::try_from(x).map_err(|_| fail("request", &format!("parameter {key} must not be negative")))
}

/// How many draws: absent means 8; present must be a whole number from 0 to 4096.
fn draws(req: &Value) -> Result<usize, Value> {
    match req.get("n") {
        None => Ok(8),
        Some(v) => v
            .as_u64()
            .filter(|n| *n <= 4096)
            .map(|n| n as usize)
            .ok_or_else(|| fail("request", "n must be a whole number from 0 to 4096")),
    }
}

fn hex_f64(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|v| Value::String(format!("{:016x}", v.to_bits()))).collect())
}

fn ints<T: ToString>(values: &[T]) -> Value {
    Value::Array(values.iter().map(|v| Value::String(v.to_string())).collect())
}

fn random_error(e: &RandomError) -> Value {
    fail("RandomError", &format!("{e:?}"))
}

/// One draw from `Generator(<bitgen>(seed))`, the method named by `dist`.
fn rng(req: &Value) -> Value {
    match try_rng(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_rng(req: &Value) -> Result<Value, Value> {
    let (kind, ss) = seeded(req)?;
    let mut g = Generator::from_seed_sequence(kind, &ss).map_err(|e| fail("BitGeneratorError", &format!("{e:?}")))?;
    let n = draws(req)?;
    let dist = req.get("dist").and_then(Value::as_str).unwrap_or("standard_normal");
    Ok(match draw(&mut g, req, dist, n)? {
        Drawn::Floats(v) => json!({ "ok": true, "kind": "float64", "values": hex_f64(&v) }),
        Drawn::Ints(v) => json!({ "ok": true, "kind": "int64", "values": ints(&v) }),
        Drawn::Counts(v) => json!({ "ok": true, "kind": "int64", "values": ints(&v) }),
    })
}

/// What one call of a Generator method returns: floats, signed integers, or counts.
enum Drawn {
    Floats(Vec<f64>),
    Ints(Vec<i64>),
    Counts(Vec<u64>),
}

impl Drawn {
    fn len(&self) -> usize {
        match self {
            Drawn::Floats(v) => v.len(),
            Drawn::Ints(v) => v.len(),
            Drawn::Counts(v) => v.len(),
        }
    }

    /// The first `k` draws as the `rng` op prints them: float bits in hex, integers in decimal.
    fn head(&self, k: usize) -> Value {
        match self {
            Drawn::Floats(v) => hex_f64(&v[..v.len().min(k)]),
            Drawn::Ints(v) => ints(&v[..v.len().min(k)]),
            Drawn::Counts(v) => ints(&v[..v.len().min(k)]),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Drawn::Floats(_) => "float64",
            _ => "int64",
        }
    }

    /// SHA-256 of the draws as NumPy stores them: little-endian float64 or int64.
    fn sha256(&self) -> String {
        let mut h = Sha256::new();
        match self {
            Drawn::Floats(v) => v.iter().for_each(|x| h.update(x.to_le_bytes())),
            Drawn::Ints(v) => v.iter().for_each(|x| h.update(x.to_le_bytes())),
            // NumPy returns these as int64; every count here is far below 2^63.
            Drawn::Counts(v) => v.iter().for_each(|x| h.update((*x as i64).to_le_bytes())),
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The draws as float64, for the histogram and the statistics. Every integer drawn
    /// here is below 2^53, so the conversion is exact, as it is when NumPy bins them.
    fn into_floats(self) -> Vec<f64> {
        match self {
            Drawn::Floats(v) => v,
            Drawn::Ints(v) => v.into_iter().map(|x| x as f64).collect(),
            Drawn::Counts(v) => v.into_iter().map(|x| x as f64).collect(),
        }
    }
}

/// `n` draws from the Generator method named by `dist`, with the parameters in `req.params`
/// or the defaults the page's Python lines show.
fn draw(g: &mut Generator, req: &Value, dist: &str, n: usize) -> Result<Drawn, Value> {
    let floats = Drawn::Floats;
    let counts = Drawn::Counts;
    let result: Result<Drawn, RandomError> = match dist {
        "random" => Ok(floats(g.random(n))),
        "standard_normal" => Ok(floats(g.standard_normal(n))),
        "standard_exponential" => Ok(floats(g.standard_exponential(n))),
        "normal" => g.normal(num(req, "loc", 0.0)?, num(req, "scale", 1.0)?, n).map(floats),
        "uniform" => g.uniform(num(req, "low", 0.0)?, num(req, "high", 1.0)?, n).map(floats),
        "exponential" => g.exponential(num(req, "scale", 1.0)?, n).map(floats),
        "gamma" => g.gamma(num(req, "shape", 2.0)?, num(req, "scale", 1.0)?, n).map(floats),
        "beta" => g.beta(num(req, "a", 2.0)?, num(req, "b", 5.0)?, n).map(floats),
        "standard_t" => g.standard_t(num(req, "df", 3.0)?, n).map(floats),
        "vonmises" => g.vonmises(num(req, "mu", 0.0)?, num(req, "kappa", 4.0)?, n).map(floats),
        "laplace" => g.laplace(num(req, "loc", 0.0)?, num(req, "scale", 1.0)?, n).map(floats),
        "integers" => g.integers(int(req, "low", 0)?, int(req, "high", 100)?, n).map(Drawn::Ints),
        "binomial" => g.binomial(count_param(req, "n", 10)?, num(req, "p", 0.5)?, n).map(counts),
        "poisson" => g.poisson(num(req, "lam", 4.0)?, n).map(counts),
        "geometric" => g.geometric(num(req, "p", 0.25)?, n).map(counts),
        "hypergeometric" => g
            .hypergeometric(count_param(req, "ngood", 20)?, count_param(req, "nbad", 30)?, count_param(req, "nsample", 10)?, n)
            .map(counts),
        "permutation" => {
            let items: Vec<f64> = (0..n).map(|i| i as f64).collect();
            g.permutation(&items).map(|v| Drawn::Ints(v.iter().map(|x| *x as i64).collect()))
        }
        other => return Err(fail("request", &format!("unknown distribution {other:?}"))),
    };
    result.map_err(|e| random_error(&e))
}

/// Up to two million draws in one call, then the histogram and the moments of all of them,
/// computed by fnp-ufunc exactly as `numpy.histogram`, `mean`, `std`, `min` and `max` would be.
fn sample(req: &Value) -> Value {
    match try_sample(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_sample(req: &Value) -> Result<Value, Value> {
    let (kind, ss) = seeded(req)?;
    let mut g = Generator::from_seed_sequence(kind, &ss).map_err(|e| fail("BitGeneratorError", &format!("{e:?}")))?;
    let n = field_count(req, "n", 1, 2_000_000, 100_000)? as usize;
    let bins = field_count(req, "bins", 1, 200, 50)? as usize;
    let range = match req.get("range") {
        None | Some(Value::Null) => None,
        Some(v) => match finite_list(Some(v), "range", 2)?.as_slice() {
            [lo, hi] if lo < hi => Some((*lo, *hi)),
            _ => return Err(fail("request", "range must be [low, high] with low < high")),
        },
    };
    let dist = req.get("dist").and_then(Value::as_str).unwrap_or("standard_normal");

    let t = Instant::now();
    let drawn = draw(&mut g, req, dist, n)?;
    let ms_draw = ms_since(t);
    let first = drawn.head(12);
    let kind_name = drawn.kind();
    let digest = req.get("digest").and_then(Value::as_bool).unwrap_or(false).then(|| drawn.sha256());
    let count = drawn.len();

    let t = Instant::now();
    let all = UFuncArray::new(vec![count], drawn.into_floats(), DType::F64).map_err(|e| ufunc_error(&e))?;
    let (hist, edges) = all.histogram_full(bins, range, None, false).map_err(|e| ufunc_error(&e))?;
    let scalar = |r: Result<UFuncArray, UFuncError>| r.map(|a| a.values().first().copied().unwrap_or(f64::NAN)).map_err(|e| ufunc_error(&e));
    let mean = scalar(all.reduce_mean(None, false))?;
    let std = scalar(all.reduce_std(None, false, 0))?;
    let min = scalar(all.reduce_min(None, false))?;
    let max = scalar(all.reduce_max(None, false))?;
    let ms_hist = ms_since(t);

    let mut out = json!({
        "ok": true,
        "n": count,
        "kind": kind_name,
        "first": first,
        "counts": hist.values().iter().map(|c| *c as u64).collect::<Vec<_>>(),
        "edges": fnums(edges.values()),
        "mean": fnum(mean),
        "std": fnum(std),
        "min": fnum(min),
        "max": fnum(max),
        "ms_draw": ms_draw,
        "ms_hist": ms_hist,
    });
    if let (Some(d), Value::Object(m)) = (digest, &mut out) {
        m.insert("sha256".into(), json!(d));
    }
    Ok(out)
}

/// The bit generator's own 64-bit outputs, NumPy's `bit_generator.random_raw(n)`.
fn raw(req: &Value) -> Value {
    let (kind, ss) = match seeded(req) {
        Ok(s) => s,
        Err(v) => return v,
    };
    let mut bg = match BitGenerator::from_seed_sequence(kind, &ss) {
        Ok(b) => b,
        Err(e) => return fail("BitGeneratorError", &format!("{e:?}")),
    };
    let n = match draws(req) {
        Ok(n) => n,
        Err(v) => return v,
    };
    // NumPy's MT19937 `random_raw` is the native 32-bit tempered output, widened;
    // every other bit generator emits 64 bits per raw draw.
    let values: Vec<String> = (0..n)
        .map(|_| match kind {
            BitGeneratorKind::Mt19937 => format!("{:016x}", u64::from(bg.next_u32())),
            _ => format!("{:016x}", bg.next_u64()),
        })
        .collect();
    json!({ "ok": true, "kind": "uint64", "values": values })
}

/* ---------------- .npy ---------------- */

fn io_error(e: &IOError) -> Value {
    json!({ "ok": false, "error": { "kind": format!("IOError::{}", variant(e)), "code": e.reason_code(), "message": e.to_string() } })
}

fn variant(e: &IOError) -> &'static str {
    match e {
        IOError::MagicInvalid => "MagicInvalid",
        IOError::HeaderSchemaInvalid(_) => "HeaderSchemaInvalid",
        IOError::DTypeDescriptorInvalid => "DTypeDescriptorInvalid",
        IOError::WriteContractViolation(_) => "WriteContractViolation",
        IOError::ReadPayloadIncomplete(_) => "ReadPayloadIncomplete",
        IOError::PicklePolicyViolation => "PicklePolicyViolation",
        IOError::MemmapContractViolation(_) => "MemmapContractViolation",
        IOError::LoadDispatchInvalid(_) => "LoadDispatchInvalid",
        IOError::NpzArchiveContractViolation(_) => "NpzArchiveContractViolation",
        IOError::PolicyUnknownMetadata(_) => "PolicyUnknownMetadata",
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    // Hex digits only: `from_str_radix` alone would also take a leading sign.
    if !s.len().is_multiple_of(2) || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Writes an array the way `numpy.save` does: the values in row-major order, a
/// descriptor such as `<f8`, and optionally Fortran order, through fnp-io's writer.
fn npy_save(req: &Value) -> Value {
    let descr = req.get("descr").and_then(Value::as_str).unwrap_or("<f8");
    let dtype = match IOSupportedDType::decode(descr) {
        Ok(d) => d,
        Err(e) => return io_error(&e),
    };
    let Some(shape) = req.get("shape").and_then(usize_list) else {
        return fail("request", "shape must be a list of non-negative integers");
    };
    let Some(values) = req
        .get("values")
        .and_then(Value::as_array)
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>())
    else {
        return fail("request", "values must be a list of numbers");
    };
    // One value per element, checked before anything indexes by the shape.
    match element_count(&shape) {
        Ok(count) if count == values.len() => {}
        Ok(count) => return fail("request", &format!("shape holds {count} elements but {} values were sent", values.len())),
        Err(e) => return shape_error(&e),
    }
    let fortran = req.get("fortran").and_then(Value::as_bool).unwrap_or(false);
    let ordered = if fortran { column_major(&values, &shape) } else { values };
    let encoded = if dtype.is_complex() {
        let pairs: Vec<(f64, f64)> = ordered.iter().map(|re| (*re, 0.0)).collect();
        fnp_io::tofile_complex(&pairs, dtype)
    } else {
        fnp_io::tobytes(&ordered, dtype)
    };
    let payload = match encoded {
        Ok(p) => p,
        Err(e) => return io_error(&e),
    };
    let header = NpyHeader { shape, fortran_order: fortran, descr: dtype };
    match fnp_io::write_npy_bytes(&header, &payload, false) {
        Ok(bytes) => json!({ "ok": true, "hex": hex(&bytes), "len": bytes.len() }),
        Err(e) => io_error(&e),
    }
}

/// Row-major values reordered column-major (first axis fastest), as NumPy writes
/// the payload of a Fortran-ordered array. The caller guarantees `values.len()` is the
/// element count of `shape`, so every flat index is in bounds and fits in usize.
fn column_major(values: &[f64], shape: &[usize]) -> Vec<f64> {
    let n = values.len();
    if shape.len() < 2 {
        return values.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    let mut index = vec![0usize; shape.len()];
    for _ in 0..n {
        let mut flat = 0usize;
        for (i, &d) in shape.iter().enumerate() {
            flat = flat * d + index[i];
        }
        out.push(values[flat]);
        for (axis, &d) in shape.iter().enumerate() {
            index[axis] += 1;
            if index[axis] < d {
                break;
            }
            index[axis] = 0;
        }
    }
    out
}

/// The largest file `npy_load` takes: a reader's own .npy or .npz, held in a browser tab.
const MAX_FILE: usize = 64 * 1024 * 1024;
/// Arrays up to this many elements are decoded whole for the preview, statistics and grid
/// (64 MiB as float64); a larger one gets its header and its first values only.
const MAX_DECODED: usize = 8 * 1024 * 1024;

/// The file's bytes, sent as `b64` (standard base64) or `hex`. The request's copy is taken
/// out of it and dropped once decoded, so a large file is not held twice.
fn file_bytes(req: &mut Value) -> Result<Vec<u8>, Value> {
    let too_big = || fail("request", &format!("the file is larger than {} MiB", MAX_FILE >> 20));
    if let Some(Value::String(text)) = req.get_mut("b64").map(Value::take) {
        if text.len() / 4 * 3 > MAX_FILE + 3 {
            return Err(too_big());
        }
        let bytes = unb64(&text).ok_or_else(|| fail("request", "b64 must be standard base64"))?;
        return if bytes.len() > MAX_FILE { Err(too_big()) } else { Ok(bytes) };
    }
    match req.get_mut("hex").map(Value::take) {
        Some(Value::String(text)) => {
            if text.len() / 2 > MAX_FILE {
                return Err(too_big());
            }
            unhex(&text).ok_or_else(|| fail("request", "hex must be an even-length hex string"))
        }
        _ => Err(fail("request", "hex must be an even-length hex string")),
    }
}

/// Standard base64 with `=` padding.
fn unb64(s: &str) -> Option<Vec<u8>> {
    let s = s.as_bytes();
    if !s.len().is_multiple_of(4) {
        return None;
    }
    let sextet = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    for (i, quad) in s.chunks(4).enumerate() {
        let last = i == s.len() / 4 - 1;
        let pad = quad.iter().rev().take_while(|c| **c == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return None;
        }
        let mut word = 0u32;
        for (k, c) in quad.iter().enumerate() {
            let v = if k >= 4 - pad { 0 } else { sextet(*c)? };
            word = (word << 6) | v;
        }
        let three = [(word >> 16) as u8, (word >> 8) as u8, word as u8];
        out.extend_from_slice(&three[..3 - pad]);
    }
    Some(out)
}

/// Reads bytes as `numpy.load` would, through fnp-io's bounded parser: the
/// magic and version, the header dictionary, then the payload, refusing at the
/// first broken contract. What it read is then previewed: the first values as
/// NumPy prints them, fnp-ufunc's min, max and mean, and a small grid or line to draw.
fn npy_load(req: &mut Value) -> Value {
    let allow_pickle = req.get("allow_pickle").and_then(Value::as_bool).unwrap_or(false);
    let bytes = match file_bytes(req) {
        Ok(b) => b,
        Err(v) => return v,
    };
    match fnp_io::load_auto(&bytes, allow_pickle) {
        Err(e) => io_error(&e),
        Ok(LoadBytes::Npy(npy)) => {
            let mut m = Map::new();
            m.insert("ok".into(), json!(true));
            m.insert("format".into(), json!("npy"));
            m.insert("version".into(), json!([npy.version.0, npy.version.1]));
            m.insert("descr".into(), json!(npy.header.descr.descr()));
            m.insert("shape".into(), json!(npy.header.shape));
            m.insert("fortran_order".into(), json!(npy.header.fortran_order));
            m.insert("payload_bytes".into(), json!(npy.payload.len()));
            preview_npy(&mut m, &bytes, &npy);
            Value::Object(m)
        }
        Ok(LoadBytes::Npz(entries)) => {
            // Each member's first values, when the archive is small enough to decode whole.
            let previews: Vec<Option<Value>> = if bytes.len() <= MAX_FILE / 4 {
                match fnp_io::load_npz(&bytes, allow_pickle) {
                    Ok(loaded) => loaded.iter().map(|(_, _, values, dtype)| Some(Value::Array(shown(&values[..values.len().min(16)], *dtype)))).collect(),
                    Err(_) => vec![None; entries.len()],
                }
            } else {
                vec![None; entries.len()]
            };
            json!({
                "ok": true,
                "format": "npz",
                "members": entries.iter().enumerate().map(|(i, e)| {
                    let mut member = json!({
                        "name": e.name,
                        "descr": e.array.header.descr.descr(),
                        "shape": e.array.header.shape,
                    });
                    if let (Some(Some(p)), Value::Object(mm)) = (previews.get(i), &mut member) {
                        mm.insert("preview".into(), p.clone());
                    }
                    member
                }).collect::<Vec<_>>(),
            })
        }
        Ok(LoadBytes::Pickle(p)) => json!({ "ok": true, "format": "pickle", "len": p.len() }),
    }
}

/// Adds `values` (the first 64 as float bits, unchanged from before), `preview`, `stats`,
/// `grid` and `line` for a .npy file fnp-io has accepted.
fn preview_npy(m: &mut Map<String, Value>, bytes: &[u8], npy: &fnp_io::NpyArrayBytes) {
    let header = &npy.header;
    let dtype = header.descr;
    let count = element_count(&header.shape).unwrap_or(usize::MAX);
    m.insert("count".into(), json!(count));
    if dtype.is_string() {
        if let Some(p) = string_preview(&npy.payload, dtype, count, header.fortran_order && header.shape.len() > 1) {
            m.insert("preview".into(), p);
        }
        return;
    }
    if dtype.is_complex() {
        if count <= MAX_DECODED
            && let Ok((_, values, _)) = fnp_io::load_complex(bytes)
        {
            let f32_parts = matches!(dtype, IOSupportedDType::Complex64 | IOSupportedDType::Complex64Be);
            m.insert("preview".into(), Value::Array(values.iter().take(64).map(|(re, im)| json!(py_complex(*re, *im, f32_parts))).collect()));
        }
        return;
    }
    if matches!(dtype, IOSupportedDType::Object) {
        return;
    }
    if count > MAX_DECODED {
        // Too large to decode whole here: the first values in file order, which is C order
        // unless the header says Fortran.
        if !(header.fortran_order && header.shape.len() > 1)
            && let Ok(first) = fnp_io::fromfile(&npy.payload, dtype, Some(64))
        {
            m.insert("preview".into(), Value::Array(wide_ints(&npy.payload, dtype, 64).unwrap_or_else(|| shown(&first, dtype))));
        }
        m.insert("preview_note".into(), json!(format!("{count} elements: larger than {MAX_DECODED}, so only the header and first values are read")));
        return;
    }
    let Ok((shape, values, _)) = fnp_io::load(bytes) else {
        return;
    };
    m.insert("values".into(), hex_f64(&values[..values.len().min(64)]));
    let exact = if header.fortran_order && shape.len() > 1 { None } else { wide_ints(&npy.payload, dtype, 64) };
    m.insert("preview".into(), Value::Array(exact.unwrap_or_else(|| shown(&values[..values.len().min(64)], dtype))));
    if let Some(g) = grid(&values, &shape, matches!(dtype, IOSupportedDType::U8)) {
        m.insert("grid".into(), g);
    }
    if shape.len() == 1 && values.len() >= 2 {
        m.insert("line".into(), line(&values));
    }
    if let Some(d) = ufunc_dtype(dtype)
        && let Ok(all) = UFuncArray::new(vec![values.len()], values, d)
        && !all.values().is_empty()
    {
        let scalar = |r: Result<UFuncArray, UFuncError>| r.ok().and_then(|a| a.values().first().copied());
        let t = Instant::now();
        let (min, max, mean) = (scalar(all.reduce_min(None, false)), scalar(all.reduce_max(None, false)), scalar(all.reduce_mean(None, false)));
        if let (Some(min), Some(max), Some(mean)) = (min, max, mean) {
            m.insert("stats".into(), json!({ "min": fnum(min), "max": fnum(max), "mean": fnum(mean), "ms": ms_since(t) }));
        }
    }
}

/// fnp-ufunc's dtype for a real numeric .npy descriptor (byte order is already undone).
fn ufunc_dtype(d: IOSupportedDType) -> Option<DType> {
    use IOSupportedDType as T;
    Some(match d {
        T::Bool => DType::Bool,
        T::I8 => DType::I8,
        T::I16 | T::I16Be => DType::I16,
        T::I32 | T::I32Be => DType::I32,
        T::I64 | T::I64Be => DType::I64,
        T::U8 => DType::U8,
        T::U16 | T::U16Be => DType::U16,
        T::U32 | T::U32Be => DType::U32,
        T::U64 | T::U64Be => DType::U64,
        T::F16 | T::F16Be => DType::F16,
        T::F32 | T::F32Be => DType::F32,
        T::F64 | T::F64Be => DType::F64,
        _ => return None,
    })
}

/// Values as NumPy prints its scalars: floats in the shortest digits for their own width,
/// integers in decimal, booleans as True and False.
fn shown(values: &[f64], d: IOSupportedDType) -> Vec<Value> {
    use IOSupportedDType as T;
    values
        .iter()
        .map(|&v| {
            Value::String(match d {
                T::Bool => (if v != 0.0 { "True" } else { "False" }).to_string(),
                T::F16 | T::F16Be => py_f16(v),
                T::F32 | T::F32Be => py_special(v).unwrap_or_else(|| numpy_float(&format!("{:e}", v as f32), v, 1e6)),
                T::F64 | T::F64Be => py_f64(v),
                // 2^63, the least float64 above i64::MAX.
                T::U64 | T::U64Be if v >= 9.223_372_036_854_776e18 => format!("{}", v as u64),
                _ if v.is_finite() => format!("{}", v as i64),
                _ => py_f64(v),
            })
        })
        .collect()
}

/// The first `k` 8-byte integers of a C-ordered payload, exactly: through float64 they would
/// round above 2^53.
fn wide_ints(payload: &[u8], d: IOSupportedDType, k: usize) -> Option<Vec<Value>> {
    use IOSupportedDType as T;
    let text = |c: [u8; 8]| match d {
        T::I64 => i64::from_le_bytes(c).to_string(),
        T::I64Be => i64::from_be_bytes(c).to_string(),
        T::U64 => u64::from_le_bytes(c).to_string(),
        _ => u64::from_be_bytes(c).to_string(),
    };
    matches!(d, T::I64 | T::I64Be | T::U64 | T::U64Be).then(|| payload.as_chunks::<8>().0.iter().take(k).map(|c| Value::String(text(*c))).collect())
}

fn py_special(x: f64) -> Option<String> {
    if x.is_nan() {
        Some("nan".into())
    } else if x.is_infinite() {
        Some(if x > 0.0 { "inf" } else { "-inf" }.into())
    } else {
        None
    }
}

/// Python's repr of a double.
fn py_f64(x: f64) -> String {
    py_special(x).unwrap_or_else(|| py_sci(&format!("{x:e}")))
}

/// NumPy's own choice for a narrower float: the shortest digits, written positionally when
/// the stored value is zero or between 1e-4 and `max_positional` (1e3 for float16, 1e6 for
/// float32), else in scientific form. It compares the value, not its digits, which is why
/// `numpy.float32(0.0001)` prints as `1e-04`.
fn numpy_float(sci: &str, value: f64, max_positional: f64) -> String {
    let positional = value == 0.0 || (1e-4..max_positional).contains(&value.abs());
    let Some((mantissa, exp)) = sci.split_once('e') else {
        return sci.to_string();
    };
    let exp: i32 = exp.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let body = if positional {
        if exp >= 0 {
            let whole = exp as usize + 1;
            if digits.len() <= whole {
                format!("{digits}{}.0", "0".repeat(whole - digits.len()))
            } else {
                format!("{}.{}", &digits[..whole], &digits[whole..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let lead = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{lead}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.unsigned_abs())
    };
    if negative { format!("-{body}") } else { body }
}

/// Python's float repr from Rust's shortest scientific form (`1.5e-7`, `1e16`): positional
/// for exponents from -4 to 15 with at least one decimal, scientific otherwise with a signed,
/// two-digit exponent.
fn py_sci(sci: &str) -> String {
    let Some((mantissa, exp)) = sci.split_once('e') else {
        return sci.to_string();
    };
    let exp: i32 = exp.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let body = if (-4..16).contains(&exp) {
        if exp >= 0 {
            let whole = exp as usize + 1;
            if digits.len() <= whole {
                format!("{digits}{}.0", "0".repeat(whole - digits.len()))
            } else {
                format!("{}.{}", &digits[..whole], &digits[whole..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let lead = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{lead}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.unsigned_abs())
    };
    if negative { format!("-{body}") } else { body }
}

/// The shortest decimal that rounds back to the same float16, as NumPy prints a float16.
fn py_f16(v: f64) -> String {
    if let Some(s) = py_special(v) {
        return s;
    }
    let target = f16_bits(v);
    for precision in 0..=4 {
        let candidate = format!("{v:.precision$e}");
        if candidate.parse::<f64>().map(f16_bits) == Ok(target) {
            // `{:.Ne}` keeps trailing zeros; the shortest form has none.
            let (m, e) = candidate.split_once('e').unwrap_or((&candidate, "0"));
            let m = if m.contains('.') { m.trim_end_matches('0').trim_end_matches('.') } else { m };
            return numpy_float(&format!("{m}e{e}"), v, 1e3);
        }
    }
    py_f64(v)
}

/// A double rounded to the nearest float16 (ties to even), as its bits.
fn f16_bits(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    if x.is_nan() {
        return sign | 0x7e00;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 6.103_515_625e-5 {
        // Subnormal: a multiple of 2^-24.
        let m = (a * 16_777_216.0).round_ties_even() as u16;
        return sign | m;
    }
    let exp = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let fraction = a / 2f64.powi(exp) - 1.0;
    let mut m = (fraction * 1024.0).round_ties_even() as u32;
    let mut e = exp;
    if m == 1024 {
        m = 0;
        e += 1;
    }
    if e > 15 {
        return sign | 0x7c00;
    }
    sign | (((e + 15) as u16) << 10) | m as u16
}

/// Python's repr of a complex number: `(1+2j)`, `2j`, `(1.5-0.25j)`.
fn py_complex(re: f64, im: f64, single: bool) -> String {
    let part = |x: f64| {
        let s = if single { py_special(x).unwrap_or_else(|| numpy_float(&format!("{:e}", x as f32), x, 1e6)) } else { py_f64(x) };
        s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
    };
    let imag = part(im);
    if re == 0.0 && !re.is_sign_negative() {
        return format!("{imag}j");
    }
    let sign = if imag.starts_with('-') { "" } else { "+" };
    format!("({}{sign}{imag}j)", part(re))
}

/// The first 64 strings of a fixed-width string array, trailing NULs removed as NumPy does.
fn string_preview(payload: &[u8], d: IOSupportedDType, count: usize, fortran: bool) -> Option<Value> {
    if fortran {
        return None;
    }
    let width = d.item_size()?;
    if width == 0 {
        return Some(Value::Array(vec![json!(""); count.min(64)]));
    }
    let take = count.min(64).min(payload.len() / width);
    let mut out = Vec::with_capacity(take);
    for k in 0..take {
        let cell = &payload[k * width..(k + 1) * width];
        let text: String = match d {
            IOSupportedDType::Bytes(_) => cell.iter().map(|b| char::from(*b)).collect(),
            _ => cell
                .chunks(4)
                .map(|c| {
                    let w = [c[0], c[1], c[2], c[3]];
                    let code = if matches!(d, IOSupportedDType::UnicodeBe(_)) { u32::from_be_bytes(w) } else { u32::from_le_bytes(w) };
                    char::from_u32(code).unwrap_or('\u{fffd}')
                })
                .collect(),
        };
        out.push(json!(text.trim_end_matches('\0')));
    }
    Some(Value::Array(out))
}

/// A 2-D array (or a 3-D one whose last axis is 1, 3 or 4 channels) as block means on a grid
/// of at most 96 × 96, scaled to 0..1 for a heatmap: uint8 images by 255, anything else by its
/// own range. Non-finite cells are null.
fn grid(values: &[f64], shape: &[usize], uint8: bool) -> Option<Value> {
    let (rows_in, cols_in, depth) = match shape {
        [r, c] => (*r, *c, 1),
        [r, c, k] if matches!(k, 1 | 3 | 4) => (*r, *c, *k),
        _ => return None,
    };
    if rows_in == 0 || cols_in == 0 {
        return None;
    }
    let channels = if depth == 1 { 1 } else { 3 };
    let (br, bc) = (rows_in.div_ceil(96), cols_in.div_ceil(96));
    let (rows_out, cols_out) = (rows_in.div_ceil(br), cols_in.div_ceil(bc));
    let mut cells = vec![f64::NAN; rows_out * cols_out * channels];
    for orow in 0..rows_out {
        for ocol in 0..cols_out {
            for ch in 0..channels {
                let (mut sum, mut n) = (0.0, 0u32);
                for r in orow * br..((orow + 1) * br).min(rows_in) {
                    for c in ocol * bc..((ocol + 1) * bc).min(cols_in) {
                        let v = values[(r * cols_in + c) * depth + ch];
                        if v.is_finite() {
                            sum += v;
                            n += 1;
                        }
                    }
                }
                if n > 0 {
                    cells[(orow * cols_out + ocol) * channels + ch] = sum / f64::from(n);
                }
            }
        }
    }
    let finite = cells.iter().copied().filter(|v| v.is_finite());
    let (lo, hi) = if uint8 { (0.0, 255.0) } else { finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v))) };
    let span = hi - lo;
    let scaled: Vec<Value> = cells
        .iter()
        .map(|v| if !v.is_finite() { Value::Null } else if span > 0.0 && span.is_finite() { json!(((v - lo) / span).clamp(0.0, 1.0)) } else { json!(0.5) })
        .collect();
    Some(json!({ "rows": rows_out, "cols": cols_out, "channels": channels, "block": [br, bc], "lo": fnum(lo), "hi": fnum(hi), "values": scaled }))
}

/// A 1-D array as at most 512 block means, for a line drawing.
fn line(values: &[f64]) -> Value {
    let block = values.len().div_ceil(512);
    let points: Vec<Value> = values
        .chunks(block)
        .map(|c| {
            let finite: Vec<f64> = c.iter().copied().filter(|v| v.is_finite()).collect();
            if finite.is_empty() { Value::Null } else { fnum(finite.iter().sum::<f64>() / finite.len() as f64) }
        })
        .collect();
    json!({ "block": block, "points": points })
}

/* ---------------- linear algebra ---------------- */

fn linalg_error(e: &LinAlgError) -> Value {
    let kind = match e {
        LinAlgError::ShapeContractViolation(_) => "ShapeContractViolation",
        LinAlgError::SolverSingularity => "SolverSingularity",
        LinAlgError::CholeskyContractViolation(_) => "CholeskyContractViolation",
        LinAlgError::QrModeInvalid => "QrModeInvalid",
        LinAlgError::SvdNonConvergence => "SvdNonConvergence",
        LinAlgError::SpectralConvergenceFailed => "SpectralConvergenceFailed",
        LinAlgError::LstsqTupleContractViolation(_) => "LstsqTupleContractViolation",
        LinAlgError::NormDetRankPolicyViolation(_) => "NormDetRankPolicyViolation",
        LinAlgError::BackendBridgeInvalid(_) => "BackendBridgeInvalid",
        LinAlgError::PolicyUnknownMetadata(_) => "PolicyUnknownMetadata",
    };
    json!({ "kind": format!("LinAlgError::{kind}"), "code": e.reason_code(), "message": e.to_string() })
}

/// A square matrix of finite numbers, 1×1 to 4×4, flattened row-major.
fn square(req: &Value) -> Result<(usize, Vec<f64>), Value> {
    let bad = || fail("request", "matrix must be a square list of rows of finite numbers, from 1×1 to 4×4");
    let rows_in = req.get("matrix").and_then(Value::as_array).ok_or_else(bad)?;
    let n = rows_in.len();
    if !(1..=4).contains(&n) {
        return Err(bad());
    }
    let mut a = Vec::with_capacity(n * n);
    for row in rows_in {
        let row = row.as_array().filter(|r| r.len() == n).ok_or_else(bad)?;
        for x in row {
            a.push(x.as_f64().filter(|v| v.is_finite()).ok_or_else(bad)?);
        }
    }
    Ok((n, a))
}

/// Puts `Ok(value)` under `key`, or `null` there and the error under `<key>_error`.
fn put<T>(m: &mut Map<String, Value>, key: &str, r: Result<T, LinAlgError>, show: impl FnOnce(T) -> Value) {
    match r {
        Ok(v) => {
            m.insert(key.into(), show(v));
        }
        Err(e) => {
            m.insert(key.into(), Value::Null);
            m.insert(format!("{key}_error"), linalg_error(&e));
        }
    }
}

/// Everything np.linalg would say about one small square matrix, from fnp-linalg's own kernels:
/// `det_nxn`, `inv_nxn`, `solve_nxn`, `svd_mxn_full`, `eig_nxn_full`, `eigh_nxn` (symmetric input
/// only), `matrix_rank_nxn_tol` with NumPy's default tolerance, and `cond_nxn` (the 2-norm).
fn linalg(req: &Value) -> Value {
    let (n, a) = match square(req) {
        Ok(x) => x,
        Err(v) => return v,
    };
    let b = match req.get("b") {
        None | Some(Value::Null) => None,
        Some(v) => match finite_list(Some(v), "b", 4) {
            Ok(b) if b.len() == n => Some(b),
            Ok(_) => return fail("request", "b must hold one finite number per row of the matrix"),
            Err(e) => return e,
        },
    };
    let t = Instant::now();
    let mut m = Map::new();
    m.insert("ok".into(), json!(true));
    m.insert("n".into(), json!(n));
    put(&mut m, "det", fnp_linalg::det_nxn(&a, n), fnum);
    if let Ok(d) = fnp_linalg::det_nxn(&a, n) {
        m.insert("det_bits".into(), bits(d));
    }
    put(&mut m, "inv", fnp_linalg::inv_nxn(&a, n), |v| rows(&v, n));
    if let Some(b) = &b {
        put(&mut m, "solve", fnp_linalg::solve_nxn(&a, b, n), |x| json!({ "x": fnums(&x), "bits": hex_f64(&x) }));
    }
    put(&mut m, "svd", fnp_linalg::svd_mxn_full(&a, n, n), |(u, s, vt)| {
        json!({ "u": rows(&u, n), "s": fnums(&s), "s_bits": hex_f64(&s), "vt": rows(&vt, n) })
    });
    // Eigenvalues come interleaved (re, im); eigenvectors column-major interleaved: column j is
    // the eigenvector of eigenvalue j.
    put(&mut m, "eig", fnp_linalg::eig_nxn_full(&a, n), |(values, vectors)| {
        let pairs: Vec<Value> = values.chunks(2).map(|p| json!([fnum(p[0]), fnum(p.get(1).copied().unwrap_or(0.0))])).collect();
        let columns: Vec<Value> = (0..n)
            .map(|j| {
                Value::Array(
                    (0..n)
                        .map(|i| {
                            let at = (j * n + i) * 2;
                            json!([fnum(vectors.get(at).copied().unwrap_or(f64::NAN)), fnum(vectors.get(at + 1).copied().unwrap_or(f64::NAN))])
                        })
                        .collect(),
                )
            })
            .collect();
        json!({ "values": pairs, "vectors": columns, "values_bits": hex_f64(&values) })
    });
    let symmetric = (0..n).all(|i| (0..n).all(|j| a[i * n + j] == a[j * n + i]));
    if symmetric {
        // Eigenvalues ascending; eigenvectors are the columns of a row-major n×n array.
        put(&mut m, "eigh", fnp_linalg::eigh_nxn(&a, n), |(values, vectors)| {
            let columns: Vec<Value> = (0..n).map(|j| fnums(&(0..n).map(|i| vectors[i * n + j]).collect::<Vec<_>>())).collect();
            json!({ "values": fnums(&values), "values_bits": hex_f64(&values), "vectors": columns })
        });
    } else {
        m.insert("eigh".into(), Value::Null);
    }
    put(&mut m, "rank", fnp_linalg::matrix_rank_nxn_tol(&a, n, None), |r| json!(r));
    put(&mut m, "cond", fnp_linalg::cond_nxn(&a, n), fnum);
    m.insert("symmetric".into(), json!(symmetric));
    m.insert("ms".into(), json!(ms_since(t)));
    Value::Object(m)
}

/* ---------------- FFT ---------------- */

/// fnp-ufunc's own FFT on a real signal: `UFuncArray::rfft` (the n/2 + 1 non-negative
/// frequencies) or `UFuncArray::fft` (all n), with NumPy's `norm` scaling applied to the
/// unscaled transform, and the matching `rfftfreq` / `fftfreq` sample frequencies.
fn fft(req: &Value) -> Value {
    let signal = match finite_list(req.get("signal"), "signal", 8192) {
        Ok(s) if !s.is_empty() => s,
        Ok(_) => return fail("request", "signal must hold at least one number"),
        Err(e) => return e,
    };
    let kind = req.get("kind").and_then(Value::as_str).unwrap_or("rfft");
    if kind != "rfft" && kind != "fft" {
        return fail("request", "kind must be \"rfft\" or \"fft\"");
    }
    let n = signal.len();
    let scale = match req.get("norm").and_then(Value::as_str).unwrap_or("backward") {
        "backward" => None,
        "ortho" => Some(1.0 / (n as f64).sqrt()),
        "forward" => Some(1.0 / n as f64),
        other => return fail("request", &format!("norm must be backward, ortho or forward, not {other:?}")),
    };
    let d = match req.get("d") {
        None => 1.0,
        Some(v) => match v.as_f64().filter(|d| d.is_finite() && *d > 0.0) {
            Some(d) => d,
            None => return fail("request", "d, the sample spacing, must be a positive number"),
        },
    };
    let input = match UFuncArray::new(vec![n], signal, DType::F64) {
        Ok(a) => a,
        Err(e) => return ufunc_error(&e),
    };
    let t = Instant::now();
    let out = if kind == "rfft" { input.rfft(None) } else { input.fft(None) };
    let ms = ms_since(t);
    let out = match out {
        Ok(o) => o,
        Err(e) => return ufunc_error(&e),
    };
    let (mut re, mut im): (Vec<f64>, Vec<f64>) = out.values().chunks(2).map(|p| (p[0], p.get(1).copied().unwrap_or(0.0))).unzip();
    if let Some(s) = scale {
        re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= s);
    }
    let freq = if kind == "rfft" { UFuncArray::rfftfreq(n, d) } else { UFuncArray::fftfreq(n, d) };
    json!({
        "ok": true,
        "kind": kind,
        "n": n,
        "re": fnums(&re),
        "im": fnums(&im),
        "re_bits": hex_f64(&re),
        "im_bits": hex_f64(&im),
        "freq": fnums(freq.values()),
        "ms": ms,
    })
}

/* ---------------- one kernel, timed ---------------- */

/// One fnp-ufunc kernel on data fnp-random draws: `sort` (NumPy's default quicksort kind),
/// `cumsum`, or `isin` against 65,536 test values. The page shows the time it takes in a
/// single WebAssembly thread; the checksum lets it show the work was done.
fn ufunc_bench(req: &Value) -> Value {
    match try_bench(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_bench(req: &Value) -> Result<Value, Value> {
    // `op` names this engine operation, so the kernel travels as `kernel`.
    let op = req.get("kernel").and_then(Value::as_str).unwrap_or("sort");
    if !matches!(op, "sort" | "cumsum" | "isin") {
        return Err(fail("request", "kernel must be sort, cumsum or isin"));
    }
    let n = field_count(req, "n", 1, 2_000_000, 1 << 20)? as usize;
    let dtype_name = req.get("dtype").and_then(Value::as_str).unwrap_or("int16");
    let (kind, ss) = seeded(req)?;
    let mut g = Generator::from_seed_sequence(kind, &ss).map_err(|e| fail("BitGeneratorError", &format!("{e:?}")))?;
    let mut make = |len: usize| -> Result<UFuncArray, Value> {
        let built = match dtype_name {
            "int16" => g.integers(-32768, 32768, len).map(|v| UFuncArray::new(vec![len], v.into_iter().map(|x| x as f64).collect(), DType::I16)),
            "int64" => g.integers(-(1 << 40), 1 << 40, len).map(|v| UFuncArray::new(vec![len], v.into_iter().map(|x| x as f64).collect(), DType::I64)),
            "float64" => Ok(UFuncArray::new(vec![len], g.standard_normal(len), DType::F64)),
            "float16" => Ok(UFuncArray::new(vec![len], g.standard_normal(len), DType::F64).map(|a| a.astype(DType::F16))),
            other => return Err(fail("request", &format!("dtype must be int16, int64, float64 or float16, not {other:?}"))),
        };
        built.map_err(|e| random_error(&e))?.map_err(|e| ufunc_error(&e))
    };
    let data = make(n)?;
    let test = if op == "isin" { Some(make(n.min(65_536))?) } else { None };
    let t = Instant::now();
    let result = match (op, &test) {
        ("sort", _) => data.sort(None, None),
        ("cumsum", _) => data.cumsum(None),
        (_, Some(test)) => data.isin_checked(test, false),
        _ => unreachable_kernel(),
    }
    .map_err(|e| ufunc_error(&e))?;
    let ms = ms_since(t);
    // FNV-1a over the result's bits: a fingerprint of the output, cheap next to the kernel.
    let checksum = result.values().iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| (h ^ v.to_bits()).wrapping_mul(0x100_0000_01b3));
    let vals = result.values();
    Ok(json!({
        "ok": true,
        "kernel": op,
        "dtype": dtype_name,
        "n": n,
        "ms": ms,
        "checksum": format!("{checksum:016x}"),
        "head": fnums(&vals[..vals.len().min(4)]),
        "tail": fnums(&vals[vals.len().saturating_sub(4)..]),
    }))
}

/// The kernel names were checked on entry; this arm only satisfies the match.
fn unreachable_kernel() -> Result<UFuncArray, UFuncError> {
    Err(UFuncError::Msg("unknown kernel".into()))
}

/* ---------------- shared helpers for the ops below ---------------- */

/// Standard base64 with `=` padding, for byte pictures.
fn b64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let at = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let word = (at(0) << 16) | (at(1) << 8) | at(2);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(char::from(ALPHABET[((word >> (18 - 6 * k)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The first value of a reduction's result (fnp-ufunc returns a 0-d or 1-element array).
fn first_value(r: Result<UFuncArray, UFuncError>) -> Result<f64, Value> {
    r.map(|a| a.values().first().copied().unwrap_or(f64::NAN)).map_err(|e| ufunc_error(&e))
}

/// A .npy file sent as standard base64 under `npy`, at most `max` bytes, read by fnp-io's `load`:
/// its shape, its values as float64 in C order, and its descriptor. The request's copy of the text
/// is taken out of it and dropped once decoded.
fn npy_input(req: &mut Value, max: usize) -> Result<(Vec<usize>, Vec<f64>, IOSupportedDType), Value> {
    let Some(Value::String(text)) = req.get_mut("npy").map(Value::take) else {
        return Err(fail("request", "npy must be a .npy file as standard base64"));
    };
    if text.len() / 4 * 3 > max + 3 {
        return Err(fail("request", &format!("the .npy file is larger than {} KiB", max >> 10)));
    }
    let bytes = unb64(&text).ok_or_else(|| fail("request", "npy must be standard base64"))?;
    if bytes.len() > max {
        return Err(fail("request", &format!("the .npy file is larger than {} KiB", max >> 10)));
    }
    fnp_io::load(&bytes).map_err(|e| io_error(&e))
}

/// A float request field within `lo..=hi`, or the default when absent.
fn field_float(req: &Value, key: &str, lo: f64, hi: f64, default: f64) -> Result<f64, Value> {
    match req.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| (lo..=hi).contains(x))
            .ok_or_else(|| fail("request", &format!("{key} must be a number from {lo} to {hi}"))),
    }
}

/* ---------------- many requests in one run ---------------- */

/// The most requests one `batch` runs.
const MAX_BATCH: usize = 1024;
/// The most reply text one `batch` collects. Once its replies pass this, the requests left
/// are not run, so that a batch of large replies cannot exhaust the module's memory.
const MAX_BATCH_REPLY: usize = 64 * 1024 * 1024;

/// Counts the bytes serde_json writes, without keeping them.
struct Counter(usize);

impl Write for Counter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Runs each request in `requests`, in order, through the same dispatch as a request of its
/// own, and returns their replies in a list, so that a page can run hundreds of small checks
/// in one WASI run. Each reply is exactly what its request alone would get, `op` included.
/// A batch inside a batch is refused, as is anything that is not a JSON object.
fn batch(req: &mut Value) -> Value {
    let Some(Value::Array(list)) = req.get_mut("requests").map(Value::take) else {
        return fail("request", "requests must be a list of request objects");
    };
    if list.len() > MAX_BATCH {
        return fail("request", &format!("requests holds {} requests; the limit is {MAX_BATCH}", list.len()));
    }
    let t = Instant::now();
    let mut size = 0usize;
    let mut replies = Vec::with_capacity(list.len());
    for mut one in list {
        let op = one.get("op").and_then(Value::as_str).unwrap_or("").to_string();
        let refusal = if !one.is_object() {
            Some(fail("request", "each request must be a JSON object"))
        } else if op == "batch" {
            Some(fail("request", "a batch cannot hold another batch"))
        } else if size > MAX_BATCH_REPLY {
            Some(fail("request", &format!("the batch's replies passed {} MiB, so this request was not run", MAX_BATCH_REPLY >> 20)))
        } else {
            None
        };
        let reply = match refusal {
            Some(mut r) => {
                if let Value::Object(m) = &mut r {
                    m.insert("op".into(), Value::String(op));
                }
                r
            }
            None => dispatch(&mut one),
        };
        let mut counter = Counter(0);
        let _ = serde_json::to_writer(&mut counter, &reply);
        size = size.saturating_add(counter.0);
        replies.push(reply);
    }
    json!({ "ok": true, "n": replies.len(), "replies": replies, "ms": ms_since(t) })
}

/* ---------------- a million draws, one fingerprint ---------------- */

/// Up to a million draws from `Generator(<bitgen>(seed)).<dist>(...)` (the same names, parameters
/// and defaults as `rng`), fingerprinted two ways.
///
/// - `sha256`: of the draws' bytes as NumPy stores them, little-endian float64 or int64 (`kind`),
///   which are the bytes `numpy.save` writes after its header. The draws are fnp-random's; the
///   hash is the sha2 crate's.
/// - `thumb`: a picture of them, defined so that NumPy can redraw it byte for byte
///   (src/oracle/capture.py). `lo` and `hi`, the least and greatest draw, are fnp-ufunc's `min`
///   and `max`; the rest is glue. The draws are laid out row by row on a `side` × `side` square,
///   `side` = ⌈√n⌉, with unfilled cells 0; each draw's byte is `min(255, ⌊(x − lo) / (hi − lo) · 256⌋)`
///   (0 when hi = lo); and pixel (r, c) of the `size` × `size` picture is the cell at
///   (⌊r · side / size⌋, ⌊c · side / size⌋). The picture travels as standard base64, one byte per
///   pixel, row by row, with its own SHA-256.
fn fingerprint(req: &Value) -> Value {
    match try_fingerprint(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_fingerprint(req: &Value) -> Result<Value, Value> {
    let (kind, ss) = seeded(req)?;
    let mut g = Generator::from_seed_sequence(kind, &ss).map_err(|e| fail("BitGeneratorError", &format!("{e:?}")))?;
    let n = field_count(req, "n", 1, 1_000_000, 1_000_000)? as usize;
    let size = field_count(req, "thumb", 1, 1000, 500)? as usize;
    let dist = req.get("dist").and_then(Value::as_str).unwrap_or("standard_normal");
    let start = Instant::now();
    let drawn = draw(&mut g, req, dist, n)?;
    let ms_draw = ms_since(start);
    let t = Instant::now();
    let sha256 = drawn.sha256();
    let ms_hash = ms_since(t);
    let first = drawn.head(12);
    let kind_name = drawn.kind();
    let count = drawn.len();

    let t = Instant::now();
    let all = UFuncArray::new(vec![count], drawn.into_floats(), DType::F64).map_err(|e| ufunc_error(&e))?;
    let lo = first_value(all.reduce_min(None, false))?;
    let hi = first_value(all.reduce_max(None, false))?;
    let (side, pixels) = thumbnail(all.values(), lo, hi, size);
    let ms_thumb = ms_since(t);
    let thumb_sha: String = Sha256::digest(&pixels).iter().map(|b| format!("{b:02x}")).collect();
    Ok(json!({
        "ok": true,
        "bitgen": req.get("bitgen").and_then(Value::as_str).unwrap_or("PCG64DXSM"),
        "dist": dist,
        "n": count,
        "kind": kind_name,
        "sha256": sha256,
        "first": first,
        "lo": fnum(lo),
        "hi": fnum(hi),
        "thumb": { "size": size, "side": side, "format": "u8, row-major, standard base64", "b64": b64(&pixels), "sha256": thumb_sha },
        "ms_draw": ms_draw,
        "ms_hash": ms_hash,
        "ms_thumb": ms_thumb,
        "ms": ms_since(start),
    }))
}

/// Glue: the picture `fingerprint` describes, and the side of the square the draws fill.
fn thumbnail(x: &[f64], lo: f64, hi: f64, size: usize) -> (usize, Vec<u8>) {
    let side = if x.is_empty() { 0 } else { (x.len() - 1).isqrt() + 1 };
    let span = hi - lo;
    let level = |v: f64| if span > 0.0 { ((v - lo) / span * 256.0).floor().min(255.0) as u8 } else { 0 };
    let mut out = Vec::with_capacity(size * size);
    for r in 0..size {
        let row = r * side / size;
        for c in 0..size {
            let col = c * side / size;
            out.push(x.get(row * side + col).map_or(0, |v| level(*v)));
        }
    }
    (side, out)
}

/* ---------------- principal components ---------------- */

const MAX_PCA_ROWS: usize = 2000;
const MAX_PCA_COLS: usize = 8;

/// The table `pca` works on, n × k, row-major: `npy`, a base64 .npy file of a 2-D real array read
/// by fnp-io, or `table`, a list of rows of numbers. Every value must be finite.
fn pca_table(req: &mut Value) -> Result<(usize, usize, Vec<f64>), Value> {
    let limits = format!("the table must have 2 to {MAX_PCA_ROWS} rows and 2 to {MAX_PCA_COLS} columns of finite numbers");
    let (n, k, values) = if req.get("npy").is_some() {
        let (shape, values, dtype) = npy_input(req, 1 << 20)?;
        if ufunc_dtype(dtype).is_none() {
            return Err(fail("request", "npy must hold a real numeric array"));
        }
        let &[n, k] = shape.as_slice() else {
            return Err(fail("request", "npy must hold a 2-D array, rows × columns"));
        };
        (n, k, values)
    } else {
        let rows_in = req
            .get("table")
            .and_then(Value::as_array)
            .ok_or_else(|| fail("request", "send the table as npy (a base64 .npy file) or as table (a list of rows)"))?;
        let k = rows_in.first().and_then(Value::as_array).map_or(0, Vec::len);
        if rows_in.len() > MAX_PCA_ROWS || k > MAX_PCA_COLS {
            return Err(fail("request", &limits));
        }
        let mut values = Vec::with_capacity(rows_in.len() * k);
        for row in rows_in {
            let row = row
                .as_array()
                .filter(|r| r.len() == k)
                .ok_or_else(|| fail("request", "every row of table must hold the same number of values"))?;
            for x in row {
                values.push(x.as_f64().ok_or_else(|| fail("request", &limits))?);
            }
        }
        (rows_in.len(), k, values)
    };
    if !(2..=MAX_PCA_ROWS).contains(&n) || !(2..=MAX_PCA_COLS).contains(&k) || values.iter().any(|x| !x.is_finite()) {
        return Err(fail("request", &limits));
    }
    Ok((n, k, values))
}

/// Principal components of a table: the columns `mask` selects are standardized, their covariance
/// formed and its eigendecomposition taken, all by FrankenNumPy's crates:
///
/// - fnp-ufunc: `mean(axis=0)` and `std(axis=0, ddof=1)`, then `(x - mean) / std` broadcast along the
///   rows, then `numpy.cov` with the columns as variables (`z.T.cov()`, ddof 1). The covariance of
///   standardized columns is their correlation matrix.
/// - fnp-linalg: `eigh_nxn`, the symmetric eigensolver, as `numpy.linalg.eigh`.
/// - fnp-ufunc: the points projected on the first two components, `z @ [v1 v2]`.
///
/// Glue: picking the columns; listing the components in descending order of eigenvalue (eigh's are
/// ascending); fixing each eigenvector's sign so that its largest entry by magnitude (the first of
/// equals) is positive, so the picture does not flip; and each eigenvalue's share of their sum.
/// NumPy's `eigh` fixes no sign, so its eigenvectors equal these up to sign.
fn pca(req: &mut Value) -> Value {
    match try_pca(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_pca(req: &mut Value) -> Result<Value, Value> {
    let (n, k, values) = pca_table(req)?;
    let mask = match req.get("mask") {
        None | Some(Value::Null) => vec![true; k],
        Some(v) => v
            .as_array()
            .filter(|a| a.len() == k)
            .and_then(|a| a.iter().map(Value::as_bool).collect::<Option<Vec<bool>>>())
            .ok_or_else(|| fail("request", &format!("mask must be a list of {k} booleans, one per column")))?,
    };
    let features: Vec<usize> = (0..k).filter(|&j| mask[j]).collect();
    let m = features.len();
    if m < 2 {
        return Err(fail("request", "mask must select at least two columns"));
    }
    let picked: Vec<f64> = (0..n).flat_map(|i| features.iter().map(move |&j| (i, j))).map(|(i, j)| values[i * k + j]).collect();
    let ue = |e: UFuncError| ufunc_error(&e);

    let start = Instant::now();
    let x = UFuncArray::new(vec![n, m], picked, DType::F64).map_err(ue)?;
    let mean = x.reduce_mean(Some(0), true).map_err(ue)?;
    let std = x.reduce_std(Some(0), true, 1).map_err(ue)?;
    if let Some(j) = std.values().iter().position(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(fail("request", &format!("column {} is constant, so it cannot be standardized", features[j])));
    }
    let z = x.elementwise_binary(&mean, BinaryOp::Sub).and_then(|d| d.elementwise_binary(&std, BinaryOp::Div)).map_err(ue)?;
    let ms_standardize = ms_since(start);

    let t = Instant::now();
    let cov = z.transpose(None).and_then(|zt| zt.cov()).map_err(ue)?;
    let ms_cov = ms_since(t);

    let t = Instant::now();
    let (w, v) = fnp_linalg::eigh_nxn(cov.values(), m).map_err(|e| json!({ "ok": false, "error": linalg_error(&e) }))?;
    let ms_eigh = ms_since(t);

    // Glue: descending order, and each eigenvector's sign fixed.
    let order: Vec<usize> = (0..m).rev().collect();
    let eigenvalues: Vec<f64> = order.iter().map(|&c| w[c]).collect();
    let mut vectors: Vec<Vec<f64>> = order.iter().map(|&c| (0..m).map(|r| v[r * m + c]).collect()).collect();
    for col in &mut vectors {
        let lead = (0..m).fold(0, |best, i| if col[i].abs() > col[best].abs() { i } else { best });
        if col[lead] < 0.0 {
            col.iter_mut().for_each(|x| *x = -*x);
        }
    }

    let t = Instant::now();
    let basis: Vec<f64> = (0..m).flat_map(|r| [vectors[0][r], vectors[1][r]]).collect();
    let basis = UFuncArray::new(vec![m, 2], basis, DType::F64).map_err(ue)?;
    let points = z.matmul(&basis).map_err(ue)?;
    let ms_project = ms_since(t);
    let ms = ms_since(start);

    let total: f64 = eigenvalues.iter().sum();
    let explained: Vec<f64> = eigenvalues.iter().map(|x| x / total).collect();
    let pts = points.values();
    let pc1: Vec<f64> = pts.iter().step_by(2).copied().collect();
    let pc2: Vec<f64> = pts.iter().skip(1).step_by(2).copied().collect();
    Ok(json!({
        "ok": true,
        "n": n,
        "k": k,
        "features": features,
        "mean": fnums(mean.values()),
        "std": fnums(std.values()),
        "cov": rows(cov.values(), m),
        "values": fnums(&eigenvalues),
        "values_bits": hex_f64(&eigenvalues),
        "vectors": vectors.iter().map(|c| fnums(c)).collect::<Vec<_>>(),
        "explained": fnums(&explained),
        "pc1": fnums(&pc1),
        "pc2": fnums(&pc2),
        "ms_standardize": ms_standardize,
        "ms_cov": ms_cov,
        "ms_eigh": ms_eigh,
        "ms_project": ms_project,
        "ms": ms,
    }))
}

/* ---------------- short-time Fourier transform ---------------- */

const MAX_STFT_SAMPLES: usize = 65_536;
/// The most magnitudes one `stft` returns (frames × bins).
const MAX_STFT_CELLS: usize = 1 << 20;

/// The signal `stft` works on: `npy`, a base64 .npy file of a 1-D int16 or float64 array read by
/// fnp-io, or `signal`, a list of finite numbers. At most 65,536 samples either way.
fn stft_signal(req: &mut Value) -> Result<Vec<f64>, Value> {
    if req.get("npy").is_some() {
        let (shape, values, dtype) = npy_input(req, MAX_STFT_SAMPLES * 8 + 4096)?;
        use IOSupportedDType as T;
        if !matches!(dtype, T::I16 | T::I16Be | T::F64 | T::F64Be) || shape.len() != 1 {
            return Err(fail("request", "npy must hold a 1-D int16 or float64 array"));
        }
        if values.len() > MAX_STFT_SAMPLES || values.iter().any(|x| !x.is_finite()) {
            return Err(fail("request", &format!("the signal must hold at most {MAX_STFT_SAMPLES} finite samples")));
        }
        return Ok(values);
    }
    finite_list(req.get("signal"), "signal", MAX_STFT_SAMPLES)
}

/// A short-time Fourier transform: the signal cut into frames of `window` samples (a power of two,
/// 16 to 1,024), frame f starting at sample f · `hop`, with no padding, so samples after the last
/// whole frame are left out. Each frame's spectrum is `numpy.abs(numpy.fft.rfft(frame *
/// numpy.hanning(window)))`, window/2 + 1 magnitudes:
///
/// - fnp-ufunc: `UFuncArray::hanning` (numpy.hanning, the symmetric Hann window); the product of
///   every frame with it, broadcast along the frames; then each frame's `rfft` and `abs_complex`.
/// - Glue: cutting the frames, and the picture. The magnitudes travel as bytes, one per magnitude,
///   frame by frame, as standard base64 (`format` "u8db"): 20·log10(mag) placed on a 0..255 scale
///   whose top is the loudest magnitude in the whole transform (`db_max`) and whose bottom is
///   `db_range` decibels below it (default 80), rounded and clamped; a magnitude of 0 is byte 0.
///   That is an eighth of the size of the float64 values, and a fifth of their JSON text or less.
/// - `frame`: one frame's exact float64 magnitudes as well, as numbers and as the hex of their
///   bits, for the comparison with NumPy.
fn stft(req: &mut Value) -> Value {
    match try_stft(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_stft(req: &mut Value) -> Result<Value, Value> {
    let window = field_count(req, "window", 16, 1024, 256)? as usize;
    if !window.is_power_of_two() {
        return Err(fail("request", "window must be a power of two from 16 to 1024"));
    }
    let hop = field_count(req, "hop", 1, window as u64, (window / 4) as u64)? as usize;
    let db_range = field_float(req, "db_range", 1.0, 200.0, 80.0)?;
    let x = stft_signal(req)?;
    if x.len() < window {
        return Err(fail("request", &format!("the signal holds {} samples, fewer than one window of {window}", x.len())));
    }
    let frames = (x.len() - window) / hop + 1;
    let bins = window / 2 + 1;
    if frames * bins > MAX_STFT_CELLS {
        return Err(fail("request", &format!("{frames} frames × {bins} bins is more than {MAX_STFT_CELLS} magnitudes; use a larger hop")));
    }
    let frame = match req.get("frame") {
        None | Some(Value::Null) => None,
        Some(_) => Some(field_count(req, "frame", 0, (frames - 1) as u64, 0)? as usize),
    };
    let ue = |e: UFuncError| ufunc_error(&e);

    let start = Instant::now();
    let hann = UFuncArray::hanning(window);
    let mut cut = Vec::with_capacity(frames * window);
    for f in 0..frames {
        cut.extend_from_slice(&x[f * hop..f * hop + window]);
    }
    let framed = UFuncArray::new(vec![frames, window], cut, DType::F64).map_err(ue)?;
    let windowed = framed.elementwise_binary(&hann, BinaryOp::Mul).map_err(ue)?;
    let mut mags = Vec::with_capacity(frames * bins);
    for one in windowed.values().chunks_exact(window) {
        let spectrum = UFuncArray::new(vec![window], one.to_vec(), DType::F64)
            .and_then(|a| a.rfft(None))
            .and_then(|s| s.abs_complex())
            .map_err(ue)?;
        mags.extend_from_slice(spectrum.values());
    }
    let ms_fft = ms_since(start);

    // Glue: the byte picture.
    let t = Instant::now();
    let peak = mags.iter().copied().fold(0.0f64, f64::max);
    let db_max = 20.0 * peak.log10();
    let bottom = db_max - db_range;
    let bytes: Vec<u8> = mags
        .iter()
        .map(|&a| if a > 0.0 && db_max.is_finite() { ((20.0 * a.log10() - bottom) / db_range * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 })
        .collect();
    let ms_quantize = ms_since(t);

    let mut out = json!({
        "ok": true,
        "n": x.len(),
        "window": window,
        "hop": hop,
        "frames": frames,
        "bins": bins,
        "format": "u8db",
        "db_max": fnum(db_max),
        "db_range": db_range,
        "b64": b64(&bytes),
        "ms_fft": ms_fft,
        "ms_quantize": ms_quantize,
        "ms": ms_since(start),
    });
    if let (Some(f), Value::Object(m)) = (frame, &mut out) {
        let exact = &mags[f * bins..(f + 1) * bins];
        m.insert("frame".into(), json!({ "index": f, "start": f * hop, "mags": fnums(exact), "bits": hex_f64(exact) }));
    }
    Ok(out)
}

/* ---------------- one binary ufunc ---------------- */

/// The most elements an operand or the result of `binary` may hold.
const MAX_BINARY: usize = 4096;

/// The real numeric dtypes `binary` takes: bool, the eight integer types and the three floats.
fn real_dtype(name: &str) -> Option<DType> {
    DType::parse(name).filter(|d| NUMERIC[..12].contains(d))
}

/// `full`'s fill value: a finite number; for an integer dtype a whole number within its range (and
/// within ±2^53, where a JSON number is exact); for bool 0, 1, false or true.
fn fill_value(spec: &Value, key: &str, dtype: DType) -> Result<f64, Value> {
    let v = match spec.get("value") {
        Some(Value::Bool(b)) => Some(f64::from(u8::from(*b))),
        Some(v) => v.as_f64(),
        None => None,
    }
    .filter(|x| x.is_finite())
    .ok_or_else(|| fail("request", &format!("{key}.value must be a finite number for the full generator")))?;
    const EXACT: f64 = 9_007_199_254_740_992.0;
    let (lo, hi) = match dtype {
        DType::Bool => (0.0, 1.0),
        DType::I8 => (-128.0, 127.0),
        DType::I16 => (-32_768.0, 32_767.0),
        DType::I32 => (-2_147_483_648.0, 2_147_483_647.0),
        DType::I64 => (-EXACT, EXACT),
        DType::U8 => (0.0, 255.0),
        DType::U16 => (0.0, 65_535.0),
        DType::U32 => (0.0, 4_294_967_295.0),
        DType::U64 => (0.0, EXACT),
        _ => return Ok(v),
    };
    if v.fract() != 0.0 || v < lo || v > hi {
        return Err(fail("request", &format!("{key}.value must be a whole number from {lo} to {hi} for {}", numpy_name(dtype))));
    }
    Ok(v)
}

/// The largest whole number `arange` may reach in each integer dtype; bool has no arange here.
fn arange_limit(dtype: DType) -> Option<f64> {
    Some(match dtype {
        DType::Bool => return None,
        DType::I8 => 127.0,
        DType::U8 => 255.0,
        DType::I16 => 32_767.0,
        _ => f64::INFINITY,
    })
}

/// One operand of `binary`: `{shape, dtype, generator, value}`, built the way NumPy would build it
/// with `ones(shape, dtype)`, `zeros(shape, dtype)`, `full(shape, value, dtype)` or
/// `arange(count, dtype=dtype).reshape(shape)`, by fnp-ufunc's own constructors.
fn binary_operand(req: &Value, key: &str) -> Result<UFuncArray, Value> {
    let spec = req
        .get(key)
        .filter(|v| v.is_object())
        .ok_or_else(|| fail("request", &format!("{key} must be an object: {{shape, dtype, generator, value}}")))?;
    let shape = match spec.get("shape") {
        None => Vec::new(),
        Some(v) => usize_list(v).ok_or_else(|| fail("request", &format!("{key}.shape must be a list of non-negative integers")))?,
    };
    if shape.len() > 8 {
        return Err(fail("request", &format!("{key}.shape must have rank 8 or less")));
    }
    let count = element_count(&shape).map_err(|e| shape_error(&e))?;
    if count > MAX_BINARY {
        return Err(fail("request", &format!("{key} holds {count} elements; the limit is {MAX_BINARY}")));
    }
    let name = spec.get("dtype").and_then(Value::as_str).unwrap_or("float64");
    let dtype = real_dtype(name).ok_or_else(|| fail("dtype", &format!("{key}.dtype must be bool, an integer or a float dtype, not {name:?}")))?;
    let made = match spec.get("generator").and_then(Value::as_str).unwrap_or("ones") {
        "ones" => UFuncArray::ones(shape, dtype),
        "zeros" => UFuncArray::zeros(shape, dtype),
        "full" => UFuncArray::full(shape, fill_value(spec, key, dtype)?, dtype),
        "arange" => {
            let reach = count.saturating_sub(1) as f64;
            match arange_limit(dtype) {
                Some(limit) if reach <= limit => {}
                _ => return Err(fail("request", &format!("{key}: arange of {count} values does not fit in {}", numpy_name(dtype)))),
            }
            let dims = shape
                .iter()
                .map(|&d| isize::try_from(d).ok())
                .collect::<Option<Vec<isize>>>()
                .ok_or_else(|| fail("request", &format!("{key}.shape is too large")))?;
            UFuncArray::arange(0.0, count as f64, 1.0, dtype).and_then(|a| a.reshape(&dims))
        }
        other => return Err(fail("request", &format!("{key}.generator must be ones, zeros, arange or full, not {other:?}"))),
    };
    made.map_err(|e| ufunc_error(&e))
}

/// One binary ufunc (`add`, `subtract`, `multiply`, or `true_divide`, also called `divide`) on two
/// generated arrays. fnp-ndarray's `broadcast_shapes` sizes the result first, so an oversized one
/// is refused before it is computed; then fnp-ufunc's `elementwise_binary` broadcasts, resolves
/// the result's dtype by fnp-dtype's promotion (true division of integers gives float64, as in
/// NumPy) and computes it; `to_storage` gives the values in that dtype, float16 and float32
/// rounded and integers exact. The floating-point warnings NumPy would raise come back as
/// `warnings`.
///
/// `values` are decimal strings for integers, true or false for bool, and for floats numbers
/// (or "nan", "inf", "-inf"), with `bits`, the hex of each one's float64 bits. `text` is each
/// element as NumPy prints it.
fn binary(req: &Value) -> Value {
    match try_binary(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_binary(req: &Value) -> Result<Value, Value> {
    let name = req.get("ufunc").and_then(Value::as_str).unwrap_or("add");
    let op = match name {
        "add" => BinaryOp::Add,
        "subtract" => BinaryOp::Sub,
        "multiply" => BinaryOp::Mul,
        "true_divide" | "divide" => BinaryOp::Div,
        other => return Err(fail("request", &format!("ufunc must be add, subtract, multiply or true_divide, not {other:?}"))),
    };
    let a = binary_operand(req, "a")?;
    let b = binary_operand(req, "b")?;
    let out_shape = broadcast_shapes(&[a.shape(), b.shape()]).map_err(|e| shape_error(&e))?;
    let count = element_count(&out_shape).map_err(|e| shape_error(&e))?;
    if count > MAX_BINARY {
        return Err(fail("request", &format!("the result would hold {count} elements; the limit is {MAX_BINARY}")));
    }
    let _ = take_float_error_events();
    let t = Instant::now();
    let out = a.elementwise_binary(&b, op).map_err(|e| ufunc_error(&e))?;
    let storage = out.to_storage().map_err(|e| ufunc_error(&e))?;
    let ms = ms_since(t);
    let warnings: Vec<String> = take_float_error_events().into_iter().map(|e| e.message).collect();

    let floats = |v: Vec<f64>, d: IOSupportedDType| (fnums(&v), Some(hex_f64(&v)), Value::Array(shown(&v, d)));
    let (values, bits, text) = match storage {
        ArrayStorage::Bool(v) => (json!(v), None, json!(v.iter().map(|b| if *b { "True" } else { "False" }).collect::<Vec<_>>())),
        ArrayStorage::I8(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::I16(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::I32(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::I64(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::U8(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::U16(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::U32(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::U64(v) => (ints(&v), None, ints(&v)),
        ArrayStorage::F16(v) => floats(v.iter().map(|x| x.to_f64()).collect(), IOSupportedDType::F16),
        ArrayStorage::F32(v) => floats(v.iter().map(|x| f64::from(*x)).collect(), IOSupportedDType::F32),
        ArrayStorage::F64(v) => floats(v, IOSupportedDType::F64),
        _ => return Err(fail("UFuncError", &format!("unexpected result dtype {}", numpy_name(out.dtype())))),
    };
    let operand = |x: &UFuncArray| json!({ "shape": x.shape(), "dtype": numpy_name(x.dtype()) });
    let mut reply = json!({
        "ok": true,
        "ufunc": name,
        "shape": out.shape(),
        "dtype": numpy_name(out.dtype()),
        "count": count,
        "values": values,
        "text": text,
        "warnings": warnings,
        "operands": [operand(&a), operand(&b)],
        "ms": ms,
    });
    if let (Some(bits), Value::Object(m)) = (bits, &mut reply) {
        m.insert("bits".into(), bits);
    }
    Ok(reply)
}

/* ---------------- SVD of a picture ---------------- */

/// The largest picture `svd_image` takes on either side.
const MAX_SVD_SIDE: usize = 128;

/// fnp-linalg's full SVD (`svd_mxn_full`) of a grayscale picture of up to 128 × 128, sent as `npy`
/// (a base64 .npy file of a 2-D real array, read by fnp-io), and its best rank-k approximations for
/// each k in `ranks` (at most 8, default 1, 4, 16 and 64, each at most the picture's shorter side).
///
/// - fnp-linalg: `svd_mxn_full`, as `numpy.linalg.svd`; `s` comes back in full.
/// - fnp-ufunc: each approximation `(U[:, :k] * s[:k]) @ Vt[:k]`, the scaling broadcast along the
///   rows, then `matmul`.
/// - Glue: taking the first k columns and rows; `energy`, each rank's share of the sum of s²; and
///   the bytes. Each approximation travels as standard base64, one byte per pixel, row by row:
///   `round((v - lo) / (hi - lo) · 255)` clamped to 0..255, where lo..hi is 0..255 for a uint8
///   picture and the picture's own range otherwise.
fn svd_image(req: &mut Value) -> Value {
    match try_svd_image(req) {
        Ok(v) | Err(v) => v,
    }
}

fn try_svd_image(req: &mut Value) -> Result<Value, Value> {
    let (shape, pixels, dtype) = npy_input(req, MAX_SVD_SIDE * MAX_SVD_SIDE * 8 + 4096)?;
    if ufunc_dtype(dtype).is_none() {
        return Err(fail("request", "npy must hold a real numeric array"));
    }
    let &[m, n] = shape.as_slice() else {
        return Err(fail("request", "npy must hold a 2-D array, rows × columns"));
    };
    if !(1..=MAX_SVD_SIDE).contains(&m) || !(1..=MAX_SVD_SIDE).contains(&n) || pixels.iter().any(|x| !x.is_finite()) {
        return Err(fail("request", &format!("the picture must be 1 to {MAX_SVD_SIDE} pixels on each side, every value finite")));
    }
    let shorter = m.min(n);
    let ranks: Vec<usize> = match req.get("ranks") {
        None | Some(Value::Null) => [1, 4, 16, 64].into_iter().filter(|&k| k <= shorter).collect(),
        Some(v) => v
            .as_array()
            .filter(|a| (1..=8).contains(&a.len()))
            .and_then(|a| a.iter().map(|k| k.as_u64().and_then(|k| usize::try_from(k).ok()).filter(|k| (1..=shorter).contains(k))).collect::<Option<Vec<usize>>>())
            .ok_or_else(|| fail("request", &format!("ranks must be a list of 1 to 8 whole numbers from 1 to {shorter}")))?,
    };
    let ue = |e: UFuncError| ufunc_error(&e);

    let start = Instant::now();
    let (u, s, vt) = fnp_linalg::svd_mxn_full(&pixels, m, n).map_err(|e| json!({ "ok": false, "error": linalg_error(&e) }))?;
    let ms_svd = ms_since(start);

    let (lo, hi) = if matches!(dtype, IOSupportedDType::U8) {
        (0.0, 255.0)
    } else {
        pixels.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    };
    let span = hi - lo;
    let t = Instant::now();
    let mut approximations = Vec::with_capacity(ranks.len());
    for &k in &ranks {
        let uk: Vec<f64> = (0..m).flat_map(|i| u[i * m..i * m + k].iter().copied()).collect();
        let uk = UFuncArray::new(vec![m, k], uk, DType::F64).map_err(ue)?;
        let sk = UFuncArray::new(vec![k], s[..k].to_vec(), DType::F64).map_err(ue)?;
        let vk = UFuncArray::new(vec![k, n], vt[..k * n].to_vec(), DType::F64).map_err(ue)?;
        let approx = uk.elementwise_binary(&sk, BinaryOp::Mul).and_then(|us| us.matmul(&vk)).map_err(ue)?;
        let bytes: Vec<u8> = approx
            .values()
            .iter()
            .map(|&v| if span > 0.0 { ((v - lo) / span * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 })
            .collect();
        approximations.push(json!({ "k": k, "b64": b64(&bytes) }));
    }
    let ms_approx = ms_since(t);

    let squares: Vec<f64> = s.iter().map(|x| x * x).collect();
    let total: f64 = squares.iter().sum();
    let mut running = 0.0;
    let energy: Vec<f64> = squares
        .iter()
        .map(|x| {
            running += x;
            if total > 0.0 { running / total } else { 0.0 }
        })
        .collect();
    Ok(json!({
        "ok": true,
        "rows": m,
        "cols": n,
        "s": fnums(&s),
        "energy": fnums(&energy),
        "format": "u8, row-major, standard base64",
        "approximations": approximations,
        "ms_svd": ms_svd,
        "ms_approx": ms_approx,
        "ms": ms_since(start),
    }))
}
