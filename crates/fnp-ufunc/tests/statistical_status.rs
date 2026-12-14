//! Floating-point policy follows the arithmetic stages of statistical reductions.

use fnp_dtype::{DType, f16};
use fnp_ufunc::{
    FloatErrorKind, FloatErrorMode, StatisticalReductionOptions, UFuncArray, UFuncError, errstate,
    seterrcall, take_float_error_events,
};
use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

fn array(values: &[f64], dtype: DType) -> UFuncArray {
    if dtype.is_complex() {
        UFuncArray::new(
            vec![values.len(), 2],
            values.iter().flat_map(|&value| [value, 0.0]).collect(),
            dtype,
        )
        .unwrap()
    } else {
        UFuncArray::new(vec![values.len()], values.to_vec(), dtype).unwrap()
    }
}

fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "bool",
        DType::F16 => "float16",
        DType::F32 => "float32",
        DType::F64 => "float64",
        DType::Complex64 => "complex64",
        DType::Complex128 => "complex128",
        _ => panic!("unsupported oracle dtype: {dtype:?}"),
    }
}

fn encode(array: &UFuncArray) -> Value {
    let mut shape = array.shape().to_vec();
    if array.dtype().is_complex() {
        assert_eq!(shape.pop(), Some(2));
    }
    json!({
        "shape": shape, "dtype": dtype_name(array.dtype()),
        "values": array.values().iter().map(f64::to_string).collect::<Vec<_>>(),
    })
}

fn kind_name(kind: FloatErrorKind) -> &'static str {
    match kind {
        FloatErrorKind::Divide => "divide by zero",
        FloatErrorKind::Over => "overflow",
        FloatErrorKind::Under => "underflow",
        FloatErrorKind::Invalid => "invalid value",
    }
}

struct Fixture {
    input: UFuncArray,
    operation: &'static str,
    correction: f64,
    mask: Option<UFuncArray>,
    mean: Option<UFuncArray>,
    dtype: Option<DType>,
}

impl Fixture {
    fn new(values: &[f64], dtype: DType, operation: &'static str, correction: f64) -> Self {
        Self {
            input: array(values, dtype),
            operation,
            correction,
            mask: None,
            mean: None,
            dtype: None,
        }
    }

    fn run(&self, interface: &str) -> Result<UFuncArray, UFuncError> {
        if interface == "options" {
            let options = StatisticalReductionOptions {
                dtype: self.dtype,
                where_mask: self.mask.as_ref(),
                ..StatisticalReductionOptions::default()
            };
            return match self.operation {
                "mean" => self.input.reduce_mean_with_options(options),
                "nanmean" => self.input.nanmean_with_options(options),
                "var" => self.input.reduce_var_with_correction(
                    options,
                    self.correction,
                    self.mean.as_ref(),
                ),
                "std" => self.input.reduce_std_with_correction(
                    options,
                    self.correction,
                    self.mean.as_ref(),
                ),
                "nanvar" => {
                    self.input
                        .nanvar_with_correction(options, self.correction, self.mean.as_ref())
                }
                "nanstd" => {
                    self.input
                        .nanstd_with_correction(options, self.correction, self.mean.as_ref())
                }
                _ => unreachable!(),
            };
        }
        let axis = if interface == "axis" { Some(0) } else { None };
        let ddof = self.correction as usize;
        match (self.operation, interface) {
            ("mean", "single" | "axis") => self.input.reduce_mean(axis, false),
            ("mean", "tuple") => self.input.reduce_mean_axes(&[0], false),
            ("nanmean", "single" | "axis") => self.input.nanmean(axis, false),
            ("nanmean", "tuple") => self.input.nanmean_axes(&[0], false),
            ("var", "single" | "axis") => self.input.reduce_var(axis, false, ddof),
            ("var", "tuple") => self.input.reduce_var_axes(&[0], false, ddof),
            ("std", "single" | "axis") => self.input.reduce_std(axis, false, ddof),
            ("std", "tuple") => self.input.reduce_std_axes(&[0], false, ddof),
            ("nanvar", "single" | "axis") => self.input.nanvar(axis, false, ddof),
            ("nanvar", "tuple") => self.input.nanvar_axes(&[0], false, ddof),
            ("nanstd", "single" | "axis") => self.input.nanstd(axis, false, ddof),
            ("nanstd", "tuple") => self.input.nanstd_axes(&[0], false, ddof),
            _ => unreachable!(),
        }
    }
}

fn fixtures() -> Vec<Fixture> {
    let mut fixtures = Vec::new();
    for dtype in [
        DType::F16,
        DType::F32,
        DType::F64,
        DType::Complex64,
        DType::Complex128,
    ] {
        let (tiny, subnormal) = match dtype {
            DType::F16 => (f16::MIN_POSITIVE.to_f64(), f16::from_bits(1).to_f64()),
            DType::F32 | DType::Complex64 => {
                (f64::from(f32::MIN_POSITIVE), f64::from(f32::from_bits(1)))
            }
            _ => (f64::MIN_POSITIVE, f64::from_bits(1)),
        };
        for operation in ["mean", "nanmean"] {
            for values in [
                vec![],
                vec![tiny, 0.0],
                vec![tiny, 0.0, 0.0],
                vec![subnormal, 0.0],
                vec![tiny, tiny - subnormal],
                vec![f64::NAN],
                vec![f64::INFINITY],
            ] {
                fixtures.push(Fixture::new(&values, dtype, operation, 0.0));
            }
            let mut masked = Fixture::new(&[1.0, 2.0], dtype, operation, 0.0);
            masked.mask = Some(array(&[0.0, 0.0], DType::Bool));
            fixtures.push(masked);
        }
        for operation in ["var", "std", "nanvar", "nanstd"] {
            for values in [
                vec![0.0, 2.0],
                vec![1.0, 1.0],
                vec![f64::NAN, f64::NAN],
                vec![],
            ] {
                fixtures.push(Fixture::new(&values, dtype, operation, 2.0));
            }
            // These deviations square exactly. Only the count division can
            // underflow, and the second case has an exact subnormal result.
            let root = tiny.sqrt();
            fixtures.push(Fixture::new(&[-root, 0.0, root], dtype, operation, 0.0));
            fixtures.push(Fixture::new(
                &[-root * 0.5, root * 0.5],
                dtype,
                operation,
                0.0,
            ));
        }
        if dtype != DType::F16 {
            let large = if matches!(dtype, DType::F32 | DType::Complex64) {
                1e15
            } else {
                1e150
            };
            for operation in ["var", "std", "nanvar", "nanstd"] {
                for correction in [
                    f64::from_bits(2.0f64.to_bits() - 1),
                    f64::from_bits(2.0f64.to_bits() + 1),
                ] {
                    fixtures.push(Fixture::new(&[large, -large], dtype, operation, correction));
                }
            }
        }
    }
    for operation in ["var", "std", "nanvar", "nanstd"] {
        fixtures.push(Fixture::new(&[0.0, 2.0], DType::F64, operation, -1e308));
        let mut negative = Fixture::new(&[0.0, 0.0], DType::F64, operation, 0.0);
        negative.mean =
            Some(UFuncArray::new(vec![1, 2], vec![0.0, 2.0], DType::Complex128).unwrap());
        negative.dtype = Some(DType::F64);
        fixtures.push(negative);
    }
    for dtype in [DType::Complex64, DType::Complex128] {
        for operation in ["var", "nanvar"] {
            let mut fixture = Fixture::new(&[0.0, 2.0], dtype, operation, f64::NAN);
            fixture.dtype = Some(dtype);
            fixtures.push(fixture);
        }
    }
    fixtures
}

#[test]
fn statistical_division_status_matches_numpy() {
    let mut cases = Vec::new();
    let mut actual = Vec::new();
    for fixture in fixtures() {
        let direct = fixture.mask.is_none()
            && fixture.mean.is_none()
            && fixture.dtype.is_none()
            && fixture.correction >= 0.0
            && fixture.correction.fract() == 0.0;
        for interface in if direct {
            &["options", "single", "axis", "tuple"][..]
        } else {
            &["options"][..]
        } {
            take_float_error_events();
            let _mode = errstate(Some(FloatErrorMode::Warn), None, None, None, None);
            fixture
                .run(interface)
                .unwrap_or_else(|error| panic!("{} {interface}: {error}", fixture.operation));
            let mut kinds: Vec<_> = take_float_error_events()
                .into_iter()
                .map(|event| kind_name(event.kind))
                .collect();
            kinds.sort_unstable();
            kinds.dedup();
            actual.push(json!(kinds));
            cases.push(json!({
                "input": encode(&fixture.input), "op": fixture.operation,
                "correction": fixture.correction.to_string(), "interface": interface,
                "mask": fixture.mask.as_ref().map(encode), "mean": fixture.mean.as_ref().map(encode),
                "dtype": fixture.dtype.map(dtype_name),
            }));
        }
    }
    let script = r#"
import json, sys, warnings
import numpy as np
warnings.simplefilter('ignore')
def decode(data):
    values = np.array([float(value) for value in data['values']], dtype=np.float64)
    if data['dtype'].startswith('complex'):
        values = values.view(np.complex128)
    return values.astype(data['dtype']).reshape(data['shape'])
results = []
for case in json.load(sys.stdin):
    with np.errstate(all='ignore'):
        value = decode(case['input'])
        kwargs = {'axis': (0,) if case['interface'] == 'tuple' else (0 if case['interface'] == 'axis' else None)}
        if case['mask'] is not None: kwargs['where'] = decode(case['mask'])
        if case['dtype'] is not None: kwargs['dtype'] = np.dtype(case['dtype'])
        if case['mean'] is not None: kwargs['mean'] = decode(case['mean'])
        if case['op'] not in ('mean', 'nanmean'): kwargs['correction'] = float(case['correction'])
    events = []
    np.seterrcall(lambda message, flags: events.append(message))
    with np.errstate(all='call'):
        getattr(np, case['op'])(value, **kwargs)
    results.append(sorted(set(events)))
json.dump(results, sys.stdout)
"#;
    let python = std::env::var("FNP_ORACLE_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut child = Command::new(python)
        .args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("NumPy status oracle");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&cases).unwrap())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(expected.len(), actual.len());
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual, expected, "status case {index}: {}", cases[index]);
    }
    eprintln!(
        "NUMPY_STATISTICAL_STATUS_ORACLE verified_cases={}",
        cases.len()
    );
}

#[test]
fn statistical_callbacks_aggregate_lanes_and_preserve_sqrt_cast_stages() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&events);
    let previous = seterrcall(Some(Arc::new(move |event| {
        captured.lock().unwrap().push((event.kind, event.op))
    })));
    let _mode = errstate(Some(FloatErrorMode::Call), None, None, None, None);
    let input =
        UFuncArray::new(vec![3, 2], vec![0.0, 2.0, 1.0, 1.0, 0.0, 2.0], DType::F64).unwrap();
    input.reduce_var(Some(1), false, 2).unwrap();
    assert_eq!(
        *events.lock().unwrap(),
        [
            (FloatErrorKind::Divide, "divide"),
            (FloatErrorKind::Invalid, "divide")
        ]
    );
    events.lock().unwrap().clear();
    let input = array(&[0.0, 22.0], DType::I8);
    let result = input
        .reduce_std_with_dtype(None, false, 0, DType::I8)
        .unwrap();
    assert_eq!(result.values(), &[0.0]);
    assert_eq!(
        *events.lock().unwrap(),
        [
            (FloatErrorKind::Invalid, "sqrt"),
            (FloatErrorKind::Invalid, "cast")
        ]
    );
    let _ = seterrcall(previous);
}

#[test]
fn statistical_raise_policy_retains_nan_division_suppression() {
    let _mode = errstate(Some(FloatErrorMode::Raise), None, None, None, None);
    let empty = array(&[], DType::F64);
    assert!(matches!(
        empty.reduce_mean(None, false),
        Err(UFuncError::FloatingPoint {
            kind: FloatErrorKind::Invalid,
            ..
        })
    ));
    assert!(empty.nanmean(None, false).unwrap().values()[0].is_nan());
    let input = array(&[0.0, 2.0], DType::F64);
    assert!(matches!(
        input.reduce_var(None, false, 2),
        Err(UFuncError::FloatingPoint {
            kind: FloatErrorKind::Divide,
            ..
        })
    ));
    assert!(input.nanvar(None, false, 2).unwrap().values()[0].is_nan());
    let tiny = array(&[f64::MIN_POSITIVE, 0.0, 0.0], DType::F64);
    assert!(matches!(
        tiny.nanmean(None, false),
        Err(UFuncError::FloatingPoint {
            kind: FloatErrorKind::Under,
            ..
        })
    ));
}
