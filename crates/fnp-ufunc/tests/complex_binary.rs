//! Complex ufuncs broadcast logical elements and preserve source precision.

use fnp_dtype::{ArrayStorage, DType};
use fnp_ufunc::{
    BinaryDispatchMethod, BinaryOp, FloatErrorMode, UFuncArray, UFuncError, UFuncLoopRegistry,
    errstate, plan_binary_dispatch_with_registry, take_float_error_events,
};
use serde_json::{Value, json};
use std::process::{Command, Stdio};

const EXTREMA: [BinaryOp; 4] = [
    BinaryOp::Minimum,
    BinaryOp::Maximum,
    BinaryOp::Fmin,
    BinaryOp::Fmax,
];

fn complex(shape: &[usize], values: &[(f64, f64)], dtype: DType) -> UFuncArray {
    let mut shape = shape.to_vec();
    shape.push(2);
    UFuncArray::new(
        shape,
        values.iter().flat_map(|&(re, im)| [re, im]).collect(),
        dtype,
    )
    .unwrap()
}

fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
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
        _ => panic!("numeric dtype required"),
    }
}

fn input(array: &UFuncArray) -> Value {
    let mut shape = array.shape().to_vec();
    let values = if array.dtype().is_complex() {
        assert_eq!(shape.pop(), Some(2));
        json!(
            array
                .values()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| {
                    [
                        format!("{:016x}", p[0].to_bits()),
                        format!("{:016x}", p[1].to_bits()),
                    ]
                })
                .collect::<Vec<_>>()
        )
    } else if array.dtype().is_integer() || array.dtype() == DType::Bool {
        let storage = array.to_storage().unwrap();
        json!(
            (0..storage.len())
                .map(|i| storage.get_i128(i).unwrap().to_string())
                .collect::<Vec<_>>()
        )
    } else {
        json!(
            array
                .values()
                .iter()
                .map(|v| format!("{:016x}", v.to_bits()))
                .collect::<Vec<_>>()
        )
    };
    json!({"shape":shape, "dtype":dtype_name(array.dtype()), "values":values})
}

fn component_bits(array: &UFuncArray) -> Vec<String> {
    match array.to_storage().unwrap() {
        ArrayStorage::Complex64(values) => values
            .into_iter()
            .flat_map(|(re, im)| [re, im])
            .map(|v| format!("{:08x}", v.to_bits()))
            .collect(),
        ArrayStorage::Complex128(values) => values
            .into_iter()
            .flat_map(|(re, im)| [re, im])
            .map(|v| format!("{:016x}", v.to_bits()))
            .collect(),
        other => panic!("complex output required, got {:?}", other.dtype()),
    }
}

fn public_extrema(
    lhs: &UFuncArray,
    rhs: &UFuncArray,
    op: BinaryOp,
) -> Result<UFuncArray, UFuncError> {
    match op {
        BinaryOp::Minimum => fnp_ufunc::minimum(lhs, rhs),
        BinaryOp::Maximum => fnp_ufunc::maximum(lhs, rhs),
        BinaryOp::Fmin => fnp_ufunc::fmin(lhs, rhs),
        BinaryOp::Fmax => fnp_ufunc::fmax(lhs, rhs),
        _ => lhs.elementwise_binary(rhs, op),
    }
}

#[derive(Default)]
struct OracleBatch {
    cases: Vec<Value>,
    actual: Vec<(Result<UFuncArray, UFuncError>, Vec<String>)>,
}

impl OracleBatch {
    fn push(&mut self, lhs: &UFuncArray, rhs: &UFuncArray, op: BinaryOp, public: bool) {
        self.cases
            .push(json!({"lhs":input(lhs), "rhs":input(rhs), "op":op.name(), "public":public}));
        let _errors = errstate(Some(FloatErrorMode::Warn), None, None, None, None);
        take_float_error_events();
        let result = if public {
            public_extrema(lhs, rhs, op)
        } else {
            lhs.elementwise_binary(rhs, op)
        };
        let events = take_float_error_events()
            .into_iter()
            .map(|e| e.message)
            .collect();
        self.actual.push((result, events));
    }

    fn assert_matches_numpy(self) {
        let python = std::env::var("FNP_ORACLE_PYTHON").unwrap_or_else(|_| "python3".into());
        let script = r#"
import json, struct, sys, warnings
import numpy as np

def floating(bits):
    return struct.unpack('>d', bytes.fromhex(bits))[0]

def load(item):
    dtype = np.dtype(item['dtype'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if dtype.kind == 'c':
            a = np.empty(len(item['values']), dtype=dtype)
            a.real = [floating(p[0]) for p in item['values']]
            a.imag = [floating(p[1]) for p in item['values']]
        else:
            convert = int if dtype.kind in 'biu' else floating
            a = np.array([convert(v) for v in item['values']], dtype=dtype)
    return a.reshape(item['shape'])

rows = []
for case in json.load(sys.stdin):
    a, b = load(case['lhs']), load(case['rhs'])
    try:
        with warnings.catch_warnings(record=True) as caught, np.errstate(all='warn'):
            warnings.simplefilter('always')
            r = np.asarray(getattr(np, case['op'])(a, b))
        component = np.dtype('uint32' if r.dtype == np.complex64 else 'uint64')
        width = component.itemsize * 2
        bits = [format(int(v), '0%dx' % width) for v in r.reshape(-1).view(component)]
        rows.append(dict(shape=list(r.shape), dtype=str(r.dtype), bits=bits,
                         warnings=[str(w.message) for w in caught]))
    except Exception as e:
        rows.append(dict(error=type(e).__name__, message=str(e)))
json.dump(rows, sys.stdout)
"#;
        let mut child = Command::new(python)
            .args(["-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("launch NumPy complex binary oracle");
        let mut stdin = child.stdin.take().unwrap();
        serde_json::to_writer(&mut stdin, &self.cases).unwrap();
        drop(stdin);
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "NumPy oracle failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expected: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(expected.len(), self.actual.len());
        for ((case, (actual, events)), expected) in self.cases.iter().zip(self.actual).zip(expected)
        {
            if expected.get("error").is_some() {
                assert!(
                    actual.is_err(),
                    "{case}: expected {expected}, got {actual:?}"
                );
                continue;
            }
            let actual = actual.unwrap_or_else(|e| panic!("{case}: {e}"));
            let mut shape = actual.shape().to_vec();
            assert_eq!(shape.pop(), Some(2), "{case}: physical component axis");
            assert_eq!(json!(shape), expected["shape"], "{case}: logical shape");
            assert_eq!(
                dtype_name(actual.dtype()),
                expected["dtype"],
                "{case}: dtype"
            );
            let actual_bits = component_bits(&actual);
            if case["op"] == "divide" {
                // Arithmetic can generate backend-specific NaN payloads.
                // Every other component still has to match bit for bit.
                let expected_bits = expected["bits"].as_array().unwrap();
                assert_eq!(actual_bits.len(), expected_bits.len());
                for (actual, expected) in actual_bits.iter().zip(expected_bits) {
                    let expected = expected.as_str().unwrap();
                    let is_nan = |bits: &str| {
                        if bits.len() == 8 {
                            f32::from_bits(u32::from_str_radix(bits, 16).unwrap()).is_nan()
                        } else {
                            f64::from_bits(u64::from_str_radix(bits, 16).unwrap()).is_nan()
                        }
                    };
                    assert!(
                        actual == expected || (is_nan(actual) && is_nan(expected)),
                        "{case}: component bits {actual} != {expected}"
                    );
                }
            } else {
                assert_eq!(
                    json!(actual_bits),
                    expected["bits"],
                    "{case}: complete typed values"
                );
            }
            assert_eq!(json!(events), expected["warnings"], "{case}: status");
        }
    }
}

#[test]
fn complex_extrema_select_whole_values_and_keep_first_equal_pair() {
    for dtype in [DType::Complex64, DType::Complex128] {
        let lhs = complex(&[3], &[(1.0, 10.0), (2.0, 3.0), (0.0, -0.0)], dtype);
        let rhs = complex(&[3], &[(2.0, -10.0), (2.0, -4.0), (-0.0, 0.0)], dtype);
        for op in EXTREMA {
            let expected = if matches!(op, BinaryOp::Minimum | BinaryOp::Fmin) {
                complex(&[3], &[(1.0, 10.0), (2.0, -4.0), (0.0, -0.0)], dtype)
            } else {
                complex(&[3], &[(2.0, -10.0), (2.0, 3.0), (0.0, -0.0)], dtype)
            };
            for public in [false, true] {
                let actual = if public {
                    public_extrema(&lhs, &rhs, op)
                } else {
                    lhs.elementwise_binary(&rhs, op)
                }
                .unwrap();
                assert_eq!(actual.dtype(), dtype);
                assert_eq!(actual.shape(), expected.shape());
                assert_eq!(component_bits(&actual), component_bits(&expected), "{op:?}");
            }
        }
    }
}

#[test]
fn complex_extrema_nan_payloads_signed_zeros_and_infinities_match_numpy() {
    let first_nan = f64::from_bits(0x7ff8_0000_0000_1234);
    let second_nan = f64::from_bits(0xfff8_0000_0000_5678);
    let points = [
        (0.0, 0.0),
        (-0.0, -0.0),
        (1.0, 9.0),
        (2.0, -9.0),
        (f64::INFINITY, -1.0),
        (f64::NEG_INFINITY, 1.0),
        (first_nan, 3.0),
        (3.0, first_nan),
        (second_nan, 4.0),
        (4.0, second_nan),
        (first_nan, second_nan),
    ];
    let mut batch = OracleBatch::default();
    for dtype in [DType::Complex64, DType::Complex128] {
        for &lhs in &points {
            for &rhs in &points {
                for op in EXTREMA {
                    for public in [false, true] {
                        batch.push(
                            &complex(&[], &[lhs], dtype),
                            &complex(&[], &[rhs], dtype),
                            op,
                            public,
                        );
                    }
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn complex_extrema_mixed_dtypes_and_logical_broadcasts_match_numpy() {
    let dtypes = [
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
    ];
    let mut batch = OracleBatch::default();
    for dtype in [DType::Complex64, DType::Complex128] {
        let lhs = complex(
            &[2, 1],
            &[(1.0 + 2.0_f64.powi(-24), -4.0), (3.0, 9.0)],
            dtype,
        );
        for real_dtype in dtypes {
            let rhs = UFuncArray::new(vec![1, 3], vec![0.0, 1.0, 4.0], real_dtype).unwrap();
            for op in EXTREMA {
                for public in [false, true] {
                    batch.push(&lhs, &rhs, op, public);
                    batch.push(&rhs, &lhs, op, public);
                }
            }
        }
        for storage in [
            ArrayStorage::I64(vec![i64::MIN, i64::MAX, 9_007_199_254_740_993]),
            ArrayStorage::U64(vec![0, u64::MAX, 9_007_199_254_740_993]),
        ] {
            let rhs = UFuncArray::from_storage(vec![3], storage).unwrap();
            for op in EXTREMA {
                batch.push(&lhs, &rhs, op, false);
                batch.push(&rhs, &lhs, op, true);
            }
        }
        for (left_shape, right_shape) in [
            (vec![0, 3], vec![1, 3]),
            (vec![2, 0, 1], vec![0, 3]),
            (vec![2, 3], vec![2]),
        ] {
            let n = left_shape.iter().product();
            let lhs = complex(&left_shape, &vec![(1.0, 2.0); n], dtype);
            let m = right_shape.iter().product();
            let rhs = UFuncArray::new(right_shape, vec![3.0; m], DType::F64).unwrap();
            for op in EXTREMA {
                batch.push(&lhs, &rhs, op, false);
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn complex_binary_plans_validate_logical_shapes_and_registry_outputs() {
    let lhs = complex(&[2, 1], &[(1.0, 2.0), (3.0, 4.0)], DType::Complex128);
    let rhs = UFuncArray::new(vec![3], vec![2.0, 4.0, 8.0], DType::F64).unwrap();
    let mut registry = UFuncLoopRegistry::new();
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Minimum,
        BinaryOp::Maximum,
        BinaryOp::Fmin,
        BinaryOp::Fmax,
    ] {
        let plan =
            plan_binary_dispatch_with_registry(op.name(), &lhs, &rhs, &registry, None).unwrap();
        assert_eq!(plan.plan.out_shape, [2, 3]);
        assert_eq!(plan.plan.out_count, 6);
        assert_eq!(plan.plan.out_dtype, DType::Complex128);
        assert_eq!(lhs.elementwise_binary(&rhs, op).unwrap().shape(), [2, 3, 2]);
    }
    registry
        .register(
            "narrow_minimum",
            "minimum",
            vec![DType::Complex128, DType::F64],
            vec![DType::Complex64],
        )
        .unwrap();
    let plan = plan_binary_dispatch_with_registry("minimum", &lhs, &rhs, &registry, None).unwrap();
    assert_eq!(plan.method, BinaryDispatchMethod::CustomLoop);
    assert_eq!(plan.plan.out_dtype, DType::Complex64);
    assert_eq!(
        lhs.elementwise_binary_with_registry(&rhs, BinaryOp::Minimum, &registry)
            .unwrap()
            .dtype(),
        DType::Complex64
    );
    registry
        .register(
            "invalid_maximum",
            "maximum",
            vec![DType::Complex128, DType::F64],
            vec![DType::F64],
        )
        .unwrap();
    assert!(matches!(
        lhs.elementwise_binary_with_registry(&rhs, BinaryOp::Maximum, &registry),
        Err(UFuncError::TypeResolutionInvalid { .. })
    ));
}

#[test]
fn complex_binary_empty_and_malformed_layouts_are_checked_before_execution() {
    let scalar = UFuncArray::scalar(1.0, DType::F64);
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Minimum,
        BinaryOp::Maximum,
        BinaryOp::Fmin,
        BinaryOp::Fmax,
    ] {
        for dtype in [DType::Complex64, DType::Complex128] {
            let empty = UFuncArray::new(vec![0, usize::MAX, usize::MAX, 2], vec![], dtype).unwrap();
            let result = empty.elementwise_binary(&scalar, op).unwrap();
            assert_eq!(result.shape(), [0, usize::MAX, usize::MAX, 2]);
            assert!(result.values().is_empty());
            for shape in [vec![3], vec![], vec![0, 3]] {
                let n = shape.iter().product();
                let malformed = UFuncArray::new(shape, vec![0.0; n], dtype).unwrap();
                assert!(malformed.elementwise_binary(&scalar, op).is_err());
                assert!(scalar.elementwise_binary(&malformed, op).is_err());
            }
        }
    }
}

#[test]
fn complex_division_preserves_large_and_small_finite_ratios() {
    for magnitude in [1.0e200, 1.0e-200] {
        let value = complex(&[1], &[(magnitude, magnitude)], DType::Complex128);
        let result = value.elementwise_binary(&value, BinaryOp::Div).unwrap();
        assert_eq!(result.values(), &[1.0, 0.0], "magnitude {magnitude}");
    }
}

#[test]
fn complex_division_values_and_status_match_numpy_at_numeric_boundaries() {
    let points = [
        (3.0, 4.0),
        (-7.0, 2.0),
        (0.0, 0.0),
        (-0.0, -0.0),
        (f64::INFINITY, 0.0),
        (0.0, f64::INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, 1.0),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::from_bits(0x7ff0_0000_0000_0001), 0.0),
        (0.0, f64::from_bits(0x7ff0_0000_0000_0001)),
        (f64::from_bits(0xfff0_0000_0000_4321), 1.0),
        (1.0, f64::from_bits(0xfff0_0000_0000_4321)),
        (f64::MIN_POSITIVE, 0.0),
        (f64::from_bits(1), 0.0),
        (1.0e-200, 1.0e-200),
        (1.0e200, 1.0e200),
        (f64::from(f32::MIN_POSITIVE), 0.0),
        (f64::from(f32::from_bits(1)), 0.0),
        (f64::from(f32::MAX), f64::from(f32::MAX)),
        (f64::MAX, f64::MAX),
        (2.0, 0.0),
        (1.0, -f64::MIN_POSITIVE),
        // These quotients by two round up to the minimum normal value but
        // still raise underflow because their exact result was tiny.
        (f64::from_bits((2.0 * f64::MIN_POSITIVE).to_bits() - 1), 0.0),
        (
            f64::from(f32::from_bits((2.0 * f32::MIN_POSITIVE).to_bits() - 1)),
            0.0,
        ),
    ];
    let mut oracle = OracleBatch::default();
    for dtype in [DType::Complex64, DType::Complex128] {
        for &lhs in &points {
            for &rhs in &points {
                oracle.push(
                    &complex(&[], &[lhs], dtype),
                    &complex(&[], &[rhs], dtype),
                    BinaryOp::Div,
                    false,
                );
            }
        }
    }
    oracle.assert_matches_numpy();
}

#[test]
fn complex_division_normalizes_source_dtypes_and_broadcasts_logical_values() {
    let mut oracle = OracleBatch::default();
    for dtype in [DType::Complex64, DType::Complex128] {
        let lhs = complex(
            &[2, 1],
            &[(1.0 + 2.0_f64.powi(-30), -3.25), (5.5, 7.75)],
            dtype,
        );
        for real_dtype in [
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
        ] {
            let rhs = UFuncArray::new(vec![3], vec![1.0, 3.0, 7.0], real_dtype).unwrap();
            oracle.push(&lhs, &rhs, BinaryOp::Div, false);
            oracle.push(&rhs, &lhs, BinaryOp::Div, false);
        }
        for rhs in [
            UFuncArray::from_storage(
                vec![3],
                ArrayStorage::I64(vec![
                    9_007_199_254_740_993,
                    i64::MAX,
                    -4_611_686_293_305_294_849,
                ]),
            )
            .unwrap(),
            UFuncArray::from_storage(
                vec![3],
                ArrayStorage::U64(vec![
                    9_007_199_254_740_993,
                    u64::MAX,
                    4_611_686_293_305_294_849,
                ]),
            )
            .unwrap(),
            complex(
                &[3],
                &[(2.25, -0.5), (-1.0, 3.0), (0.0, 2.0)],
                DType::Complex128,
            ),
        ] {
            oracle.push(&lhs, &rhs, BinaryOp::Div, false);
            oracle.push(&rhs, &lhs, BinaryOp::Div, false);
        }
    }
    oracle.assert_matches_numpy();
}

#[test]
fn complex_division_honors_raise_and_ignore_error_policies() {
    let nonzero = complex(&[1], &[(1.0, 2.0)], DType::Complex128);
    let zero = complex(&[], &[(0.0, -0.0)], DType::Complex128);
    {
        let _guard = errstate(Some(FloatErrorMode::Raise), None, None, None, None);
        let error = nonzero
            .elementwise_binary(&zero, BinaryOp::Div)
            .unwrap_err();
        assert!(error.to_string().contains("divide by zero"), "{error}");
        let error = zero.elementwise_binary(&zero, BinaryOp::Div).unwrap_err();
        assert!(error.to_string().contains("invalid value"), "{error}");
    }
    {
        let _guard = errstate(Some(FloatErrorMode::Ignore), None, None, None, None);
        take_float_error_events();
        let result = nonzero.elementwise_binary(&zero, BinaryOp::Div).unwrap();
        assert_eq!(result.values(), &[f64::INFINITY, f64::INFINITY]);
        assert!(take_float_error_events().is_empty());
    }
}
