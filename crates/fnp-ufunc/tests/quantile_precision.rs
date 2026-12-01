//! Quantiles select exact source values and interpolate at the requested precision.

use fnp_dtype::{ArrayStorage, DType};
use fnp_ufunc::{QuantileInterp, QuantileOptions, UFuncArray, UFuncError};
use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};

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
        _ => panic!("numeric quantile fixture required"),
    }
}

fn methods() -> [(QuantileInterp, &'static str); 13] {
    [
        (QuantileInterp::Linear, "linear"),
        (QuantileInterp::Lower, "lower"),
        (QuantileInterp::Higher, "higher"),
        (QuantileInterp::Nearest, "nearest"),
        (QuantileInterp::Midpoint, "midpoint"),
        (QuantileInterp::InvertedCdf, "inverted_cdf"),
        (QuantileInterp::AveragedInvertedCdf, "averaged_inverted_cdf"),
        (QuantileInterp::ClosestObservation, "closest_observation"),
        (
            QuantileInterp::InterpolatedInvertedCdf,
            "interpolated_inverted_cdf",
        ),
        (QuantileInterp::Hazen, "hazen"),
        (QuantileInterp::Weibull, "weibull"),
        (QuantileInterp::MedianUnbiased, "median_unbiased"),
        (QuantileInterp::NormalUnbiased, "normal_unbiased"),
    ]
}

#[derive(Default)]
struct OracleBatch {
    inputs: Vec<Value>,
    cases: Vec<Value>,
    actual: Vec<Result<UFuncArray, UFuncError>>,
}

impl OracleBatch {
    fn input(&mut self, array: &UFuncArray) -> usize {
        let mut shape = array.shape().to_vec();
        if array.dtype().is_complex() {
            assert_eq!(shape.pop(), Some(2));
        }
        let values = if array.dtype().is_integer() || array.dtype() == DType::Bool {
            let storage = array.to_storage().unwrap();
            (0..storage.len())
                .map(|index| storage.get_i128(index).unwrap().to_string())
                .collect::<Vec<_>>()
        } else {
            array.values().iter().map(f64::to_string).collect()
        };
        self.inputs
            .push(json!({"shape": shape, "dtype": dtype_name(array.dtype()), "values": values}));
        self.inputs.len() - 1
    }

    fn case(
        &mut self,
        input: usize,
        array: &UFuncArray,
        operation: &str,
        q: f64,
        axis: Option<isize>,
        method: (QuantileInterp, &str),
    ) {
        let actual = match operation {
            "percentile" => array.percentile_method(q, axis, method.0),
            "quantile" => array.quantile_method(q, axis, method.0),
            "nanpercentile" => array.nanpercentile(q, axis),
            "nanquantile" => array.nanquantile(q, axis),
            _ => unreachable!(),
        };
        self.cases.push(json!({"input": input, "operation": operation, "q": q.to_string(), "axis": axis, "method": method.1}));
        self.actual.push(actual);
    }

    fn typed_case(
        &mut self,
        input: usize,
        array: &UFuncArray,
        operation: &str,
        probability: (usize, &UFuncArray),
        options: QuantileOptions<'_>,
        method_name: &str,
    ) {
        let (q_input, q) = probability;
        let actual = match operation {
            "percentile" => array.percentile_with_options(q, options),
            "quantile" => array.quantile_with_options(q, options),
            "nanpercentile" => array.nanpercentile_with_options(q, options),
            "nanquantile" => array.nanquantile_with_options(q, options),
            _ => unreachable!(),
        };
        self.cases.push(json!({
            "input": input, "operation": operation, "q_input": q_input,
            "axes": options.axes, "keepdims": options.keepdims, "method": method_name,
        }));
        self.actual.push(actual);
    }

    fn vector_case(
        &mut self,
        input: usize,
        array: &UFuncArray,
        wrapper: &str,
        qs: &[f64],
        axis: Option<usize>,
    ) {
        let actual = match wrapper {
            "quantiles_axis_none" => array.quantiles_axis_none(qs),
            "nan_fractions_axis_none" => array.nan_fractions_axis_none(qs),
            "fractions_last_axis" => array.fractions_last_axis(qs),
            "nan_fractions_last_axis" => array.nan_fractions_last_axis(qs),
            "fractions_axis0_2d" => array.fractions_axis0_2d(qs),
            "nan_fractions_axis0_2d" => array.nan_fractions_axis0_2d(qs),
            "fractions_strided_axis" => array.fractions_strided_axis(qs, axis.unwrap()),
            "nan_fractions_strided_axis" => array.nan_fractions_strided_axis(qs, axis.unwrap()),
            _ => unreachable!(),
        };
        let probabilities = UFuncArray::new(vec![qs.len()], qs.to_vec(), DType::F64).unwrap();
        let q_input = self.input(&probabilities);
        let operation = if wrapper.starts_with("nan_") {
            "nanquantile"
        } else {
            "quantile"
        };
        self.cases.push(json!({
            "input": input, "operation": operation, "q_input": q_input,
            "axis": axis, "method": "linear", "wrapper": wrapper,
        }));
        self.actual.push(actual);
    }

    fn assert_matches_numpy(self) {
        let script = r#"
import json, sys, warnings
import numpy as np
warnings.simplefilter('ignore')
np.seterr(all='ignore')
data = json.load(sys.stdin)
inputs = []
for item in data['inputs']:
    dtype = np.dtype(item['dtype'])
    if dtype.kind == 'c':
        parts = [float(value) for value in item['values']]
        array = np.empty(len(parts) // 2, dtype=dtype)
        array.real = parts[::2]
        array.imag = parts[1::2]
    else:
        scalar = int if dtype.kind in 'biu' else float
        array = np.array([scalar(value) for value in item['values']], dtype=dtype)
    inputs.append(array.reshape(item['shape']))
rows = []
for case in data['cases']:
    try:
        q = inputs[case['q_input']] if 'q_input' in case else float(case['q'])
        axis = case.get('axes', case.get('axis'))
        if isinstance(axis, list):
            axis = tuple(axis)
        result = np.asarray(getattr(np, case['operation'])(inputs[case['input']], q, axis=axis, method=case['method'], keepdims=case.get('keepdims', False)))
        values = ([str(int(value)) for value in result.flat] if result.dtype.kind in 'biu' else [str(float(value)) for value in result.flat])
        rows.append(dict(dtype=str(result.dtype), shape=list(result.shape), values=values))
    except Exception as error:
        rows.append(dict(error=type(error).__name__, message=str(error)))
json.dump(rows, sys.stdout, allow_nan=False)
"#;
        let python = std::env::var("FNP_ORACLE_PYTHON").unwrap_or_else(|_| "python3".into());
        let mut child = Command::new(python)
            .arg("-c")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("NumPy oracle must start");
        let payload =
            serde_json::to_vec(&json!({"inputs": self.inputs, "cases": self.cases})).unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let writer = std::thread::spawn(move || stdin.write_all(&payload).unwrap());
        let output = child.wait_with_output().unwrap();
        writer.join().unwrap();
        assert!(
            output.status.success(),
            "oracle failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expected: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(expected.len(), self.actual.len());
        for (index, (actual, expected)) in self.actual.iter().zip(expected).enumerate() {
            let context = format!("case {}: {}", index, self.cases[index]);
            if expected.get("error").is_some() {
                assert!(
                    actual.is_err(),
                    "{context}: expected {expected}, got {actual:?}"
                );
                continue;
            }
            let actual = actual
                .as_ref()
                .unwrap_or_else(|error| panic!("{context}: {error:?}; expected {expected}"));
            assert_eq!(
                dtype_name(actual.dtype()),
                expected["dtype"].as_str().unwrap(),
                "{context}"
            );
            let shape: Vec<usize> = serde_json::from_value(expected["shape"].clone()).unwrap();
            assert_eq!(actual.shape(), shape, "{context}");
            let values = expected["values"].as_array().unwrap();
            assert_eq!(actual.values().len(), values.len(), "{context}");
            if actual.dtype().is_integer() || actual.dtype() == DType::Bool {
                let storage = actual.to_storage().unwrap();
                for (position, expected) in values.iter().enumerate() {
                    assert_eq!(
                        storage.get_i128(position).unwrap().to_string(),
                        expected.as_str().unwrap(),
                        "{context}, element {position}"
                    );
                }
            } else {
                for (position, (&actual, expected)) in
                    actual.values().iter().zip(values).enumerate()
                {
                    let expected: f64 = expected.as_str().unwrap().parse().unwrap();
                    assert!(
                        actual.is_nan() && expected.is_nan()
                            || actual.to_bits() == expected.to_bits(),
                        "{context}, element {position}: got {actual:?}, expected {expected:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn cdf_and_order_statistic_methods_preserve_signed_zero_in_pairs() {
    let mut batch = OracleBatch::default();
    for values in [vec![0.0, -0.0], vec![-0.0, 0.0]] {
        let array = UFuncArray::new(vec![2], values, DType::F64).unwrap();
        let input = batch.input(&array);
        for q in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for method in methods() {
                batch.case(input, &array, "quantile", q, Some(0), method);
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn tuple_quantiles_reduce_joint_lanes_with_exact_selection_and_keepdims() {
    let mut batch = OracleBatch::default();
    let exact = (0..24).rev().map(|i| u64::MAX - i).collect();
    for array in [
        UFuncArray::from_storage(vec![2, 3, 4], ArrayStorage::U64(exact)).unwrap(),
        UFuncArray::new(
            vec![2, 3, 4],
            (0..24)
                .map(|i| {
                    if i % 4 == 0 {
                        f64::NAN
                    } else {
                        (i * 17 % 23) as f64 / 3.0
                    }
                })
                .collect(),
            DType::F32,
        )
        .unwrap(),
        UFuncArray::new(vec![0, 3, 2], vec![], DType::I16).unwrap(),
    ] {
        let input = batch.input(&array);
        for axes in [
            &[][..],
            &[0, 2],
            &[-1, 0],
            &[1, 2],
            &[1],
            &[2, 0, 1],
            &[1, -2],
            &[3],
        ] {
            for keepdims in [true, false] {
                for (method, name) in methods() {
                    for (op, q, actual) in [
                        (
                            "quantile",
                            0.37,
                            array.quantile_axes(0.37, axes, keepdims, method),
                        ),
                        (
                            "nanquantile",
                            0.37,
                            array.nanquantile_axes(0.37, axes, keepdims, method),
                        ),
                        (
                            "percentile",
                            37.0,
                            array.percentile_axes(37.0, axes, keepdims, method),
                        ),
                        (
                            "nanpercentile",
                            37.0,
                            array.nanpercentile_axes(37.0, axes, keepdims, method),
                        ),
                    ] {
                        batch.cases.push(json!({"input": input, "operation": op, "q": q.to_string(), "axis": axes, "method": name, "keepdims": keepdims}));
                        batch.actual.push(actual);
                    }
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn typed_quantiles_combine_joint_axes_probability_shapes_and_keepdims() {
    let mut batch = OracleBatch::default();
    let values = [
        3.10000003, 1.00000003, 7.5003, 4.00000003, 0.00000003, 2.0003, 6.10003, 10.003, 5.50003,
        8.30003, 12.3003, 9.70003,
    ];
    for dtype in [
        DType::F16,
        DType::F32,
        DType::F64,
        DType::I8,
        DType::I64,
        DType::Bool,
    ] {
        let array = if dtype.is_float() {
            UFuncArray::new(vec![2, 2, 3], values.to_vec(), dtype).unwrap()
        } else {
            UFuncArray::new(vec![2, 2, 3], values.to_vec(), DType::F64)
                .unwrap()
                .astype(dtype)
        };
        let input = batch.input(&array);
        for q_dtype in [DType::F16, DType::F32, DType::F64] {
            for (q_shape, q_values) in [
                (vec![], vec![0.1000000000001]),
                (vec![2, 2], vec![0.0, 1.0 / 3.0, 0.9, 1.0]),
            ] {
                for operation in ["quantile", "percentile"] {
                    let q_values = q_values
                        .iter()
                        .map(|&q| {
                            if operation == "percentile" {
                                q * 100.0
                            } else {
                                q
                            }
                        })
                        .collect();
                    let probabilities =
                        UFuncArray::new(q_shape.clone(), q_values, q_dtype).unwrap();
                    let q_input = batch.input(&probabilities);
                    for axes in [
                        None,
                        Some(&[][..]),
                        Some(&[0, 2][..]),
                        Some(&[-1, 0][..]),
                        Some(&[1][..]),
                    ] {
                        for keepdims in [false, true] {
                            for (method, name) in methods() {
                                batch.typed_case(
                                    input,
                                    &array,
                                    operation,
                                    (q_input, &probabilities),
                                    QuantileOptions {
                                        axes,
                                        keepdims,
                                        method,
                                    },
                                    name,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn typed_quantiles_preserve_integer_endpoints_and_exact_order_statistics() {
    let mut batch = OracleBatch::default();
    for storage in [
        ArrayStorage::I64(vec![
            i64::MAX,
            i64::MIN,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
            i64::MAX - 1,
            0,
        ]),
        ArrayStorage::U64(vec![
            u64::MAX,
            0,
            9_007_199_254_740_993,
            u64::MAX - 1,
            9_007_199_254_740_995,
            1,
        ]),
        ArrayStorage::I8(vec![i8::MIN, i8::MAX, -100, 100, 0, 1]),
        ArrayStorage::Bool(vec![true, false, true, true, false, false]),
    ] {
        let array = UFuncArray::from_storage(vec![2, 3], storage).unwrap();
        let input = batch.input(&array);
        for q_dtype in [
            DType::Bool,
            DType::I8,
            DType::I64,
            DType::U64,
            DType::F32,
            DType::F64,
        ] {
            let q = UFuncArray::new(vec![3], vec![1.0, 0.0, 1.0], q_dtype).unwrap();
            let q_input = batch.input(&q);
            for axes in [None, Some(&[0][..]), Some(&[1, 0][..])] {
                for (method, name) in methods() {
                    batch.typed_case(
                        input,
                        &array,
                        "quantile",
                        (q_input, &q),
                        QuantileOptions {
                            axes,
                            keepdims: true,
                            method,
                        },
                        name,
                    );
                }
            }
        }
    }
    for dtype in [DType::F16, DType::F32, DType::F64] {
        for values in [
            vec![1.00003, 2.00003, 3.00003],
            vec![f64::NEG_INFINITY, 1.0, f64::INFINITY],
            vec![-0.0; i8::MAX as usize],
        ] {
            let array = UFuncArray::new(vec![values.len()], values, dtype).unwrap();
            let input = batch.input(&array);
            for q_dtype in [DType::Bool, DType::I8, DType::I64, DType::U8] {
                let q = UFuncArray::new(vec![2], vec![0.0, 1.0], q_dtype).unwrap();
                let q_input = batch.input(&q);
                batch.typed_case(
                    input,
                    &array,
                    "quantile",
                    (q_input, &q),
                    QuantileOptions {
                        method: QuantileInterp::Weibull,
                        ..QuantileOptions::default()
                    },
                    "weibull",
                );
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn typed_cdf_probabilities_preserve_rank_precision_integer_dtypes_and_errors() {
    let cdf_methods = [
        (QuantileInterp::InvertedCdf, "inverted_cdf"),
        (QuantileInterp::AveragedInvertedCdf, "averaged_inverted_cdf"),
        (QuantileInterp::ClosestObservation, "closest_observation"),
        (
            QuantileInterp::InterpolatedInvertedCdf,
            "interpolated_inverted_cdf",
        ),
    ];
    let mut batch = OracleBatch::default();
    for count in [2049, 2052, 4096, 65_520] {
        for dtype in [DType::I32, DType::F32] {
            let array = UFuncArray::new(
                vec![count],
                (0..count).map(|value| value as f64).collect(),
                dtype,
            )
            .unwrap();
            let input = batch.input(&array);
            for q_dtype in [DType::F16, DType::F32, DType::F64] {
                for values in [
                    vec![0.0, 0.1, 0.5, 0.5005, 0.75, 0.9, 0.9995, 1.0],
                    vec![1.0],
                ] {
                    let probabilities =
                        UFuncArray::new(vec![values.len()], values, q_dtype).unwrap();
                    let q_input = batch.input(&probabilities);
                    for (method, name) in methods() {
                        batch.typed_case(
                            input,
                            &array,
                            "quantile",
                            (q_input, &probabilities),
                            QuantileOptions {
                                method,
                                ..QuantileOptions::default()
                            },
                            name,
                        );
                    }
                }
            }
        }
    }
    let array =
        UFuncArray::new(vec![2052], (0..2052).map(f64::from).collect(), DType::F64).unwrap();
    let input = batch.input(&array);
    let probabilities = UFuncArray::new(vec![1], vec![0.9995], DType::F16).unwrap();
    let q_input = batch.input(&probabilities);
    for (method, name) in methods() {
        batch.typed_case(
            input,
            &array,
            "quantile",
            (q_input, &probabilities),
            QuantileOptions {
                method,
                ..QuantileOptions::default()
            },
            name,
        );
    }
    let probabilities = UFuncArray::new(vec![2], vec![0.5, 1.0], DType::F16).unwrap();
    let q_input = batch.input(&probabilities);
    for dtype in [DType::F16, DType::F32, DType::F64] {
        let array = UFuncArray::new(vec![65_520], vec![-0.0; 65_520], dtype).unwrap();
        let input = batch.input(&array);
        batch.typed_case(
            input,
            &array,
            "quantile",
            (q_input, &probabilities),
            QuantileOptions {
                method: QuantileInterp::Midpoint,
                ..QuantileOptions::default()
            },
            "midpoint",
        );
    }
    for count in [3, 127, 128] {
        for dtype in [DType::I8, DType::F32] {
            let array = UFuncArray::new(
                vec![count],
                (0..count).map(|value| value as f64).collect(),
                dtype,
            )
            .unwrap();
            let input = batch.input(&array);
            for q_dtype in [DType::Bool, DType::I8, DType::U8, DType::I64, DType::U64] {
                for values in [vec![0.0, 1.0], vec![0.0], vec![1.0], vec![]] {
                    let probabilities =
                        UFuncArray::new(vec![values.len()], values, q_dtype).unwrap();
                    let q_input = batch.input(&probabilities);
                    for (method, name) in cdf_methods {
                        batch.typed_case(
                            input,
                            &array,
                            "quantile",
                            (q_input, &probabilities),
                            QuantileOptions {
                                method,
                                ..QuantileOptions::default()
                            },
                            name,
                        );
                    }
                }
            }
        }
    }
    for (count, q_dtype, q) in [(3, DType::U8, 0.0), (4096, DType::F16, 1.0)] {
        let probabilities = UFuncArray::new(vec![1], vec![q], q_dtype).unwrap();
        let q_input = batch.input(&probabilities);
        for (shape, values, axis) in [
            (vec![count], vec![f64::NAN; count], 0),
            (vec![0, count], vec![], 1),
            (vec![count, 0], vec![], 0),
        ] {
            let array = UFuncArray::new(shape, values, DType::F32).unwrap();
            let input = batch.input(&array);
            for operation in ["quantile", "nanquantile"] {
                for (method, name) in cdf_methods {
                    batch.typed_case(
                        input,
                        &array,
                        operation,
                        (q_input, &probabilities),
                        QuantileOptions {
                            axes: Some(&[axis]),
                            method,
                            keepdims: false,
                        },
                        name,
                    );
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn nan_quantile_options_preserve_lane_counts_and_first_result_precision() {
    let mut batch = OracleBatch::default();
    for dtype in [DType::F16, DType::F32, DType::F64] {
        for values in [
            vec![
                f64::NAN,
                f64::NAN,
                f64::NAN,
                1.00003,
                f64::NAN,
                4.00003,
                7.003,
                2.103,
                3.001,
                f64::NAN,
                5.03,
                6.01,
            ],
            vec![
                1.00003,
                f64::NAN,
                4.00003,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                7.003,
                2.103,
                3.001,
                f64::NAN,
                5.03,
                6.01,
            ],
            vec![f64::NAN; 12],
            vec![
                f64::NEG_INFINITY,
                -1.0,
                2.0,
                f64::INFINITY,
                0.0,
                1.0,
                f64::NAN,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
            ],
        ] {
            let array = UFuncArray::new(vec![2, 2, 3], values, dtype).unwrap();
            let input = batch.input(&array);
            for q_dtype in [DType::F16, DType::F64] {
                for (q_shape, q_values) in [(vec![], vec![0.1]), (vec![3], vec![0.0, 0.1, 1.0])] {
                    for operation in ["nanquantile", "nanpercentile"] {
                        let q_values = q_values
                            .iter()
                            .map(|&q| {
                                if operation == "nanpercentile" {
                                    q * 100.0
                                } else {
                                    q
                                }
                            })
                            .collect();
                        let q = UFuncArray::new(q_shape.clone(), q_values, q_dtype).unwrap();
                        let q_input = batch.input(&q);
                        for axes in [None, Some(&[][..]), Some(&[2][..]), Some(&[-1, 0][..])] {
                            for (method, name) in methods() {
                                batch.typed_case(
                                    input,
                                    &array,
                                    operation,
                                    (q_input, &q),
                                    QuantileOptions {
                                        axes,
                                        keepdims: true,
                                        method,
                                    },
                                    name,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn quantile_options_validate_empty_dimensions_probabilities_and_axes() {
    let mut batch = OracleBatch::default();
    for dtype in [DType::F32, DType::I32, DType::Bool] {
        for shape in [vec![0], vec![0, 3], vec![3, 0], vec![2, 0, 3], vec![0, 0]] {
            let array = UFuncArray::new(shape, vec![], dtype).unwrap();
            let input = batch.input(&array);
            for (q_shape, q_values) in [
                (vec![], vec![0.5]),
                (vec![0], vec![]),
                (vec![2], vec![0.1, 0.9]),
            ] {
                let q = UFuncArray::new(q_shape, q_values, DType::F64).unwrap();
                let q_input = batch.input(&q);
                for axes in [None, Some(&[][..]), Some(&[0][..]), Some(&[-1][..])] {
                    for keepdims in [false, true] {
                        for (method, name) in [
                            (QuantileInterp::Linear, "linear"),
                            (QuantileInterp::Lower, "lower"),
                        ] {
                            for operation in ["quantile", "nanquantile"] {
                                batch.typed_case(
                                    input,
                                    &array,
                                    operation,
                                    (q_input, &q),
                                    QuantileOptions {
                                        axes,
                                        keepdims,
                                        method,
                                    },
                                    name,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    let array = UFuncArray::new(vec![2, 3], vec![1.0; 6], DType::F32).unwrap();
    let input = batch.input(&array);
    for q in [
        UFuncArray::new(vec![2], vec![0.0, f64::NAN], DType::F64).unwrap(),
        UFuncArray::new(vec![2], vec![0.0, f64::INFINITY], DType::F64).unwrap(),
        UFuncArray::scalar(-0.1, DType::F64),
        UFuncArray::scalar(1.1, DType::F64),
        UFuncArray::new(vec![1, 1, 1], vec![0.5], DType::F64).unwrap(),
    ] {
        let q_input = batch.input(&q);
        for operation in ["quantile", "nanquantile"] {
            batch.typed_case(
                input,
                &array,
                operation,
                (q_input, &q),
                QuantileOptions::default(),
                "linear",
            );
        }
    }
    let q = UFuncArray::scalar(0.5, DType::F64);
    let q_input = batch.input(&q);
    for axes in [&[0, -2][..], &[2][..], &[-3][..]] {
        for operation in ["quantile", "nanquantile"] {
            batch.typed_case(
                input,
                &array,
                operation,
                (q_input, &q),
                QuantileOptions {
                    axes: Some(axes),
                    ..QuantileOptions::default()
                },
                "linear",
            );
        }
    }
    for shape in [vec![0, 300], vec![1, 300]] {
        let size = shape.iter().product();
        let array = UFuncArray::new(shape, vec![1.0; size], DType::F32).unwrap();
        let input = batch.input(&array);
        for dtype in [DType::I8, DType::U8, DType::U64] {
            for values in [vec![], vec![0.0, 1.0]] {
                let q = UFuncArray::new(vec![values.len()], values, dtype).unwrap();
                let q_input = batch.input(&q);
                for operation in ["quantile", "nanquantile"] {
                    for (method, name) in [
                        (QuantileInterp::Linear, "linear"),
                        (QuantileInterp::Hazen, "hazen"),
                    ] {
                        batch.typed_case(
                            input,
                            &array,
                            operation,
                            (q_input, &q),
                            QuantileOptions {
                                axes: Some(&[-1]),
                                keepdims: false,
                                method,
                            },
                            name,
                        );
                    }
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn flat_vector_quantiles_share_typed_probability_semantics() {
    let mut batch = OracleBatch::default();
    for dtype in [
        DType::F16,
        DType::F32,
        DType::F64,
        DType::I64,
        DType::U64,
        DType::Bool,
    ] {
        let array = UFuncArray::new(
            vec![4],
            vec![1.00000003, 3.00003, 2.50003, 4.00000003],
            DType::F64,
        )
        .unwrap()
        .astype(dtype);
        let input = batch.input(&array);
        for operation in ["quantile", "percentile"] {
            let qs = if operation == "quantile" {
                vec![0.1, 0.5, 1.0]
            } else {
                vec![10.0, 50.0, 100.0]
            };
            let q = UFuncArray::new(vec![qs.len()], qs.clone(), DType::F64).unwrap();
            let q_input = batch.input(&q);
            batch.cases.push(json!({"input": input, "operation": operation, "q_input": q_input, "axis": null, "method": "linear"}));
            batch.actual.push(if operation == "quantile" {
                array.quantiles_axis_none(&qs)
            } else {
                array.percentiles_axis_none(&qs)
            });
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn specialized_vector_quantiles_preserve_typed_lanes_and_probability_dimensions() {
    let mut batch = OracleBatch::default();
    let values = [
        1.00000003, 3.00003, 2.50003, 4.00000003, 0.00000003, 8.0003, 7.5003, 6.0003, 5.50003,
        12.3003, 10.003, 9.70003,
    ];
    let mut arrays = Vec::new();
    for shape in [vec![3, 4], vec![2, 3, 2]] {
        for dtype in [DType::F16, DType::F32, DType::F64, DType::I8, DType::Bool] {
            let array = if dtype.is_float() {
                UFuncArray::new(shape.clone(), values.to_vec(), dtype).unwrap()
            } else {
                UFuncArray::new(shape.clone(), values.to_vec(), DType::F64)
                    .unwrap()
                    .astype(dtype)
            };
            arrays.push(array);
        }
        arrays.push(
            UFuncArray::from_storage(
                shape.clone(),
                ArrayStorage::I64(vec![
                    i64::MAX,
                    i64::MIN,
                    9_007_199_254_740_993,
                    -9_007_199_254_740_993,
                    9_007_199_254_740_995,
                    9_007_199_254_740_992,
                    i64::MAX - 1,
                    0,
                    -9_007_199_254_740_995,
                    1,
                    i64::MIN + 1,
                    -1,
                ]),
            )
            .unwrap(),
        );
        arrays.push(
            UFuncArray::from_storage(
                shape.clone(),
                ArrayStorage::U64(vec![
                    u64::MAX,
                    0,
                    9_007_199_254_740_993,
                    u64::MAX - 1,
                    9_007_199_254_740_995,
                    1,
                    9_007_199_254_740_992,
                    u64::MAX - 3,
                    2,
                    9_007_199_254_740_999,
                    3,
                    u64::MAX - 2,
                ]),
            )
            .unwrap(),
        );
        for dtype in [DType::F16, DType::F32, DType::F64] {
            let mut partial_nan = values.to_vec();
            partial_nan[0] = f64::NAN;
            arrays.push(UFuncArray::new(shape.clone(), partial_nan, dtype).unwrap());
            arrays.push(
                UFuncArray::new(
                    shape.clone(),
                    vec![
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        1.00003,
                        f64::NAN,
                        3.00003,
                        4.00003,
                        5.00003,
                        6.00003,
                        f64::NAN,
                        -0.0,
                    ],
                    dtype,
                )
                .unwrap(),
            );
        }
    }
    for array in arrays {
        let ndim = array.shape().len();
        let input = batch.input(&array);
        let mut wrappers = vec![
            ("quantiles_axis_none", None),
            ("nan_fractions_axis_none", None),
            ("fractions_last_axis", Some(ndim - 1)),
            ("nan_fractions_last_axis", Some(ndim - 1)),
        ];
        if ndim == 2 {
            wrappers.extend([
                ("fractions_axis0_2d", Some(0)),
                ("nan_fractions_axis0_2d", Some(0)),
            ]);
        }
        for axis in 0..ndim - 1 {
            wrappers.extend([
                ("fractions_strided_axis", Some(axis)),
                ("nan_fractions_strided_axis", Some(axis)),
            ]);
        }
        for qs in [&[0.0, 0.1, 0.5, 0.9, 1.0][..], &[0.25][..]] {
            for &(wrapper, axis) in &wrappers {
                batch.vector_case(input, &array, wrapper, qs, axis);
            }
        }
    }
    batch.assert_matches_numpy();

    let array = UFuncArray::new(vec![2, 3, 2], values.to_vec(), DType::F32).unwrap();
    assert!(array.fractions_strided_axis(&[0.5], usize::MAX).is_err());
    assert!(
        array
            .nan_fractions_strided_axis(&[0.5], usize::MAX)
            .is_err()
    );
}

#[test]
fn scalar_quantiles_use_source_precision_and_method_dtypes() {
    let mut batch = OracleBatch::default();
    for dtype in [
        DType::F16,
        DType::F32,
        DType::F64,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::U16,
        DType::U32,
        DType::U64,
        DType::Bool,
    ] {
        let values = [
            3.10000003, 1.00000003, 7.5003, 4.00000003, 0.00000003, 2.0003, 6.10003, 10.003,
            5.50003, 8.30003, 12.3003, 9.70003,
        ];
        let array = UFuncArray::new(vec![3, 4], values.to_vec(), DType::F64)
            .unwrap()
            .astype(dtype);
        // Leave narrow floating inputs unrounded in their f64 carrier, so the
        // operation must apply the declared dtype before comparing values.
        let array = if dtype.is_float() {
            UFuncArray::new(vec![3, 4], values.to_vec(), dtype).unwrap()
        } else {
            array
        };
        let input = batch.input(&array);
        for axis in [None, Some(0), Some(1), Some(-1)] {
            for q in [0.0, 0.03125, 0.1000000000001, 1.0 / 3.0, 0.5, 0.9, 1.0] {
                for method in methods() {
                    batch.case(input, &array, "quantile", q, axis, method);
                    batch.case(input, &array, "percentile", q * 100.0, axis, method);
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn quantile_integer_order_statistics_preserve_wide_bits_and_wrapped_differences() {
    let mut batch = OracleBatch::default();
    for storage in [
        ArrayStorage::I64(vec![
            i64::MAX,
            i64::MIN,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
            i64::MAX - 1,
            i64::MIN + 1,
        ]),
        ArrayStorage::U64(vec![
            u64::MAX,
            0,
            9_007_199_254_740_993,
            u64::MAX - 1,
            9_007_199_254_740_995,
            1,
        ]),
        ArrayStorage::I8(vec![i8::MIN, i8::MAX, -100, 100, 0, 1]),
    ] {
        let array = UFuncArray::from_storage(vec![2, 3], storage).unwrap();
        let input = batch.input(&array);
        for axis in [None, Some(0), Some(1)] {
            for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
                for method in methods() {
                    batch.case(input, &array, "quantile", q, axis, method);
                }
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn nan_quantiles_preserve_dtype_source_rounding_and_probability_bits() {
    let mut batch = OracleBatch::default();
    for dtype in [DType::F16, DType::F32, DType::F64, DType::I64, DType::U64] {
        let values = if dtype.is_float() {
            vec![
                f64::NAN,
                0.100000003,
                2.5003,
                8.30003,
                1.00000003,
                f64::NAN,
                6.0003,
                10.30003,
            ]
        } else {
            vec![3.0, 2.0, 1.0, 0.0, 5.0, 4.0, 7.0, 6.0]
        };
        let array = UFuncArray::new(vec![2, 4], values, dtype).unwrap();
        let input = batch.input(&array);
        for axis in [None, Some(0), Some(1), Some(-1)] {
            for q in [
                0.0,
                0.010001,
                0.07,
                0.1000000000001,
                1.0 / 3.0,
                0.5,
                0.9,
                1.0,
            ] {
                batch.case(
                    input,
                    &array,
                    "nanquantile",
                    q,
                    axis,
                    (QuantileInterp::Linear, "linear"),
                );
                batch.case(
                    input,
                    &array,
                    "nanpercentile",
                    q * 100.0,
                    axis,
                    (QuantileInterp::Linear, "linear"),
                );
            }
        }
    }
    batch.assert_matches_numpy();
}

#[test]
fn quantile_scalar_empty_nonfinite_and_complex_cases_match_numpy() {
    let mut batch = OracleBatch::default();
    for dtype in [
        DType::F16,
        DType::F32,
        DType::F64,
        DType::Bool,
        DType::Complex64,
        DType::Complex128,
    ] {
        for (shape, values) in [
            (vec![], vec![2.0]),
            (vec![0], vec![]),
            (vec![2, 0], vec![]),
            (vec![0, 3], vec![]),
            (vec![1], vec![f64::INFINITY]),
            (vec![2], vec![0.0, f64::INFINITY]),
            (vec![2], vec![f64::NEG_INFINITY, 0.0]),
            (vec![2], vec![-1.0e308, 1.0e308]),
            (vec![2], vec![f64::NAN, f64::NAN]),
            (vec![2], vec![-0.0, -0.0]),
        ] {
            let array = if dtype.is_complex() {
                UFuncArray::from_storage(
                    shape,
                    ArrayStorage::Complex128(
                        values.into_iter().map(|value| (value, 1.0)).collect(),
                    ),
                )
                .unwrap()
                .astype(dtype)
            } else {
                UFuncArray::new(shape, values, DType::F64)
                    .unwrap()
                    .astype(dtype)
            };
            let input = batch.input(&array);
            for axis in [None, Some(0), Some(-1), Some(2)] {
                for q in [0.0, 0.25, 0.5, 1.0] {
                    for method in methods() {
                        batch.case(input, &array, "quantile", q, axis, method);
                    }
                    batch.case(
                        input,
                        &array,
                        "nanquantile",
                        q,
                        axis,
                        (QuantileInterp::Linear, "linear"),
                    );
                }
            }
        }
    }
    batch.assert_matches_numpy();
}
