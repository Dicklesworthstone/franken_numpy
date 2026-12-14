//! Standalone array exports must remain live through typed item assignment.

mod common;

use common::with_fnp_and_numpy;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[test]
fn existing_buffer_and_array_interface_views_observe_mutation() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import gc

class InterfaceOnly:
    def __init__(self, owner):
        self.owner = owner
    @property
    def __array_interface__(self):
        return self.owner.__array_interface__

for dtype in ['bool', 'int8', 'uint8', 'int16', 'uint16', 'int32',
              'uint32', 'int64', 'uint64', 'float16', 'float32', 'float64']:
    expected = np.arange(6).reshape(2, 3).astype(dtype)
    a = fnp.PyNdArray.from_bytes(expected.tobytes(), dtype=dtype, shape=(2, 3))
    before = a.__array_interface__['data'][0]
    exported = memoryview(a)
    byte_view = exported.cast('B')
    numpy_view = np.asarray(a)
    interface_view = np.asarray(InterfaceOnly(a))
    assert numpy_view.__array_interface__['data'][0] == before
    assert interface_view.__array_interface__['data'][0] == before
    assert exported.readonly and not numpy_view.flags.writeable
    for value in [17, 0, 31, 7]:
        a[1, 2] = value
        expected[1, 2] = value
        assert a.__array_interface__['data'][0] == before, dtype
        assert exported.shape == (2, 3) and exported.strides == expected.strides
        assert exported.tobytes() == expected.tobytes(), dtype
        assert byte_view.tobytes() == expected.tobytes(), dtype
        assert a.tobytes() == expected.tobytes(), dtype
        np.testing.assert_array_equal(numpy_view, expected)
        np.testing.assert_array_equal(interface_view, expected)
    independent = a.copy()
    independent[0, 0] = 1
    assert a.tobytes() == expected.tobytes()
    del a, independent
    gc.collect()
    assert exported.tobytes() == expected.tobytes(), dtype
    np.testing.assert_array_equal(numpy_view, expected)
    np.testing.assert_array_equal(interface_view, expected)
    byte_view.release()
    exported.release()
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_indexing_and_assignment_preserve_wide_integers() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
cases = [
    ('int64', [2**53+1, 2**63-1, -2**63+1, -2**53-3], [-2**63, 2**63-1]),
    ('uint64', [2**64-1, 2**63+3, 2**53+5, 0], [2**64-3, 2**63+1]),
]
for dtype, values, replacements in cases:
    expected = np.array(values, dtype=dtype).reshape(2, 2)
    a = fnp.PyNdArray.from_bytes(expected.tobytes(), dtype=dtype, shape=(2, 2))
    exported = memoryview(a)
    view = np.asarray(a)
    for row in [0, 1, -1, -2]:
        assert a[row].tolist() == expected[row].tolist()
        assert a[row].tobytes() == expected[row].tobytes()
    for value in replacements:
        a[-1, 0] = value
        expected[-1, 0] = value
        assert a.tolist() == expected.tolist()
        assert a[1, 0] == int(expected[1, 0])
        assert exported.tobytes() == expected.tobytes()
        assert view.tobytes() == expected.tobytes()
    # Writing a small float must not round the other wide integer elements.
    a[0, 1] = 12.75
    expected[0, 1] = 12.75
    assert a.tolist() == expected.tolist()
    assert exported.tobytes() == expected.tobytes()
    one_dimensional = fnp.PyNdArray.from_bytes(expected[1].tobytes(), dtype=dtype)
    one_dimensional[0] = replacements[0]
    assert one_dimensional[0] == replacements[0]
    assert one_dimensional[1] == int(expected[1, 1])
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn failed_standalone_assignments_leave_all_exports_unchanged() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
for dtype in ['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64']:
    bounds = np.iinfo(dtype)
    expected = np.array([1, 2], dtype=dtype)
    a = fnp.PyNdArray.from_bytes(expected.tobytes(), dtype=dtype)
    exported = memoryview(a)
    view = np.asarray(a)
    address = a.__array_interface__['data'][0]
    for invalid in [int(bounds.min)-1, int(bounds.max)+1, float('nan'), float('inf'), object()]:
        try:
            expected[0] = invalid
        except Exception as error:
            expected_error = type(error)
        else:
            raise AssertionError(('oracle accepted invalid scalar', dtype, invalid))
        try:
            a[0] = invalid
        except Exception as error:
            assert type(error) is expected_error, (dtype, invalid, type(error), expected_error)
        else:
            raise AssertionError(('assignment accepted invalid scalar', dtype, invalid))
        assert a.__array_interface__['data'][0] == address
        assert a.tobytes() == expected.tobytes()
        assert exported.tobytes() == expected.tobytes()
        assert view.tobytes() == expected.tobytes()

a = fnp.PyNdArray([1.0, 2.0])
view = memoryview(a)
class Reentrant:
    def __float__(self):
        memoryview(a)
        return 3.0
try:
    a[0] = Reentrant()
except RuntimeError:
    pass
else:
    raise AssertionError('reentrant buffer export must reject the active mutable borrow')
assert view.tolist() == [1.0, 2.0]
assert a.tolist() == [1.0, 2.0]
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn typed_scalar_and_zero_dimensional_integer_assignment_matches_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings

scalars = [
    np.int8(-1), np.uint8(255), np.int64(-1), np.int64(-129),
    np.int64(128), np.int64(2**53+1), np.int64(-2**63), np.int64(2**63-1),
    np.uint64(2**53+1), np.uint64(2**63+1), np.uint64(2**64-1),
    np.bool_(False), np.bool_(True),
]
float_values = [
    -129.75, -128.75, -1.75, -0.75, -0.0, 0.75, 12.75,
    127.75, 128.75, 255.75, 256.75,
    -(2.0**31), 2.0**31, 2.0**32,
    -(2.0**63), 2.0**63, 2.0**64,
    float('nan'), float('inf'), float('-inf'),
]
with warnings.catch_warnings(), np.errstate(all='ignore'):
    warnings.simplefilter('ignore')
    for dtype in [np.float16, np.float32, np.float64]:
        scalars.extend(dtype(value) for value in float_values)
        for boundary in [2.0**15, 2.0**16, 2.0**31, 2.0**32, 2.0**63, 2.0**64]:
            point = dtype(boundary)
            scalars.extend([
                np.nextafter(point, dtype('-inf')),
                np.nextafter(point, dtype('inf')),
            ])

cases = []
for scalar in scalars:
    # Scalar and 0-D ndarray assignment are distinct NumPy contracts. For
    # signed destinations, np.int64(128) raises when assigned to int8 whereas
    # a zero-dimensional int64 ndarray wraps. Unsigned destinations also
    # distinguish strongly typed NumPy scalars from builtin Python values.
    label = (str(scalar.dtype), repr(scalar))
    array = np.asarray(scalar).copy()
    readonly = array.copy()
    readonly.flags.writeable = False
    cases.extend([
        (("scalar", *label), scalar),
        (("zero-dimensional", *label), array),
        (("readonly-zero-dimensional", *label), readonly),
    ])

for dtype in ['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64']:
    bounds = np.iinfo(dtype)
    expected = np.array([1, bounds.max, 0, bounds.min], dtype=dtype)
    a = fnp.PyNdArray.from_bytes(expected.tobytes(), dtype=dtype)
    exported = memoryview(a)
    byte_view = exported.cast('B')
    numpy_view = np.asarray(a)
    address = a.__array_interface__['data'][0]
    for label, value in cases:
        before = expected.tobytes()
        expected_error = None
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                expected[0] = value
            except Exception as error:
                expected_error = type(error)
                assert expected.tobytes() == before, (dtype, label, 'oracle rollback')
            try:
                a[0] = value
            except Exception as error:
                assert type(error) is expected_error, (dtype, label, type(error), expected_error)
            else:
                assert expected_error is None, (dtype, label, 'missing exception', expected_error)
        assert a.__array_interface__['data'][0] == address, (dtype, label, 'address')
        assert a.tobytes() == expected.tobytes(), (dtype, label, 'owned bytes')
        assert exported.tobytes() == expected.tobytes(), (dtype, label, 'exported bytes')
        assert byte_view.tobytes() == expected.tobytes(), (dtype, label, 'byte view')
        assert numpy_view.tobytes() == expected.tobytes(), (dtype, label, 'numpy view')
        assert a.tolist() == expected.tolist(), (dtype, label, 'typed values')
    byte_view.release()
    exported.release()
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_float_and_boolean_scalar_conversions_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings

class FloatLike:
    def __float__(self):
        return 3.25

class BrokenFloat:
    def __float__(self):
        raise RuntimeError('conversion failed')

class BrokenTruth:
    def __bool__(self):
        raise ValueError('truth conversion failed')

float_cases = [
    None, False, True, -0.0, 12.75, -18.5, 2**53+1,
    np.uint64(2**64-1), np.float16(1.25), np.float32(1.25), np.float64(-2.75),
    np.array(2.75), float('nan'), float('inf'), float('-inf'),
    '1.25', 'nan', '-inf', b'2.5', FloatLike(), BrokenFloat(),
    object(), 'not-a-number', complex(1, 2),
]
bool_cases = [
    None, False, True, 0, 1, -5, -0.0, 0.75, float('nan'), float('inf'),
    '', '0', 'false', b'', b'0', complex(0, 0), complex(0, 1),
    np.bool_(False), np.int64(0), np.uint64(2**64-1), np.float32(float('nan')),
    np.array(0), np.array(3), object(), BrokenTruth(),
]

for dtype in ['float16', 'float32', 'float64', 'bool']:
    expected = np.array([1, -0.0, 3], dtype=dtype)
    a = fnp.PyNdArray.from_bytes(expected.tobytes(), dtype=dtype)
    exported = memoryview(a)
    numpy_view = np.asarray(a)
    address = a.__array_interface__['data'][0]
    for value in bool_cases if dtype == 'bool' else float_cases:
        label = (dtype, type(value).__name__, repr(value))
        before = expected.tobytes()
        expected_error = None
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                expected[0] = value
            except Exception as error:
                expected_error = type(error)
                assert expected.tobytes() == before, (label, 'oracle rollback')
            try:
                a[0] = value
            except Exception as error:
                assert type(error) is expected_error, (label, type(error), expected_error)
            else:
                assert expected_error is None, (label, 'missing exception', expected_error)
        assert a.__array_interface__['data'][0] == address, (label, 'address')
        assert a.tobytes() == expected.tobytes(), (label, 'owned bytes')
        assert exported.tobytes() == expected.tobytes(), (label, 'exported bytes')
        assert numpy_view.tobytes() == expected.tobytes(), (label, 'numpy view')
        np.testing.assert_array_equal(np.asarray(a.tolist()), expected)
    exported.release()
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_integer_construction_matches_python_packing_and_array_casts() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
def compare(data, dtype=None):
    try:
        reference = np.array(data, dtype=dtype)
    except (ValueError, OverflowError, TypeError) as expected:
        try:
            fnp.PyNdArray(data, dtype=dtype)
        except type(expected):
            return
        raise AssertionError(('expected', type(expected), data, dtype))
    result = fnp.PyNdArray(data, dtype=dtype)
    assert result.dtype.name == reference.dtype.name, (data, dtype)
    assert tuple(result.shape) == reference.shape
    assert result.tobytes() == reference.tobytes(), (data, dtype, result.tolist())

for dt in ('int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64'):
    info = np.iinfo(dt)
    lo, hi = int(info.min), int(info.max)
    compare([[lo, True], [hi, 1.75]], dt)
    for value in (lo-1, hi+1, float('nan'), float('inf'), -float('inf')):
        compare([[value]], dt)
    compare([[], []], dt)
    compare([[1], [1, 2]], dt)
    # Typed buffers and nested zero-dimensional arrays use strong cast semantics.
    compare(np.array([hi+1 if hi < 2**63-1 else -1], dtype='int64'), dt)
    compare([np.array(256, dtype='int64')], dt)

for data in (2**64-1, [True, 2**63+1], [2**63+1, 2**64-1], [1, 2**63+1],
             [-2**63, 2**63], [True, False], [[1.25, 2], [3, 4]], [2**53+1]):
    compare(data)
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_cast_rules_and_invalid_events_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings
def capture(operation, mode):
    calls = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with np.errstate(invalid=mode, call=lambda *event: calls.append(event)):
            try:
                result = ('ok', operation().tobytes())
            except (ValueError, TypeError, FloatingPointError) as error:
                result = (type(error).__name__,)
        return result, [(w.category, str(w.message)) for w in caught], calls

for dt in ('float16', 'float32', 'float64'):
    for values in ([1.75, -2.25], [float('nan'), float('inf'), -float('inf')], []):
        src = np.array(values, dtype=dt)
        local = fnp.PyNdArray(src)
        for target in ('int8', 'uint32', 'int64', 'uint64'):
            for mode in ('ignore', 'warn', 'raise', 'call'):
                assert capture(lambda: local.astype(target), mode) == capture(lambda: src.astype(target), mode)
                assert capture(lambda: fnp.PyNdArray(src, dtype=target), mode) == capture(lambda: np.array(src, dtype=target), mode)
        for policy in ('safe', 'same_kind', 'no', 'equiv', 'unsafe'):
            assert capture(lambda: local.astype('int32', casting=policy), 'raise') == capture(lambda: src.astype('int32', casting=policy), 'raise')
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_complex_storage_and_logical_exports_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
class InterfaceOnly:
    def __init__(self, owner):
        self.owner = owner
    @property
    def __array_interface__(self):
        return self.owner.__array_interface__

for dtype, format in [('complex64', 'Zf'), ('complex128', 'Zd')]:
    seed = np.array([complex(-0.0, 0.0), 1.25-3.5j, 2+4j, -5-6j,
                     complex(0.0, -0.0), complex(float('inf'), -2.0)], dtype=dtype).reshape(2, 3)
    inputs = [seed, seed.T, seed[:, ::-1], seed[::-1, ::2], np.asfortranarray(seed),
              seed[0, 0], np.array(2-3j, dtype=dtype), np.empty((2, 0, 3), dtype=dtype)]
    for source in inputs:
        expected = np.array(source, copy=True, order='C')
        for result in [fnp.PyNdArray(source),
                       fnp.PyNdArray.from_bytes(expected.tobytes(), dtype=dtype, shape=expected.shape),
                       fnp.PyNdArray(expected.tobytes(), dtype=dtype, shape=expected.shape)]:
            assert result.shape == expected.shape, (dtype, expected.shape, result.shape)
            assert result.ndim == expected.ndim and result.size == expected.size
            assert result.itemsize == expected.itemsize and result.nbytes == expected.nbytes
            assert result.dtype.name == dtype
            assert result.dtype.alignment == expected.dtype.alignment
            assert result.tobytes() == expected.tobytes()
            reconstruct, arguments = result.__reduce__()
            restored = reconstruct(*arguments)
            assert restored.shape == expected.shape and restored.tobytes() == expected.tobytes()
            exported = memoryview(result)
            assert exported.format == format and exported.shape == expected.shape
            assert exported.readonly
            assert exported.tobytes() == expected.tobytes()
            view = np.asarray(result)
            interface = np.asarray(InterfaceOnly(result))
            assert view.shape == expected.shape and view.dtype == expected.dtype
            assert view.tobytes() == expected.tobytes()
            assert interface.tobytes() == expected.tobytes()
            assert view.__array_interface__['data'][0] == result.__array_interface__['data'][0]
            assert not view.flags.writeable
            listed = np.array(result.tolist(), dtype=dtype).reshape(expected.shape)
            assert listed.tobytes() == expected.tobytes(), (dtype, 'tolist', expected.shape)
            if expected.size == 1:
                scalar = result.item()
                assert isinstance(scalar, complex)
                assert np.asarray(scalar, dtype=dtype).tobytes() == expected.tobytes()
            exported.release()

for alias, dtype in [('F', 'complex64'), ('Zf', 'complex64'), ('D', 'complex128'), ('Zd', 'complex128')]:
    assert fnp.PyDType(alias).name == dtype
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_narrowing_casts_report_numpy_warning_modes_and_aggregate_flags() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import io
import warnings

def observe(run, mode):
    calls = []
    log = io.StringIO()
    previous = np.geterrcall()
    np.seterrcall(log if mode == 'log' else lambda name, mask: calls.append((name, mask)))
    try:
        with np.errstate(all=mode), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = run()
                outcome = (result.dtype.name, result.shape, result.tobytes())
            except Exception as error:
                outcome = (type(error), str(error))
        return outcome, [(w.category, str(w.message)) for w in caught], calls, log.getvalue()
    finally:
        np.seterrcall(previous)

sources = [
    np.array([[1e300, 1e-300, -1e300], [0.0, float('inf'), float('nan')]]),
    np.array([complex(1e300, 1e-300), complex(1e-300, 1e300), complex(1.0, -1e300)]),
    np.array([complex(1.0, 1e300), complex(-0.0, 1e-300)]),
    np.array([1e10, 1e-20, -0.0], dtype='float32'),
    np.array([complex(1e10, 1e-20), complex(1, 1e10)], dtype='complex64'),
    np.array([2**64-1, 2**63+1, 2**53+1], dtype='uint64'),
    np.array([np.finfo('float32').tiny, 2.0**-149, 2.0**-24]),
    np.array(1e-300),
    np.array([], dtype='float64').reshape(2, 0),
    np.array([], dtype='complex128').reshape(2, 0),
]
for source in sources:
    native = fnp.PyNdArray.from_bytes(source.tobytes(), dtype=source.dtype.name, shape=source.shape)
    before = native.tobytes()
    for target in ['float16', 'float32', 'float64', 'complex64', 'complex128', 'int32', 'bool']:
        for mode in ['ignore', 'warn', 'raise', 'call', 'log']:
            expected = observe(lambda: source.astype(target), mode)
            actual = observe(lambda: native.astype(target), mode)
            assert actual == expected, (source, target, mode, actual, expected)
            assert native.tobytes() == before

# A single cast raises both conditions; each callback receives the whole mask.
source = np.array([1e300, 1e-300])
native = fnp.PyNdArray(source)
assert observe(lambda: native.astype('float32'), 'call')[2] == [('overflow', 6), ('underflow', 6)]
with np.errstate(over='ignore', under='raise'):
    for array in [source, native]:
        try:
            array.astype('float32')
        except FloatingPointError as error:
            assert str(error) == 'underflow encountered in cast'
        else:
            raise AssertionError('underflow policy was not applied')

# ComplexWarning is independent of seterr and precedes the narrowing warning.
source = fnp.PyNdArray([complex(1e300, 1e-300)])
with np.errstate(all='raise'), warnings.catch_warnings():
    warnings.simplefilter('error', np.exceptions.ComplexWarning)
    try:
        source.astype('float32')
    except np.exceptions.ComplexWarning:
        pass
    else:
        raise AssertionError('ComplexWarning did not take precedence')
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_narrowing_constructors_distinguish_scalar_packing_and_array_casts() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings

def observe(run, mode):
    calls = []
    previous = np.geterrcall()
    np.seterrcall(lambda name, mask: calls.append((name, mask)))
    try:
        with np.errstate(all=mode), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = run()
                outcome = (result.dtype.name, result.shape, result.tobytes())
            except Exception as error:
                outcome = (type(error), str(error) if isinstance(error, FloatingPointError) else None)
        return outcome, [(w.category, str(w.message)) for w in caught], calls
    finally:
        np.seterrcall(previous)

data_cases = [
    1e300, 1e-300, [1e300, 1e300], [1e-300, 1e-300],
    [[1e300, 1e-300], [1e-300, -1e300]],
    np.array([1e300, 1e-300])[::-1],
    np.array([1e10, 1e-20], dtype='float32'),
    np.array([2**64-1, 2**53+1], dtype='uint64'),
    [2**63 + 2**39 + 1],
    [2**63 + 2**39 + 1, 0.0],
    [np.uint64(2**63 + 2**39 + 1), 0.0],
    [np.int64(2**62 + 2**38 + 1), 1.0],
    [np.float64(1e-300), np.float64(1e300)],
    [np.array(1e-300), np.array(1e300)],
    [complex(1e300, 1e-300), complex(1e-300, 1e300)],
    np.array([complex(1e300, 1e-300), complex(1e-300, 1e300)]),
    np.array([], dtype='complex128').reshape(2, 0),
]
for data in data_cases:
    for target in ['float16', 'float32', 'complex64']:
        for mode in ['warn', 'raise', 'call']:
            expected = observe(lambda: np.array(data, dtype=target), mode)
            actual = observe(lambda: fnp.PyNdArray(data, dtype=target), mode)
            assert actual == expected, (data, target, mode, actual, expected)

for data in [1e300, 1e-300, complex(1e300, 1e-300), complex(1e10, 1e-300),
             np.float64(1e-300), np.complex128(complex(1e-300, 1e300)),
             np.array([1e300, 1e-300]), np.array([1e-300]), [1e300, 1e-300]]:
    for target in ['float16', 'float32', 'complex64']:
        for shape in [(0,), (2,)]:
            for mode in ['warn', 'raise', 'call']:
                expected = observe(lambda: np.full(shape, data, dtype=target), mode)
                actual = observe(lambda: fnp.PyNdArray.full(shape, data, dtype=target), mode)
                assert actual == expected, (data, target, shape, mode, actual, expected)
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_narrowing_validates_shape_before_reporting_scalar_casts() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings

def observe(run, mode):
    calls = []
    previous = np.geterrcall()
    np.seterrcall(lambda name, mask: calls.append((name, mask)))
    try:
        with np.errstate(all=mode), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                run()
                error = None
            except Exception as exception:
                error = (type(exception), str(exception))
        return error, [(w.category, str(w.message)) for w in caught], calls
    finally:
        np.seterrcall(previous)

ragged = [
    [[1e300], [1e300, 0.0]],
    [[np.float64(1e-300)], [1.0, 2.0]],
    [[np.complex128(complex(1e300, 1e-300))], [1.0, 2.0]],
    [[np.float64(float('nan'))], [1.0, 2.0]],
]
for data in ragged:
    for target in ['float16', 'float32', 'complex64', 'int32']:
        for mode in ['warn', 'raise', 'call']:
            expected = observe(lambda: np.array(data, dtype=target), mode)
            actual = observe(lambda: fnp.PyNdArray(data, dtype=target), mode)
            assert expected[0][0] is ValueError, (target, mode, expected)
            assert actual[0][0] is ValueError, (target, mode, actual)
            assert actual[1:] == expected[1:] == ([], []), (target, mode, actual, expected)

# On a valid shape, the first scalar's overflow still precedes a later scalar
# conversion error. Raising must stop at overflow; warn/call report it first.
for target in ['float16', 'float32', 'complex64']:
    for mode in ['warn', 'raise', 'call']:
        expected = observe(lambda: np.array([1e300, 'bad'], dtype=target), mode)
        actual = observe(lambda: fnp.PyNdArray([1e300, 'bad'], dtype=target), mode)
        assert actual[1:] == expected[1:], (target, mode, actual, expected)
        if mode == 'raise':
            assert actual[0] == expected[0] == (FloatingPointError, 'overflow encountered in cast')
        else:
            assert expected[0][0] is ValueError
            assert actual[0][0] in (TypeError, ValueError)

class TracedFloat:
    def __init__(self, value):
        self.value = value
    def __float__(self):
        visits.append(self.value)
        return float(self.value)

for construct in [lambda data: np.array(data, dtype='float32'),
                  lambda data: fnp.PyNdArray(data, dtype='float32')]:
    visits = []
    result = construct([[TracedFloat(1), TracedFloat(2)], [TracedFloat(3), TracedFloat(4)]])
    assert result.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert visits == [1, 2, 3, 4]
    visits = []
    try:
        construct([[TracedFloat(1)], [TracedFloat(2), TracedFloat(3)]])
    except ValueError:
        pass
    else:
        raise AssertionError('ragged shape was accepted')
    assert visits == [], visits

# Discovery retains leaves from one-pass iterators for the conversion phase.
rows = (iter(row) for row in ((1.0, 2.0), (3.0, 4.0)))
assert fnp.PyNdArray(rows, dtype='float32').tolist() == [[1.0, 2.0], [3.0, 4.0]]
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_narrowing_casts_honor_python_warning_filters_without_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import sys
import warnings

source = fnp.PyNdArray([1e300, 1e-300])
module = sys.modules.pop('numpy')
try:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = source.astype('float32')
    assert [(w.category, str(w.message)) for w in caught] == [(RuntimeWarning, 'overflow encountered in cast')]
    assert result.tolist() == [float('inf'), 0.0]
    assert 'numpy' not in sys.modules
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        try:
            source.astype('float16')
        except RuntimeWarning as error:
            assert str(error) == 'overflow encountered in cast'
        else:
            raise AssertionError('standalone warnings-as-errors was not honored')
    assert source.tolist() == [1e300, 1e-300]
finally:
    sys.modules['numpy'] = module
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_complex_construction_casts_and_live_mutation_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings

for dtype in ['complex64', 'complex128']:
    for data in [1+2j, [[1+2j, 3], [4.5, complex(-0.0, -0.0)]],
                 [[], []], [None, '2-3j', b'4+5j'],
                 np.array([2**64-1, 2**63+1], dtype='uint64')]:
        result = fnp.PyNdArray(data, dtype=dtype)
        expected = np.array(data, dtype=dtype)
        assert result.shape == expected.shape
        assert result.tobytes() == expected.tobytes(), (dtype, data)
    for data in [1+2j, [1+2j, 3.5], [[1+2j], [3-4j]],
                 [np.complex64(1+2j), np.float32(3)],
                 [np.complex64(1+2j), np.int8(3)],
                 [np.complex64(1+2j), np.bool_(True)],
                 [np.complex64(1+2j), 3],
                 [np.float32(1.5), np.float32(2.5)],
                 [np.uint64(2**64-1), np.uint64(2**63+1)]]:
        result, expected = fnp.PyNdArray(data), np.array(data)
        assert result.dtype.name == expected.dtype.name
        assert result.shape == expected.shape and result.tobytes() == expected.tobytes()
    for shape in [(), (2, 3), (2, 0, 3)]:
        for name in ['zeros', 'ones']:
            result = getattr(fnp.PyNdArray, name)(shape, dtype=dtype)
            expected = getattr(np, name)(shape, dtype=dtype)
            assert result.shape == expected.shape and result.tobytes() == expected.tobytes()
        result = fnp.PyNdArray.full(shape, 2-3j, dtype=dtype)
        expected = np.full(shape, 2-3j, dtype=dtype)
        assert result.shape == expected.shape and result.tobytes() == expected.tobytes()
    for name in ['zeros', 'ones']:
        try:
            getattr(fnp.PyNdArray, name)((2**62,), dtype=dtype)
        except (ValueError, MemoryError, OverflowError):
            pass
        else:
            raise AssertionError(('unrepresentable complex allocation accepted', dtype, name))

    expected = np.array([[1+2j, 3-4j], [5+6j, 7-8j]], dtype=dtype)
    result = fnp.PyNdArray(expected)
    buffer = memoryview(result)
    numpy_view = np.asarray(result)
    address = result.__array_interface__['data'][0]
    for value in [3+4j, complex(-0.0, -0.0), 17, np.complex64(2-7j), '3+8j', None]:
        result[-1, 0] = value
        expected[-1, 0] = value
        assert result.__array_interface__['data'][0] == address
        assert buffer.tobytes() == expected.tobytes()
        assert numpy_view.tobytes() == expected.tobytes()
        assert result.tobytes() == expected.tobytes()
    before = result.tobytes()
    for invalid in [object(), 'bad-complex']:
        try:
            result[0, 0] = invalid
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(('accepted invalid complex', invalid))
        assert result.tobytes() == before and buffer.tobytes() == before

    for target in ['complex64', 'complex128', 'float32', 'float64', 'bool', 'int64']:
        with warnings.catch_warnings(record=True) as expected_warnings, np.errstate(invalid='ignore'):
            warnings.simplefilter('always')
            cast = expected.astype(target)
        with warnings.catch_warnings(record=True) as actual_warnings, np.errstate(invalid='ignore'):
            warnings.simplefilter('always')
            got = result.astype(target)
        assert got.shape == cast.shape and got.dtype.name == cast.dtype.name
        assert got.tobytes() == cast.tobytes()
        assert [(w.category, str(w.message)) for w in actual_warnings] == [(w.category, str(w.message)) for w in expected_warnings]
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        try:
            result.astype('float64')
        except np.exceptions.ComplexWarning:
            pass
        else:
            raise AssertionError('ComplexWarning filter was not honored')
    assert result.tobytes() == before
    buffer.release()

for fill, target in [(1+2j, 'float64'), (1+2j, 'int64'), (1+2j, 'bool'),
                     (257.5, 'int8'), (np.int64(257), 'int8'),
                     (np.array(257), 'int8'), ([257], 'int8'),
                     (2**100, 'float64'), (2**100, 'complex128')]:
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter('always')
        expected = np.full((2,), fill, dtype=target)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter('always')
        result = fnp.PyNdArray.full((2,), fill, dtype=target)
    assert result.shape == expected.shape and result.dtype.name == expected.dtype.name
    assert result.tobytes() == expected.tobytes()
    assert [(w.category, str(w.message)) for w in actual_warnings] == [(w.category, str(w.message)) for w in expected_warnings]

for fill, target in [(257, 'int8'), (257, 'uint8'), (-1, 'uint8')]:
    for full in [np.full, fnp.PyNdArray.full]:
        try:
            full((2,), fill, dtype=target)
        except OverflowError:
            pass
        else:
            raise AssertionError(('Python integer range check missing', fill, target))
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_complex_transforms_arithmetic_and_reductions_use_logical_axes() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
def compare(result, expected, exact=False):
    actual = np.asarray(result)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    if hasattr(result, 'dtype'):
        assert result.dtype.name == expected.dtype.name, (result.dtype.name, expected.dtype.name)
    if exact:
        assert actual.tobytes() == expected.tobytes()
    else:
        np.testing.assert_allclose(actual, expected, rtol=8*np.finfo(expected.real.dtype).eps, atol=0, equal_nan=True)

for dtype in ['complex64', 'complex128']:
    source = np.array([[1+2j, 3-4j, 5+0j], [-2+1j, 0.5-0.25j, 2+3j]], dtype=dtype)
    a = fnp.PyNdArray(source)
    assert len(a) == len(source)
    compare(a[1], source[1], exact=True)
    assert a[-1, -2] == complex(source[-1, -2])
    for key in [slice(None), slice(None, None, -1), slice(0, 2, 2), slice(1, 0, -1), slice(0, 0)]:
        compare(a[key], source[key], exact=True)
    compare(a.reshape(3, 2), source.reshape(3, 2), exact=True)
    compare(a.T, source.T, exact=True)
    compare(a.flatten(), source.flatten(), exact=True)
    compare(a.expand_dims(0).squeeze(0), source[None].squeeze(0), exact=True)
    compare(a.conj(), source.conj(), exact=True)
    compare(-a, -source, exact=True)
    compare(abs(a), abs(source))
    b = fnp.PyNdArray(np.ones((1, 3), dtype=dtype)*(2-1j))
    expected_b = np.asarray(b)
    compare(a+b, source+expected_b)
    compare(a*b, source*expected_b)
    compare(a@a.T, source@source.T)
    compare(np.sqrt(a), np.sqrt(source))
    for axis in [None, 0, 1, -1, (0, 1), ()]:
        for name in ['sum', 'prod', 'mean', 'var', 'std', 'min', 'max']:
            compare(getattr(a, name)(axis=axis), getattr(source, name)(axis=axis))
            compare(getattr(a, name)(axis=axis, keepdims=True), getattr(source, name)(axis=axis, keepdims=True))
    compare(a.sum(axis=1, initial=1+2j), source.sum(axis=1, initial=1+2j))
    compare(a.cumsum(axis=1), source.cumsum(axis=1))
    compare(a.cumprod(axis=0), source.cumprod(axis=0))
    scalar = fnp.PyNdArray(2-3j, dtype=dtype)
    assert scalar.ndim == 0 and scalar.shape == () and scalar.size == 1
    assert scalar[()] == 2-3j and scalar.sum() == 2-3j
    scalar[()] = -4+5j
    assert scalar.item() == -4+5j
    try:
        len(scalar)
    except TypeError:
        pass
    else:
        raise AssertionError('complex scalar unexpectedly has a length')
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}
