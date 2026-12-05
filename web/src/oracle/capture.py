"""NumPy's own answers, captured for the website's figures.

Every figure on the home page that says "NumPy's answer" reads it from the JSON this
script prints. The page computes FrankenNumPy's answer live, in the browser, from
the same inputs, and compares the two.

Run it with the oracle the project's CI pins (Linux x86-64, `numpy<2.5`), standard
library and NumPy only, writing nothing but stdout:

    ssh <linux-x86_64-host> python3 - < web/src/oracle/capture.py > web/src/oracle/numpy.json
"""

import inspect
import io
import json
import platform
import struct
import sys
import zipfile

import numpy as np

SEEDS = [0, 1, 42, 1234, 12345, 2026]
DRAWS = 12
BITGENS = ["PCG64DXSM", "PCG64", "MT19937", "Philox", "SFC64"]
# name -> (call, kind); parameters match the defaults in web/engine/src/main.rs
DISTS = {
    "random": (lambda g, n: g.random(n), "float64"),
    "standard_normal": (lambda g, n: g.standard_normal(n), "float64"),
    "standard_exponential": (lambda g, n: g.standard_exponential(n), "float64"),
    "normal": (lambda g, n: g.normal(0.0, 1.0, n), "float64"),
    "uniform": (lambda g, n: g.uniform(0.0, 1.0, n), "float64"),
    "exponential": (lambda g, n: g.exponential(1.0, n), "float64"),
    "gamma": (lambda g, n: g.gamma(2.0, 1.0, n), "float64"),
    "beta": (lambda g, n: g.beta(2.0, 5.0, n), "float64"),
    "standard_t": (lambda g, n: g.standard_t(3.0, n), "float64"),
    "vonmises": (lambda g, n: g.vonmises(0.0, 4.0, n), "float64"),
    "laplace": (lambda g, n: g.laplace(0.0, 1.0, n), "float64"),
    "integers": (lambda g, n: g.integers(0, 100, n), "int64"),
    "binomial": (lambda g, n: g.binomial(10, 0.5, n), "int64"),
    "poisson": (lambda g, n: g.poisson(4.0, n), "int64"),
    "geometric": (lambda g, n: g.geometric(0.25, n), "int64"),
    "hypergeometric": (lambda g, n: g.hypergeometric(20, 30, 10, n), "int64"),
    "permutation": (lambda g, n: g.permutation(n), "int64"),
}


def f64_hex(x):
    return format(struct.unpack("<Q", struct.pack("<d", float(x)))[0], "016x")


def encode(values, kind):
    if kind == "float64":
        return [f64_hex(v) for v in values]
    return [str(int(v)) for v in values]


def rng():
    out = {}
    for name in BITGENS:
        cls = getattr(np.random, name)
        for seed in SEEDS:
            key = f"{name}/{seed}"
            series = {"raw": [format(int(v), "016x") for v in cls(seed).random_raw(DRAWS)]}
            for dist, (call, kind) in DISTS.items():
                series[dist] = encode(call(np.random.Generator(cls(seed)), DRAWS), kind)
            out[key] = series
    return out


NUMERIC = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
           "float16", "float32", "float64", "complex64", "complex128"]


def promotion():
    return [[np.result_type(np.dtype(a), np.dtype(b)).name for b in NUMERIC] for a in NUMERIC]


def kind_of(obj):
    if isinstance(obj, np.ufunc):
        return "ufunc"
    if inspect.ismodule(obj):
        return "module"
    if isinstance(obj, type):
        if issubclass(obj, np.generic):
            return "scalar"
        if issubclass(obj, BaseException):
            return "exception"
        return "class"
    if callable(obj):
        return "function"
    if isinstance(obj, (bool, int, float)) or obj is None:
        return "constant"
    return "object"


def surface():
    names = sorted(np.__all__)
    return [{"name": n, "kind": kind_of(getattr(np, n))} for n in names]


SAVE_DTYPES = ["<f8", "<f4", "<f2", ">f8", "<c16", "<c8", "<i8", "<i4", "<i2", "|i1",
               ">i4", "<u8", "<u4", "<u2", "|u1", "|b1"]
SAVE_SHAPES = [[8], [2, 4], [2, 2, 2]]


def save_values(descr):
    kind = np.dtype(descr).kind
    if kind in "fc":
        return [0.5, -1.25, 2.0, 3.75, -4.5, 5.0, 6.125, -7.0]
    if kind == "i":
        return [0, -1, 2, -3, 5, -8, 13, -21]
    if kind == "b":
        return [0, 1, 1, 0, 1, 0, 0, 1]
    return [0, 1, 2, 3, 5, 8, 13, 21]


def npy_saves():
    cases = []
    for descr in SAVE_DTYPES:
        values = save_values(descr)
        for shape in SAVE_SHAPES:
            for fortran in ([False, True] if len(shape) > 1 else [False]):
                a = np.array(values, dtype=np.float64).astype(np.dtype(descr)).reshape(shape)
                if fortran:
                    a = np.asfortranarray(a)
                buf = io.BytesIO()
                np.save(buf, a)
                cases.append({"descr": descr, "shape": shape, "fortran": fortran,
                              "values": values, "hex": buf.getvalue().hex()})
    return cases


def npy(header: str, payload: bytes, version=(1, 0)) -> bytes:
    """A .npy file with exactly this header text, then the spaces and newline that bring the
    data to a 64-byte boundary. The 1 to 64 spaces follow numpy.lib.format's own rule; unlike
    numpy.save, no spare room is left for the shape to grow."""
    head = header.encode("latin1")
    prefix = 6 + 2 + (2 if version == (1, 0) else 4)
    pad = 64 - (prefix + len(head) + 1) % 64
    head = head + b" " * pad + b"\n"
    size = struct.pack("<H", len(head)) if version == (1, 0) else struct.pack("<I", len(head))
    return b"\x93NUMPY" + bytes(version) + size + head + payload


def zip_claiming(members: int) -> bytes:
    """An empty ZIP whose end-of-central-directory record claims `members` entries."""
    return struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, min(members, 0xFFFF), min(members, 0xFFFF), 0, 0, 0)


def zip_with_declared_size(declared: int) -> bytes:
    """A one-member .npz whose headers declare `declared` uncompressed bytes for a tiny member."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        member = io.BytesIO()
        np.save(member, np.arange(4.0))
        # A fixed timestamp, so that every capture writes the same bytes.
        z.writestr(zipfile.ZipInfo("a.npy", date_time=(2026, 1, 1, 0, 0, 0)), member.getvalue())
    data = bytearray(buf.getvalue())
    # Rewrite the uncompressed-size field of the local header (offset 22) and of the
    # central directory entry (offset 24 from its signature).
    struct.pack_into("<I", data, 22, declared)
    cd = data.find(b"PK\x01\x02")
    struct.pack_into("<I", data, cd + 24, declared)
    return bytes(data)


def hostile():
    ok = io.BytesIO()
    np.save(ok, np.arange(6.0).reshape(2, 3))
    obj = io.BytesIO()
    np.save(obj, np.array([1, "two", 3.0], dtype=object), allow_pickle=True)
    files = {
        "valid": ok.getvalue(),
        "header_bomb": b"\x93NUMPY\x02\x00" + struct.pack("<I", 200_000_000) + b"{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }\n" + b"\x00" * 16,
        # Each dimension fits in 32 bits; their product does not fit in 64.
        "size_overflow": npy("{'descr': '<f8', 'fortran_order': False, 'shape': (4294967295, 4294967295, 4294967295), }", b"\x00" * 16),
        "negative_dim": npy("{'descr': '<f8', 'fortran_order': False, 'shape': (-1, 2), }", b"\x00" * 16),
        "truncated": npy("{'descr': '<f8', 'fortran_order': False, 'shape': (1000000,), }", b"\x00" * 16),
        "pickle": obj.getvalue(),
        "future_version": npy("{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }", b"\x00" * 16, version=(9, 0)),
        "bad_descr": npy("{'descr': '<q16', 'fortran_order': False, 'shape': (2,), }", b"\x00" * 32),
        "npz_members": zip_claiming(65_535),
        "npz_declared_3gib": zip_with_declared_size(3 * 1024 ** 3),
    }
    out = {}
    for name, data in files.items():
        try:
            loaded = np.load(io.BytesIO(data), allow_pickle=False)
            if hasattr(loaded, "files"):
                for member in loaded.files:
                    loaded[member]
                outcome = {"loaded": True, "summary": f"NpzFile with {len(loaded.files)} member(s)"}
            else:
                outcome = {"loaded": True, "summary": f"array of shape {loaded.shape}, dtype {loaded.dtype}"}
        except BaseException as e:  # noqa: BLE001 - recording NumPy's outcome, whatever it is
            outcome = {"loaded": False, "exception": type(e).__name__, "message": str(e)[:300]}
        out[name] = {"hex": data.hex(), "numpy": outcome}
    return out


def broadcast_messages():
    cases = [[[3, 4], [3, 5]], [[2, 1, 4], [3, 1], [5]], [[8, 1, 6, 1], [7, 1, 5]]]
    out = []
    for shapes in cases:
        arrays = [np.zeros(s) for s in shapes]
        try:
            np.broadcast(*arrays)
            text = None
        except ValueError as e:
            text = str(e)
        try:
            res = list(np.broadcast_shapes(*[tuple(s) for s in shapes]))
        except ValueError:
            res = None
        out.append({"shapes": shapes, "shape": res, "message": text})
    return out


# The linear-algebra figure's preset matrices, each with a right-hand side for solve.
LINALG = [
    ("Stretch", [[2.0, 0.0], [0.0, 0.5]], [1.0, 1.0]),
    ("Shear", [[1.0, 1.2], [0.0, 1.0]], [1.0, 2.0]),
    ("Rotate and scale", [[1.2, -0.9], [0.9, 1.2]], [1.0, 0.0]),
    ("Symmetric", [[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]),
    ("Nearly singular", [[1.0, 2.0], [0.5, 1.0001]], [3.0, 1.5]),
    ("Reflection", [[0.0, 1.0], [1.0, 0.0]], [2.0, -1.0]),
]


def hexes(a):
    return [f64_hex(float(x)) for x in np.asarray(a, dtype=np.float64).ravel()]


def linalg():
    out = []
    for name, m, b in LINALG:
        a = np.array(m, dtype=np.float64)
        u, s, vt = np.linalg.svd(a)
        w = np.linalg.eigvals(a)
        try:
            inv = hexes(np.linalg.inv(a))
        except np.linalg.LinAlgError:
            inv = None
        out.append({
            "name": name,
            "matrix": m,
            "b": b,
            "det": f64_hex(float(np.linalg.det(a))),
            "inv": inv,
            "s": hexes(s),
            "u": hexes(u),
            "vt": hexes(vt),
            "eig": [[f64_hex(float(z.real)), f64_hex(float(z.imag))] for z in np.sort_complex(w.astype(np.complex128))],
            "solve": hexes(np.linalg.solve(a, np.array(b, dtype=np.float64))),
        })
    return out


def fft_signals():
    """The spectrum figure's preset signals, built here so their bits are fixed, with numpy.fft.rfft of each."""
    t = np.arange(512, dtype=np.float64)
    noise = np.random.Generator(np.random.PCG64DXSM(12345)).standard_normal(512)
    signals = [
        ("Two tones", np.sin(2 * np.pi * 10 * t / 512) + 0.5 * np.sin(2 * np.pi * 40 * t / 512)),
        ("Square wave", np.sign(np.sin(2 * np.pi * 6 * t / 512 + 0.1))),
        ("Chirp", np.sin(2 * np.pi * (4 + 30 * t / 512) * t / 512)),
        ("Tone in noise", np.sin(2 * np.pi * 24 * t / 512) + 0.8 * noise),
    ]
    out = []
    for name, x in signals:
        spec = np.fft.rfft(x)
        out.append({"name": name, "signal": hexes(x), "re": hexes(spec.real), "im": hexes(spec.imag)})
    return out


# The histogram figure: a million draws from PCG64DXSM(12345), binned by numpy.histogram.
HIST_N = 1_000_000
HIST = [
    ("standard_normal", 60, (-4.0, 4.0)),
    ("exponential", 60, (0.0, 8.0)),
    ("gamma", 60, (0.0, 12.0)),
    ("beta", 60, (0.0, 1.0)),
    ("standard_t", 60, (-6.0, 6.0)),
    ("binomial", 11, (-0.5, 10.5)),
    ("poisson", 16, (-0.5, 15.5)),
]


def histograms():
    out = []
    for dist, bins, rng_ in HIST:
        g = np.random.Generator(np.random.PCG64DXSM(12345))
        x = DISTS[dist][0](g, HIST_N)
        counts, _ = np.histogram(x, bins=bins, range=rng_)
        out.append({"dist": dist, "n": HIST_N, "bins": bins, "range": list(rng_), "counts": counts.tolist(),
                    "mean": f64_hex(float(np.mean(x))), "std": f64_hex(float(np.std(x)))})
    return out


print(json.dumps({
    "captured_with": {
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
    },
    "surface": surface(),
    "promotion": {"dtypes": NUMERIC, "table": promotion()},
    "rng": {"seeds": SEEDS, "draws": DRAWS, "bitgens": BITGENS, "dists": {k: v[1] for k, v in DISTS.items()}, "series": rng()},
    "npy_save": npy_saves(),
    "hostile": hostile(),
    "broadcast": broadcast_messages(),
    "linalg": linalg(),
    "fft": fft_signals(),
    "hist": histograms(),
}, separators=(",", ":")))
