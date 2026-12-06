"""NumPy's own answers, captured for the website's figures.

Every figure on the home page that says "NumPy's answer" reads it from the JSON this
script prints. The page computes FrankenNumPy's answer live, in the browser, from
the same inputs, and compares the two.

Run it with the oracle the project's CI pins (Linux x86-64, `numpy<2.5`), standard
library and NumPy only, writing nothing but stdout:

    ssh <linux-x86_64-host> python3 - < web/src/oracle/capture.py > web/src/oracle/numpy.json

It reads no files: the real data some answers need is written into this script. The penguins
table (PENGUINS) is samples.py's penguins.npy as text, each value the shortest decimal that
reads back to the same float64; APOLLO_FRAMES is four 256-sample frames of samples.py's
apollo11-eagle.npy, as base64 of their little-endian int16 bytes. The output carries the
SHA-256 of both, so a check can match them with the sample files byte for byte.
"""

import base64
import hashlib
import inspect
import io
import json
import math
import platform
import struct
import sys
import warnings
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


# The fingerprint figure: a million draws per bit generator and method from one seed, as the
# engine's `fingerprint` op lays them out, and the SHA-256 of its picture of them.
FP_SEED = 12345
FP_N = 1_000_000
FP_THUMB = 500


def fingerprint_picture(x):
    """The engine's `fingerprint` picture, byte for byte: the draws row by row on a side x side
    square (side = ceil(sqrt(n)), unfilled cells 0), each draw's byte
    min(255, floor((x - lo) / (hi - lo) * 256)) with lo and hi the least and greatest draw (0 when
    they are equal), then the FP_THUMB x FP_THUMB cells at rows and columns floor(i * side / FP_THUMB)."""
    v = np.asarray(x, dtype=np.float64)
    lo, hi = v.min(), v.max()
    side = math.isqrt(len(v) - 1) + 1
    cells = np.zeros(side * side, dtype=np.uint8)
    if hi > lo:
        cells[:len(v)] = np.minimum(np.floor((v - lo) / (hi - lo) * 256.0), 255.0).astype(np.uint8)
    at = np.arange(FP_THUMB) * side // FP_THUMB
    return cells.reshape(side, side)[np.ix_(at, at)]


def fingerprints():
    out = {}
    for name in BITGENS:
        cls = getattr(np.random, name)
        for dist, (call, kind) in DISTS.items():
            x = call(np.random.Generator(cls(FP_SEED)), FP_N)
            stored = np.ascontiguousarray(x, dtype="<f8" if kind == "float64" else "<i8")
            out[f"{name}/{dist}"] = {
                "sha256": hashlib.sha256(stored.tobytes()).hexdigest(),
                "thumb_sha256": hashlib.sha256(fingerprint_picture(x).tobytes()).hexdigest(),
            }
    return {"seed": FP_SEED, "n": FP_N, "thumb": FP_THUMB, "hashes": out}


# The penguins figure: samples.py's penguins.npy (Palmer penguins, CC0), 342 rows of
# bill length (mm), bill depth (mm), flipper length (mm) and body mass (g).
PENGUINS_COLUMNS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
PENGUINS = """
39.1,18.7,181,3750 39.5,17.4,186,3800 40.3,18,195,3250 36.7,19.3,193,3450 39.3,20.6,190,3650 38.9,17.8,181,3625
39.2,19.6,195,4675 34.1,18.1,193,3475 42,20.2,190,4250 37.8,17.1,186,3300 37.8,17.3,180,3700 41.1,17.6,182,3200
38.6,21.2,191,3800 34.6,21.1,198,4400 36.6,17.8,185,3700 38.7,19,195,3450 42.5,20.7,197,4500 34.4,18.4,184,3325
46,21.5,194,4200 37.8,18.3,174,3400 37.7,18.7,180,3600 35.9,19.2,189,3800 38.2,18.1,185,3950 38.8,17.2,180,3800
35.3,18.9,187,3800 40.6,18.6,183,3550 40.5,17.9,187,3200 37.9,18.6,172,3150 40.5,18.9,180,3950 39.5,16.7,178,3250
37.2,18.1,178,3900 39.5,17.8,188,3300 40.9,18.9,184,3900 36.4,17,195,3325 39.2,21.1,196,4150 38.8,20,190,3950
42.2,18.5,180,3550 37.6,19.3,181,3300 39.8,19.1,184,4650 36.5,18,182,3150 40.8,18.4,195,3900 36,18.5,186,3100
44.1,19.7,196,4400 37,16.9,185,3000 39.6,18.8,190,4600 41.1,19,182,3425 37.5,18.9,179,2975 36,17.9,190,3450
42.3,21.2,191,4150 39.6,17.7,186,3500 40.1,18.9,188,4300 35,17.9,190,3450 42,19.5,200,4050 34.5,18.1,187,2900
41.4,18.6,191,3700 39,17.5,186,3550 40.6,18.8,193,3800 36.5,16.6,181,2850 37.6,19.1,194,3750 35.7,16.9,185,3150
41.3,21.1,195,4400 37.6,17,185,3600 41.1,18.2,192,4050 36.4,17.1,184,2850 41.6,18,192,3950 35.5,16.2,195,3350
41.1,19.1,188,4100 35.9,16.6,190,3050 41.8,19.4,198,4450 33.5,19,190,3600 39.7,18.4,190,3900 39.6,17.2,196,3550
45.8,18.9,197,4150 35.5,17.5,190,3700 42.8,18.5,195,4250 40.9,16.8,191,3700 37.2,19.4,184,3900 36.2,16.1,187,3550
42.1,19.1,195,4000 34.6,17.2,189,3200 42.9,17.6,196,4700 36.7,18.8,187,3800 35.1,19.4,193,4200 37.3,17.8,191,3350
41.3,20.3,194,3550 36.3,19.5,190,3800 36.9,18.6,189,3500 38.3,19.2,189,3950 38.9,18.8,190,3600 35.7,18,202,3550
41.1,18.1,205,4300 34,17.1,185,3400 39.6,18.1,186,4450 36.2,17.3,187,3300 40.8,18.9,208,4300 38.1,18.6,190,3700
40.3,18.5,196,4350 33.1,16.1,178,2900 43.2,18.5,192,4100 35,17.9,192,3725 41,20,203,4725 37.7,16,183,3075
37.8,20,190,4250 37.9,18.6,193,2925 39.7,18.9,184,3550 38.6,17.2,199,3750 38.2,20,190,3900 38.1,17,181,3175
43.2,19,197,4775 38.1,16.5,198,3825 45.6,20.3,191,4600 39.7,17.7,193,3200 42.2,19.5,197,4275 39.6,20.7,191,3900
42.7,18.3,196,4075 38.6,17,188,2900 37.3,20.5,199,3775 35.7,17,189,3350 41.1,18.6,189,3325 36.2,17.2,187,3150
37.7,19.8,198,3500 40.2,17,176,3450 41.4,18.5,202,3875 35.2,15.9,186,3050 40.6,19,199,4000 38.8,17.6,191,3275
41.5,18.3,195,4300 39,17.1,191,3050 44.1,18,210,4000 38.5,17.9,190,3325 43.1,19.2,197,3500 36.8,18.5,193,3500
37.5,18.5,199,4475 38.1,17.6,187,3425 41.1,17.5,190,3900 35.6,17.5,191,3175 40.2,20.1,200,3975 37,16.5,185,3400
39.7,17.9,193,4250 40.2,17.1,193,3400 40.6,17.2,187,3475 32.1,15.5,188,3050 40.7,17,190,3725 37.3,16.8,192,3000
39,18.7,185,3650 39.2,18.6,190,4250 36.6,18.4,184,3475 36,17.8,195,3450 37.8,18.1,193,3750 36,17.1,187,3700
41.5,18.5,201,4000 46.1,13.2,211,4500 50,16.3,230,5700 48.7,14.1,210,4450 50,15.2,218,5700 47.6,14.5,215,5400
46.5,13.5,210,4550 45.4,14.6,211,4800 46.7,15.3,219,5200 43.3,13.4,209,4400 46.8,15.4,215,5150 40.9,13.7,214,4650
49,16.1,216,5550 45.5,13.7,214,4650 48.4,14.6,213,5850 45.8,14.6,210,4200 49.3,15.7,217,5850 42,13.5,210,4150
49.2,15.2,221,6300 46.2,14.5,209,4800 48.7,15.1,222,5350 50.2,14.3,218,5700 45.1,14.5,215,5000 46.5,14.5,213,4400
46.3,15.8,215,5050 42.9,13.1,215,5000 46.1,15.1,215,5100 44.5,14.3,216,4100 47.8,15,215,5650 48.2,14.3,210,4600
50,15.3,220,5550 47.3,15.3,222,5250 42.8,14.2,209,4700 45.1,14.5,207,5050 59.6,17,230,6050 49.1,14.8,220,5150
48.4,16.3,220,5400 42.6,13.7,213,4950 44.4,17.3,219,5250 44,13.6,208,4350 48.7,15.7,208,5350 42.7,13.7,208,3950
49.6,16,225,5700 45.3,13.7,210,4300 49.6,15,216,4750 50.5,15.9,222,5550 43.6,13.9,217,4900 45.5,13.9,210,4200
50.5,15.9,225,5400 44.9,13.3,213,5100 45.2,15.8,215,5300 46.6,14.2,210,4850 48.5,14.1,220,5300 45.1,14.4,210,4400
50.1,15,225,5000 46.5,14.4,217,4900 45,15.4,220,5050 43.8,13.9,208,4300 45.5,15,220,5000 43.2,14.5,208,4450
50.4,15.3,224,5550 45.3,13.8,208,4200 46.2,14.9,221,5300 45.7,13.9,214,4400 54.3,15.7,231,5650 45.8,14.2,219,4700
49.8,16.8,230,5700 46.2,14.4,214,4650 49.5,16.2,229,5800 43.5,14.2,220,4700 50.7,15,223,5550 47.7,15,216,4750
46.4,15.6,221,5000 48.2,15.6,221,5100 46.5,14.8,217,5200 46.4,15,216,4700 48.6,16,230,5800 47.5,14.2,209,4600
51.1,16.3,220,6000 45.2,13.8,215,4750 45.2,16.4,223,5950 49.1,14.5,212,4625 52.5,15.6,221,5450 47.4,14.6,212,4725
50,15.9,224,5350 44.9,13.8,212,4750 50.8,17.3,228,5600 43.4,14.4,218,4600 51.3,14.2,218,5300 47.5,14,212,4875
52.1,17,230,5550 47.5,15,218,4950 52.2,17.1,228,5400 45.5,14.5,212,4750 49.5,16.1,224,5650 44.5,14.7,214,4850
50.8,15.7,226,5200 49.4,15.8,216,4925 46.9,14.6,222,4875 48.4,14.4,203,4625 51.1,16.5,225,5250 48.5,15,219,4850
55.9,17,228,5600 47.2,15.5,215,4975 49.1,15,228,5500 47.3,13.8,216,4725 46.8,16.1,215,5500 41.7,14.7,210,4700
53.4,15.8,219,5500 43.3,14,208,4575 48.1,15.1,209,5500 50.5,15.2,216,5000 49.8,15.9,229,5950 43.5,15.2,213,4650
51.5,16.3,230,5500 46.2,14.1,217,4375 55.1,16,230,5850 44.5,15.7,217,4875 48.8,16.2,222,6000 47.2,13.7,214,4925
46.8,14.3,215,4850 50.4,15.7,222,5750 45.2,14.8,212,5200 49.9,16.1,213,5400 46.5,17.9,192,3500 50,19.5,196,3900
51.3,19.2,193,3650 45.4,18.7,188,3525 52.7,19.8,197,3725 45.2,17.8,198,3950 46.1,18.2,178,3250 51.3,18.2,197,3750
46,18.9,195,4150 51.3,19.9,198,3700 46.6,17.8,193,3800 51.7,20.3,194,3775 47,17.3,185,3700 52,18.1,201,4050
45.9,17.1,190,3575 50.5,19.6,201,4050 50.3,20,197,3300 58,17.8,181,3700 46.4,18.6,190,3450 49.2,18.2,195,4400
42.4,17.3,181,3600 48.5,17.5,191,3400 43.2,16.6,187,2900 50.6,19.4,193,3800 46.7,17.9,195,3300 52,19,197,4150
50.5,18.4,200,3400 49.5,19,200,3800 46.4,17.8,191,3700 52.8,20,205,4550 40.9,16.6,187,3200 54.2,20.8,201,4300
42.5,16.7,187,3350 51,18.8,203,4100 49.7,18.6,195,3600 47.5,16.8,199,3900 47.6,18.3,195,3850 52,20.7,210,4800
46.9,16.6,192,2700 53.5,19.9,205,4500 49,19.5,210,3950 46.2,17.5,187,3650 50.9,19.1,196,3550 45.5,17,196,3500
50.9,17.9,196,3675 50.8,18.5,201,4450 50.1,17.9,190,3400 49,19.6,212,4300 51.5,18.7,187,3250 49.8,17.3,198,3675
48.1,16.4,199,3325 51.4,19,201,3950 45.7,17.3,193,3600 50.7,19.7,203,4050 42.5,17.3,187,3350 52.2,18.8,197,3450
45.2,16.6,191,3250 49.3,19.9,203,4050 50.2,18.8,202,3800 45.6,19.4,194,3525 51.9,19.5,206,3950 46.8,16.5,189,3650
45.7,17,195,3650 55.8,19.8,207,4000 43.5,18.1,202,3400 49.6,18.2,193,3775 50.8,19,210,4100 50.2,18.7,198,3775
"""
# Which columns each PCA capture uses: all four, then three subsets.
PCA_MASKS = [
    [True, True, True, True],
    [True, True, False, False],
    [False, True, True, True],
    [True, False, True, False],
]


def penguins_table():
    return np.array([[float(c) for c in row.split(",")] for row in PENGUINS.split()], dtype=np.float64)


def pca():
    """The engine's `pca` op in NumPy: each selected column standardized with its mean and its
    std (ddof=1), numpy.cov of the result with the columns as variables, numpy.linalg.eigh, the
    components in descending order of eigenvalue with each eigenvector's largest entry by
    magnitude (the first of equals) made positive, and the points projected on the first two."""
    x = penguins_table()
    out = {"columns": PENGUINS_COLUMNS, "n": len(x), "k": x.shape[1],
           "table_sha256": hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest(), "masks": []}
    for mask in PCA_MASKS:
        sub = x[:, [j for j, keep in enumerate(mask) if keep]]
        mean = sub.mean(axis=0)
        std = sub.std(axis=0, ddof=1)
        z = (sub - mean) / std
        cov = np.cov(z, rowvar=False)
        w, v = np.linalg.eigh(cov)
        w = w[::-1].copy()
        v = v[:, ::-1].copy()
        for j in range(v.shape[1]):
            if v[np.argmax(np.abs(v[:, j])), j] < 0:
                v[:, j] = -v[:, j]
        entry = {"mask": mask, "mean": hexes(mean), "std": hexes(std), "cov": hexes(cov),
                 "values": hexes(w), "vectors": [hexes(v[:, j]) for j in range(v.shape[1])]}
        if all(mask):
            points = z @ v[:, :2]
            entry["pc1"] = hexes(points[:, 0])
            entry["pc2"] = hexes(points[:, 1])
        out["masks"].append(entry)
    return out


# The spectrogram figure: four frames of samples.py's apollo11-eagle.npy (NASA, public domain),
# frame f being samples f * STFT_HOP to f * STFT_HOP + STFT_WINDOW, as the engine's `stft` op cuts them.
STFT_WINDOW = 256
STFT_HOP = 64
STFT_FRAMES = [40, 70, 100, 130]
APOLLO_FRAMES = """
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
"""


def stft():
    """numpy.abs(numpy.fft.rfft(frame * numpy.hanning(STFT_WINDOW))) for each frame, the frame's
    int16 samples taken as float64, as the engine's `stft` op computes each frame's magnitudes."""
    raw = base64.b64decode("".join(APOLLO_FRAMES.split()))
    frames = np.frombuffer(raw, dtype="<i2").reshape(len(STFT_FRAMES), STFT_WINDOW)
    window = np.hanning(STFT_WINDOW)
    out = []
    for index, samples in zip(STFT_FRAMES, frames):
        mags = np.abs(np.fft.rfft(samples.astype(np.float64) * window))
        out.append({"index": index, "start": index * STFT_HOP,
                    "samples_sha256": hashlib.sha256(samples.tobytes()).hexdigest(), "mags": hexes(mags)})
    return {"sample": "apollo11-eagle.npy", "window": STFT_WINDOW, "hop": STFT_HOP,
            "hann": "numpy.hanning(window)", "frames": out}


# The playground's presets: each the engine's `binary` request, with the NumPy expression it
# stands for. An operand is {shape, dtype, generator, value}: ones, zeros, full (with value), or
# arange(count, dtype=dtype).reshape(shape). The last one NumPy refuses.
def operand(shape, dtype, generator, value=None):
    spec = {"shape": shape, "dtype": dtype, "generator": generator}
    if value is not None:
        spec["value"] = value
    return spec


BINARY = [
    ("np.ones((3, 1), np.uint8) + np.arange(4, dtype=np.int16)", "add",
     operand([3, 1], "uint8", "ones"), operand([4], "int16", "arange")),
    ("np.float16(0.1) * np.arange(3)", "multiply",
     operand([], "float16", "full", 0.1), operand([3], "int64", "arange")),
    ("np.full(4, 0.1, np.float16) * np.arange(4, dtype=np.float16)", "multiply",
     operand([4], "float16", "full", 0.1), operand([4], "float16", "arange")),
    ("np.arange(6, dtype=np.int8).reshape(2, 3) / np.full((2, 1), 4, np.int8)", "true_divide",
     operand([2, 3], "int8", "arange"), operand([2, 1], "int8", "full", 4)),
    ("np.full(8, 250, np.uint8) + np.arange(8, dtype=np.uint8)", "add",
     operand([8], "uint8", "full", 250), operand([8], "uint8", "arange")),
    ("np.ones((2, 1, 3), np.float32) - np.arange(4, dtype=np.int32).reshape(4, 1)", "subtract",
     operand([2, 1, 3], "float32", "ones"), operand([4, 1], "int32", "arange")),
    ("np.arange(4, dtype=np.int64) - np.ones(4, np.uint64)", "subtract",
     operand([4], "int64", "arange"), operand([4], "uint64", "ones")),
    ("np.arange(3.0) / np.zeros(3)", "true_divide",
     operand([3], "float64", "arange"), operand([3], "float64", "zeros")),
    ("np.ones(3, bool) - np.ones(3, bool)", "subtract",
     operand([3], "bool", "ones"), operand([3], "bool", "ones")),
]


def build(spec):
    shape, dtype = tuple(spec["shape"]), np.dtype(spec["dtype"])
    generator = spec["generator"]
    if generator == "ones":
        return np.ones(shape, dtype)
    if generator == "zeros":
        return np.zeros(shape, dtype)
    if generator == "full":
        return np.full(shape, spec["value"], dtype)
    return np.arange(math.prod(shape), dtype=dtype).reshape(shape)


def typed_values(a):
    """Integers as decimal strings, booleans as JSON booleans, floats as the hex of their float64 bits."""
    flat = a.ravel()
    if a.dtype.kind == "b":
        return [bool(v) for v in flat]
    if a.dtype.kind in "iu":
        return [str(int(v)) for v in flat]
    return hexes(flat)


def binary():
    out = []
    for expr, ufunc, a, b in BINARY:
        entry = {"expr": expr, "request": {"ufunc": ufunc, "a": a, "b": b}}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                r = np.asarray(getattr(np, ufunc)(build(a), build(b)))
                entry.update({"shape": list(r.shape), "dtype": r.dtype.name, "values": typed_values(r)})
            except Exception as e:  # noqa: BLE001 - recording NumPy's refusal
                entry.update({"error": type(e).__name__, "message": str(e)})
        entry["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
        if "values" in entry:
            # The same answer from the expression as written, which uses NumPy scalars and reshape.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                written = np.asarray(eval(expr, {"np": np}))
            entry["expr_agrees"] = (written.dtype.name == entry["dtype"] and list(written.shape) == entry["shape"]
                                    and typed_values(written) == entry["values"])
        out.append(entry)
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
    "fingerprint": fingerprints(),
    "pca": pca(),
    "stft": stft(),
    "binary": binary(),
}, separators=(",", ":")))
