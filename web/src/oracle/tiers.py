"""Which names fnp_python answers with its own object, and which it hands back from NumPy.

For every name in numpy.__all__, `fnp_python.<name> is numpy.<name>` says whether the
module passes NumPy's own object through unchanged (a re-export) or answers with an
object of its own (a Rust kernel with a NumPy fallback, a native class, or an overlay
module). Reads the platform's numpy.__all__; the two names it lacks on hosts without an
extended long double (float128, complex256) are NumPy's own scalar types wherever they exist.

    PYTHONPATH=<dir holding fnp_python.so> python web/src/oracle/tiers.py > web/src/oracle/tiers.json

The commit recorded is the one the fnp_python build came from: FNP_COMMIT if set, else the
repository's HEAD when the probe runs.
"""

import json
import os
import pathlib
import platform
import subprocess

import fnp_python
import numpy as np

tiers = {}
for name in sorted(np.__all__):
    theirs = getattr(np, name)
    ours = getattr(fnp_python, name)
    if ours is theirs:
        tiers[name] = "numpy"
    elif isinstance(theirs, (bool, int, float)) and type(ours) is type(theirs) and (ours == theirs or ours != ours):
        # A constant such as pi or nan: the same value, whichever object carries it.
        tiers[name] = "numpy"
    else:
        tiers[name] = "fnp"
for name in ("float128", "complex256"):
    tiers.setdefault(name, "numpy")

repo = pathlib.Path(__file__).resolve().parents[3]
commit = os.environ.get("FNP_COMMIT") or subprocess.run(
    ["git", "-C", str(repo), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True, check=True
).stdout.strip()

print(json.dumps({
    "probed_with": {
        "commit": commit,
        "fnp_python": getattr(fnp_python, "__version__", "?"),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
    },
    "counts": {"fnp": sum(v == "fnp" for v in tiers.values()), "numpy": sum(v == "numpy" for v in tiers.values())},
    "tiers": tiers,
}, indent=None, separators=(",", ":")))
