"""Module search path of the EviFL code.

The code uses flat imports (e.g. `import dataset`, `from crypto import pdp`). Importing this module puts every source
folder on sys.path and exports the same folders in PYTHONPATH, so that the Ray worker processes started by Flower can
import them too. Scripts start with
    sys.path.insert(0, <src/evifl>); import paths
"""
import os
import sys
from pathlib import Path

EVIFL = Path(__file__).resolve().parent
STEP2 = EVIFL                     # alias kept for the code that refers to the protocol folder by this name
SRC = EVIFL.parent
CONFIG = EVIFL / "config"
DIRS = [SRC / "analysis", SRC / "experiments", SRC / "scoring", SRC / "fl", SRC / "data", EVIFL, SRC]
for _p in DIRS:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
_env = os.environ.get("PYTHONPATH", "")
_missing = [str(p) for p in DIRS if str(p) not in _env.split(os.pathsep)]
if _missing:
    os.environ["PYTHONPATH"] = os.pathsep.join(_missing + ([_env] if _env else []))
