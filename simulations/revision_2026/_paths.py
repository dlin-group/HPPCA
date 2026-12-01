"""Paths and run scale shared by the revision simulation scripts.

No machine-specific paths: everything is located relative to this package checkout.
Set HPPCA_SMALL=1 for the small-scale mode (n=200, p=20, at most 300 EM iterations); a small run that stops at the
iteration limit is recorded as nonconverged, and its numbers are not comparable with the paper.
Optional archived results of the original submission (used only for consistency checks) are located through
HPPCA_REFERENCE_DIR; when it is unset the checks are skipped and recorded as missing.
"""
import os
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
SIM = PKG/"simulations"
SRC = PKG/"src"
DRIVER = SIM/"section_3_1_3_4_hppca"/"simulate_and_fit_hppca.py"
SMALL = os.environ.get("HPPCA_SMALL", "0") == "1"
N = 200 if SMALL else 1000
P = 20 if SMALL else 50
ITER = 300 if SMALL else 50000


def reference_dir(sub=""):
    v = os.environ.get("HPPCA_REFERENCE_DIR")
    return (Path(v)/sub) if v else None


def add_src_to_pythonpath():
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))
