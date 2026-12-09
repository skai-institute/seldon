"""Run the tests in the environment the worker image sets.

torch reads these before its first import, so they are set here, before any
test module imports the package's runtime.
"""

import os

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
