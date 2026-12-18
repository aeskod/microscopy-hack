#!/usr/bin/env bash
set -euo pipefail
source scripts/cuda86_env.sh
cuda86_wait_cpu
"$CNN_PY" -m unittest discover -s tests -p cuda86_tests.py -v
"$GPU_PY" - <<'PY'
import unittest
from scipy.optimize import linprog
# HiGHS fixes its thread count on first use.
assert linprog([1.], options={"threads": 1}).success
suite = unittest.defaultTestLoader.discover("tests")
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
PY
