#!/bin/bash
source scripts/contest100_env.sh
export CUDA_VISIBLE_DEVICES="" RUN_GPU_TESTS=0 RUN_GPU_PUBLISHED=0
"$cpu" -m unittest discover -s tests -p 'contest100_test.py' -v
"$cpu" - <<'PY'
import unittest
from scipy.optimize import linprog
init = linprog([1.], bounds=(0., 1.), method="highs", options={"threads": 1})
if not init.success:
    raise RuntimeError(init.message)
suite = unittest.defaultTestLoader.discover("tests")
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
PY
