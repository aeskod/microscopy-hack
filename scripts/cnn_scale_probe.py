"""Ориентир по dev в окружении с Numba."""
import json
import sys
from pathlib import Path

from cascade_matcher.benchmark import dev_cases, evaluate
from cascade_matcher.matcher import Matcher


if __name__ == "__main__":
    result = evaluate(Matcher(), dev_cases(channels=("didv",)), methods=["probe"])
    print(result["methods"]["probe"]["overall"])
    Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False))
