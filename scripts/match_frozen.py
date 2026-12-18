"""Reproduce the frozen competition result on the pinned dev and test sets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV_SHA256 = "f6c1f27f73a35cf88a36f0526a8d878ce3bd812a3b75face355196c60bd0cbb3"
VOTES_SHA256 = {
    "dev": "9a75b20022cde2d47a7fd3e6c355f714bce6d450957a01102261a367d5541f4e",
    "test": "5dbb927fb596ca79ac3e7ae5e02b3db280db5d5507197a23a9535faddcc9b8ea",
}


def verify(split, folder):
    summary = json.loads((folder / "report.json").read_text())["refined"]
    with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
        votes = arrays["votes"]
        if (votes.shape != (6, 60 if split == "dev" else 240) or votes.dtype != np.int16
                or hashlib.sha256(votes.astype("<i2").tobytes()).hexdigest() != VOTES_SHA256[split]):
            raise ValueError(f"{split}: unexpected model votes")
    if split == "dev":
        for level in ("easy", "medium", "hard"):
            row = summary[level]
            if (row["n"], row["missing"], row["exact"], row["near"]) != (20, 0, 1., 1.):
                raise ValueError(f"dev: unexpected score for {level}")
    elif (summary["validated"] != 240
          or hashlib.sha256((folder / "refined.csv").read_bytes()).hexdigest() != CSV_SHA256):
        raise ValueError("test: unexpected submission")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    data = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not data.is_absolute() or args.out.resolve().is_relative_to(data.resolve()):
        parser.error("Set an absolute CASCADE_HUNTERS_DATA and choose an output outside it")
    from download_data import verify_snapshot
    verify_snapshot(data)
    sys.path.insert(0, str(ROOT / "src"))
    from match_hybrid import run
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    for split in VOTES_SHA256:
        run(split, args.weights, args.out / split, refine_ties=True, top3=False)
        verify(split, args.out / split)
    print("Verified dev 60/60, test 240 IDs, all votes and CSV SHA-256", CSV_SHA256)


if __name__ == "__main__":
    main()
