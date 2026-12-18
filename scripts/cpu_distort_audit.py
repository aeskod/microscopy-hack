"""Independent read-only check of the training hand-off, including the manifest order."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import cascade_hunters as ch

from scripts.cpu_distort_scale import sha
from scripts.cpu_distort_verify import same


def audit(root, last="C"):
    rows = ch.theory_index()
    labels = np.asarray([[r["theta"], r["eps"], r["w0w1"]] for r in rows])
    if len(set(map(tuple, labels))) != 86:
        raise ValueError("Expected 86 unique IPT labels")
    result, previous, checked = {}, {}, set()
    start = perf_counter()
    status = json.loads((root / "status.json").read_text())
    for split, reps, first in (("holdout", 1, 500), ("A", 5, 0), ("B", 50, 0), ("C", 500, 0)):
        path = root / f"{split}.json"
        if sha(path) != status["stages"][split]["manifest_sha256"]:
            raise ValueError(f"{split}: wrong manifest checksum")
        doc = json.loads(path.read_text())
        count = 86 * reps * 12
        if doc["count"] != count:
            raise ValueError(split)
        index = 0
        blocks = {}
        total_bytes = 0
        for block in doc["blocks"]:
            name = block["keys"]
            if name in blocks or (name in previous and previous[name] != block):
                raise ValueError(f"{name}: conflicting block")
            blocks[name] = block
            arrays = {}
            size = 0
            for field in ("fft", "y", "class_id", "keys"):
                p = root / block[field]
                if not p.resolve().is_relative_to(root.resolve()) or p.stat().st_mode & 0o222:
                    raise ValueError(f"Unprotected or misplaced file {p}")
                if p not in checked:
                    if sha(p) != block["sha256"][field]:
                        raise ValueError(f"{p}: SHA-256 mismatch")
                    checked.add(p)
                size += p.stat().st_size
                arrays[field] = np.load(p, mmap_mode="r", allow_pickle=False)
            n = len(arrays["keys"])
            if n != block["count"] or block["bytes"] != size:
                raise ValueError(name)
            total_bytes += size
            pos = np.arange(index, index + n)
            i = pos // (12 * reps)
            expected = np.column_stack((i, (pos // 12) % reps + first, pos // 4 % 3, pos % 4))
            same(arrays["keys"], expected, name)
            same(arrays["class_id"], i, name)
            same(arrays["y"], labels[i], name)
            fft = arrays["fft"]
            if fft.shape != (n, 188, 57) or fft.dtype != np.float32 or not np.isfinite(fft).all():
                raise ValueError(block["fft"])
            index += n
        if index != count or doc["bytes"] != total_bytes or not previous.keys() <= blocks.keys():
            raise ValueError(f"{split}: coverage or nesting error")
        result[split] = dict(count=count, bytes=total_bytes, blocks=len(blocks),
                             manifest_sha256=sha(path), reps=[first, first + reps - 1])
        if split != "holdout":
            previous = blocks
        if split == last:
            break
    dev = json.loads((root / "dev.json").read_text())
    if dev["ids"] != sorted(ch.dev_answers()) or dev["count"] != 60:
        raise ValueError("dev IDs")
    b, = dev["blocks"]
    for field in ("fft", "keys", "class_id", "y"):
        if sha(root / b[field]) != b["sha256"][field]:
            raise ValueError(f"dev/{field}")
    keys = np.load(root / b["keys"], allow_pickle=False)
    if keys.shape != (60, 4) or not np.all(keys[:, 1] == -1):
        raise ValueError("dev keys")
    result["dev"] = dict(count=60, bytes=dev["bytes"], manifest_sha256=sha(root / "dev.json"))
    result.update(verified=True, synthetic_files=len(checked), elapsed_s=perf_counter()-start)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--last", choices=("A", "B", "C"), default="C")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.last), indent=2))
