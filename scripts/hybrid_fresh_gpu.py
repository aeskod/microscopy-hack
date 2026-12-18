"""Stream frozen batches through the existing Probe and CNN implementations."""
import argparse
import json
import os
import time

import numpy as np

from contest100_cpu import CACHE, OUT, freeze, require, sha
from hybrid_infer import CHECKPOINTS, predict

BLOCK = 24000
COUNT = 240000


def wait_for(path):
    end = time.monotonic() + 600
    while not path.is_file():
        if time.monotonic() > end:
            raise TimeoutError(str(path))
        time.sleep(1)


def save(path, **kwargs):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **kwargs)
    tmp.replace(path)


def prepare():
    from cascade_matcher import Matcher
    from cascade_matcher.physical import PhysicalSearch, SHIFT_MAX
    from hybrid_prepare import paths
    search = PhysicalSearch(Matcher())
    for warmth in range(3):
        matrix, power = search._bank(warmth, False, SHIFT_MAX)
        np.save(CACHE/f"matrix{warmth}.npy", matrix)
        np.save(CACHE/f"power{warmth}.npy", power)
    for j in range(COUNT//BLOCK):
        path = OUT/f"groups{j}.json"
        wait_for(path)
        for lo, hi in json.loads(path.read_text()):
            dest = CACHE/f"paths{lo}_{hi}.npz"
            if dest.exists():
                continue
            arrays = {}
            for k, (ids, indices) in enumerate(paths(search, np.arange(lo, hi+1))):
                arrays[f"ids{k}"] = ids
                arrays[f"paths{k}"] = indices
            # tensors() expects two non-path entries.
            save(dest, lo=lo, hi=hi, **arrays)
        print("prepared", j, flush=True)


def infer():
    import torch
    from hybrid_probe_gpu import score, tensors

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    wait_for(CACHE/"power2.npy")
    banks = [(torch.from_numpy(np.load(CACHE/f"matrix{k}.npy").T.copy()).cuda(),
              torch.from_numpy(np.load(CACHE/f"power{k}.npy")).cuda()) for k in range(3)]
    freeze(OUT/"models.json", dict(checkpoints=CHECKPOINTS, torch=str(torch.__version__),
                                  gpu=torch.cuda.get_device_name()))
    for j in range(COUNT//BLOCK):
        path = OUT/f"groups{j}.json"
        target = CACHE/f"pred{j}.npz"
        if target.exists():
            continue
        wait_for(path)
        images = np.load(CACHE/f"fft{j}.npy", mmap_mode="c", allow_pickle=False)
        votes, probs = predict(images, os.environ["WEIGHTS"], "cuda")
        scores = np.full((BLOCK, 86), np.nan)
        for k, (lo, hi) in enumerate(json.loads(path.read_text())):
            file = CACHE/f"paths{lo}_{hi}.npz"
            wait_for(file)
            with np.load(file) as data:
                pick, groups = tensors(data)
            with np.load(CACHE/f"obs{j}_{k}.npz") as block:
                obs = torch.from_numpy(block["obs"]).cuda()
                values = torch.cat([score(x, banks, pick, groups) for x in obs.split(256)])
                scores[block["ids"]] = values.cpu().numpy()
        require(np.isfinite(scores).all(), "GPU coverage")
        save(target, votes=votes, probs=probs, scores=scores)
        print("predicted", (j+1)*BLOCK, sha(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "infer"])
    args = parser.parse_args()
    (prepare if args.action == "prepare" else infer)()
