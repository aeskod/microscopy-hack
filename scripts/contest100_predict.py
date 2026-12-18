"""Применение шести финальных моделей, выбор по измерениям без ответов."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import cascade_hunters as ch
import numpy as np
from scipy.special import softmax

from cnn_bench import BATCH, KEYS, SEEDS
from cnn_scale_data import require, sha
from contest100_cpu import CACHE, OUT, freeze, read

GRID = np.array([[r[k] for k in KEYS] for r in ch.theory_index()])
HEADS = ("bce", "ce")


def combine(votes, probabilities, probe, runner, gap):
    counts = np.zeros_like(probabilities)
    i = np.arange(len(probe))
    for vote in votes:
        counts[i, vote] += 1
    best = np.where(counts == counts.max(1, keepdims=True), probabilities, -1).argmax(1)
    replace = (gap < .001) & (best == runner) & np.all(votes[3:] == runner, axis=0)
    return best, np.where(replace, runner, probe)


def checkpoint(seed, head):
    directory = Path(os.environ["WEIGHTS"])/f"C-{seed}-{head}"
    meta = json.loads((directory/"done.json").read_text())
    stats = json.loads((directory/"161280.json").read_text())
    require(meta.items() <= stats.items() and meta["seed"] == seed and meta["head"] == head
            and meta["n"] == 516000 and stats["step"] == 161280
            and stats["seen"] == 20640000, str(directory))
    return directory/"161280.pt"


def infer():
    import torch
    from cnn_scale_train import model, gpu_window
    from cnn_scale_metrics import decode

    weights = {(h,s):checkpoint(s,h) for h in HEADS for s in SEEDS}
    audit = json.loads((OUT/"audit500.json").read_text())
    images = np.load(CACHE/"images500.npy", mmap_mode="c", allow_pickle=False)
    require(hashlib.sha256(images).hexdigest() == audit["images"], "input hash")
    gpu_window()
    torch.use_deterministic_algorithms(True)
    x = torch.from_numpy(images[:,None]).cuda()
    index = {tuple(r):i for i,r in enumerate(GRID)}
    votes, probs, meta = {}, [], {}
    for (head, seed), path in weights.items():
        key = f"{head}{seed}"
        rawfile = CACHE/f"{key}.npy"
        settings = dict(checkpoint=sha(path), images=audit["images"])
        record = OUT/f"{key}.json"
        if record.exists():
            info = json.loads(record.read_text())
            require(settings.items() <= info.items() and info["raw"] == sha(rawfile), key)
            raw = np.load(rawfile, allow_pickle=False)
        else:
            net = model(head, seed)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            require(all(int(m.num_batches_tracked) == 161280 for m in net
                        if isinstance(m, torch.nn.BatchNorm2d)), key)
            net.cuda().eval()
            torch.cuda.synchronize()
            start = perf_counter()
            with torch.inference_mode():
                raw = torch.cat([net(b) for b in x.split(BATCH)]).cpu().numpy()
            elapsed = perf_counter()-start
            np.save(rawfile, raw, allow_pickle=False)
            info = dict(**settings, raw=sha(rawfile), seconds=elapsed)
            freeze(record, info)
        print(key, info, flush=True)
        meta[key] = info
        require(raw.shape == (120000, 86 if head == "ce" else 3) and np.isfinite(raw).all(), key)
        label = "argmax" if head == "ce" else "nearest"
        decoded = decode(raw, GRID, head)[label]
        votes[key] = np.array([index[tuple(row)] for row in decoded], dtype=np.int16)
        if head == "ce":
            probs.append(softmax(raw.astype(float), axis=1))
    rows = np.array(read("probe", 500))
    top, runner = rows[:,1:3].astype(int).T
    ensemble, hybrid = combine(np.stack(list(votes.values())), np.mean(probs, axis=0),
                               top, runner, rows[:,3]-rows[:,4])
    np.savez(OUT/"predictions.npz", probe=top, **votes, ensemble=ensemble, hybrid=hybrid)
    freeze(OUT/"inference.json", dict(weights=meta, gpu=torch.cuda.get_device_name(),
           torch=str(torch.__version__), cuda=torch.version.cuda, batch=BATCH,
           predictions=sha(OUT/"predictions.npz")))


if __name__ == "__main__":
    infer()
