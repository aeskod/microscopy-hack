"""Независимое чтение весов, повтор прогноза и проверка пар на Sage."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cnn_bench import BATCH, EPOCHS, SEEDS
from cnn_scale_data import REPS, hashes, read, reference, require
from cnn_scale_train import CUTS, HEADS, gpu_window, model, orders


def audit(root, out, stages):
    gpu_window()
    torch.use_deterministic_algorithms(True)
    grid, dev, groups, ids, levels = reference()
    hx, hk, _ = read(root, "holdout", grid, {}, set(hashes(dev)), out)
    x = np.concatenate([hx, dev])
    meta = json.loads((out / "run.json").read_text())
    require(hashlib.sha256(x).hexdigest() == meta["validation"], "validation hash")
    data = np.load(out / "validation.npz", allow_pickle=False)
    np.testing.assert_array_equal(data["group"], np.r_[hk[:, 0], groups])
    np.testing.assert_array_equal(data["ids"][-60:], ids)
    np.testing.assert_array_equal(data["grid"], grid)
    np.testing.assert_array_equal(data["levels"], [["easy","medium","hard"][j] for j in hk[:, 2]]+levels)
    x = torch.from_numpy(x[:, None]).cuda()
    audited = 0
    for stage in stages:
        n = REPS[stage][1]*1032
        steps = EPOCHS*((n+BATCH-1)//BATCH)
        for seed in SEEDS:
            order = hashlib.sha256(orders(n, seed)).hexdigest()
            body = None
            for head in HEADS:
                directory = out / f"{stage}-{seed}-{head}"
                net = model(head, seed)
                init = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net[:-1].parameters()))
                body = body or init.hexdigest()
                require(body == init.hexdigest(), "different initialization")
                net.cuda().eval()
                for step in [s for s in CUTS if s <= steps]:
                    stats = json.loads((directory / f"{step}.json").read_text())
                    require(stats["initial_body"] == body and stats["permutations"] == order, "unpaired")
                    weights = torch.load(directory / f"{step}.pt", map_location="cpu", weights_only=True)
                    require(all(torch.isfinite(v).all() for v in weights.values()), "weights")
                    require([int(v) for k, v in weights.items()
                             if k.endswith("num_batches_tracked")] == [step]*3, "step")
                    net.load_state_dict(weights)
                    with torch.inference_mode():
                        raw = torch.cat([net(b) for b in x.split(BATCH)]).cpu().numpy()
                    np.testing.assert_array_equal(raw, np.load(directory / f"{step}.npy", allow_pickle=False))
                    audited += 1
                print(directory, "OK", flush=True)
    result = dict(checkpoints=audited, predictions=audited*len(x), stages=stages)
    (out / "audit.json").write_text(json.dumps(result))
    print(result)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "ABC")
