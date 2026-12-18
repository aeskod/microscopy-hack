"""Paired deterministic BCE training following cnn_bench, with coverage controls."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scripts.cnn_bench import BATCH, CENTER, EPOCHS, HALF, SEEDS, transform


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def orders(seed, size, budget):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(size)[:budget] for _ in range(EPOCHS)])


def model(seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    layers = []
    channels = 1
    for width in (16, 32, 64):
        layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
        channels = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64*23*7, 96), nn.ReLU(), nn.Linear(96, 3)).cuda()


def fit(seed, tx, ty, budget, vx, dest):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    seq = orders(seed, len(tx), budget)
    assert len(np.unique(seq)) == len(tx)
    indices = torch.tensor(seq, device="cuda")
    net = model(seed)
    init_hash = hashlib.sha256()
    for tensor in net.state_dict().values():
        init_hash.update(tensor.cpu().numpy().tobytes())
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    torch.cuda.synchronize()
    start = perf_counter()
    for order in indices:
        for idx in order.split(BATCH):
            z = net(tx[idx])
            loss = binary_cross_entropy_with_logits(z, (ty[idx]+1)/2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    torch.cuda.synchronize()
    training = perf_counter() - start
    net.eval()
    with torch.no_grad():
        start = perf_counter()
        pred = transform(net(vx), "bce")
        torch.cuda.synchronize()
        forward = perf_counter() - start
        values = pred.cpu().numpy().astype(float)*HALF+CENTER
        if not np.isfinite(values).all():
            raise ValueError("Invalid predictions")
    torch.save(net.state_dict(), dest.with_suffix(".pt"))
    np.save(dest.with_suffix(".npy"), values)
    return dict(train_s=training, infer_s=forward, initial=init_hash.hexdigest(),
                order=hashlib.sha256(seq.tobytes()).hexdigest(), n=len(tx),
                per_epoch=budget, steps=EPOCHS*((budget+BATCH-1)//BATCH))


def main(out):
    import torch

    start = perf_counter()
    torch.use_deterministic_algorithms(True)
    if "A100" not in torch.cuda.get_device_name() or os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8":
        raise RuntimeError("Use the configured Sage A100")
    dest = out / "nets"
    dest.mkdir()
    maps = read(out / "maps.csv")
    full = [i for i, m in enumerate(maps) if m["full"] == "True"]
    paired = [i for i, m in enumerate(maps) if m["paired"] == "True"]
    all_ids = list(range(len(maps)))
    labels = np.load(out / "labels.npy")
    assert len(maps) == len(labels) == 86 and set(full) <= set(paired)
    arrays = {}
    for i in all_ids:
        with np.load(out / "images" / f"{i}.npz") as data:
            for key in data.files:
                assert data[key].shape == (60, 188, 57)
                arrays[key, i] = data[key]
    variants = {"ref": ("original", full, len(full)), "cuda": ("gpu", full, len(full)),
                "matched86": ("original", all_ids, len(full)), "all86": ("original", all_ids, 86)}
    if paired != full:
        variants.update(joint_ref=("reduced", paired, len(paired)), joint_cuda=("gpu", paired, len(paired)))
    records = read(out / "measurements.csv")
    assert len(records) == len({r["id"] for r in records}) == 5160
    tests, images = [], []
    for source, key, groups in (("original", "original", all_ids), ("gpu", "gpu", paired),
                                ("reduced", "reduced", paired)):
        for i in groups:
            for j in range(48, 60):
                r = records[i*60+j]
                assert r["rep"] == "4" and int(r["group"]) == i
                tests.append(dict(source=source, **{k: r[k] for k in ("group", "id", "level", "profile")}))
                images.append(arrays[key, i][j])
    tests.extend(dict(source="dev", **r) for r in read(out / "dev.csv"))
    images.extend(np.load(out / "dev.npy"))
    assert len(tests) == len(images)
    vx = torch.tensor(np.stack(images)[:, None], device="cuda")
    meta = dict(python=sys.version, numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), full=full, paired=paired, variants=variants, tests=tests,
                epochs=EPOCHS, batch=BATCH, runs=[])
    for seed in SEEDS:
        hashes = {}
        for variant, (key, groups, count) in variants.items():
            tx = torch.tensor(np.concatenate([arrays[key, i][:48] for i in groups])[:, None], device="cuda")
            ty = torch.tensor((np.repeat(labels[groups], 48, axis=0)-CENTER)/HALF,
                              dtype=torch.float32, device="cuda")
            run = fit(seed, tx, ty, count*48, vx, dest / f"{variant}-{seed}")
            pair = (tuple(groups), count)
            fingerprint = run["initial"], run["order"]
            assert hashes.setdefault(pair, fingerprint) == fingerprint
            meta["runs"].append(dict(seed=seed, variant=variant, **run))
            print(seed, variant, run, flush=True)
            del tx, ty
    meta["seconds"] = perf_counter()-start
    (out / "training.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
