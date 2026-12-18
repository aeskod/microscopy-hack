"""Paired CNN study. Run only on a Sage GPU worker."""
import csv
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

CENTER = np.array([1.05, 7., .8])
HALF = np.array([.05, 3., .1])
KEYS = ("theta", "eps", "w0w1")
SMOOTH = ("sigmoid", "tanh", "softsign", "probit")
SEEDS = (17, 43, 91)
EPOCHS = 40
BATCH = 128


def spectrum(sample):
    gate = np.asarray(sample["gate"])
    keep = np.abs(gate) <= 28
    if not (np.array_equal(gate[keep], np.arange(-28, 29)) and
            np.allclose(sample["bias"], np.linspace(-75, 74.6, 188), atol=1e-5, rtol=0)):
        raise ValueError("Unexpected Gate/Bias support or spacing")
    x = sample["didv"][:, keep].astype(np.float32).astype(float)
    if not np.isfinite(x).all() or x.std() == 0:
        raise ValueError("Invalid conductance")
    window = np.outer(np.hanning(188), np.hanning(57))
    fft = np.fft.fftshift(np.fft.fft2(window * (x - x.mean()) / x.std(), norm="ortho"))
    return np.log1p(abs(fft)).astype(np.float32)


def folds(n):
    return np.array_split(np.random.default_rng(61027).permutation(n), 5)


def dataset():
    import cascade_hunters as ch
    from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
    from cascade_hunters._pseudoexp import Grid, make_pseudo

    rows = ch.theory_index()
    names = [r["name"] for r in rows]
    labels = np.array([[r[k] for k in KEYS] for r in rows])
    assert len(rows) == len(set(map(tuple, labels))) == 86
    np.testing.assert_allclose([labels.min(0), labels.max(0)], [CENTER-HALF, CENTER+HALF])
    images, groups, ids, parts = [], [], [], []

    def add(sample, group, uid, part):
        images.append(spectrum(sample))
        groups.append(group)
        ids.append(uid)
        parts.append(part)

    for i, name in enumerate(names):
        theory = ch.load_theory(name)
        for rep in range(5):
            for j, (level, scale) in enumerate(LEVELS.items()):
                for k, (profile, families) in enumerate(PROFILES.items()):
                    rng = np.random.default_rng([80331, i, rep, j, k])
                    p = params_for(families, scale, rng, jitter=(.7, 1.3))
                    sample = make_pseudo(theory, p, Grid.like(), rng, max_nu_gap=.151)
                    add(sample, i, f"{name}/{rep}/{level}/{profile}", "train" if rep < 4 else "new")
        print("Generated", i + 1, flush=True)
    answers = ch.dev_answers()
    assert len(answers) == 60 and set(answers) == set(ch.pseudo_ids())
    for uid, row in sorted(answers.items()):
        i = names.index(row["cascade"])
        np.testing.assert_allclose(labels[i], [row[k] for k in KEYS])
        add(ch.load_pseudo(uid), i, uid, "dev")
    return np.stack(images)[:, None], labels[groups], np.array(groups), np.array(parts), ids


def transform(z, head):
    if head == "identity":
        return z
    if head == "clamp":
        return z.clamp(-1, 1)
    if head in ("sigmoid", "bce"):
        return 2 * z.sigmoid() - 1
    if head == "tanh":
        return z.tanh()
    if head == "softsign":
        return z / (1 + z.abs())
    if head == "probit":
        return (z / np.sqrt(2.)).erf()
    raise ValueError(head)


def main(out):
    import torch
    from torch import nn

    if not torch.cuda.is_available():
        raise RuntimeError("Requires a Sage CUDA worker")
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True)
    start = perf_counter()
    meta = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=torch.__version__,
                python=sys.version, host=platform.node(), numpy=np.__version__, seeds=SEEDS,
                epochs=EPOCHS, batch=BATCH, data="1f0c22f", command=sys.argv)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    images, labels, groups, parts, ids = dataset()
    meta["generation_s"] = perf_counter() - start
    x = torch.tensor(images, device="cuda")
    y = torch.tensor((labels-CENTER)/HALF, dtype=torch.float32, device="cuda")
    with (out / "pred.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "fold", "seed", "method", "id", "group", *KEYS,
                         "p_theta", "p_eps", "p_w0w1", "train_s", "infer_s"])
        for fold, held in enumerate([[], *folds(86)]):
            excluded = np.isin(groups, held)
            train = np.flatnonzero((parts == "train") & ~excluded)
            test = np.flatnonzero((parts == "new") & excluded if fold else parts != "train")
            assert not fold or not set(groups[train]).intersection(groups[test])
            tx, ty, vx = x[train], y[train], x[test]

            def save(method, pred, training, inference):
                values = pred.cpu().numpy().astype(float) * HALF + CENTER
                if not np.isfinite(values).all():
                    raise ValueError(method)
                for i, value in zip(test, values, strict=True):
                    writer.writerow(["group" if fold else parts[i], fold, seed, method,
                                     ids[i], groups[i], *labels[i], *value, training, inference])
                file.flush()

            for seed in SEEDS:
                save("mean", ty.mean(0).expand(len(test), 3), 0, 0)
                rng = np.random.default_rng(seed)
                orders = torch.tensor(np.stack([rng.permutation(len(train)) for _ in range(EPOCHS)]),
                                      device="cuda")
                for head in ("identity", *SMOOTH, "bce"):
                    torch.manual_seed(seed)
                    layers = []
                    channels = 1
                    for width in (16, 32, 64):
                        layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                                       nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
                        channels = width
                    net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64*23*7, 96),
                                        nn.ReLU(), nn.Linear(96, 3)).cuda()
                    opt = torch.optim.AdamW(net.parameters(), lr=.001)
                    torch.cuda.synchronize()
                    t = perf_counter()
                    for order in orders:
                        for idx in order.split(BATCH):
                            z = net(tx[idx])
                            target = ty[idx]
                            if head == "bce":
                                loss = nn.functional.binary_cross_entropy_with_logits(z, (target+1)/2)
                            else:
                                loss = nn.functional.mse_loss(transform(z, head), target)
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                    torch.cuda.synchronize()
                    training = perf_counter() - t
                    net.eval()
                    with torch.no_grad():
                        t = perf_counter()
                        raw = net(vx)
                        torch.cuda.synchronize()
                        forward = perf_counter() - t
                        for post in (("identity", "clamp", *SMOOTH) if head == "identity" else (head,)):
                            t = perf_counter()
                            pred = transform(raw, post)
                            torch.cuda.synchronize()
                            elapsed = forward + perf_counter() - t
                            save(("A/" if head == "identity" else "B/") + post, pred, training, elapsed)
                    torch.save(net.state_dict(), out / f"{fold}-{seed}-{head}.pt")
                    print(fold, seed, head, training, flush=True)
    meta["total_s"] = perf_counter() - start
    (out / "run.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    main(Path(sys.argv[1]))
