"""Парные запуски на Sage. Повтор команды продолжает с последней полной эпохи."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from cascade_hunters._pseudo_set import LEVELS

from cnn_bench import BATCH, CENTER, EPOCHS, HALF, SEEDS
from cnn_scale_data import hashes, read, reference, require, sha

HEADS = ("bce", "ce")
CUTS = (410, 820, 1640, 4040, 8080, 16160, 40320, 80640, 161280)


def model(head, seed):
    torch.manual_seed(seed)
    layers = []
    channels = 1
    for width in (16, 32, 64):
        layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
        channels = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64*23*7, 96),
                         nn.ReLU(), nn.Linear(96, 3 if head == "bce" else 86))


def gpu_window():
    while True:
        rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                        "--format=csv,noheader,nounits"], text=True)
        foreign = [r for r in rows.splitlines() if r.split(",")[0].strip() != str(os.getpid())]
        if not foreign:
            return
        print(time.ctime(), "Waiting for GPU", foreign, flush=True)
        time.sleep(20)


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def orders(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n) for _ in range(EPOCHS)])


def train(x, y, vx, seed, head, directory):
    directory.mkdir(exist_ok=True)
    if (directory / "done.json").exists():
        return
    torch.cuda.reset_peak_memory_stats()
    net = model(head, seed)
    init = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net[:-1].parameters()))
    net.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True, capturable=True)
    criterion = nn.BCEWithLogitsLoss() if head == "bce" else nn.CrossEntropyLoss()
    order = orders(len(x), seed)
    meta = dict(seed=seed, head=head, n=len(x), initial_body=init.hexdigest(),
                permutations=hashlib.sha256(order).hexdigest())
    order = torch.from_numpy(order).cuda()
    per_epoch = (len(x)+BATCH-1)//BATCH
    resume = directory / "resume.pt"
    seconds = start = 0
    if resume.exists():
        state = torch.load(resume, weights_only=True)
        require(meta == state["meta"], "resume settings")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start, seconds = state["epoch"], state["seconds"]
        del state

    def update(idx):
        opt.zero_grad(set_to_none=True)
        loss = criterion(net(x[idx]), y[idx])
        loss.backward()
        opt.step()

    buffer = torch.empty(BATCH, dtype=torch.long, device="cuda")
    graph = None
    step = start*per_epoch
    for epoch in range(start, EPOCHS):
        gpu_window()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for batch, idx in enumerate(order[epoch].split(BATCH)):
            if idx.numel() != BATCH or (epoch == start and batch < 5):
                update(idx)
            else:
                buffer.copy_(idx)
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        update(buffer)
                graph.replay()
            step += 1
            if step in CUTS or step == per_epoch*EPOCHS:
                torch.cuda.synchronize()
                seconds += time.perf_counter()-t
                count = epoch*len(x) + min((batch+1)*BATCH, len(x))
                require(all(int(m.num_batches_tracked) == step for m in net
                            if isinstance(m, nn.BatchNorm2d)), "BN steps")
                require(all(int(s["step"]) == step for s in opt.state.values()), "AdamW steps")
                net.eval()
                with torch.inference_mode():
                    before = time.perf_counter()
                    raw = torch.cat([net(b) for b in vx.split(BATCH)]).cpu().numpy()
                    infer = time.perf_counter()-before
                require(np.isfinite(raw).all(), "nonfinite predictions")
                net.train()
                save(net.state_dict(), directory / f"{step}.pt")
                np.save(directory / f"{step}.npy", raw, allow_pickle=False)
                stats = dict(**meta, step=step, seen=count, train_s=seconds, infer_s=infer,
                             examples_s=count/seconds, peak_bytes=torch.cuda.max_memory_allocated())
                (directory / f"{step}.json").write_text(json.dumps(stats, indent=2))
                print(time.ctime(), directory, step, round(seconds, 2), round(count/seconds), flush=True)
                t = time.perf_counter()
        torch.cuda.synchronize()
        seconds += time.perf_counter()-t
        save(dict(net=net.state_dict(), opt=opt.state_dict(), epoch=epoch+1, seconds=seconds,
                  meta=meta), resume)
        print(time.ctime(), directory, "epoch", epoch+1, round(seconds, 2), flush=True)
    (directory / "done.json").write_text(json.dumps(meta))


def main(root, out):
    out.mkdir(exist_ok=True, parents=True)
    grid, dev, dg, ids, levels = reference()
    forbidden = set(hashes(dev))
    hx, hk, hh = read(root, "holdout", grid, {}, forbidden, out)
    forbidden.update(hh.values())
    validation = np.concatenate([hx, dev])
    np.savez(out / "validation.npz", grid=grid, ids=["/".join(map(str, k)) for k in hk]+ids,
             group=np.r_[hk[:, 0], dg], levels=[list(LEVELS)[j] for j in hk[:, 2]]+levels,
             split=["holdout"]*len(hx)+["dev"]*len(dev))
    torch.use_deterministic_algorithms(True)
    gpu_window()
    meta = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=torch.__version__,
                python=sys.version, host=platform.node(), numpy=np.__version__, seeds=SEEDS,
                epochs=EPOCHS, batch=BATCH, data="1f0c22f", command=sys.argv, cuts=CUTS,
                validation=hashlib.sha256(validation).hexdigest(),
                sources={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("cnn_bench.py"),
                                                  Path(__file__).with_name("cnn_scale_data.py"))})
    run = out / "run.json"
    if run.exists():
        require(json.loads(run.read_text()) == json.loads(json.dumps(meta)), "changed run")
    run.write_text(json.dumps(meta, indent=2))
    vx = torch.from_numpy(validation[:, None]).cuda()
    previous = {}
    for stage in "ABC":
        images, keys, previous = read(root, stage, grid, previous, forbidden, out)
        gpu_window()
        x = torch.from_numpy(images[:, None]).cuda()
        del images
        groups = torch.from_numpy(keys[:, 0].copy()).cuda()
        normalized = torch.tensor((grid-CENTER)/HALF, dtype=torch.float32, device="cuda")
        targets = {"bce": (normalized[groups]+1)/2, "ce": groups}
        for seed in SEEDS:
            for head in HEADS:
                train(x, targets[head], vx, seed, head, out / f"{stage}-{seed}-{head}")
        del x, groups, targets
        torch.cuda.empty_cache()
    print("Complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.manifest, args.output)
