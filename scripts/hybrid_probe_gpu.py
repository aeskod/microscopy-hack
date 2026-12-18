"""Batch the existing discrete Probe search by identical gate grids on A100."""
import json
import time

import numpy as np
import torch
import triton
import triton.language as tl

from contest100_cpu import CACHE, OUT, require


@triton.jit
def _paths(Corr, Power, Pick, Group, Score, G, P, B: tl.constexpr,
           WIDTH: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    m = tl.program_id(0)
    tile = tl.program_id(1)
    h = tile * H + tl.arange(0, H)
    b = tl.program_id(2) * W + tl.arange(0, W)
    group = tl.load(Group + m)
    dot = tl.full((H, W), 0., tl.float64)
    norm = tl.full((H,), 0., tl.float64)
    for g in range(G):
        index = tl.load(Pick + (group * G + g) * P + h).to(tl.int32) + m * WIDTH
        norm += tl.load(Power + index).to(tl.float64)
        addr = (index.to(tl.int64) * G + g) * B
        dot += tl.load(Corr + addr[:, None] + b[None, :]).to(tl.float64)
    best = tl.max(dot / tl.sqrt(norm[:, None]), axis=0)
    tl.store(Score + (m * (P // H) + tile) * B + b, best)


def tensors(data):
    count = (len(data.files)-2)//2
    paths = [data[f"paths{k}"] for k in range(count)]
    size = triton.cdiv(max(p.shape[1] for p in paths), 32)*32
    groups = np.full(86, -1, dtype=np.int32)
    padded = np.empty((count, paths[0].shape[0], size), dtype=np.int16)
    for k, matrix in enumerate(paths):
        groups[data[f"ids{k}"]] = k
        padded[k, :, :matrix.shape[1]] = matrix
        padded[k, :, matrix.shape[1]:] = matrix[:, :1]
    require(groups.min() >= 0, "grid coverage")
    return torch.from_numpy(padded).cuda(), torch.from_numpy(groups).cuda()


def score(obs, banks, pick, groups):
    n, gates, features = obs.shape
    batch = triton.cdiv(n, 32)*32
    x = torch.zeros((features, gates, batch), device="cuda")
    x[:, :, :n] = obs.permute(2, 1, 0)
    blocks = pick.shape[2]//32
    partial = torch.empty((86, blocks, batch), device="cuda", dtype=torch.float64)
    winner = []
    for matrix, power in banks:
        corr = matrix @ x.flatten(1)
        _paths[(86, blocks, batch//32)](corr, power, pick, groups, partial, gates,
                                       pick.shape[2], batch, power[0].numel(), 32, 32)
        winner.append(partial.amax(1)[:, :n])
        del corr
    return torch.stack(winner).amax(0).T / obs.double().norm(dim=(1, 2))[:, None]


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    banks = [(torch.from_numpy(np.load(CACHE/f"matrix{k}.npy").T.copy()).cuda(),
              torch.from_numpy(np.load(CACHE/f"power{k}.npy")).cuda()) for k in range(3)]
    keys = json.loads((OUT/"groups.json").read_text())
    for j in range(len(keys)):
        target = CACHE/f"scores{j}.npz"
        if target.exists():
            continue
        with np.load(CACHE/f"group{j}.npz") as data:
            pick, groups = tensors(data)
            obs = torch.from_numpy(data["obs"]).cuda()
            scores = torch.cat([score(x, banks, pick, groups) for x in obs.split(256)])
            values = scores.cpu().numpy()
            require(np.isfinite(values).all(), "invalid scores")
            with target.with_suffix(".tmp").open("wb") as f:
                np.savez(f, ids=data["ids"], scores=values)
            target.with_suffix(".tmp").replace(target)
            print(j, len(values), round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main()
