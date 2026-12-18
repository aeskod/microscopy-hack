"""Fixed six-model inference for Probe reranking. No fitting or labels."""
import hashlib
import json
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from scipy.special import softmax

from cnn_bench import BATCH, KEYS, SEEDS
from cnn_scale_data import require, sha

GRID = np.array([[r[k] for k in KEYS] for r in ch.theory_index()])
HEADS = ("bce", "ce")

CHECKPOINTS = {
    "bce17": "7df78c7a94654814eb3c5240c33b767dcfb144b4cb024adcf0757bed2bfe26ac",
    "bce43": "2beb826559edbf022c4cffbf62f553e10ed0c1dfb82962bb419e014ad91d0931",
    "bce91": "05f4a65449296decf8398a7501562834344d8b83a874502eb7f0354476e3a3f0",
    "ce17": "c9297a6e36c22e85490b611ccfb5f2583d448ee4fa31fbc20538cd295cfb0f97",
    "ce43": "38eb780bc8714002f4467b3dba19ea28c635852ff3ce5fe298b2cff3f9795481",
    "ce91": "1e4e93a9bf7d324deef91050b20ebaf41a83f34dc5d15dcee77c43b7df4dd928",
}


def predict(images, weights, device="cpu"):
    import torch
    from cnn_scale_train import model
    from cnn_scale_metrics import decode

    require(images.shape[1:] == (188, 57) and images.dtype == np.float32, "FFT input")
    inputs = torch.from_numpy(images[:, None]).to(device)
    index = {tuple(row): i for i, row in enumerate(GRID)}
    votes, probs = [], []
    for head in HEADS:
        for seed in SEEDS:
            path = Path(weights) / f"C-{seed}-{head}/161280.pt"
            require(sha(path) == CHECKPOINTS[f"{head}{seed}"], f"wrong checkpoint {path}")
            net = model(head, seed)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            net.to(device).eval()
            with torch.inference_mode():
                raw = torch.cat([net(b) for b in inputs.split(BATCH)]).cpu().numpy()
            require(np.isfinite(raw).all(), "invalid network outputs")
            label = "argmax" if head == "ce" else "nearest"
            decoded = decode(raw, GRID, head)[label]
            votes.append(np.array([index[tuple(row)] for row in decoded], dtype=np.int16))
            if head == "ce":
                probs.append(softmax(raw.astype(float), axis=1))
    return np.stack(votes), np.mean(probs, axis=0)


if __name__ == "__main__":
    import os
    import torch
    from contest100_cpu import CACHE, OUT, freeze

    torch.use_deterministic_algorithms(True)
    images = np.load(CACHE/"fft.npy", mmap_mode="c", allow_pickle=False)
    audit = json.loads((OUT/"audit.json").read_text())
    require(hashlib.sha256(images).hexdigest() == audit["fft"], "FFT digest")
    votes, probs = predict(images, os.environ["WEIGHTS"], "cuda")
    np.savez(CACHE/"votes.npz", votes=votes, probs=probs)
    freeze(OUT/"models.json", dict(checkpoints=CHECKPOINTS, torch=str(torch.__version__),
                                  gpu=torch.cuda.get_device_name(), votes=sha(CACHE/"votes.npz")))
