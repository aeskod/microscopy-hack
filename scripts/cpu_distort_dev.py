"""Keep the official dev measurements separate from every synthetic split."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudo_set import LEVELS, PROFILES

from scripts import cnn_bench
from scripts.cpu_distort_scale import publish, sync_dir, validate


def export_dev(root):
    answers = ch.dev_answers()
    ids = sorted(answers)
    if len(ids) != 60 or ids != ch.pseudo_ids():
        raise ValueError("Unexpected dev IDs")
    rows = ch.theory_index()
    names = [row["name"] for row in rows]
    values, keys, images = [], [], []
    for uid in ids:
        answer = answers[uid]
        i = names.index(answer["cascade"])
        if any(answer[key] != rows[i][key] for key in cnn_bench.KEYS):
            raise ValueError(uid)
        values.append([answer[key] for key in cnn_bench.KEYS])
        keys.append([i, -1, list(LEVELS).index(answer["level"]), list(PROFILES).index(answer["profile"])])
        images.append(cnn_bench.spectrum(ch.load_pseudo(uid)))
    arrays = dict(y=np.asarray(values), keys=np.asarray(keys), class_id=np.asarray(keys)[:, 0].copy(),
                  fft=np.stack(images))
    folder = root / "official_dev"
    if not folder.exists():
        tmp = Path(tempfile.mkdtemp(dir=root, prefix=".dev-"))
        for key, a in arrays.items():
            path = tmp / f"{key}.npy"
            with path.open("xb") as f:
                np.save(f, a, allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            path.chmod(0o444)
        sync_dir(tmp)
        tmp.rename(folder)
        sync_dir(root)
    meta = validate(folder, arrays)
    if np.load(folder / "fft.npy", allow_pickle=False).tobytes() != arrays["fft"].tobytes():
        raise ValueError("dev FFT")
    block = {key: f"official_dev/{key}.npy" for key in arrays}
    doc = dict(count=60, bytes=meta["bytes"], blocks=[dict(**block, **meta)], ids=ids,
               split="official dev", rep=-1, synthetic=False)
    publish(root / "dev.json", doc)
    print(len(ids), meta["bytes"])


if __name__ == "__main__":
    export_dev(Path(sys.argv[1]))
