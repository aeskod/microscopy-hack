"""Read-only inputs for Wong A and Oh A/B with author-file checksums (CC BY 4.0)."""
import argparse
from hashlib import md5
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from science_ipt_runs import data_path, digest

WONG = {
    "fig_1_bias_high_res": "fcf679da07ae1f6db4be3f3f246f59ee",
    "fig_1_bias_low_res": "273f394e63024fa893f222d79f08ee37",
    "fig_1_current_high_res": "13c43104d99ec682c1d7414f897374a3",
    "fig_1_current_low_res": "5d559b7b14eb4d74fed216ac255c8c3f",
    "fig_1_didv_high_res": "09820776c30f645449ad06f873ae41c1",
    "fig_1_didv_low_res": "ded0302261c38dff4b7a6b46ddbda936",
    "fig_1_gate_high_res": "36814a44ccbede98e89d79418e631497",
    "fig_1_gate_low_res": "d47b9a878ea3eb0cdfd7e00ffca75a8b",
}
OH = {
    "fig1c": "4c282729fc6993e92c8f2578f6f98040",
    "fig1d": "87dc738815b9b67720f0408b3c4d1002",
    "fig1f": "8c3ea5b80f0904d5290dfdad37fe1a39",
    "fig1g_1": "762a041dde9e9729a64ae3acab575a53",
    "fig1g_2": "73676e8ad7ca8f6d99f8febc018f6549",
}
EXTRA = {
    "ext_fig_2a": "45d94bced682e321e6a592ffd6f73aba",
    "ext_fig_2b": "5120b095b921991b5195bce8121fdfff",
    "ext_fig_2c": "9df3bbbee10e0e29bffaefc9ea40ab5e",
    "ext_fig_2d": "6d364b5fbdf97593ebd0dd980344039d",
}


def verify(folder, *, download=False, extra=False):
    out = {}
    if download:
        if folder.resolve().is_relative_to(data_path().resolve()):
            raise ValueError("Do not download to the snapshot")
        folder.mkdir(exist_ok=True, parents=True)
    for identifier, files in ((3653524, WONG | (EXTRA if extra else {})), (5722484, OH)):
        for key, checksum in files.items():
            file = folder/key
            if download and not file.exists():
                for url in [f"https://zenodo.org/records/{identifier}/files/{key}?download=1",
                            f"https://zenodo.org/api/records/{identifier}/files/{key}/content"]:
                    try:
                        with urlopen(url, timeout=90) as r:
                            raw = r.read(8_000_000)
                        if md5(raw, usedforsecurity=False).hexdigest() != checksum:
                            raise ValueError("Unexpected Zenodo content")
                    except (ValueError, OSError) as err:
                        print(key, err, flush=True)
                        continue
                    with file.open("xb") as dest:
                        dest.write(raw)
                    print("Verified", file, digest(file), flush=True)
                    break
            if md5(file.read_bytes(), usedforsecurity=False).hexdigest() != checksum:
                raise ValueError(f"Unexpected checksum for {file}")
            out[str(file)] = digest(file)
    return out


def oh_grid(file):
    raw = np.loadtxt(file)
    w, i = np.unique(raw[:, 0]*1000, return_inverse=True)
    v, j = np.unique(raw[:, 1], return_inverse=True)
    if len(raw) != len(v)*len(w) or len(np.unique(i*len(v)+j)) != len(raw):
        raise ValueError("Missing or repeated grid points")
    z = np.empty((len(w), len(v)))
    z[i, j] = raw[:, 2]
    return w, v, z


def compare(folder, sources):
    """Confirm published maps after unit conversion and sorting. Never adjust a data value."""
    result = {}
    for res in ("low", "high"):
        path = data_path()/f"experiment/wong2020/fig1c_{res}_res.npz"
        sources[str(path)] = digest(path)
        w, g, z, i = [np.loadtxt(folder/f"fig_1_{k}_{res}_res") for k in
                      ("bias", "gate", "didv", "current")]
        order = np.ix_(np.argsort(w), np.argsort(g))
        with np.load(path, allow_pickle=False) as f:
            for key, raw in [("bias", np.sort(w)*1000), ("gate", np.sort(g)),
                             ("didv", z[order]), ("current", i[order]*1.e9)]:
                result[res+"_"+key] = float(abs(raw-f[key]).max())
    for label in ("fig1c", "fig1d"):
        path = data_path()/f"experiment/oh2021/{label}.npz"
        sources[str(path)] = digest(path)
        w, g, z = oh_grid(folder/label)
        with np.load(path, allow_pickle=False) as f:
            for key, raw in [("bias", w.round(4)), ("gate", g.round(4)), ("didv", z)]:
                result[label+"_"+key] = float(abs(raw-f[key]).max())
    if max(result.values()) > 1.e-9:
        raise ValueError(f"Mismatch with published arrays: {result}")
    return result


def device_b(folder):
    w, v, z = oh_grid(folder/"fig1f")
    mask = np.isfinite(z).all(axis=0)
    if (z.shape != (401, 134) or mask.sum() != 133 or
            not np.isclose(v[~mask], -36.6).all() or np.isnan(z).sum() != 161):
        raise ValueError("Unexpected mask for the terminal trace")
    return dict(bias=w, gate=v[mask], didv=z[:, mask])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--extra", action="store_true", help="Also verify Extended Data Fig. 2")
    a = p.parse_args()
    sources = verify(a.folder, download=a.download, extra=a.extra)
    print(compare(a.folder, sources))
    print("Oh B, complete shape", device_b(a.folder)["didv"].shape)
    print("Verified files", len(sources))


if __name__ == "__main__":
    main()
