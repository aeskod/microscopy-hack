"""Verify the original Wong AB maps against the two converted panels. No imputation."""
import argparse
from hashlib import md5
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from science_ipt_runs import data_path, digest

EXPECTED = {"bias": "d12111fa5255247c97724261e1553365", "gate": "af7062b87f7ded59b2925b1bafcdfaa4",
            "a": "df16016561478c19e3d3188918487919", "b": "b50040e09d7ad1aff43a6acf96dd9ccc"}


ADDITIONAL = {
    "ext_fig_5c": "bab1d3df4e58fbccfbb2d20c93e980cd",
    "ext_fig_5d": "0a16b3c4982f1ccb86b62d4d8eb95216",
    "ext_fig_4a_bias": "64ab6b327d7835c7ad2cd6d2fcc31afd",
    "ext_fig_4a_gate": "bba26fa1725e078a4a27e8ec5d6c96d6",
    "ext_fig_4a_didv": "1be16ea84a5090e050b8e4fea6bc9b30",
    "ext_fig_4a_current": "6463efa79ec1f05d16aadb6c26a73143",
    "ext_fig_4b_bias": "f1c92ccab881036cbe31cc096203736f",
    "ext_fig_4b_gate": "11a1fc645dcb786fa64bcb351af6565f",
    "ext_fig_4b_didv": "4884285d6cc0b3680f7d64958f5204be",
    "ext_fig_4b_current": "41179584281e8fa7076d90b494b019d8",
    "ext_fig_6": "907e858cb123f373809f8fe6bf97f232",
}


def original(path, key, download):
    expected = (EXPECTED | ADDITIONAL)[key]
    if download and not path.exists():
        for url in [f"https://zenodo.org/records/3653524/files/{path.name}?download=1",
                    f"https://zenodo.org/api/records/3653524/files/{path.name}/content"]:
            try:
                with urlopen(url, timeout=60) as f:
                    data = f.read(8_000_000)
                if md5(data, usedforsecurity=False).hexdigest() != expected:
                    raise ValueError("Wong AB checksum mismatch")
            except (OSError, ValueError) as exc:
                print(exc, flush=True)
                continue
            with path.open("xb") as dest:
                dest.write(data)
            break
    if md5(path.read_bytes(), usedforsecurity=False).hexdigest() != expected:
        raise ValueError(f"Author file changed {path}")
    return np.loadtxt(path)


def panels(folder, inputs, *, download=False):
    if download:
        if folder.resolve().is_relative_to(data_path().resolve()):
            raise ValueError("Do not write in the input snapshot")
        folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for key in "ab":
        files = [folder/f"fig_3{key}_{field}" for field in ("bias", "gate", "didv")]
        w, g, y = [original(p, t, download) for p, t in zip(files, ["bias", "gate", key], strict=True)]
        source = data_path()/f"experiment/wong2020/fig3{key}.npz"
        order = np.ix_(np.argsort(w), np.argsort(g))
        if (y.shape != (len(w), len(g)) or not np.isfinite(y).all()
                or len(np.unique(w)) != len(w) or len(np.unique(g)) != len(g)):
            raise ValueError("Missing or repeated AB measurement")
        with np.load(source, allow_pickle=False) as f:
            for label, values in [("bias", np.sort(w)*1.e3), ("gate", np.sort(g)), ("didv", y[order])]:
                if values.shape != f[label].shape or not np.allclose(values, f[label], atol=1.e-9, rtol=0):
                    raise ArithmeticError(f"{key} {label} differs: {np.max(abs(values-f[label]))}")
            result[key] = dict(w=f["bias"], gate=f["gate"], y=f["didv"].T)
        inputs.update({str(path): digest(path) for path in files+[source]})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--extra", action="store_true")
    args = ap.parse_args()
    src = {}
    data = panels(args.folder, src, download=args.download)
    for key, q in data.items():
        print(key, q["w"][[0, -1]], q["gate"][[0, -1]], q["y"].shape, q["y"].min(), q["y"].max())
    if args.extra:
        for k in ADDITIONAL:
            file = args.folder/k
            try:
                table = original(file, k, args.download)
            except FileNotFoundError:
                print(k, "unavailable")
                continue
            src[str(file)] = digest(file)
            print(k, table.shape, np.nanmin(table), np.nanmax(table), np.isnan(table).sum(), flush=True)
        if any(str(args.folder/k) not in src for k in ADDITIONAL):
            raise ValueError("Missing files")
    print(src)


if __name__ == "__main__":
    main()
