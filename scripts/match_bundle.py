"""Build a local inference-only ZIP from explicit sources, a torch lock and six weights."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = Path("external/cascade-hunters")
SCRIPTS = ("match_frozen", "match_hybrid", "match_submit", "hybrid_infer", "download_data",
           "cnn_bench", "cnn_scale_data", "cnn_scale_metrics", "cnn_scale_train")
MATCHER = ("__init__", "matcher", "physical", "hybrid")
LIBRARY = ("__init__", "_pseudo_set", "_pseudoexp", "baseline", "features", "forward",
           "io", "params", "score", "style")


def build(lock, weights, out):
    data = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not data.is_absolute() or out.resolve().is_relative_to(data.resolve()):
        raise ValueError("Set absolute CASCADE_HUNTERS_DATA and choose an output outside it")
    from hybrid_infer import CHECKPOINTS, HEADS, SEEDS
    files = {"README.md": ROOT / "docs/hybrid_bundle_ru.md", ".python-version": ROOT / ".python-version",
             "pyproject.toml": lock / "pyproject.toml", "uv.lock": lock / "uv.lock"}
    for folder, modules in (("scripts", SCRIPTS), ("src/cascade_matcher", MATCHER),
                            ("external/cascade-hunters/src/cascade_hunters", LIBRARY)):
        for name in modules:
            path = f"{folder}/{name}.py"
            files[path] = ROOT / path
    for name in ("LICENSE", "README.md", "pyproject.toml"):
        files[str(OFFICIAL / name)] = ROOT / OFFICIAL / name
    for head in HEADS:
        for seed in SEEDS:
            name = f"C-{seed}-{head}/161280.pt"
            path = weights / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINTS[f"{head}{seed}"]:
                raise ValueError(f"Wrong weights: {path}")
            files[f"weights/{name}"] = path
    payload = {}
    for name, path in files.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file: {path}")
        payload[name] = path.read_bytes()
    versions = []
    for folder in (Path("."), OFFICIAL):
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / folder, text=True)
        versions.append(f"{folder} {revision}")
    payload["BASE_COMMITS"] = "".join(versions).encode()
    payload["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(payload.items())
    ).encode()
    out.mkdir(parents=True, exist_ok=False)
    archive = out / "cascade-hybrid-v1.zip"
    with ZipFile(archive, "x") as bundle:
        for name, data in sorted(payload.items()):
            bundle.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (out / "SHA256SUMS").write_text(f"{digest}  {archive.name}\n")
    print(archive, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.lock, args.weights, args.out)
