"""Build a static Pages site and a self-contained offline copy of the lab."""

import argparse
from base64 import b64encode
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab"


def encode_columns(models, bank):
    """Store repeated spectra once per template, preserving every binary64 value."""
    indices = {}
    for method, rows in models.items():
        grid = np.asarray(rows, dtype="<f8")
        if not np.isfinite(grid).all():
            raise ValueError("Non-finite spectrum")
        indices[method] = [bank.setdefault(col.tobytes(), len(bank)) for col in grid.T]
    return indices


def write_data(site, lab, wong):
    def save(name, value):
        if not isinstance(value, bytes):
            value = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
        (site / f"{name}.bin").write_bytes(gzip.compress(value, compresslevel=3, mtime=0))

    samples = lab.samples()
    save("samples", samples)
    save("wong", wong)
    banks = {name: {} for name in lab.templates()}
    for i, sample in enumerate(samples, 1):
        result = lab.compare(sample)
        refs = {}
        for candidate in result["candidates"]:
            name = candidate["name"]
            models = lab.models(sample, name)
            refs[name] = encode_columns(models, banks[name])
        save(sample, {"comparison": result, "refs": refs})
        print(f"{i}/{len(samples)} {sample}", flush=True)
    for name, bank in banks.items():
        save(name, b"".join(bank))


def build_html(site, offline):
    page = (LAB / "index.html").read_text()
    css = (LAB / "lab.css").read_text()
    page = page.replace('<link rel="stylesheet" href="/lab.css">', f"<style>{css}</style>")
    page = page.replace('<script type="module" src="/lab.js"></script>', '')
    client = (LAB / "lab.js").read_text()
    for source, module in (("plots", "plots"), ("request", "static")):
        encoded = b64encode((LAB / f"{module}.js").read_bytes()).decode("ascii")
        client = client.replace(f'"./{source}.js"', f'"data:text/javascript;base64,{encoded}"')
    script = f'<script type="module">\n{client}\n</script>'
    page = page.replace("Loading the local library", "Loading the lab")
    page = page.replace('<dialog id="info">', '<dialog id="info">\n  <p>Static edition · Rankings and fits were computed in Python for snapshot 1f0c22f.</p>')
    before, after = page.split("</body>")
    (site / "index.html").write_text(before + script + "</body>" + after)
    (site / ".nojekyll").touch()
    with offline.open("w") as out:
        out.write(before)
        for path in sorted(site.glob("*.bin")):
            blob = b64encode(path.read_bytes()).decode("ascii")
            out.write(f'<script type="application/octet-stream" id="data-{path.stem}">{blob}</script>\n')
        out.write(script + "</body>" + after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data/cascade-hunters-1f0c22f"))
    sys.path.insert(0, str(ROOT / "src"))
    from lab_data import LabData
    from lab_wong import load_wong

    site = args.output / "site"
    site.mkdir(parents=True, exist_ok=False)
    write_data(site, LabData(), load_wong())
    build_html(site, args.output / "Cascade-Hunters.html")
