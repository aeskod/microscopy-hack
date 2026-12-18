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


def pack_bank(bank):
    """Group equal byte positions for gzip. Never round the exported values."""
    grid = np.frombuffer(b"".join(bank), dtype="<f8").reshape(len(bank), -1)
    # Probe renders a centred float32 spectrum plus one. Only use that
    # representation when it reconstructs every original bit in the column.
    centred = (grid - 1).astype("<f4")
    restored = centred.astype("<f8") + 1
    compact = (restored.view("<u8") == grid.view("<u8")).all(axis=1)
    words = centred[compact].view("<u4")
    # Second differences of the bit patterns, modulo 2**32.
    for _ in range(2):
        words[:, 1:] -= words[:, :-1]
    planes = words.view("u1").reshape(-1, 4).T
    full = grid[~compact].view("u1").reshape(-1, 8).T
    return (len(bank).to_bytes(4, "little") + compact.tobytes()
            + planes.tobytes() + full.tobytes())


def pack_12bit(bank):
    """Quantize each spectrum on a square-root scale, reserving 4095 for maxima."""
    grid = np.frombuffer(b"".join(bank), dtype="<f8").reshape(len(bank), -1)
    low = grid.min(axis=1, keepdims=True)
    high = grid.max(axis=1, keepdims=True)
    span = high - low
    scaled = np.sqrt((grid - low) / np.where(span > 0, span, 1))
    codes = np.rint(4095 * scaled).astype(np.int32)
    codes[(grid != high) & (codes == 4095)] = 4094
    for _ in range(2):
        codes[:, 1:] -= codes[:, :-1]
    words = codes.ravel() & 4095
    top = words >> 8
    packed = top[::2].copy()
    packed[:len(top) // 2] |= top[1::2] << 4
    return (b"LABQ" + len(bank).to_bytes(4, "little") + low.tobytes() + high.tobytes()
            + words.astype("u1").tobytes() + packed.astype("u1").tobytes())


def write_data(site, lab, wong, *, quantize=False):
    def save(name, value):
        if not isinstance(value, bytes):
            value = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
        (site / f"{name}.bin").write_bytes(gzip.compress(value, compresslevel=6, mtime=0))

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
        # Keep the first screen self-contained for fast online loading.
        if quantize or sample != "pe_2659":
            result.pop("models", None)
        save(sample, {"comparison": result, "refs": refs})
        print(f"{i}/{len(samples)} {sample}", flush=True)
    for name, bank in banks.items():
        save(name, pack_12bit(bank) if quantize else pack_bank(bank))


def compact_text(data):
    """Encode 15 bits per pair using printable Windows-1252 characters."""
    alphabet = np.array([i for i in range(32, 127) if i != 60] + list(range(160, 248)), dtype="u1")
    bits = np.unpackbits(np.frombuffer(data, dtype="u1"))
    bits = np.pad(bits, (0, -bits.size % 15)).reshape(-1, 15)
    values = bits @ (1 << np.arange(14, -1, -1, dtype=np.uint16))
    digits = np.column_stack(divmod(values, len(alphabet)))
    return alphabet[digits].tobytes()


def build_html(site, offline, *, compact=False, quantize=False):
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
    if quantize:
        page = page.replace("<body>", '<body data-precision="12bit">')
        page = page.replace("<h2>Reading the maps</h2>", """<h2>Reading the maps</h2>
  <p>12-bit demo · Synthetic templates and their CSV residuals are approximate.
  Rankings and scores use the original precision. Inputs and Wong A fits are unchanged.</p>""")
    before, after = page.split("</body>")
    (site / "index.html").write_text(before + script + "</body>" + after)
    (site / ".nojekyll").touch()
    if compact:
        # Keep non-ASCII UI labels as HTML entities and JavaScript as UTF-8.
        before = before.replace('charset="utf-8"', 'charset="windows-1252"')
        script = '<script type="module" src="data:text/javascript;charset=utf-8;base64,' + b64encode(
            client.encode()
        ).decode("ascii") + '"></script>'
    with offline.open("wb") as out:
        out.write(before.encode("ascii", "xmlcharrefreplace") if compact else before.encode())
        for path in sorted(site.glob("*.bin")):
            data = path.read_bytes()
            blob = compact_text(data) if compact else b64encode(data)
            size = f' data-length="{len(data)}"' if compact else ""
            out.write(f'<script type="application/octet-stream" id="data-{path.stem}"{size}>'.encode())
            out.write(blob)
            out.write(b"</script>\n")
        out.write((script + "</body>" + after).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact", action="store_true", help="Use printable Windows-1252 for offline data")
    parser.add_argument("--12bit", dest="quantize", action="store_true",
                        help="Compress synthetic templates with peak-preserving 12-bit precision")
    args = parser.parse_args()
    os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data/cascade-hunters-1f0c22f"))
    sys.path.insert(0, str(ROOT / "src"))
    from lab_data import LabData
    from lab_wong import load_wong

    site = args.output / "site"
    site.mkdir(parents=True, exist_ok=False)
    write_data(site, LabData(), load_wong(), quantize=args.quantize)
    build_html(site, args.output / "Cascade-Hunters.html", compact=args.compact or args.quantize,
               quantize=args.quantize)
