"""Check Zhang Fig. 2b/c against Source Data 2, keep calibrated and published curves separate."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.integrate import cumulative_trapezoid

from science_ipt_benchmarks import GRID, ZHANG, rms
from science_ipt_runs import data_path, digest, prepare
from science_ipt_weights import write_csv

COMPRESSIBILITY = "experiment/zhang2026/fig2b_dmu_dn.npz"
NAME = "41467_2026_76179_MOESM4_ESM.xlsx"
HASH = "275c1fcbb3df455996565c0e022c155a620d65f8c836273931851f2d4216312f"
URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13575161/supplementaryFiles"
# 1e12 cm^-2, as measured through Landau/Chern fans in Methods.
DENSITY = .67
# Read from Fig. 2c, bottom to top of legend. The xlsx itself has no headers.
TEMPS = [4.6, 5.76, 7.15, 8.56, 10.16, 11.46, 12.76, 14.26, 15.9,
         17.9, 20.19, 24.39, 28.47, 31.96, 35.45, 40.8]


def source(path):
    with ZipFile(path) as archive:
        with archive.open(NAME) as f:
            raw = f.read(2_000_000)
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("Source Data 2 changed")
    with ZipFile(BytesIO(raw)) as x:
        names = ElementTree.fromstring(x.read("xl/workbook.xml")).findall(".//{*}sheet")
        if [s.attrib["name"] for s in names] != ["Fig2a", "Fig2b"]:
            raise ValueError("Unexpected original worksheets")
        # Source Data 2 uses only numeric cells throughout these two rectangular sheets.
        sheets = []
        for i in (1, 2):
            doc = ElementTree.fromstring(x.read(f"xl/worksheets/sheet{i}.xml"))
            sheets.append(np.array([[float(c.findtext("{*}v")) for c in r] for r in doc.findall(".//{*}row")]))
    return sheets


def checked(path):
    b, c = source(path)
    if b.shape != (79*301, 3) or c.shape != (246, 17):
        raise ValueError("Unexpected shape")
    b = b.reshape(79, 301, 3)
    with np.load(data_path()/COMPRESSIBILITY, allow_pickle=False) as f:
        nu, temp, d = f["nu"], f["T_K"], f["dmu_dn"]
    with np.load(data_path()/ZHANG, allow_pickle=False) as f:
        axis, labels, mu = f["nu"], f["T_K"], f["mu_meV"]
    if not (np.all(b[:, :, 0] == nu) and np.all(b[:, :, 1] == temp[:, None])
            and np.array_equal(b[:, :, 2], d) and np.array_equal(c[:, 0], axis)
            and np.array_equal(c[:, 1:].T, mu) and np.array_equal(labels, TEMPS)):
        raise ValueError("Different local conversion or temperature label")
    if (min(np.diff(nu)) <= 0 or min(np.diff(axis)) <= 0 or min(np.diff(temp)) < 0 or
            max(nu[0], axis[0]) > 0 or min(nu[-1], axis[-1]) < 3.8):
        raise ValueError("Not in calibrated domain")
    return nu, temp, d, axis, labels, mu


def integral(x, axis, values):
    """Exact integral of the piecewise linear interpolant from 0. Never extrapolate or clip."""
    full = np.unique(np.r_[axis, 0., x])
    result = cumulative_trapezoid(np.interp(full, axis, values), full, initial=0.)
    return result[np.searchsorted(full, x)] - result[np.searchsorted(full, 0.)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/primary/zhang/supplementaryFiles_"))
    a = ap.parse_args()
    nu, temp, d, axis, labels, mu = checked(a.source)
    keep = (axis >= 0) & (axis <= 3.8)
    x = axis[keep]
    points, diagnostics = [], []
    response = np.array([integral(x, nu, row) for row in d])
    for t, curve in zip(labels, mu, strict=True):
        near = int(np.argmin(abs(temp-t)))
        y = curve[keep]-np.interp(0., axis, curve)
        # Relative shape only. Never replace the measured density by this coefficient.
        amp = (response@y)/(response**2).sum(axis=1)
        err = np.sqrt(np.mean((response*amp[:, None]-y)**2, axis=1))
        deriv = np.diff(y)/np.diff(x)
        dlin = np.interp((x[1:]+x[:-1])/2, nu, d[near])
        diagnostics.append(dict(T=t, nearest_K=temp[near], idx=near, n=len(x),
                                calibrated_rmse=rms(DENSITY*response[near]-y),
                                fitted_density=amp[near], fitted_rmse=err[near],
                                slope_density=dlin@deriv/(dlin@dlin),
                                slope_corr=np.corrcoef(deriv, dlin)[0, 1],
                                best_shape_temp=temp[err.argmin()], best_shape_rmse=err.min()))
        grid = np.interp(GRID, axis, curve)
        b = DENSITY*integral(GRID, nu, d[near])
        for v, val_c, val_b in zip(GRID, grid-grid[0], b, strict=True):
            points.append(dict(T=t, nearest_K=temp[near], nu=v, fig2c=val_c, fig2b=val_b))
    prepare(a.out, file=NAME, url=URL, sha256=HASH, inputs={p: digest(data_path()/p)
            for p in [COMPRESSIBILITY, ZHANG]}, density=DENSITY, grid=GRID.tolist(), rng=None,
            xlsx_header=False, exact_numeric_match=True, repeated_lowest=int(sum(temp == min(temp))))
    write_csv(a.out/"calibration.csv", diagnostics)
    write_csv(a.out/"curves.csv", points)
    for r in diagnostics:
        if r["T"] in (11.46, 35.45, 40.8):
            print(r)


if __name__ == "__main__":
    main()
