"""Adversarial controls for the Zhang static THF temperature contrast."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import roots_legendre

from cascade_science.static_thf import KB, Material, Static, hex_rule, matrices
from cascade_science.strained_atom import Quartets
from science_ipt_zhang import DENSITY, HASH, ZHANG, checked, integral


TEMPS = (11.40675, 40.75045)
FILLS = np.arange(8) / 10


def shape(delta):
    return {"k": float(delta[1] - 2 * delta[3] + delta[5]),
            "at_07": float(delta[7]), "delta": delta.tolist()}


class Quadrature(Static):
    def __init__(self, material, order, geometry):
        if geometry == "hexagon":
            super().__init__(material, order)
            return
        self.p = material
        if geometry == "affine":
            k, weight = hex_rule(material, order)
            epsilon_x = -material.strain
            epsilon_y = material.poisson * material.strain
            angle = np.deg2rad(material.theta)
            # Linearized difference of reciprocal bases: theta J - strain.
            k = k.real + 1j * k.imag + (-epsilon_x * k.imag + 1j * epsilon_y * k.real) / angle
        else:
            raw, weights = roots_legendre(2 * order)
            r2 = (raw + 1) / 2
            angles = 2 * np.pi * np.arange(12 * order) / (12 * order)
            radius = material.radius * np.sqrt(3 * np.sqrt(3) / (2 * np.pi))
            k = (radius * np.sqrt(r2[:, None]) * np.exp(1j * angles)).ravel()
            weight = np.repeat(weights / (2 * len(angles)), len(angles))
        self.h = matrices(material, k)
        self.mass = 4 * np.repeat(weight, 4)


def evaluate(material, order, geometry, stability):
    model = Quadrature(material, order, geometry)
    potentials = {field: [] for field in ("mu", "atom_field", "c_field", "wrong_c_charge")}
    lower_total_curvatures = []
    partition = []
    for temp in TEMPS:
        sol = [model.solve(float(nu), temp) for nu in FILLS]
        potentials["mu"].append([r.mu for r in sol])
        potentials["atom_field"].append([r.a for r in sol])
        potentials["c_field"].append([r.b for r in sol])
        potentials["wrong_c_charge"].append([r.mu - material.l*r.y for r in sol])
        partition.append([r.y for r in sol])
        if not stability:
            continue
        t = KB * temp
        cell = Quartets(t, material.u, material.splitting)
        for nu in np.linspace(0, 4, 161):
            r = model.solve(nu, temp)
            c = model.bands(r.x, r.b, t)
            s = material.d * c.cross
            h_yy = material.l + 1/c.chi
            h_xy = material.w + s/c.chi
            h_xx = t/cell.field(r.a).variance + s*s/c.chi - material.d**2*c.bound
            # h_xx is a lower bound. Since partition curvature is positive,
            # replacing h_xx by a lower bound can only reduce this Schur complement.
            bound = h_yy - (h_xy - h_yy)**2 / (h_xx + h_yy - 2*h_xy)
            lower_total_curvatures.append((float(bound), float(nu), temp))
    shapes = {field: shape(np.diff(np.array(rows) - np.array(rows)[:, :1], axis=0)[0])
              for field, rows in potentials.items()}
    return {"shapes": shapes, "c_charge": partition,
            "sampled_total_curvature_min": min(lower_total_curvatures, default=None)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--order", type=int, default=11)
    cli.add_argument("--root", type=Path, default=Path("outputs/primary/zhang"))
    args = cli.parse_args()
    archive = args.root / "supplementaryFiles_"
    nu, temp, inv_comp, x, labels, mu = checked(archive)
    indices = [int(np.flatnonzero(temp == value)[0]) for value in TEMPS]
    measured = DENSITY * integral(FILLS, nu, inv_comp[indices[1]] - inv_comp[indices[0]])
    experiment = {"fig2b": shape(measured)}
    for low in (10.16, 11.46, 12.76):
        for high in (35.45, 40.8):
            lo, hi = [int(np.flatnonzero(labels == q)[0]) for q in (low, high)]
            curve = np.interp(FILLS, x, mu[hi] - mu[lo])
            experiment[f"fig2c_{low}_{high}"] = shape(curve - curve[0])

    p = Material()
    si = replace(p, mf=4252.)
    v1 = replace(p, c=7011., cp=-5017., mp=-4578., mf=4252., s=-1, m=-3.7, v=-4300.)
    specs = {
        "v3": (p, "hexagon"), "v3_si_split": (si, "hexagon"), "v1": (v1, "hexagon"),
        "v3_si_affine": (si, "affine"), "v3_si_equal_area_disk": (si, "disk"),
        "v3_si_geometric_l": (replace(si, l=4*np.pi*60*4*si.density), "hexagon"),
        "v3_si_angle_low": (replace(si, theta=1.04), "hexagon"),
        "v3_si_angle_high": (replace(si, theta=1.08), "hexagon"),
    }
    runs = {label: evaluate(material, args.order, geometry, label == "v3")
            for label, (material, geometry) in specs.items()}
    si_name = "41467_2026_76179_MOESM1_ESM.pdf"
    with ZipFile(archive) as source:
        si_hash = hashlib.sha256(source.read(si_name)).hexdigest()
    result = {"order": args.order, "temperatures": TEMPS, "source_data_sha256": HASH,
              "si_sha256": si_hash, "snapshot_panel": ZHANG, "experiment": experiment, "runs": runs}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
