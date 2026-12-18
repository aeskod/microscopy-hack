"""Evaluate analytic mixture bounds and finite-spectrum examples."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


KAPPA = 23.095
STATES = tuple(range(-4, 5))


def slope_interval(x, t, spread):
    r = math.exp(-KAPPA / t)
    even = sum((2 * j) ** 2 * r ** (j * j) for j in range(1, 5))
    odd = sum(((2 * j + 1) ** 2 - 1) * r ** (j * (j + 1)) for j in range(1, 4))
    tails = sum(
        j * (j + 1) * 10**j * math.exp((j * spread - KAPPA * j * (j + 1) / 2) / t)
        for j in range(1, 5)
    )
    variance_cap = min(0.25 + even / 2 + odd / 4, x * (1 - x) + tails)
    mix_factor = math.sinh(spread / (2 * t)) ** 2
    variance_floor = 2 * x * (1 - x) / (1 + math.sqrt(1 + 4 * mix_factor * x * (1 - x)))
    return [t / variance_cap, t / variance_floor]


def local_moments(mu, t, transition, gap):
    logits = [(mu - transition) * n / t - gap * n * (n - 1) / (2 * t) for n in STATES]
    maximum = max(logits)
    weights = [math.exp(value - maximum) for value in logits]
    denominator = sum(weights)
    mean = sum(weight * n for weight, n in zip(weights, STATES)) / denominator
    variance = sum(weight * (n - mean) ** 2 for weight, n in zip(weights, STATES)) / denominator
    return mean, variance


def mixture_at(x, t, cells, gap):
    left, right = -20.0, 20.0
    for _ in range(80):
        mu = (left + right) / 2
        mean = sum(weight * local_moments(mu, t, transition, gap)[0] for weight, transition in cells)
        if mean < x:
            left = mu
        else:
            right = mu
    mu = (left + right) / 2
    variance = sum(weight * local_moments(mu, t, transition, gap)[1] for weight, transition in cells)
    return mu, t / variance


def central_gap_example(t, spread):
    gap = 100.0
    cells = [(0.5, 0.0), (0.5, spread)]
    mu, slope = mixture_at(0.5, t, cells, gap)
    bound = slope_interval(0.5, t, spread)[1]
    assert math.isclose(mu, spread / 2, abs_tol=1e-10)
    assert math.isclose(slope, bound, rel_tol=1e-10)
    return {"t": t, "spread": spread, "gap": gap, "slope": slope}


def temperature_example(cells, points):
    gap = 100.0
    differences = []
    for t in (1.0, 3.5):
        left, center, right = [mixture_at(x, t, cells, gap)[0] for x in points]
        differences.append(right - 2 * center + left)
    return {
        "cells": cells,
        "gap": gap,
        "points": points,
        "second_differences": differences,
        "temperature_contrast": differences[1] - differences[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bounds = [
        {"x": x, "t": t, "spread": spread, "slope_interval": slope_interval(x, t, spread)}
        for t in (1.0, 3.5)
        for spread in (0.0, 2.0, 4.0, 6.0, 8.0)
        for x in (0.1, 0.25, 0.5)
    ]
    for record in bounds:
        x, t, spread = (record[key] for key in ("x", "t", "spread"))
        lower, upper = record["slope_interval"]
        for gap in (KAPPA, 100.0):
            for weight in (0.1, 0.25, 0.5, 0.75, 0.9):
                _, slope = mixture_at(x, t, [(weight, 0.0), (1 - weight, spread)], gap)
                assert lower - 1e-10 <= slope <= upper + 1e-10

    points = (0.6, 0.65, 0.7)
    uniform = temperature_example([(1.0, 0.0)], points)
    unequal = temperature_example([(0.75, 0.0), (0.25, 8.0)], points)
    assert uniform["temperature_contrast"] > 0.01
    assert unequal["temperature_contrast"] < -0.01
    result = {
        "study_revision": os.environ.get("STUDY_REVISION"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": [sys.executable, *sys.argv],
        "seed": None,
        "kappa": KAPPA,
        "bounds": bounds,
        "center_examples": [central_gap_example(t, 8.0) for t in (1.0, 3.5)],
        "temperature_examples": [uniform, unequal],
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
