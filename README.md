# Cascade Hunters · Measuring the twist in bilayer graphene

[ML for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) · [Challenge 2.3](https://omniscale-ai.github.io/cascade-hunters/) · Nikita Sevriukov, Artyom Sokolov and Artem Skorobogatov

**[Two-page report](docs/submission/Cascade-Hunters.pdf)** · [Reproduce the predictions](#reproduce-the-predictions) · **[Open the interactive lab](https://aeskod.github.io/microscopy-hack/index.html)** · [Русская документация](README.ru.md)

**Can we measure the angle between two graphene sheets from a tunnelling spectrum?** A shift in voltage calibration can mimic a change in twist angle. Our method, **Probe**, accounts for that shift. It recovered all three material parameters on **60 of 60 simulated development maps**, up from 43 with the organizers’ baseline. On real graphene, two angles fit almost equally well.

![Simulated conductance map, aligned template and a voltage slice showing the fitted peak overlapping the input.](docs/submission/calibration.png)

*On map `pe_2659`, calibration moved the correct template (1.02°, 8, 0.8) from 18th place to first. At a gate voltage of +19 V, the predicted peak moved from −7.8 mV to −23 mV, exactly where it appears in the input.*

## How Probe finds a match

As electrons enter the sample, bright ridges in the conductance map repeatedly shift and restart. These patterns are called **cascades**. Each of the organizers’ 86 simulated maps corresponds to a twist angle θ, a dielectric constant ε and a ratio of tunnelling amplitudes w₀/w₁.

[Probe](src/cascade_matcher/physical.py) fits the gate calibration, bias shift and spectral broadening separately for each template, then ranks the templates by cosine similarity. Allowing the bias shift to vary with electron filling raised exact matches from 51 to 60 compared with a constant shift.

| Public development set | All three parameters correct | Within tolerance | Weighted score |
| :--- | ---: | ---: | ---: |
| Organizers’ baseline | 43/60 | 51/60 | 83.33/100 |
| **Probe** | **60/60** | **60/60** | **100/100** |

The challenge allows errors of up to 0.02° in θ and 1 in ε, with w₀/w₁ unchanged. Hard cases carry three times the weight of easy ones. **The official score on the 240 hidden test maps is unknown.**

### How the hybrid matcher decides

Probe aligns the conductance maps. In parallel, [six neural networks](scripts/hybrid_infer.py) look for patterns in the Fourier spectrum, including the spacing between ridges. Three choose a template directly. The other three estimate the parameters and vote for the nearest template. The [hybrid](scripts/match_hybrid.py) uses these votes to decide between Probe’s top two candidates.

![Probe ranks 86 templates. Five or six votes for the runner-up promote it. A 3–3 split between the top two triggers a finer gate fit. Otherwise Probe’s first choice wins.](docs/submission/hybrid-flow.svg)

**Why refit a tie?** On [one simulated map](tests/test_match_ties.py), Probe ranked 1.08° ahead of the true 1.06°. The networks split 3–3. A finer search over gate calibration reversed the ranking and recovered 1.06°.

Across [two runs totalling 480,000 synthetic maps](docs/matching.md), the hybrid missed 14 exact matches. All 14 stayed within tolerance. These simulations used the same 86 templates as the matcher. In a [separate stress test](docs/hybrid_stress_ru.md), adding a nonlinear gate error of up to 2.5 V pushed **12 of 86** predictions outside tolerance.

## What changes on real graphene?

We ranked the fits for [Wong et al.’s device A](https://doi.org/10.1038/s41586-020-2339-0) before checking the published angle. On the low-resolution scan, the best fit **(1.08°, 10, 0.7)** explained just **5.45%** of the conductance variance across 67 fillings and 73 bias values from −36 to +36 mV. The reported angle of 1.06° came second by just 0.004 nS in root mean square error. These spectra leave the three parameters poorly constrained.

![Two scans of Wong device A at adjacent fillings. The tallest peak switches in the low-resolution scan, while the fit errors at 1.06 and 1.08 degrees nearly coincide.](docs/submission/wong-peaks.png)

*An apparent 15 mV jump. Between fillings −1.8 and −1.7, the tallest peak switches from +15 to 0 mV in the low-resolution scan. [Tracking the peaks individually](docs/science/peak_tracks_ru.md) shows that each moves by at most 1 mV. What changes is which peak is taller.*

### What repeated when Wong and Oh measured the same device?

Wong et al. called the chip **device A** (Fig. 1c, about 6 K). Oh et al. called it **device B** (Fig. 1f, 0.20 K). We retrieved [Oh’s original scan](https://doi.org/10.5281/zenodo.5722484) because the challenge dataset omitted that panel. Both scans showed a dip in conductance at zero bias near filling ν = −2.

**The dip repeated, but the rest of the spectrum was a poor match.** We adjusted the gate calibration on part of each map and compared the spectral shapes in three filling ranges left out of the fit. In all three, Oh’s device B resembled a different chip measured by Oh more closely than it resembled Wong’s scan of the same chip.

The dip alone tells us little about the twist angle. The microscope settings differed, and we could not verify that both scans covered the same spot, so we cannot attribute the mismatch to temperature alone. [Full comparison and controls (in Russian)](docs/science/ipt_oh_repeat_independent_ru.md) · [Analysis code](scripts/science_ipt_oh_repeat_independent.py)

## How reliable is the simulator?

- **Speed and agreement.** Our [CUDA solver](src/ipt_gpu/) ran five selected sweeps in 12.58 s on an NVIDIA A100, about **100× faster** than the original solver on a 14-thread Xeon Gold 6348 (1,256.49 s). At 193 of 202 points where both solvers converged, both spectra agreed within 1% relative L₂ error. At the other nine, at least one spectrum differed by more than 20%.
- **Physical consistency.** For [two finite impurity models](docs/science/ipt_global_ru.md), we showed that every solution of the iterated perturbation theory (IPT) equations violates a physical bound on electron pair occupancy. The proof is specific to those models.
- **Independent benchmark.** Against [published quantum Monte Carlo results](https://zenodo.org/records/13378388) at 39 nominal fillings, our [CT-HYB solver](src/cascade_science/cthyb.py) reduced the root mean square error in chemical potential μc from 6.54 meV with IPT to 0.263 meV on the same lattice. [Benchmark details](docs/science/ipt_observations_ru.md)

## Literature search with Valency MCP

We used Valency MCP to search beyond the graphene literature for ways to track overlapping peaks. The search led us to [speech analysis](docs/science/methods_from_other_fields_ru.md), where researchers follow individual frequencies across successive frames of audio. We adapted that approach to follow peaks across neighbouring graphene spectra, even when a different peak became the tallest.

Valency also helped us find [Rai et al.’s published quantum Monte Carlo data](https://zenodo.org/records/13378388), an independent benchmark for comparing IPT and CT-HYB on the same lattice.

## Reproduce the predictions

You need Git, [uv](https://docs.astral.sh/uv/) and a CPU. The project pins Python 3.12.16 and downloads about 300 MB of data. Run these commands in Bash or zsh from the repository root.

```sh
git submodule update --init --recursive
uv sync --locked
uv run --locked python scripts/download_data.py
export CASCADE_HUNTERS_DATA="$PWD/data/cascade-hunters-1f0c22f"
uv run --locked python scripts/check_setup.py
```

Compare both methods on the public development set, then generate and validate the test CSV.

```sh
mkdir -p outputs
out=$(mktemp -d outputs/predictions.XXXXXXXX)
uv run --locked python scripts/match_benchmark.py --split dev \
  --method baseline --method probe --output "$out/dev.json"
uv run --locked python scripts/match_submit.py --method probe \
  --output "$out/submission.csv" --progress-every 40
uv run --locked python scripts/match_submit.py --validate-only --output "$out/submission.csv"
```

Expect **60 exact Probe matches** and **240 validated test IDs**. The scripts only write local files. We omit optional uncertainty columns because we have no calibrated uncertainty estimates.

**Why do these commands run Probe alone?** The hybrid changed none of Probe’s 240 predictions on this dataset. The CPU commands above reproduce the frozen CSV byte for byte. Replaying the [six-network experiment](scripts/match_frozen.py) separately requires PyTorch and six trained checkpoints that are outside this repository.

<details>
<summary>Verify the CSV checksum</summary>

On macOS with Apple Silicon, `shasum -a 256 "$out/submission.csv"` returned

```text
f6c1f27f73a35cf88a36f0526a8d878ce3bd812a3b75face355196c60bd0cbb3
```

</details>

## Interactive lab

[Explore all 60 maps and the Wong A experiment in your browser](https://aeskod.github.io/microscopy-hack/index.html). You can also [download the offline lab](https://aeskod.github.io/microscopy-hack/Cascade-Hunters-12bit.zip), unzip it and open the HTML file in a browser.

Both demos use 12-bit synthetic templates. The model and residual columns in `_12bit.csv` exports are approximate. Rankings, scores, input measurements and Wong A fits retain their original precision. For full-precision exports, run the local server or [build the lossless HTML](lab/README.md#статическая-версия).

### Run the Python server locally

After setup, run `uv run --locked python scripts/lab.py` and open the local address it prints. On map `pe_2659`, select **Baseline** and click **Best match**. Click **Show source**, then switch to **Probe** to see the correct template move from 18th to first. Drag the vertical line to inspect the spectrum at any gate voltage.

To enable **Wong A experiment**, generate the fits in the lab’s default directory before starting the server. This step also writes the rankings, plots and fit summary to `outputs/science/`.

```sh
uv run --locked python scripts/science_wong.py --output outputs/science \
  --sobol-power 9 --seed 20261215 --draws 128
```

## Project history and credits

Before the hackathon launch we set up the project, built the first Probe matcher and CUDA simulator, tested the simulator and ran an initial analysis of Wong’s spectra. During the event we verified the revised dataset, developed and evaluated the hybrid, tested new distortions, tracked individual peaks and investigated the simulator’s physical limits.

We used the organizers’ [Cascade Hunters library and scoring code](https://github.com/omniscale-ai/cascade-hunters), [tbg-ipt solver](https://github.com/omniscale-ai/tbg-ipt) and [pinned dataset](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc). The model follows [Rai, Crippa et al.](https://doi.org/10.1103/PhysRevX.14.031045) and [Călugăru et al.](https://arxiv.org/abs/2303.03429). L. Crippa supplied the challenge’s quantum Monte Carlo reference data.

The figures show normalized and aligned simulated maps and resampled spectra from [Wong et al., Fig. 1c](https://doi.org/10.5281/zenodo.3653524). The Wong data, IPT templates and simulated maps are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Other datasets retain their own terms. We do not redistribute the Xiao or Yu data.

[Russian setup guide](README.ru.md#установка) · [Research notes](docs/science/ipt_index_ru.md) · [Contributing](CONTRIBUTING.md)
