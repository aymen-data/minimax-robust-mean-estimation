# Minimax robust mean estimation under anisotropic Gaussian noise

**Numerical experiments and reproducibility materials — v2.4**

Aymen Hammami · SAMM (UR 4543), Université Paris 1 Panthéon-Sorbonne.

This repository candidate accompanies the manuscript *Minimax Robust Mean Estimation under Anisotropic Gaussian Noise and Star-Shaped Constraints: Sharp rates on Euclidean balls and known subspaces*. It studies mean estimation for a Gaussian distribution with known anisotropic covariance, a radius constraint in a known affine subspace, and a fixed budget of arbitrarily replaced observations. The numerical experiments examine selected robust estimators, including coordinate, directional and geometric medians.

The manuscript was deposited on HAL (record `hal-05886156`, version 1) and is still in moderation according to the last observed status. No public access, arXiv identifier or journal acceptance is asserted. The full manuscript and editorial correspondence are not distributed in this code-only edition.

## Results at a glance

| Numerical experiment | Scope |
|---|---|
| Gaussian benchmark | Three covariance spectra, three corruption budgets, two attack scenarios, four estimators and 200 shared replicates: 14,400 recorded squared losses |
| Handwritten digits | Official UCI test split (1,797 images), eight PCA coordinates, four estimators and 24 contaminated draws per scenario |
| Additional checks | Scalar risk, disk experiment, sample-size illustration, classification, margins, rotation sensitivity and median ranks |

The benchmarks describe the tested settings, not the worst-case minimax risk itself. The digits experiments are exploratory; uncertainty intervals describe the variability across contamination draws with the dataset fixed.

![Gaussian benchmark](audit_run/gauss/fig_gaussian_fr.png)

![Four classifiers](audit_run/digits/fig_classification_4_en.png)

## Getting started

Open [the notebook](Audit_Hammami_v2_4.ipynb) to inspect the executed numerical outputs. Use a fresh Python 3.13 environment for the verified local configuration (Python 3.13.5 on Linux). The original Windows/Python 3.12.14 dependency versions are preserved separately in `requirements-reference.txt`; those exact versions have not been independently installed in the new environment.

Linux / macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python execute_notebook.py
```

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe execute_notebook.py
```

The launcher writes a new executed notebook, `Audit_Hammami_v2_4_reexecute.ipynb`, and recalculates outputs under `audit_run/`. The rotations and Gaussian benchmark solve many small optimization problems. The data are bundled; the computations do not need a network connection after dependencies are installed. Run from a fresh copy if you wish to preserve the original audit outputs.

The notebook skips the optional bilingual source comparison unless both original manuscript `.tex` files are provided locally. The independent median-rank check still runs.

## Independent experiments

Run from the root with the environment activated:

```bash
python digits/verify_v23.py --root . --output audit_run/recomputed
python sample_size.py
python gauss/gaussian_benchmark.py --output audit_run/gauss --repeats 200
python gauss/plot_gaussian.py --data-dir audit_run/gauss --output audit_run/gauss
python digits/geometric_digits.py --ml-dir ml --output audit_run/digits
python digits/plot_geometric_digits.py --summary audit_run/digits/four_method_summary.csv --output-dir audit_run/digits
python ml/rotation_digits.py --model-dir ml --archive ml/optdigits.zip --reference ml/accuracy_runs.csv --output audit_run/recomputed/rotation
```

## Repository layout

| Path | Contents |
|---|---|
| `gauss/` | Gaussian simulation code, protocol and reference results |
| `digits/` | Four-method digit benchmark and paired comparisons |
| `ml/` | Earlier experiments, official dataset archive, classification and rotation results |
| `results/` | Archived scalar and anisotropic reference tables |
| `figures/`, `plot_en/` | Original bilingual figures and plotting scripts |
| `audit_run/` | Original archived run and comparison reports |
| `verification/2026-12-01/` | Separate evidence from the successful full rerun and the code-only final-cell checks |
| `CITATION.cff`, `DATA_LICENSE.md` | Software citation and third-party dataset attribution |

## Reproducibility verification

On 1 December 2026, the full original notebook completed all 13 code cells and produced three embedded figures in a Linux/Python 3.13.5 environment. All 14,400 Gaussian losses were compared by scenario and replicate; the maximum absolute difference was `7.993605777301127e-15`. The historical tables met their specified numerical tolerances. The labelled-equation comparison between the reference English and French sources passed for 48 displays, and a separate comparison between the English reference and the HAL LaTeX source also matched 48 labelled displays. These are numerical and textual checks, not independent validation of the mathematical proofs.

The present notebook preserves the outputs of the first eleven code cells from that successful run. Its last two cells were adapted to make the source comparison optional and executed separately against the real rerun results; an end-to-end rerun of the adapted notebook is not claimed. See [verification details](verification/2026-12-01/README.md).

## Data and citation

The original Optical Recognition of Handwritten Digits data are from E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, [DOI: 10.24432/C50P49](https://doi.org/10.24432/C50P49), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [DATA_LICENSE.md](DATA_LICENSE.md). Cite the software using [CITATION.cff](CITATION.cff).

No open-source license for the original research code has been assigned by the author in the supplied materials. The dataset license is separate; public visibility alone would not grant an open-source license. This release candidate should remain private until the author confirms rights and the applicable editorial conditions.
