"""Nearest-centre classifiers on UCI Optical Recognition of Handwritten Digits.

Run: python classify_digits.py --output results
Requires Python 3.10+, NumPy and SciPy. No model or parameter is fitted on test data.
Data: E. Alpaydin and C. Kaynak, UCI (1998), doi:10.24432/C50P49, CC BY 4.0.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
from pathlib import Path
from urllib.request import urlopen
import zipfile

import numpy as np
import scipy
from scipy.optimize import linprog


ARCHIVE_URL = ("https://archive.ics.uci.edu/static/public/80/"
               "optical+recognition+of+handwritten+digits.zip")
ARCHIVE_SHA256 = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
SEED = 20261127
DIMENSION = 8
FRACTIONS = (0., .05, .10, .20, .30, .40)
METHODS = ("mean", "coordinate_median", "directional_median")
SCENARIOS = ("cyclic", "mixed")


def load_dataset(path):
    if not path.exists():
        with urlopen(ARCHIVE_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Unexpected download digest")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return [np.loadtxt(archive.open(name), delimiter=",", dtype=np.int32)
                for name in ("optdigits.tra", "optdigits.tes")]


def prepare(train, test):
    labels = train[:, -1]
    classes, counts = np.unique(labels, return_counts=True)
    assert np.array_equal(classes, np.arange(10))
    per_class = int(counts.min())
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 0]))
    ix = np.stack([rng.choice(np.flatnonzero(labels == cls), per_class, replace=False)
                   for cls in classes])
    images = train[ix, :-1].astype(float)
    flat = images.reshape(-1, images.shape[-1])
    center = flat.mean(axis=0)
    eigenval, eigenvec = np.linalg.eigh(np.cov(flat, rowvar=False))
    basis = eigenvec[:, -DIMENSION:][:, ::-1]
    # Canonical sign for each PCA axis.
    peak = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[peak, np.arange(DIMENSION)])
    scale = np.sqrt(eigenval[-DIMENSION:][::-1])
    train_scores = (images - center) @ basis
    test_scores = (test[:, :-1] - center) @ basis
    return train_scores, test_scores, test[:, -1], scale, eigenval


def directional_centres(sample, scale):
    # Four fixed pairs of adjacent PC scores; the direction net is fixed before fitting.
    angles = 2 * np.pi * np.arange(16) / 16
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    A = np.c_[np.vstack([directions, -directions]), -np.ones(32)]
    bounds = [(None, None), (None, None), (0, None)]
    centers = np.empty((len(sample), DIMENSION))
    for i, observations in enumerate(sample / scale):
        for j in range(0, DIMENSION, 2):
            projections = observations[:, j:j+2] @ directions.T
            medians = np.median(projections, axis=0)
            solution = linprog([0., 0., 1.], A_ub=A, b_ub=np.r_[medians, -medians],
                               bounds=bounds, method="highs-ds")
            if not solution.success:
                raise RuntimeError(solution.message)
            centers[i, j:j+2] = solution.x[:2] * scale[j:j+2]
    return centers


def correct_counts(sample, test_scores, test_labels, scale):
    prototypes = (sample.mean(axis=1), np.median(sample, axis=1),
                  directional_centres(sample, scale))
    counts = {}
    for method, centers in zip(METHODS, prototypes):
        distances = np.sum((test_scores[:, None, :] - centers[None, :, :])**2, axis=2)
        counts[method] = int((distances.argmin(axis=1) == test_labels).sum())
    return counts


def replace_images(scores, order, shifts, k):
    # At rank t, each recipient class c gets the image of class (c+shift[t]) mod 10.
    # This is a permutation: all images and the representation learner see the same pool.
    contaminated = scores.copy()
    ranks = np.arange(k)[None, :]
    classes = np.arange(len(scores))[:, None]
    donors = (classes + shifts[:k][None, :]) % len(scores)
    contaminated[classes, order[:, :k]] = scores[donors, order[donors, ranks]]
    return contaminated


def write_csv(output, rows):
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output, archive, repeats):
    output.mkdir(parents=True, exist_ok=True)
    train, test = load_dataset(archive)
    assert train.shape == (3823, 65) and test.shape == (1797, 65)
    scores, test_scores, test_labels, scale, eigenvalues = prepare(train, test)
    classes, n, _ = scores.shape
    clean = correct_counts(scores, test_scores, test_labels, scale)
    rows = []
    for repeat in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, repeat]))
        order = np.stack([rng.permutation(n) for _ in range(classes)])
        shifts_by_scenario = {"cyclic": np.ones(n, dtype=int),
                              "mixed": rng.integers(1, classes, size=n)}
        for scenario in SCENARIOS:
            for fraction in FRACTIONS:
                k = int(np.floor(n * fraction))
                counts = clean
                if k:
                    attacked = replace_images(scores, order, shifts_by_scenario[scenario], k)
                    if repeat == 0:
                        assert np.all(np.sum((attacked != scores).any(axis=2), axis=1) == k)
                        np.testing.assert_allclose(attacked.sum(axis=(0,1)),
                                                   scores.sum(axis=(0,1)), atol=1e-8)
                    counts = correct_counts(attacked, test_scores, test_labels, scale)
                for method in METHODS:
                    count = counts[method]
                    rows.append(dict(scenario=scenario, fraction=fraction, k_per_class=k,
                                     repeat=repeat, method=method, correct=count,
                                     n_test=len(test_labels), accuracy=count/len(test_labels)))
    write_csv(output / "accuracy_runs.csv", rows)
    summary = []
    for scenario in SCENARIOS:
        for fraction in FRACTIONS:
            for method in METHODS:
                values = np.array([r["accuracy"] for r in rows if r["scenario"] == scenario
                                   and r["fraction"] == fraction and r["method"] == method])
                summary.append(dict(scenario=scenario, fraction=fraction,
                                    k_per_class=int(n*fraction), method=method,
                                    accuracy_mean=values.mean(), accuracy_sd=values.std(ddof=1),
                                    accuracy_p10=np.quantile(values, .10),
                                    accuracy_p90=np.quantile(values, .90)))
    write_csv(output / "accuracy_summary.csv", summary)
    metadata = dict(dataset_doi="10.24432/C50P49", archive_sha256=ARCHIVE_SHA256,
                    numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                    seed=SEED, repeats=repeats, train_original=len(train),
                    train_balanced=classes*n, per_class=n, test_official=len(test),
                    test_counts=np.bincount(test_labels).tolist(),
                    eigenvalues= (scale**2).tolist(), pca_fraction_variance=float(
                        np.sum(scale**2)/np.sum(eigenvalues)), dimensions=DIMENSION)
    (output/"benchmark_metadata.json").write_text(json.dumps(metadata, indent=2),
                                                    encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    for row in summary:
        print(row["scenario"], row["fraction"], row["method"], round(100*row["accuracy_mean"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--archive", type=Path, default=Path("optdigits.zip"))
    parser.add_argument("--repeats", type=int, default=24)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least 2 replicates to report dispersion")
    run(args.output, args.archive, args.repeats)
