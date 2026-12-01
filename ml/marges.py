"""Stability of directional nearest-centre predictions at 30% nominal contamination.

Run alongside classify_digits.py:
    python marges.py --archive optdigits.zip --output results
The distance gaps use the clean fitted classifier and unstandardized PCA scores.
"""
import argparse
from pathlib import Path

import numpy as np
from classify_digits import (SCENARIOS, SEED, directional_centres, load_dataset,
                             prepare, replace_images, write_csv)


def distances(test_scores, centers):
    return np.linalg.norm(test_scores[:, None, :] - centers[None, :, :], axis=2)


def run(archive, output):
    train, test = load_dataset(archive)
    scores, test_scores, _, scale, _ = prepare(train, test)
    clean_centers = directional_centres(scores, scale)
    clean_dist = distances(test_scores, clean_centers)
    clean_labels = np.argmin(clean_dist, axis=1)
    first_two = np.sort(clean_dist, axis=1)[:, :2]
    gaps = first_two[:, 1] - first_two[:, 0]
    thresholds = np.quantile(gaps, [.25, .50, .75])
    # Right-closed bins: first group includes values equal to its upper quartile.
    groups = np.searchsorted(thresholds, gaps, side="left")
    edges = np.r_[gaps.min(), thresholds, gaps.max()]
    classes, n, _ = scores.shape
    k = int(np.floor(.30 * n))
    repeats = 24
    runs = []
    for repeat in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, repeat]))
        order = np.stack([rng.permutation(n) for _ in range(classes)])
        shifts = {"cyclic": np.ones(n, dtype=int),
                  "mixed": rng.integers(1, classes, size=n)}
        for scenario in SCENARIOS:
            attacked = replace_images(scores, order, shifts[scenario], k)
            centers = directional_centres(attacked, scale)
            new_labels = np.argmin(distances(test_scores, centers), axis=1)
            changes = clean_labels != new_labels
            drift = np.max(np.linalg.norm(centers - clean_centers, axis=1))
            certified = gaps > 2 * drift
            assert not np.any(changes & certified)
            for quartile in range(4):
                members = groups == quartile
                runs.append(dict(scenario=scenario, draw=repeat, quartile=quartile+1,
                                 n_test=int(members.sum()), per_class=n, k=k,
                                 drift_max=float(drift),
                                 changed=int(np.sum(members & changes)),
                                 certified=int(np.sum(members & certified)),
                                 changed_certified=int(np.sum(members & changes & certified))))
    summary = []
    for scenario in SCENARIOS:
        for quartile in range(4):
            subset = [row for row in runs if row["scenario"] == scenario
                      and row["quartile"] == quartile+1]
            count = subset[0]["n_test"]
            drift_values = [row["drift_max"] for row in subset]
            rates = np.array([row["changed"] / count for row in subset])
            summary.append(dict(scenario=scenario, quartile=quartile+1,
                                gap_lower=edges[quartile],
                                gap_upper=edges[quartile+1], n_test=count,
                                draws=len(subset), per_class=n, k=k,
                                mean_change_rate=rates.mean(), sd_change_rate=rates.std(ddof=1),
                                mean_drift_max=np.mean(drift_values),
                                maximum_drift=np.max(drift_values),
                                certified_test_draw_pairs=sum(row["certified"] for row in subset),
                                changed_certified_test_draw_pairs=sum(row["changed_certified"] for row in subset)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "marge_resume.csv", summary)
    write_csv(output / "marge_tirages.csv", runs)
    for row in summary:
        print(row["scenario"], row["quartile"], row["n_test"], row["gap_lower"],
              row["gap_upper"], row["mean_change_rate"],
              row["mean_drift_max"], row["maximum_drift"], row["certified_test_draw_pairs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("optdigits.zip"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.archive, args.output)
