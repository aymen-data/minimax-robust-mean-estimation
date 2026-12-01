"""Rotate the estimation axes within each standardized PCA pair; keep the test metric fixed.

Put this file beside classify_digits.py or pass --model-dir. The individual zero-angle
counts are checked against --reference (accuracy_runs.csv from the main experiment).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog


ANGLES = tuple(range(0, 91, 5))
METHODS = ("mean", "coordinate_median", "directional_median")


def rotated_frame(degrees):
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def solve_directional(blocks, angle, directions, constraints):
    # The points are row vectors; multiplying by the column-frame matrix gives
    # coordinates in the rotated system. We undo the change before restoring PCA units.
    axes = rotated_frame(angle)
    rotated = blocks @ axes
    projections = rotated @ directions.T
    targets = np.median(projections, axis=1)
    centres = np.empty((len(blocks), 2))
    for i, target in enumerate(targets):
        sol = linprog([0.0, 0.0, 1.0], A_ub=constraints, b_ub=np.r_[target, -target],
                      bounds=[(None, None), (None, None), (0, None)], method="highs-ds")
        if not sol.success:
            raise ValueError(sol.message)
        centres[i] = sol.x[:2]
    return centres @ axes.T


def evaluate(sample, scale, test_scores, labels, directions, constraints):
    nclass, num, dim = sample.shape
    blocks = (sample / scale).reshape(nclass, num, dim // 2, 2)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(nclass * dim // 2, num, 2)

    def predict(prototypes):
        d2 = np.sum((test_scores[:, None, :] - prototypes[None, :, :])**2, axis=2)
        return d2.argmin(axis=1)

    average = predict(sample.mean(axis=1))
    predicted = {}
    results = {}
    # All actual angles are solved directly. This also checks symmetry with the
    # concrete LP solver including its numerical convention for choosing a solution.
    for angle in ANGLES:
        axes = rotated_frame(angle)
        coord = np.median(blocks @ axes, axis=1) @ axes.T
        direct = solve_directional(blocks, angle, directions, constraints)
        for method, value in [("mean", average),
                              ("coordinate_median", predict(coord.reshape(nclass, dim)*scale)),
                              ("directional_median", predict(direct.reshape(nclass, dim)*scale))]:
            predicted[angle, method] = value
            results[angle, method] = (int((value == labels).sum()),
                                      int((value != predicted[0, method]).sum()))
    for method in METHODS:
        np.testing.assert_array_equal(predicted[0, method], predicted[90, method])
    np.testing.assert_array_equal(predicted[0, "directional_median"],
                                  predicted[45, "directional_median"])
    return results


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(args):
    sys.path.insert(0, str(args.model_dir.resolve()))
    from classify_digits import SEED, load_dataset, prepare, replace_images

    args.output.mkdir(parents=True, exist_ok=True)
    train, test = load_dataset(args.archive)
    scores, test_scores, labels, scale, _ = prepare(train, test)
    nclass, n, _ = scores.shape
    k = int(np.floor(n * .4))
    phi = 2 * np.pi * np.arange(16) / 16
    directions = np.column_stack((np.cos(phi), np.sin(phi)))
    constraints = np.c_[np.vstack([directions, -directions]), -np.ones(32)]
    with args.reference.open(encoding="utf-8-sig", newline="") as f:
        reference = {(r["scenario"], int(r["repeat"]), float(r["fraction"]), r["method"]):
                     int(r["correct"]) for r in csv.DictReader(f)}
    rows = []

    def record(sample, case, repeat):
        result = evaluate(sample, scale, test_scores, labels, directions, constraints)
        for (angle, method), (correct, changed) in result.items():
            if angle == 0:
                refkey = ("cyclic", 0, 0.0, method) if case == "clean" else (case, repeat, .4, method)
                assert correct == reference[refkey], (case, repeat, method, correct, reference[refkey])
            rows.append(dict(scenario=case, repeat=repeat, k=0 if case == "clean" else k,
                             per_class=n, angle_degrees=angle, method=method,
                             correct=correct, changed_from_zero=changed, n_test=len(labels),
                             accuracy=correct/len(labels)))

    record(scores, "clean", 0)
    for repeat in range(args.repeats):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, repeat]))
        order = np.stack([rng.permutation(n) for _ in range(nclass)])
        shifts = {"cyclic": np.ones(n, dtype=int), "mixed": rng.integers(1, nclass, size=n)}
        for case, offsets in shifts.items():
            record(replace_images(scores, order, offsets, k), case, repeat)
        print(f"Completed paired draw {repeat+1}/{args.repeats}", flush=True)
    summary = []
    ranges = []
    for case in ("clean", "cyclic", "mixed"):
        for method in METHODS:
            selected = [r for r in rows if r["scenario"] == case and r["method"] == method]
            at_zero = np.array([r["accuracy"] for r in selected if r["angle_degrees"] == 0])
            means = []
            changed_means = []
            for angle in ANGLES:
                at_angle = [r for r in selected if r["angle_degrees"] == angle]
                accuracy = np.array([r["accuracy"] for r in at_angle])
                changes = np.array([r["changed_from_zero"]/r["n_test"] for r in at_angle])
                delta = accuracy - at_zero
                means.append(accuracy.mean())
                changed_means.append(changes.mean())
                summary.append(dict(scenario=case, angle_degrees=angle, method=method,
                                    accuracy_mean=accuracy.mean(), draws=len(accuracy),
                                    delta_points=100*delta.mean(), change_rate_mean=changes.mean(),
                                    delta_p10=100*np.quantile(delta,.1),
                                    delta_p90=100*np.quantile(delta,.9)))
            means = np.array(means)
            by_draw = np.array([r["accuracy"] for r in selected]).reshape(-1,len(ANGLES))
            ranges.append(dict(scenario=case, method=method,
                               zero_percent=100*means[0], min_percent=100*means.min(),
                               max_percent=100*means.max(), range_points=100*np.ptp(means),
                               min_angle=ANGLES[int(np.argmin(means))],
                               max_angle=ANGLES[int(np.argmax(means))],
                               mean_draw_range_points=100*np.ptp(by_draw,axis=1).mean(),
                               max_change_percent=100*max(changed_means)))
    write(args.output / "rotation_runs.csv", rows)
    write(args.output / "rotation_summary.csv", summary)
    write(args.output / "rotation_ranges.csv", ranges)
    meta = dict(n_angles=len(ANGLES), degrees=list(ANGLES), directions=16, attacked_draws=args.repeats,
                n_test=len(labels), per_class=n, attacked_per_class=k, seed=SEED,
                clean_draws=1, metric="Euclidean in eight unstandardized training PCA scores",
                checks="All zero-angle counts match supplied reference. Predictions at 0 and "
                       "90 agree for all methods; at 0 and 45 for directional medians.")
    (args.output / "rotation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for r in ranges:
        print(r["scenario"], r["method"], round(r["min_percent"],3),
              round(r["max_percent"],3), round(r["range_points"],3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("."))
    parser.add_argument("--archive", type=Path, default=Path("optdigits.zip"))
    parser.add_argument("--reference", type=Path, default=Path("accuracy_runs.csv"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--repeats", type=int, default=24)
    parsed = parser.parse_args()
    if parsed.repeats < 1:
        parser.error("Require at least one paired draw.")
    run(parsed)
