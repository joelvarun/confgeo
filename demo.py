"""confgeo demo: benchmark voting strategies on simulated reasoning traces.

Generates a set of problems with multiple reasoning traces per problem,
extracts confidence geometry features, trains a scorer on a calibration
split, and evaluates four voting strategies on held-out test problems.

Results are saved to results.json for chart generation and printed to stdout.
"""

import json
import time
import numpy as np

from confgeo.simulator import simulate_problem_set
from confgeo.trajectory import ConfidenceTrajectory
from confgeo.geometry import compute_features
from confgeo.scorer import GeometryScorer
from confgeo.voting import (
    majority_vote,
    confidence_weighted_vote,
    geometry_weighted_vote,
    oracle_vote,
)

# Configuration

N_PROBLEMS = 500
K_TRACES = 16
CALIBRATION_SPLIT = 200  # first 200 for training, rest for evaluation
SEED = 42

DIFFICULTY_BINS = {
    "Hard (0.15-0.35)": (0.15, 0.35),
    "Medium (0.35-0.60)": (0.35, 0.60),
    "Easy (0.60-0.85)": (0.60, 0.85),
}


def main():
    print(f"confgeo demo: {N_PROBLEMS} problems, {K_TRACES} traces each\n")

    # 1. Generate synthetic reasoning traces
    print("[1/4] Generating simulated reasoning traces...")
    t0 = time.time()
    problems = simulate_problem_set(N_PROBLEMS, K_TRACES, seed=SEED)
    print(f"      Done in {time.time() - t0:.1f}s\n")

    # 2. Extract features from all traces
    print("[2/4] Extracting confidence geometry features...")
    t0 = time.time()
    for problem in problems:
        for trace in problem["traces"]:
            traj = ConfidenceTrajectory(trace["logprobs"])
            trace["trajectory"] = traj
            trace["features"] = compute_features(traj)
    print(f"      Done in {time.time() - t0:.1f}s\n")

    # 3. Train scorer on calibration split
    print("[3/4] Training geometry scorer on calibration set...")
    t0 = time.time()
    cal_problems = problems[:CALIBRATION_SPLIT]
    test_problems = problems[CALIBRATION_SPLIT:]

    cal_features = []
    cal_labels = []
    for problem in cal_problems:
        for trace in problem["traces"]:
            cal_features.append(trace["features"])
            cal_labels.append(1 if trace["correct"] else 0)

    scorer = GeometryScorer()
    scorer.fit(cal_features, np.array(cal_labels))
    print(f"      Done in {time.time() - t0:.3f}s")

    # Show learned feature importances
    importances = scorer.feature_importances()
    print("      Feature importances:")
    for name, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"        {name:20s} {imp:.4f}")
    print()

    # 4. Evaluate voting strategies on test set
    print("[4/4] Evaluating voting strategies on test set...")
    t0 = time.time()

    strategies = {
        "Majority Vote": [],
        "Final-Token Conf": [],
        "Mean Conf": [],
        "Geometry (ours)": [],
        "Oracle (upper bound)": [],
    }

    # Per-problem evaluation
    for problem in test_problems:
        gt = problem["ground_truth"]
        answers = [t["answer"] for t in problem["traces"]]
        trajectories = [t["trajectory"] for t in problem["traces"]]
        labels = [t["correct"] for t in problem["traces"]]

        # Majority vote
        strategies["Majority Vote"].append(majority_vote(answers) == gt)

        # Final-token confidence weighted
        final_confs = np.array([
            np.exp(t["logprobs"][-1]) for t in problem["traces"]
        ])
        strategies["Final-Token Conf"].append(
            confidence_weighted_vote(answers, final_confs) == gt
        )

        # Mean confidence weighted
        mean_confs = np.array([
            np.mean(np.exp(t["logprobs"])) for t in problem["traces"]
        ])
        strategies["Mean Conf"].append(
            confidence_weighted_vote(answers, mean_confs) == gt
        )

        # Geometry weighted (ours)
        strategies["Geometry (ours)"].append(
            geometry_weighted_vote(answers, trajectories, scorer) == gt
        )

        # Oracle (upper bound)
        strategies["Oracle (upper bound)"].append(
            oracle_vote(answers, labels) == gt
        )

    eval_time = time.time() - t0

    # Compute overall accuracies
    overall = {}
    for name, results in strategies.items():
        overall[name] = float(np.mean(results) * 100)

    # Compute per-bin accuracies
    per_bin = {}
    for bin_name, (lo, hi) in DIFFICULTY_BINS.items():
        bin_mask = [
            lo <= p["difficulty"] < hi for p in test_problems
        ]
        bin_results = {}
        for strat_name, results in strategies.items():
            bin_vals = [r for r, m in zip(results, bin_mask) if m]
            bin_results[strat_name] = float(np.mean(bin_vals) * 100) if bin_vals else 0.0
        per_bin[bin_name] = bin_results

    # Print results
    n_test = len(test_problems)
    print(f"      Done in {eval_time:.1f}s ({n_test} test problems)\n")

    print("=" * 60)
    print("OVERALL ACCURACY")
    print("=" * 60)
    for name, acc in overall.items():
        marker = " <--" if name == "Geometry (ours)" else ""
        print(f"  {name:25s} {acc:6.1f}%{marker}")
    print()

    print("=" * 60)
    print("ACCURACY BY DIFFICULTY BIN")
    print("=" * 60)
    for bin_name, bin_results in per_bin.items():
        print(f"\n  {bin_name}:")
        for strat_name, acc in bin_results.items():
            marker = " <--" if strat_name == "Geometry (ours)" else ""
            print(f"    {strat_name:25s} {acc:6.1f}%{marker}")

    # Compute improvement stats
    geo_acc = overall["Geometry (ours)"]
    maj_acc = overall["Majority Vote"]
    improvement = geo_acc - maj_acc
    relative_improvement = (improvement / maj_acc) * 100 if maj_acc > 0 else 0

    print(f"\n{'=' * 60}")
    print(f"Geometry voting improves over majority vote by "
          f"{improvement:.1f} percentage points ({relative_improvement:.1f}% relative)")

    hard_geo = per_bin["Hard (0.15-0.35)"]["Geometry (ours)"]
    hard_maj = per_bin["Hard (0.15-0.35)"]["Majority Vote"]
    hard_improvement = hard_geo - hard_maj
    print(f"On hard problems specifically: +{hard_improvement:.1f} percentage points")
    print(f"{'=' * 60}\n")

    # Save results for plotting
    output = {
        "overall": overall,
        "per_bin": per_bin,
        "config": {
            "n_problems": N_PROBLEMS,
            "k_traces": K_TRACES,
            "calibration_split": CALIBRATION_SPLIT,
            "n_test": n_test,
            "seed": SEED,
        },
        "feature_importances": importances,
    }
    with open("results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Results saved to results.json")

    return overall


if __name__ == "__main__":
    main()
