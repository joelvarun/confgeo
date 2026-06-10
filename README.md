# confgeo

Confidence geometry scoring for LLM reasoning trace selection.

## Problem

When using repeated sampling (self-consistency) to improve LLM reasoning accuracy, the standard approach is majority voting: sample N reasoning traces and pick the most common answer. This works well on easy problems where most traces are correct. On hard problems, where the majority of traces are wrong, majority voting fails badly (36% accuracy in our benchmark). Naive confidence weighting (using mean or final-token probability) helps, but treats each token's confidence as independent, ignoring the trajectory shape.

Recent work (Wang et al., 2026; arxiv 2605.16824, 2605.25244) shows that the geometric shape of token-level confidence over a reasoning trace carries a strong signal about correctness. Correct traces tend to exhibit a characteristic "insight transition": moderate confidence during exploration, followed by a jump to high, stable confidence once the model converges on the answer. Incorrect traces wander without convergence, or converge confidently on the wrong path.

No existing tool extracts and operationalizes these geometric features for answer selection.

## What It Does

confgeo extracts seven geometric features from the token-level confidence trajectory of each reasoning trace, trains a lightweight logistic regression scorer on a small calibration set, and uses the learned scores as voting weights for answer selection. The full pipeline:

1. **Trajectory extraction**: Converts raw per-token logprobs into a `ConfidenceTrajectory` object with windowed statistics and resampling.
2. **Feature computation**: Computes slope, tail gain, monotonicity, stability, curvature, tail confidence, and linearity from each trajectory.
3. **Scorer training**: Fits a standardized logistic regression on labeled calibration traces (correct vs. incorrect) using the seven features.
4. **Geometry-weighted voting**: Each trace's vote is weighted by the scorer's P(correct) estimate, and the highest-weighted answer wins.

The scorer is cheap to train (30ms on 3,200 traces) and adds negligible overhead at inference time. It works as a drop-in replacement for majority voting in any self-consistency pipeline.

## Why It Is Interesting

This implements the core insight from two May 2026 papers that have not yet been packaged as a reusable tool:

- **Confidence Geometry** (arxiv 2605.16824): Demonstrates that correct and incorrect reasoning traces form geometrically separable clusters in the space of confidence trajectories, measurable via the Davies-Bouldin index.
- **Confidence Dynamic Gain** (arxiv 2605.25244): Shows that correct traces exhibit positive confidence gain over time, while incorrect traces show attenuated or declining confidence.

confgeo combines these insights into a practical library with a clean API. The key differentiator over simpler confidence-weighting schemes is that it captures the *shape* of the trajectory (how confidence evolves), not just pointwise values (mean or final confidence). This shape encodes whether the model genuinely converged on an answer or wandered into one by chance.

## Architecture

The system has four layers: trajectory extraction from raw logprobs, geometric feature computation, scorer training/inference, and voting aggregation.

```mermaid
graph TD
    A[Token Logprobs] --> B[ConfidenceTrajectory]
    B --> C[Geometric Feature Extraction]
    C --> D{GeometryScorer}
    D --> E[Geometry-Weighted Voting]

    subgraph Features
        C --> F1[slope]
        C --> F2[tail_gain]
        C --> F3[monotonicity]
        C --> F4[stability]
        C --> F5[curvature]
        C --> F6[tail_confidence]
        C --> F7[linearity]
    end

    subgraph Training
        G[Calibration Traces] --> H[Feature Extraction]
        H --> I[Logistic Regression Fit]
        I --> D
    end

    subgraph Inference
        J[N Sampled Traces] --> K[Extract Features per Trace]
        K --> L[Score Each Trace]
        L --> M[Weighted Vote Aggregation]
        M --> N[Selected Answer]
    end
```

The design is intentionally simple: no neural networks, no embeddings, no external model calls. The entire scoring pipeline is a matrix multiply through a 7-feature logistic regression, making it effectively free compared to the cost of generating the reasoning traces themselves.

## Results

![Before vs After](docs/before_after.png)

**Metric**: Answer selection accuracy across 300 test problems, each with 16 sampled reasoning traces. Problems span a uniform difficulty range from 0.15 (hard, where only 15% of traces are correct) to 0.85 (easy, where 85% are correct). Traces are generated using a calibrated Ornstein-Uhlenbeck process that follows the empirical confidence patterns documented in the source papers, including adversarial cases (25% of correct traces are "lucky guesses" with no insight signal, 15% of incorrect traces exhibit false high confidence).

**Baseline**: Majority voting, the standard approach in self-consistency decoding (Wang et al., 2023).

**What changed**: Geometry-weighted voting uses the learned seven-feature scorer to weight each trace's vote by its estimated P(correct). This concentrates voting power on traces that exhibit the characteristic insight-transition geometry, even when those traces are in the minority.

| Strategy | Overall | Hard (0.15-0.35) | Medium (0.35-0.60) | Easy (0.60-0.85) |
|---|---|---|---|---|
| Majority Vote | 80.0% | 36.5% | 94.4% | 100.0% |
| Final-Token Conf | 88.7% | 62.4% | 98.1% | 100.0% |
| Mean Conf | 88.0% | 60.0% | 98.1% | 100.0% |
| **Geometry (ours)** | **93.7%** | **77.6%** | **100.0%** | **100.0%** |
| Oracle (upper bound) | 99.7% | 98.8% | 100.0% | 100.0% |

The largest gains are on hard problems, where majority voting fails because most traces are wrong. Geometry scoring identifies the minority correct traces through their distinctive confidence shape, improving accuracy from 36.5% to 77.6% (+41.2 percentage points). Overall improvement is +13.7pp over majority voting and +5.0pp over the next-best baseline (final-token confidence weighting).

Learned feature importances confirm the theoretical predictions: monotonicity (0.70) and stability (0.66) are the strongest signals, followed by curvature (0.58) and tail confidence (0.40). These capture the core insight-transition pattern: correct traces become monotonically increasing and stable after the model "finds" the answer.

## How to Run

```bash
# Clone and install
git clone https://github.com/joelvarun/confgeo.git
cd confgeo
pip install -r requirements.txt

# Run the benchmark demo
python demo.py

# Generate the comparison chart
python plot_results.py
```

The demo takes about 15 seconds on a modern CPU. It generates 500 problems with 16 traces each, trains the scorer on 200 calibration problems, and evaluates four voting strategies on 300 test problems. Results are saved to `results.json` and printed to stdout.

### Using confgeo in Your Own Code

```python
import numpy as np
from confgeo import ConfidenceTrajectory, compute_features, GeometryScorer
from confgeo.voting import geometry_weighted_vote

# 1. Collect logprobs from your LLM's reasoning traces
#    (each trace is a 1D array of per-token log-probabilities)
traces_logprobs = [np.array(trace["logprobs"]) for trace in sampled_traces]
answers = [trace["answer"] for trace in sampled_traces]

# 2. Build trajectories and extract features
trajectories = [ConfidenceTrajectory(lp) for lp in traces_logprobs]
features = [compute_features(t) for t in trajectories]

# 3. Train scorer on labeled calibration data (one-time)
scorer = GeometryScorer()
scorer.fit(calibration_features, calibration_labels)

# 4. Select the best answer via geometry-weighted voting
best_answer = geometry_weighted_vote(answers, trajectories, scorer)
```

The scorer needs a calibration set of labeled traces (correct/incorrect). In practice, you can build this from a small eval set where you know the ground truth answers. A few hundred traces is sufficient.

## Example Output

```
confgeo demo: 500 problems, 16 traces each

[1/4] Generating simulated reasoning traces...
      Done in 4.4s

[2/4] Extracting confidence geometry features...
      Done in 4.3s

[3/4] Training geometry scorer on calibration set...
      Done in 0.030s
      Feature importances:
        monotonicity         0.7009
        stability            0.6561
        curvature            0.5831
        tail_confidence      0.4020
        linearity            0.3522
        tail_gain            0.1234
        slope                0.0211

[4/4] Evaluating voting strategies on test set...
      Done in 2.7s (300 test problems)

============================================================
OVERALL ACCURACY
============================================================
  Majority Vote               80.0%
  Final-Token Conf            88.7%
  Mean Conf                   88.0%
  Geometry (ours)             93.7% <--
  Oracle (upper bound)        99.7%

============================================================
Geometry voting improves over majority vote by 13.7 percentage points (17.1% relative)
On hard problems specifically: +41.2 percentage points
============================================================
```
