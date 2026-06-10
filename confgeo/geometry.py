"""Geometric feature extraction from confidence trajectories.

Implements the seven features that capture the shape of a confidence
trajectory: slope, tail gain, monotonicity, stability, curvature,
tail confidence, and linearity. These features are motivated by the
empirical finding (Wang et al., 2026; arxiv 2605.16824) that correct
reasoning traces exhibit rising, stable confidence while incorrect
traces wander or decline.
"""

import numpy as np
from scipy import stats

from confgeo.trajectory import ConfidenceTrajectory


FEATURE_NAMES = [
    "slope",
    "tail_gain",
    "monotonicity",
    "stability",
    "curvature",
    "tail_confidence",
    "linearity",
]


def compute_features(trajectory: ConfidenceTrajectory) -> dict:
    """Compute geometric features from a single confidence trajectory.

    Parameters
    ----------
    trajectory : ConfidenceTrajectory
        The trajectory to analyze.

    Returns
    -------
    dict
        Feature name to float value mapping. Keys match FEATURE_NAMES.
    """
    probs = trajectory.probs
    n = len(probs)

    # 1. Linear slope via OLS regression on the probability sequence.
    #    Positive slope indicates confidence trending upward over time.
    x = np.arange(n, dtype=np.float64)
    reg = stats.linregress(x, probs)
    slope = reg.slope

    # 2. Tail gain: mean confidence in the last 20% minus the first 20%.
    #    Captures the net confidence shift from start to finish, which is
    #    large and positive for correct traces that "find the answer."
    tail_gain = trajectory.window_mean(0.8, 1.0) - trajectory.window_mean(0.0, 0.2)

    # 3. Monotonicity: fraction of consecutive token pairs where
    #    confidence increases. Correct traces tend to be more monotonically
    #    increasing, especially after the insight transition.
    diffs = np.diff(probs)
    monotonicity = float(np.mean(diffs > 0))

    # 4. Stability: inverse coefficient of variation, normalized to [0, 1].
    #    Correct traces (especially post-insight) have stable, low-variance
    #    confidence. Incorrect traces oscillate.
    mean_p = np.mean(probs)
    std_p = np.std(probs)
    cv = std_p / (mean_p + 1e-10)
    stability = 1.0 / (1.0 + cv)

    # 5. Curvature: mean absolute second difference of the probability
    #    sequence. High curvature indicates rapid oscillations (typical
    #    of incorrect traces); low curvature indicates smooth trajectories.
    if n >= 3:
        second_diff = np.diff(probs, n=2)
        curvature = float(np.mean(np.abs(second_diff)))
    else:
        curvature = 0.0

    # 6. Tail confidence: mean probability in the last 10% of the trace.
    #    Directly measures how confident the model is at the conclusion
    #    of its reasoning.
    tail_confidence = trajectory.window_mean(0.9, 1.0)

    # 7. Linearity: R-squared of the linear fit. Correct traces often
    #    follow a cleaner linear trend (pre-insight ramp followed by
    #    post-insight plateau), yielding higher R-squared.
    linearity = reg.rvalue ** 2

    return {
        "slope": slope,
        "tail_gain": tail_gain,
        "monotonicity": monotonicity,
        "stability": stability,
        "curvature": curvature,
        "tail_confidence": tail_confidence,
        "linearity": linearity,
    }


def compute_features_batch(trajectories: list) -> list:
    """Compute features for a list of trajectories.

    Parameters
    ----------
    trajectories : list of ConfidenceTrajectory
        Trajectories to analyze.

    Returns
    -------
    list of dict
        Feature dictionaries, one per trajectory.
    """
    return [compute_features(t) for t in trajectories]
