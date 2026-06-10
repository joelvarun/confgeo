"""Voting strategies for answer selection from multiple reasoning traces.

Provides four strategies with increasing sophistication:
  1. majority_vote: plain count (baseline)
  2. confidence_weighted_vote: weight by a scalar confidence per trace
  3. geometry_weighted_vote: weight by GeometryScorer output
  4. oracle_vote: uses ground truth labels (upper-bound reference)
"""

import numpy as np
from collections import defaultdict

from confgeo.trajectory import ConfidenceTrajectory
from confgeo.geometry import compute_features
from confgeo.scorer import GeometryScorer


def majority_vote(answers: list) -> str:
    """Select the most frequent answer. Ties broken by first occurrence.

    Parameters
    ----------
    answers : list of str
        One answer per trace.

    Returns
    -------
    str
        The answer with the highest count.
    """
    counts = defaultdict(int)
    for a in answers:
        counts[a] += 1
    return max(counts, key=counts.get)


def confidence_weighted_vote(answers: list, weights) -> str:
    """Select the answer with the highest total weight.

    Parameters
    ----------
    answers : list of str
        One answer per trace.
    weights : array-like of float
        One weight per trace.

    Returns
    -------
    str
        The answer with the largest summed weight.
    """
    weights = np.asarray(weights, dtype=np.float64)
    scores = defaultdict(float)
    for ans, w in zip(answers, weights):
        scores[ans] += w
    return max(scores, key=scores.get)


def geometry_weighted_vote(
    answers: list,
    trajectories: list,
    scorer: GeometryScorer,
) -> str:
    """Select the answer weighted by confidence geometry scores.

    This is the primary method introduced by confgeo. Each trace is
    scored by the GeometryScorer, and the trace's vote is weighted by
    the scorer's P(correct) estimate.

    Parameters
    ----------
    answers : list of str
        One answer per trace.
    trajectories : list of ConfidenceTrajectory
        One trajectory per trace.
    scorer : GeometryScorer
        A fitted scorer.

    Returns
    -------
    str
        The answer with the largest geometry-weighted vote total.
    """
    features_list = [compute_features(t) for t in trajectories]
    scores = scorer.score_batch(features_list)
    return confidence_weighted_vote(answers, scores)


def oracle_vote(answers: list, labels: list) -> str:
    """Select using ground truth correctness labels (upper bound).

    Only correct traces get a vote. If no trace is correct, falls back
    to majority vote.

    Parameters
    ----------
    answers : list of str
        One answer per trace.
    labels : list of bool
        True if the trace's answer is correct.

    Returns
    -------
    str
        The answer selected by correct traces, or majority fallback.
    """
    correct_answers = [a for a, lbl in zip(answers, labels) if lbl]
    if not correct_answers:
        return majority_vote(answers)
    return majority_vote(correct_answers)
