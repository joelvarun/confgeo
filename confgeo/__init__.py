"""confgeo: Confidence geometry scoring for LLM reasoning trace selection.

Extracts geometric features from token-level confidence trajectories
and uses them to score reasoning traces, improving answer selection
over majority voting and naive confidence weighting.
"""

from confgeo.trajectory import ConfidenceTrajectory
from confgeo.geometry import compute_features, compute_features_batch
from confgeo.scorer import GeometryScorer
from confgeo.voting import (
    majority_vote,
    confidence_weighted_vote,
    geometry_weighted_vote,
)

__version__ = "0.1.0"

__all__ = [
    "ConfidenceTrajectory",
    "compute_features",
    "compute_features_batch",
    "GeometryScorer",
    "majority_vote",
    "confidence_weighted_vote",
    "geometry_weighted_vote",
]
