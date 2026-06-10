"""Geometry-based trace scorer.

Trains a lightweight logistic regression on geometric features extracted
from a calibration set of labeled (correct / incorrect) reasoning traces.
At inference time, returns P(correct) as the trace score, which is then
used as a voting weight in answer aggregation.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from confgeo.geometry import FEATURE_NAMES


class GeometryScorer:
    """Scores reasoning traces using confidence geometry features.

    Wraps a standardized logistic regression that maps geometric feature
    vectors to P(correct). The scorer is calibrated so that its output
    probabilities are well-calibrated for use as voting weights.

    Parameters
    ----------
    C : float
        Inverse regularization strength for the logistic regression.
    """

    def __init__(self, C: float = 1.0):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(C=C, max_iter=1000, random_state=42)
        self.feature_names = list(FEATURE_NAMES)
        self.fitted = False

    def _to_matrix(self, features_list: list) -> np.ndarray:
        """Convert list of feature dicts to a 2D array."""
        return np.array(
            [[f[k] for k in self.feature_names] for f in features_list],
            dtype=np.float64,
        )

    def fit(self, features_list: list, labels) -> "GeometryScorer":
        """Fit the scorer on labeled calibration data.

        Parameters
        ----------
        features_list : list of dict
            Each dict maps feature names to values (output of
            compute_features).
        labels : array-like of int
            1 for correct traces, 0 for incorrect.

        Returns
        -------
        GeometryScorer
            self, for chaining.
        """
        X = self._to_matrix(features_list)
        y = np.asarray(labels, dtype=int)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.fitted = True
        return self

    def score(self, features: dict) -> float:
        """Score a single trace.

        Parameters
        ----------
        features : dict
            Feature dict from compute_features.

        Returns
        -------
        float
            Estimated P(correct) in [0, 1].
        """
        if not self.fitted:
            raise RuntimeError("Scorer has not been fitted. Call fit() first.")
        X = self._to_matrix([features])
        X_scaled = self.scaler.transform(X)
        return float(self.model.predict_proba(X_scaled)[0, 1])

    def score_batch(self, features_list: list) -> np.ndarray:
        """Score multiple traces at once.

        Parameters
        ----------
        features_list : list of dict
            Feature dicts from compute_features.

        Returns
        -------
        np.ndarray
            Array of P(correct) scores, shape (N,).
        """
        if not self.fitted:
            raise RuntimeError("Scorer has not been fitted. Call fit() first.")
        X = self._to_matrix(features_list)
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def feature_importances(self) -> dict:
        """Return the learned importance of each geometric feature.

        Returns
        -------
        dict
            Feature name to absolute coefficient value.
        """
        if not self.fitted:
            raise RuntimeError("Scorer has not been fitted. Call fit() first.")
        coefs = np.abs(self.model.coef_[0])
        return dict(zip(self.feature_names, coefs))
