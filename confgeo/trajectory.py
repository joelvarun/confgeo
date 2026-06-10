"""Confidence trajectory extraction from token-level logprobs."""

import numpy as np


class ConfidenceTrajectory:
    """Represents a token-level confidence trajectory for a reasoning trace.

    A confidence trajectory is the sequence of token probabilities (or
    equivalently, negative entropies) observed during autoregressive
    generation. The geometric shape of this sequence carries information
    about whether the reasoning is converging toward a correct answer.

    Parameters
    ----------
    logprobs : array-like
        Per-token log-probabilities from the model. Shape: (T,) where T
        is the number of generated tokens.
    """

    def __init__(self, logprobs):
        self.logprobs = np.asarray(logprobs, dtype=np.float64)
        self.probs = np.exp(self.logprobs)
        self.length = len(self.logprobs)

    def window_mean(self, start_frac: float, end_frac: float) -> float:
        """Mean probability in a fractional window of the trace.

        Parameters
        ----------
        start_frac : float
            Start of window as fraction of trace length, in [0, 1).
        end_frac : float
            End of window as fraction of trace length, in (0, 1].

        Returns
        -------
        float
            Mean token probability in the window.
        """
        start = int(self.length * start_frac)
        end = max(int(self.length * end_frac), start + 1)
        return float(np.mean(self.probs[start:end]))

    def window_std(self, start_frac: float, end_frac: float) -> float:
        """Standard deviation of probability in a fractional window."""
        start = int(self.length * start_frac)
        end = max(int(self.length * end_frac), start + 1)
        return float(np.std(self.probs[start:end]))

    def subsample(self, n_points: int = 64) -> np.ndarray:
        """Resample the probability trajectory to a fixed number of points.

        Uses linear interpolation, producing a length-normalized view of
        the trajectory that allows comparison across traces of different
        token counts.

        Parameters
        ----------
        n_points : int
            Number of output points.

        Returns
        -------
        np.ndarray
            Resampled probability trajectory of shape (n_points,).
        """
        x_orig = np.linspace(0, 1, self.length)
        x_new = np.linspace(0, 1, n_points)
        return np.interp(x_new, x_orig, self.probs)
