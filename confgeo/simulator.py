"""Synthetic reasoning trace generator.

Generates realistic confidence trajectories using an Ornstein-Uhlenbeck
process with an "insight transition" for correct traces. The simulation
follows the empirical patterns documented in Wang et al. (2026) and the
Confidence Geometry paper (arxiv 2605.16824):

  - Correct traces: moderate initial confidence, followed by a transition
    to high, stable confidence once the model "finds" the answer.
  - Incorrect traces: wandering confidence without clear convergence,
    occasional false confidence spikes.
"""

import numpy as np


def simulate_trace(
    correct: bool,
    length: int = 200,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Simulate a single confidence trajectory.

    Generates trajectories with realistic noise levels. Not all correct
    traces show a clean insight transition (some are "lucky guesses"
    with wandering confidence), and some incorrect traces exhibit high
    false confidence (the model is confidently wrong). This prevents
    the geometric features from being trivially separable.

    Parameters
    ----------
    correct : bool
        Whether this trace arrives at the correct answer.
    length : int
        Number of tokens in the trace.
    rng : np.random.Generator or None
        Random state. Created from default entropy if None.

    Returns
    -------
    np.ndarray
        Log-probabilities of shape (length,).
    """
    if rng is None:
        rng = np.random.default_rng()

    probs = np.zeros(length, dtype=np.float64)

    if correct:
        # 25% of correct traces are "lucky": they arrive at the right
        # answer without a clear confidence signal (no insight transition).
        lucky = rng.random() < 0.25

        if lucky:
            # Lucky guess: wandering confidence, similar to incorrect
            mu = rng.uniform(0.35, 0.55)
            theta = rng.uniform(0.03, 0.06)
            sigma = rng.uniform(0.07, 0.12)
            drift = rng.uniform(-0.0001, 0.0003)

            probs[0] = mu + rng.normal(0, 0.06)
            for t in range(1, length):
                dx = theta * (mu - probs[t - 1]) + drift + sigma * rng.normal()
                probs[t] = probs[t - 1] + dx
        else:
            # Standard correct trace with insight transition
            insight_frac = rng.uniform(0.25, 0.70)
            insight_idx = int(length * insight_frac)

            pre_mu = rng.uniform(0.35, 0.55)
            pre_theta = 0.05
            pre_sigma = rng.uniform(0.06, 0.10)
            pre_drift = rng.uniform(0.0001, 0.0005)

            post_mu = rng.uniform(0.72, 0.92)
            post_theta = 0.08
            post_sigma = rng.uniform(0.03, 0.07)
            post_drift = rng.uniform(0.0, 0.0002)

            probs[0] = pre_mu + rng.normal(0, 0.05)

            for t in range(1, length):
                if t < insight_idx:
                    mu = pre_mu
                    theta = pre_theta
                    sigma = pre_sigma
                    drift = pre_drift
                elif t == insight_idx:
                    probs[t] = post_mu + rng.normal(0, 0.06)
                    continue
                else:
                    mu = post_mu
                    theta = post_theta
                    sigma = post_sigma
                    drift = post_drift

                dx = theta * (mu - probs[t - 1]) + drift + sigma * rng.normal()
                probs[t] = probs[t - 1] + dx
    else:
        # 15% of incorrect traces have "false confidence": they
        # converge to high confidence on a wrong answer.
        false_confidence = rng.random() < 0.15

        if false_confidence:
            # Mimics a correct trace but with wrong answer
            insight_frac = rng.uniform(0.3, 0.65)
            insight_idx = int(length * insight_frac)

            pre_mu = rng.uniform(0.30, 0.50)
            post_mu = rng.uniform(0.65, 0.85)

            probs[0] = pre_mu + rng.normal(0, 0.06)
            for t in range(1, length):
                if t < insight_idx:
                    dx = 0.04 * (pre_mu - probs[t - 1]) + 0.0003 + 0.08 * rng.normal()
                elif t == insight_idx:
                    probs[t] = post_mu + rng.normal(0, 0.06)
                    continue
                else:
                    dx = 0.06 * (post_mu - probs[t - 1]) + 0.05 * rng.normal()
                probs[t] = probs[t - 1] + dx
        else:
            # Standard incorrect: wandering, mean-reverting to low confidence
            mu = rng.uniform(0.25, 0.50)
            theta = rng.uniform(0.02, 0.05)
            sigma = rng.uniform(0.08, 0.14)
            drift = rng.uniform(-0.0003, 0.0001)

            probs[0] = mu + rng.normal(0, 0.08)

            for t in range(1, length):
                dx = theta * (mu - probs[t - 1]) + drift + sigma * rng.normal()
                probs[t] = probs[t - 1] + dx

                # Occasional false confidence spike
                if rng.random() < 0.005:
                    probs[t] += rng.uniform(0.10, 0.25)

    probs = np.clip(probs, 0.01, 0.99)
    return np.log(probs)


def simulate_problem(
    difficulty: float,
    k_traces: int = 16,
    n_answers: int = 5,
    rng: np.random.Generator = None,
) -> dict:
    """Simulate a single problem with multiple reasoning traces.

    Parameters
    ----------
    difficulty : float
        Probability that each trace is correct, in (0, 1).
        Low = hard problem (few correct traces).
    k_traces : int
        Number of sampled reasoning traces.
    n_answers : int
        Size of the answer space.
    rng : np.random.Generator or None
        Random state.

    Returns
    -------
    dict with keys:
        ground_truth : str
        difficulty : float
        traces : list of dict (answer, correct, logprobs)
    """
    if rng is None:
        rng = np.random.default_rng()

    ground_truth = "A"
    wrong_answers = [chr(ord("B") + i) for i in range(n_answers - 1)]

    traces = []
    for _ in range(k_traces):
        correct = rng.random() < difficulty
        answer = ground_truth if correct else rng.choice(wrong_answers)
        trace_length = rng.integers(120, 400)
        logprobs = simulate_trace(correct, trace_length, rng)
        traces.append({
            "answer": answer,
            "correct": bool(correct),
            "logprobs": logprobs,
        })

    return {
        "ground_truth": ground_truth,
        "difficulty": difficulty,
        "traces": traces,
    }


def simulate_problem_set(
    n_problems: int = 500,
    k_traces: int = 16,
    n_answers: int = 5,
    seed: int = 42,
) -> list:
    """Generate a full benchmark of problems with reasoning traces.

    Problem difficulties are drawn uniformly from [0.15, 0.85] to include
    a mix of easy, medium, and hard problems.

    Parameters
    ----------
    n_problems : int
        Number of problems to generate.
    k_traces : int
        Traces per problem.
    n_answers : int
        Answer space size.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        Problem dicts as returned by simulate_problem.
    """
    rng = np.random.default_rng(seed)
    problems = []
    for _ in range(n_problems):
        difficulty = rng.uniform(0.15, 0.85)
        problem = simulate_problem(difficulty, k_traces, n_answers, rng)
        problems.append(problem)
    return problems
