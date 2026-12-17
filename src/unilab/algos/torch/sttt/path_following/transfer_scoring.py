"""Reduced-rank prediction and candidate selection for the physical transfer probe."""
from __future__ import annotations

import numpy as np


_PRIOR_STD = np.array([1., .15, .15, .15, .04, .04, .04, .02, .02, .02])


def predict(H: np.ndarray, Q: np.ndarray, residual: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """Predict only the load correction to normalized candidate-minus-base responses.

    H and residual use unit observation noise. Only the oracle sees the true SI load p.
    """
    u, s, vt = np.linalg.svd(H * _PRIOR_STD, full_matrices=False)
    # In the U basis the observation covariance is diagonal, with entries 1+s².
    # Orthogonal noise directions have zero cross-covariance with the response.
    scale = np.hypot(1., s)
    observed = (u.T @ residual) / scale
    cross = ((Q * _PRIOR_STD) @ vt.T) * (s / scale)
    result = {'nominal': np.zeros(Q.shape[0]), 'oracle': Q @ p, 'full': cross @ observed}

    # Truncate the response/whitened-observation cross-covariance, not H.
    left, strength, right_t = np.linalg.svd(cross, full_matrices=False)
    weights = strength * (right_t @ observed)
    for rank in (1, 2, 3, 4, 6, 8):
        result[f'rank{rank}'] = left[:, :rank] @ weights[:rank]
    return result


def score(pred: np.ndarray, truth: np.ndarray, error: np.ndarray) -> dict[str, float | int | None]:
    """Score normalized full motion deltas against actual base-minus-target error.

    Sign compares each candidate with no-op; ranking compares candidate pairs.
    Ties count as a distinct sign. Selection includes no-op first, so it wins ties.
    """
    delta = pred - truth
    x, y, yaw = np.mean(np.abs(delta), axis=0)
    base = np.mean(np.square(error))
    predicted = np.r_[base, np.mean(np.square(error + pred), axis=1)]
    actual = np.r_[base, np.mean(np.square(error + truth), axis=1)]
    selected = int(np.argmin(predicted))
    best = int(np.argmin(actual))
    sign_match = np.sign(base - predicted[1:]) == np.sign(base - actual[1:])
    i, j = np.triu_indices(len(pred), k=1)
    pair_match = np.sign(predicted[1:][i] - predicted[1:][j]) == np.sign(actual[1:][i] - actual[1:][j])
    return {
        'rmse': float(np.sqrt(np.mean(np.square(delta)))),
        'mae_x_mm': float(x * 10.),
        'mae_y_mm': float(y * 10.),
        'mae_yaw_deg': float(np.degrees(yaw * .02)),
        'sign_accuracy': float(np.mean(sign_match)),
        'pair_accuracy': float(np.mean(pair_match)) if pair_match.size else None,
        'best_id': best,
        'selected_id': selected,
        'regret': float(actual[selected] - actual[best]),
    }
