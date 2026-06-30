from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


HASH_DIM = 128
HASH_SEED = 42
RELIABILITY_CLIP_QUANTILES = (0.01, 0.99)


def pstable_hash(X: np.ndarray, n_hash: int = HASH_DIM, seed: int = HASH_SEED) -> np.ndarray:
    rng = np.random.RandomState(seed)
    projections = rng.normal(size=(X.shape[1], n_hash)).astype(np.float32)
    return X.astype(np.float32) @ projections


def postprocess_reliability(
    scores: np.ndarray,
    clip_quantiles: tuple[float, float] = RELIABILITY_CLIP_QUANTILES,
) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    if scores.size == 0:
        return scores

    finite_mask = np.isfinite(scores)
    if not finite_mask.all():
        fill_value = float(np.nanmedian(scores[finite_mask])) if finite_mask.any() else 0.5
        scores = scores.copy()
        scores[~finite_mask] = fill_value

    low_q, high_q = clip_quantiles
    if scores.size > 1 and np.nanmax(scores) > np.nanmin(scores):
        low, high = np.quantile(scores, [low_q, high_q])
        scores = np.clip(scores, low, high)

    min_score = float(np.min(scores))
    shifted = scores - min_score
    logged = np.log1p(shifted)

    min_logged = float(np.min(logged))
    max_logged = float(np.max(logged))
    if max_logged <= min_logged:
        return np.full_like(logged, 0.5, dtype=np.float32)

    return ((logged - min_logged) / (max_logged - min_logged)).astype(np.float32)


def compute_hash_classaware_reliability(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_query_scaled: np.ndarray,
    query_pred: np.ndarray,
    k: int = 10,
    n_hash: int = HASH_DIM,
    seed: int = HASH_SEED,
    postprocess: bool = True,
) -> np.ndarray:
    X_train_hash = pstable_hash(X_train_scaled, n_hash=n_hash, seed=seed)
    X_query_hash = pstable_hash(X_query_scaled, n_hash=n_hash, seed=seed)

    reliabilities = []

    for i in range(len(X_query_hash)):
        x = X_query_hash[i].reshape(1, -1)
        pred_class = query_pred[i]

        same_mask = y_train == pred_class
        other_mask = y_train != pred_class

        X_same = X_train_hash[same_mask]
        X_other = X_train_hash[other_mask]

        k_same = min(k, len(X_same))
        k_other = min(k, len(X_other))

        if k_same == 0 or k_other == 0:
            reliabilities.append(0.5)
            continue

        nn_same = NearestNeighbors(n_neighbors=k_same, metric="euclidean")
        nn_same.fit(X_same)
        d_same = nn_same.kneighbors(x, return_distance=True)[0].mean()

        nn_other = NearestNeighbors(n_neighbors=k_other, metric="euclidean")
        nn_other.fit(X_other)
        d_other = nn_other.kneighbors(x, return_distance=True)[0].mean()

        reliabilities.append(d_other / (d_same + d_other + 1e-8))

    reliability = np.asarray(reliabilities, dtype=np.float32)
    if postprocess:
        reliability = postprocess_reliability(reliability)
    return reliability
