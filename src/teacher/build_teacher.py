import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression

from src.data.io import read_csv, save_csv
from src.utils.features import FEATURE_COLUMNS, LABEL_COLUMN
from configs.paths import RAW_DATA_DIR, OUTPUTS_DIR


def _pstable_hash(X: np.ndarray, n_hash: int = 64, seed: int = 42) -> np.ndarray:
    """
    p-stable random projection.
    """
    rng = np.random.RandomState(seed)
    projections = rng.normal(size=(X.shape[1], n_hash))
    return X @ projections


def _append_hash_features(df, X_hash):
    """
    Append hash features to dataframe.
    """
    df = df.copy()
    for i in range(X_hash.shape[1]):
        df[f"hash_{i}"] = X_hash[:, i]
    return df


def _compute_train_margin_reliability(
    X_hash: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """
    Compute teacher reliability on train set without building full NxN distance matrix.

    reliability_i = d_diff - d_same
    """
    n = len(y)
    reliability = np.zeros(n, dtype=float)

    unique_labels = np.unique(y)
    label_to_indices = {label: np.where(y == label)[0] for label in unique_labels}

    for i in range(n):
        yi = y[i]

        same_idx = label_to_indices[yi]
        diff_idx = np.where(y != yi)[0]

        same_idx_wo_i = same_idx[same_idx != i]
        if len(same_idx_wo_i) == 0:
            d_same = np.nan
        else:
            nn_same = NearestNeighbors(n_neighbors=1, metric="euclidean")
            nn_same.fit(X_hash[same_idx_wo_i])
            d_same = nn_same.kneighbors(
                X_hash[i].reshape(1, -1),
                return_distance=True
            )[0][0, 0]

        if len(diff_idx) == 0:
            d_diff = np.nan
        else:
            nn_diff = NearestNeighbors(n_neighbors=1, metric="euclidean")
            nn_diff.fit(X_hash[diff_idx])
            d_diff = nn_diff.kneighbors(
                X_hash[i].reshape(1, -1),
                return_distance=True
            )[0][0, 0]

        reliability[i] = d_diff - d_same

    return reliability


def _compute_test_margin_reliability(
    X_train_hash: np.ndarray,
    y_train: np.ndarray,
    X_test_hash: np.ndarray,
    y_test: np.ndarray,
) -> np.ndarray:
    """
    Compute teacher reliability for test samples using train as reference bank.

    reliability_i = d_diff - d_same
    """
    n_test = len(y_test)
    reliability = np.zeros(n_test, dtype=float)

    unique_labels = np.unique(y_train)
    label_to_indices = {label: np.where(y_train == label)[0] for label in unique_labels}

    for i in range(n_test):
        yi = y_test[i]

        same_idx = label_to_indices.get(yi, np.array([], dtype=int))
        diff_idx = np.where(y_train != yi)[0]

        if len(same_idx) == 0:
            d_same = np.nan
        else:
            nn_same = NearestNeighbors(n_neighbors=1, metric="euclidean")
            nn_same.fit(X_train_hash[same_idx])
            d_same = nn_same.kneighbors(
                X_test_hash[i].reshape(1, -1),
                return_distance=True
            )[0][0, 0]

        if len(diff_idx) == 0:
            d_diff = np.nan
        else:
            nn_diff = NearestNeighbors(n_neighbors=1, metric="euclidean")
            nn_diff.fit(X_train_hash[diff_idx])
            d_diff = nn_diff.kneighbors(
                X_test_hash[i].reshape(1, -1),
                return_distance=True
            )[0][0, 0]

        reliability[i] = d_diff - d_same

    return reliability


def build_teacher_train() -> None:
    print("Building teacher reliability for TRAIN")

    df = read_csv(RAW_DATA_DIR / "trainData_cleaned.csv")

    # 这里只取原始 csv 中真实存在的列，避免 FEATURE_COLUMNS 里的 hash_* 报错
    raw_feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    if len(raw_feature_cols) == 0:
        raise ValueError("No valid raw feature columns found in trainData_cleaned.csv")

    print("Raw feature columns used for teacher build:", raw_feature_cols)

    X = df[raw_feature_cols].values
    y = df[LABEL_COLUMN].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train a simple classifier to generate confidence-related features
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_scaled, y)

    probs = clf.predict_proba(X_scaled)

    p_max = probs.max(axis=1)

    sorted_probs = np.sort(probs, axis=1)
    if probs.shape[1] >= 2:
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    else:
        margin = sorted_probs[:, -1]

    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)

    pred_class = probs.argmax(axis=1)

    # Original hash-based teacher
    X_hash = _pstable_hash(X_scaled)
    reliability = _compute_train_margin_reliability(X_hash, y)

    out_df = df.copy()
    out_df["teacher_reliability"] = reliability
    out_df["p_max"] = p_max
    out_df["margin"] = margin
    out_df["entropy"] = entropy
    out_df["pred_class"] = pred_class

    out_df = _append_hash_features(out_df, X_hash)

    save_csv(out_df, OUTPUTS_DIR / "dataset_with_teacher.csv")

    print("Saved dataset_with_teacher.csv")


def compute_teacher_test() -> None:
    """
    Compute teacher reliability on test set using train as reference set
    and save teacher_test_reliability.csv
    """
    print("Computing teacher reliability for TEST")

    train_df = read_csv(RAW_DATA_DIR / "trainData_cleaned.csv")
    test_df = read_csv(RAW_DATA_DIR / "testData_cleaned.csv")

    raw_feature_cols = [c for c in FEATURE_COLUMNS if c in train_df.columns and c in test_df.columns]
    if len(raw_feature_cols) == 0:
        raise ValueError("No valid raw feature columns found in train/test csv files")

    print("Raw feature columns used for test teacher build:", raw_feature_cols)

    X_train = train_df[raw_feature_cols].values
    y_train = train_df[LABEL_COLUMN].values

    X_test = test_df[raw_feature_cols].values
    y_test = test_df[LABEL_COLUMN].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train classifier on train set, then generate confidence features on test set
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_scaled, y_train)

    probs_test = clf.predict_proba(X_test_scaled)

    p_max = probs_test.max(axis=1)

    sorted_probs = np.sort(probs_test, axis=1)
    if probs_test.shape[1] >= 2:
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    else:
        margin = sorted_probs[:, -1]

    entropy = -(probs_test * np.log(probs_test + 1e-12)).sum(axis=1)

    pred_class = probs_test.argmax(axis=1)

    X_train_hash = _pstable_hash(X_train_scaled)
    X_test_hash = _pstable_hash(X_test_scaled)

    reliability = _compute_test_margin_reliability(
        X_train_hash=X_train_hash,
        y_train=y_train,
        X_test_hash=X_test_hash,
        y_test=y_test,
    )

    out_df = test_df.copy()
    out_df["teacher_reliability"] = reliability
    out_df["p_max"] = p_max
    out_df["margin"] = margin
    out_df["entropy"] = entropy
    out_df["pred_class"] = pred_class

    out_df = _append_hash_features(out_df, X_test_hash)

    save_csv(out_df, OUTPUTS_DIR / "teacher_test_reliability.csv")

    print("Saved teacher_test_reliability.csv")