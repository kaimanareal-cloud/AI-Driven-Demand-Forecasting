"""Sequence-building helpers for deep learning models."""

import numpy as np


def create_sequences(df, feature_columns=None, target_col="sales", window=28, return_index=False):
    """Create next-day supervised sequences grouped by item.

    Returns X with shape ``(samples, window, features)``. If no feature columns
    are supplied, this falls back to a univariate sales sequence.
    """
    df = df.sort_values(["item_id", "date"]).reset_index(drop=True)
    feature_columns = feature_columns or [target_col]

    X, y, row_index = [], [], []
    for _, item_df in df.groupby("item_id", sort=False):
        values = item_df[feature_columns].to_numpy(dtype=np.float32)
        targets = item_df[target_col].to_numpy(dtype=np.float32)
        indexes = item_df.index.to_numpy()
        for i in range(len(item_df) - window):
            X.append(values[i : i + window])
            y.append(targets[i + window])
            row_index.append(indexes[i + window])

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if return_index:
        return X, y, np.asarray(row_index)
    return X, y
