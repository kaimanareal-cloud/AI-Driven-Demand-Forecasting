"""Model training and end-to-end pipeline for demand forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .data_prep import build_dataset
    from .feature_engineering import create_features, get_feature_columns
    from .optimization import optimize_inventory
    from .sequence import create_sequences
    from .simulation import simulate_inventory
except ImportError:  # pragma: no cover
    from data_prep import build_dataset
    from feature_engineering import create_features, get_feature_columns
    from optimization import optimize_inventory
    from sequence import create_sequences
    from simulation import simulate_inventory

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None

try:
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling1D, Input, LayerNormalization, MultiHeadAttention
except ImportError:  # pragma: no cover
    tf = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_STATE = 42


@dataclass
class ModelResult:
    name: str
    model: Any
    rmse: float
    predictions: np.ndarray
    actual: np.ndarray
    test_index: np.ndarray


def rmse_score(actual, predicted) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def temporal_train_test_split(df, test_size=0.2):
    """Split by date so every model evaluates on the same holdout period."""
    dates = np.sort(pd.to_datetime(df["date"]).unique())
    split_idx = max(1, int(len(dates) * (1 - test_size)))
    cutoff = dates[min(split_idx, len(dates) - 1)]
    train_df = df[pd.to_datetime(df["date"]) < cutoff].copy()
    test_df = df[pd.to_datetime(df["date"]) >= cutoff].copy()
    return train_df, test_df


def _fit_random_forest(X_train, y_train, X_test, y_test, test_index):
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return ModelResult("random_forest", model, rmse_score(y_test, predictions), predictions, y_test, test_index)


def _fit_xgboost(X_train, y_train, X_test, y_test, test_index):
    if XGBRegressor is None:
        return None
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return ModelResult("xgboost", model, rmse_score(y_test, predictions), predictions, y_test, test_index)


def _fit_mlp(X_train, y_train, X_test, y_test, test_index):
    use_early_stopping = len(X_train) >= 50
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    early_stopping=use_early_stopping,
                    max_iter=200,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return ModelResult("neural_net", model, rmse_score(y_test, predictions), predictions, y_test, test_index)


def build_transformer(input_shape):
    if tf is None:
        return None

    inputs = Input(shape=input_shape)
    x = LayerNormalization()(inputs)
    attention = MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.1)(x, x)
    x = LayerNormalization()(x + attention)
    x = GlobalAveragePooling1D()(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.1)(x)
    outputs = Dense(1)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def _fit_transformer(X_train_seq, y_train_seq, X_test_seq, y_test_seq, test_index):
    if tf is None or len(X_train_seq) == 0 or len(X_test_seq) == 0:
        return None

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = build_transformer(input_shape=X_train_seq.shape[1:])
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    model.fit(
        X_train_seq,
        y_train_seq,
        validation_split=0.1,
        epochs=20,
        batch_size=256,
        callbacks=callbacks,
        verbose=0,
    )
    predictions = model.predict(X_test_seq, verbose=0).ravel()
    return ModelResult("transformer", model, rmse_score(y_test_seq, predictions), predictions, y_test_seq, test_index)


def train_all_models(df, feature_columns=None, target_col="sales", test_size=0.2, window=28):
    """Train RF, XGBoost, MLP, and Transformer on a shared temporal split."""
    feature_columns = feature_columns or get_feature_columns(df)
    train_df, test_df = temporal_train_test_split(df, test_size=test_size)

    X_train = train_df[feature_columns].to_numpy(dtype=np.float32)
    y_train = train_df[target_col].to_numpy(dtype=np.float32)
    X_test = test_df[feature_columns].to_numpy(dtype=np.float32)
    y_test = test_df[target_col].to_numpy(dtype=np.float32)
    test_index = test_df.index.to_numpy()

    results = []
    for fit_func in [_fit_random_forest, _fit_xgboost, _fit_mlp]:
        result = fit_func(X_train, y_train, X_test, y_test, test_index)
        if result is not None:
            results.append(result)

    X_seq, y_seq, row_index = create_sequences(df, feature_columns=feature_columns, target_col=target_col, window=window, return_index=True)
    dates = pd.to_datetime(df.loc[row_index, "date"]).to_numpy()
    cutoff = pd.to_datetime(test_df["date"]).min().to_datetime64()
    train_mask = dates < cutoff
    test_mask = dates >= cutoff
    transformer_result = _fit_transformer(X_seq[train_mask], y_seq[train_mask], X_seq[test_mask], y_seq[test_mask], row_index[test_mask])
    if transformer_result is not None:
        results.append(transformer_result)

    if not results:
        raise RuntimeError("No models were trained. Check installed dependencies and input data.")

    metrics = {result.name: result.rmse for result in results}
    best = min(results, key=lambda result: result.rmse)
    return {
        "results": {result.name: result for result in results},
        "metrics": metrics,
        "best_model": best.name,
        "best_result": best,
        "feature_columns": feature_columns,
    }


def main(max_items=100):
    dataset_path = PROCESSED_DIR / "merged_sales_macro.csv"
    df = build_dataset(save_path=dataset_path, max_items=max_items)
    features = create_features(df)
    feature_columns = get_feature_columns(features)

    training = train_all_models(features, feature_columns=feature_columns)
    best = training["best_result"]

    inventory = optimize_inventory(best.predictions, lead_time=7, service_level=0.95)
    simulation = simulate_inventory(
        best.actual,
        best.predictions,
        inventory["reorder_point"],
        lead_time=7,
    )

    print("RMSE per model:")
    for model_name, value in sorted(training["metrics"].items(), key=lambda item: item[1]):
        print(f"- {model_name}: {value:.4f}")
    print(f"Best model: {training['best_model']}")
    print(f"Reorder point: {inventory['reorder_point']:.2f}")
    print(f"Safety stock: {inventory['safety_stock']:.2f}")
    print(f"Total cost: {simulation['total_cost']:.2f}")
    print(f"Service level: {simulation['service_level']:.2%}")

    return {"training": training, "inventory": inventory, "simulation": simulation}


if __name__ == "__main__":
    main()
