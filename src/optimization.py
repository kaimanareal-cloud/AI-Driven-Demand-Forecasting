"""Inventory optimization routines for demand forecasts."""

from statistics import NormalDist

import numpy as np


def optimize_inventory(predictions, lead_time=7, service_level=0.95, rmse_forecast=None):
    """Compute reorder point and safety stock from demand predictions.

    Safety stock formula:
        SS = z × RMSE_forecast × √(lead_time)

    Using the model's RMSE (forecast error) instead of σ_demand (raw demand
    variability) gives a tighter, more accurate buffer — it directly measures
    how wrong the model's predictions tend to be, which is what safety stock
    is actually protecting against.

    Args:
        predictions: Array of forecast demand values.
        lead_time: Number of days between placing and receiving an order.
        service_level: Target fill rate (e.g. 0.95 = 95%).
        rmse_forecast: RMSE of the forecast model. If None, falls back to
                       σ_demand (standard deviation of predictions).
    """
    predictions = np.asarray(predictions, dtype=float)
    if predictions.size == 0:
        raise ValueError("predictions must contain at least one value")
    if lead_time <= 0:
        raise ValueError("lead_time must be positive")
    if not 0 < service_level < 1:
        raise ValueError("service_level must be between 0 and 1")

    lead_time_predictions = predictions[:lead_time]
    if lead_time_predictions.size < lead_time:
        lead_time_predictions = np.pad(
            lead_time_predictions,
            (0, lead_time - lead_time_predictions.size),
            mode="edge",
        )

    demand_during_lead = float(np.sum(lead_time_predictions))
    demand_std = float(np.std(predictions, ddof=1)) if predictions.size > 1 else 0.0

    # Use RMSE_forecast if provided; fall back to σ_demand
    forecast_error = float(rmse_forecast) if rmse_forecast is not None else demand_std

    z_score = NormalDist().inv_cdf(service_level)
    safety_stock = float(z_score * forecast_error * np.sqrt(lead_time))
    reorder_point = float(max(0.0, demand_during_lead + safety_stock))

    return {
        "reorder_point": reorder_point,
        "safety_stock": safety_stock,
        "demand_during_lead": demand_during_lead,
        "demand_std": demand_std,
        "forecast_rmse": forecast_error,
        "service_level_target": service_level,
    }
