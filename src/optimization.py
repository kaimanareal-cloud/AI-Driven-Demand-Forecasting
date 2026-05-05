"""Inventory optimization routines for demand forecasts."""

from statistics import NormalDist

import numpy as np


def optimize_inventory(predictions, lead_time=7, service_level=0.95):
    """Compute reorder point and safety stock from demand predictions."""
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
    z_score = NormalDist().inv_cdf(service_level)
    safety_stock = float(z_score * demand_std * np.sqrt(lead_time))
    reorder_point = float(max(0.0, demand_during_lead + safety_stock))

    return {
        "reorder_point": reorder_point,
        "safety_stock": safety_stock,
        "demand_during_lead": demand_during_lead,
        "demand_std": demand_std,
        "service_level_target": service_level,
    }
