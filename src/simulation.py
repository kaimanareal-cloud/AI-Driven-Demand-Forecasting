"""Inventory simulation utilities."""

import numpy as np


def simulate_inventory(
    actual,
    predicted,
    reorder_point,
    lead_time=1,
    holding_cost=1.0,
    stockout_cost=5.0,
    initial_inventory=None,
):
    """Simulate inventory cost, stockouts, and service level over time."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.size == 0:
        raise ValueError("actual demand must contain at least one value")
    if predicted.size != actual.size:
        raise ValueError("actual and predicted must have the same length")

    reorder_point = float(reorder_point)
    lead_time = int(lead_time)
    if lead_time <= 0:
        raise ValueError("lead_time must be positive")
    inventory = float(initial_inventory if initial_inventory is not None else reorder_point)
    pipeline = np.zeros(lead_time, dtype=float)
    total_cost = 0.0
    stockouts = 0
    fulfilled_units = 0.0
    total_demand = float(np.sum(actual))
    inventory_trace = []

    for demand, _forecast in zip(actual, predicted):
        demand = max(0.0, float(demand))

        # Receive any order scheduled for this period.
        arriving = float(pipeline[0])
        if lead_time > 1:
            pipeline[:-1] = pipeline[1:]
        pipeline[-1] = 0.0
        inventory += arriving

        if inventory < demand:
            stockouts += 1
            fulfilled_units += inventory
            total_cost += (demand - inventory) * stockout_cost
            inventory = 0.0
        else:
            inventory -= demand
            fulfilled_units += demand

        total_cost += inventory * holding_cost

        inventory_position = inventory + float(np.sum(pipeline))
        if inventory_position < reorder_point:
            order_quantity = reorder_point - inventory_position
            pipeline[-1] += order_quantity

        inventory_trace.append(inventory)

    service_level = fulfilled_units / total_demand if total_demand > 0 else 1.0
    return {
        "total_cost": float(total_cost),
        "stockouts": int(stockouts),
        "service_level": float(service_level),
        "ending_inventory": float(inventory),
        "inventory_trace": inventory_trace,
    }
