"""Presentation-ready matplotlib visualizations for forecasting results."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
DPI = 300
FIGSIZE = (11, 5.5)

# ── Palette ──────────────────────────────────────────────────────────────────
PURPLE   = "#7F77DD"
TEAL     = "#1D9E75"
CORAL    = "#D85A30"
PINK     = "#D4537E"
AMBER    = "#EF9F27"
BLUE     = "#378ADD"
GREEN    = "#639922"
RED      = "#E24B4A"
GRAY     = "#888780"

PURPLE_L = "#EEEDFE"
TEAL_L   = "#E1F5EE"
CORAL_L  = "#FAECE7"
PINK_L   = "#FBEAF0"
AMBER_L  = "#FAEEDA"
BLUE_L   = "#E6F1FB"

PALETTE  = [PURPLE, TEAL, CORAL, AMBER, BLUE, PINK, GREEN]
BG       = "#FAFAF9"
GRID_C   = "#E8E6E0"
TEXT_PRI = "#2C2C2A"
TEXT_SEC = "#888780"

plt.rcParams.update(
    {
        "font.family":           "DejaVu Sans",
        "font.size":             11,
        "axes.titlesize":        16,
        "axes.titleweight":      "bold",
        "axes.titlecolor":       TEXT_PRI,
        "axes.labelsize":        12,
        "axes.labelcolor":       TEXT_SEC,
        "axes.spines.top":       False,
        "axes.spines.right":     False,
        "axes.spines.left":      False,
        "axes.spines.bottom":    False,
        "axes.facecolor":        BG,
        "figure.facecolor":      BG,
        "legend.frameon":        False,
        "legend.fontsize":       10,
        "legend.labelcolor":     TEXT_PRI,
        "xtick.color":           TEXT_SEC,
        "ytick.color":           TEXT_SEC,
        "xtick.labelsize":       10,
        "ytick.labelsize":       10,
        "figure.dpi":            120,
        "axes.prop_cycle":       plt.cycler(color=PALETTE),
    }
)

MODEL_LABELS = {
    "baseline":     "Baseline",
    "random_forest": "Random Forest",
    "rf":           "Random Forest",
    "xgboost":      "XGBoost",
    "xgb":          "XGBoost",
    "neural_net":   "Neural Net",
    "nn":           "Neural Net",
    "transformer":  "Transformer",
    "tf":           "Transformer",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _ensure_output_path(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _as_array(values):
    return np.asarray(values, dtype=float).ravel()


def _finish_plot(output_path):
    output_path = _ensure_output_path(output_path)
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches="tight", facecolor=BG)
    plt.close()
    return output_path


def _style_axis(ax, integer_y=False):
    ax.set_facecolor(BG)
    ax.yaxis.grid(True, color=GRID_C, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=6)
    if integer_y:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    return ax


def _format_thousands(value, _):
    return f"{value:,.0f}"


def _display_name(model_name):
    return MODEL_LABELS.get(str(model_name), str(model_name).replace("_", " ").title())


def _gradient_bar(ax, bar, color, light_color, alpha=1.0):
    """Overlay a vertical gradient on a bar using an imshow strip."""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x = bar.get_x()
    w = bar.get_width()
    h = bar.get_height()
    if h <= 0:
        return
    grad = np.linspace(0.85, 0.25, 256).reshape(256, 1)
    cmap = LinearSegmentedColormap.from_list("g", [light_color, color])
    ax.imshow(
        grad, aspect="auto", cmap=cmap,
        extent=[x, x + w, 0, h], origin="lower",
        zorder=3, alpha=alpha,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


# ── Public API ────────────────────────────────────────────────────────────────

def plot_model_performance(
    rmse_values,
    output_path=PLOTS_DIR / "model_rmse_comparison.png",
):
    """Plot model RMSE values sorted from worst to best."""
    if not rmse_values:
        raise ValueError("rmse_values must contain at least one model")

    ordered = sorted(rmse_values.items(), key=lambda item: item[1], reverse=True)
    labels  = [_display_name(name) for name, _ in ordered]
    values  = [float(v) for _, v in ordered]
    colors  = PALETTE[: len(values)]
    lights  = [PURPLE_L, TEAL_L, CORAL_L, AMBER_L, BLUE_L, PINK_L, TEAL_L][: len(values)]

    fig, ax = plt.subplots(figsize=FIGSIZE)

    bars = ax.bar(labels, values, width=0.58, color=colors, zorder=3, edgecolor="none")
    for bar, c, lc in zip(bars, colors, lights):
        _gradient_bar(ax, bar, c, lc)

    ax.set_title("Model Performance Comparison", pad=18)
    ax.set_xlabel("Model", labelpad=8)
    ax.set_ylabel("RMSE", labelpad=8)
    ax.set_ylim(0, max(values) * 1.22)
    ax.tick_params(axis="x", rotation=18)
    _style_axis(ax)

    offset = max(values) * 0.015
    for bar, value, c in zip(bars, values, colors):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            f"{value:.3f}",
            ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=c,
        )

    # Best / worst callout badge
    best_label  = labels[-1]
    worst_label = labels[0]
    ax.annotate(
        "best", xy=(bars[-1].get_x() + bars[-1].get_width() / 2, values[-1] + offset * 4),
        fontsize=9, color=TEAL, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", fc=TEAL_L, ec=TEAL, lw=0.8),
    )

    return _finish_plot(output_path)


def plot_predictions(
    y_test,
    xgb_preds,
    rf_preds=None,
    nn_preds=None,
    tf_preds=None,
    max_steps=200,
    output_path=PLOTS_DIR / "predictions_comparison.png",
):
    """Plot actual demand against model predictions for the first time steps."""
    actual = _as_array(y_test)[:max_steps]
    steps  = np.arange(len(actual))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.fill_between(steps, actual, alpha=0.08, color=PURPLE, zorder=1)
    ax.plot(steps, actual, linewidth=2.8, color=PURPLE, label="Actual", zorder=5)

    line_cfg = [
        (xgb_preds, TEAL,  "XGBoost"),
        (rf_preds,  CORAL, "Random Forest"),
        (nn_preds,  AMBER, "Neural Net"),
        (tf_preds,  BLUE,  "Transformer"),
    ]
    for preds, color, lbl in line_cfg:
        if preds is not None:
            ax.plot(
                steps, _as_array(preds)[: len(actual)],
                linewidth=1.8, alpha=0.9, color=color, label=lbl, zorder=4,
            )

    ax.set_title("Model Predictions vs Actual Demand", pad=18)
    ax.set_xlabel("Time Step", labelpad=8)
    ax.set_ylabel("Demand", labelpad=8)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04),
              framealpha=0, edgecolor="none", fontsize=10)
    _style_axis(ax, integer_y=True)

    return _finish_plot(output_path)


def plot_xgb_focus(
    y_test,
    xgb_preds,
    max_steps=200,
    shade_error=True,
    output_path=PLOTS_DIR / "xgboost_vs_actual.png",
):
    """Plot actual demand against XGBoost predictions with optional error shading."""
    actual    = _as_array(y_test)[:max_steps]
    predicted = _as_array(xgb_preds)[: len(actual)]
    steps     = np.arange(len(actual))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.fill_between(steps, actual, alpha=0.10, color=PURPLE, zorder=1)
    ax.plot(steps, actual,    linewidth=2.8, color=PURPLE, label="Actual",   zorder=5)
    ax.plot(steps, predicted, linewidth=2.2, color=TEAL,   label="XGBoost",  zorder=4)

    if shade_error:
        ax.fill_between(
            steps, actual, predicted,
            where=(actual > predicted), interpolate=True,
            alpha=0.22, color=CORAL, label="Under-forecast", zorder=2,
        )
        ax.fill_between(
            steps, actual, predicted,
            where=(actual < predicted), interpolate=True,
            alpha=0.22, color=BLUE, label="Over-forecast", zorder=2,
        )

    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    ax.text(
        0.985, 0.94,
        f"RMSE  {rmse:.3f}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=11, fontweight="bold", color=TEXT_PRI,
        bbox=dict(boxstyle="round,pad=0.45", fc=BG, ec=GRID_C, lw=1.0),
    )
    ax.set_title("XGBoost Forecast Accuracy", pad=18)
    ax.set_xlabel("Time Step", labelpad=8)
    ax.set_ylabel("Demand", labelpad=8)
    ax.legend(loc="upper left", fontsize=10)
    _style_axis(ax, integer_y=True)

    return _finish_plot(output_path)


def plot_error_distribution(
    y_test,
    xgb_preds,
    output_path=PLOTS_DIR / "error_distribution.png",
):
    """Plot XGBoost residual distribution centered around zero."""
    residuals = _as_array(y_test) - _as_array(xgb_preds)
    mean_r    = np.mean(residuals)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    n, bins, patches = ax.hist(residuals, bins=34, color=PURPLE, edgecolor="white",
                                linewidth=0.4, zorder=3)

    # Color bars by sign
    for patch, left in zip(patches, bins[:-1]):
        patch.set_facecolor(TEAL if left >= 0 else CORAL)
        patch.set_alpha(0.85)

    ax.axvline(0,       linestyle="--", linewidth=1.8, color=GRAY,  label="Zero error", zorder=4)
    ax.axvline(mean_r,  linestyle="-",  linewidth=1.8, color=AMBER,
               label=f"Mean: {mean_r:.2f}", zorder=4)

    ymax = n.max()
    ax.fill_betweenx([0, ymax * 1.05], 0, bins.max(), alpha=0.04, color=TEAL, zorder=1)
    ax.fill_betweenx([0, ymax * 1.05], bins.min(), 0, alpha=0.04, color=CORAL, zorder=1)

    ax.set_title("Prediction Error Distribution (XGBoost)", pad=18)
    ax.set_xlabel("Residual (Actual − Predicted)", labelpad=8)
    ax.set_ylabel("Frequency", labelpad=8)
    ax.set_ylim(0, ymax * 1.18)
    ax.legend(fontsize=10)
    _style_axis(ax, integer_y=True)

    return _finish_plot(output_path)


def _extract_feature_importances(xgb_model):
    if hasattr(xgb_model, "feature_importances_"):
        return np.asarray(xgb_model.feature_importances_, dtype=float)
    if hasattr(xgb_model, "named_steps"):
        for step in reversed(xgb_model.named_steps.values()):
            if hasattr(step, "feature_importances_"):
                return np.asarray(step.feature_importances_, dtype=float)
    if hasattr(xgb_model, "get_booster"):
        booster = xgb_model.get_booster()
        return booster.get_score(importance_type="gain")
    raise ValueError("xgb_model does not expose feature importances")


def plot_feature_importance(
    xgb_model,
    feature_names,
    top_n=10,
    output_path=PLOTS_DIR / "feature_importance.png",
):
    """Plot top feature importances from a trained XGBoost model."""
    importances  = _extract_feature_importances(xgb_model)
    feature_names = np.asarray(feature_names)

    if isinstance(importances, dict):
        values = np.array(
            [importances.get(f"f{i}", 0.0) for i in range(len(feature_names))], dtype=float
        )
    else:
        values = np.asarray(importances, dtype=float)

    if len(values) != len(feature_names):
        raise ValueError("feature_names length must match model feature importances")

    top_n  = min(top_n, len(feature_names))
    order  = np.argsort(values)[-top_n:]
    labels = [n.replace("_", " ").title() for n in feature_names[order].astype(str)]
    top_v  = values[order]

    norm_v    = top_v / top_v.max()
    bar_colors = [
        plt.cm.colors.to_hex(
            LinearSegmentedColormap.from_list("vi", [PURPLE_L, PURPLE])(v)
        )
        for v in norm_v
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.barh(labels, top_v, color=bar_colors, edgecolor="none", height=0.62, zorder=3)

    for bar, value, c in zip(bars, top_v, bar_colors):
        ax.text(
            bar.get_width() + top_v.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center", ha="left", fontsize=9, color=TEXT_PRI,
        )

    ax.set_title("Feature Importance (XGBoost)", pad=18)
    ax.set_xlabel("Importance Score", labelpad=8)
    ax.set_xlim(0, top_v.max() * 1.18)
    ax.xaxis.grid(True, color=GRID_C, linewidth=0.8, zorder=0)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)

    return _finish_plot(output_path)


def plot_inventory_simulation(
    inventory_levels,
    demand,
    stockout_mask=None,
    max_steps=200,
    output_path=PLOTS_DIR / "inventory_simulation.png",
):
    """Plot inventory and demand over time, marking stockout periods."""
    inventory = _as_array(inventory_levels)[:max_steps]
    demand    = _as_array(demand)[: len(inventory)]
    steps     = np.arange(len(inventory))

    if stockout_mask is None:
        stockout_mask = demand > inventory
    else:
        stockout_mask = np.asarray(stockout_mask, dtype=bool)[: len(inventory)]

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.fill_between(steps, inventory, alpha=0.12, color=TEAL, zorder=1)
    ax.fill_between(steps, demand,    alpha=0.08, color=CORAL, zorder=1)
    ax.plot(steps, inventory, linewidth=2.4, color=TEAL,  label="Inventory Level", zorder=4)
    ax.plot(steps, demand,    linewidth=1.8, color=CORAL, label="Demand",           zorder=3)

    if np.any(stockout_mask):
        ax.scatter(
            steps[stockout_mask], demand[stockout_mask],
            marker="x", s=60, linewidths=1.8, color=RED,
            label="Stockout", zorder=6,
        )
        # Shade stockout windows
        starts = np.where(np.diff(stockout_mask.astype(int)) == 1)[0] + 1
        ends   = np.where(np.diff(stockout_mask.astype(int)) == -1)[0] + 1
        if stockout_mask[0]:
            starts = np.r_[0, starts]
        if stockout_mask[-1]:
            ends = np.r_[ends, len(steps)]
        for s, e in zip(starts, ends):
            ax.axvspan(s, e, alpha=0.10, color=RED, zorder=0)

    ax.set_title("Inventory Simulation Over Time", pad=18)
    ax.set_xlabel("Time Step", labelpad=8)
    ax.set_ylabel("Units", labelpad=8)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=10)
    _style_axis(ax, integer_y=True)

    return _finish_plot(output_path)


def plot_cost_comparison(
    baseline_total_cost,
    optimized_total_cost,
    baseline_service_level,
    optimized_service_level,
    output_path=PLOTS_DIR / "cost_comparison.png",
):
    """Plot total cost and service level for baseline and optimized policies."""
    labels        = ["Baseline Policy", "Optimized Policy"]
    costs         = [float(baseline_total_cost), float(optimized_total_cost)]
    service_levels = [float(baseline_service_level), float(optimized_service_level)]

    cost_colors    = [CORAL,  TEAL]
    cost_lights    = [CORAL_L, TEAL_L]
    svc_colors     = [CORAL,  TEAL]

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Inventory Strategy Comparison", fontsize=16, fontweight="bold",
                 color=TEXT_PRI, y=1.01)

    # ── Cost bars ──
    cost_bars = axes[0].bar(labels, costs, width=0.52, color=cost_colors,
                             edgecolor="none", zorder=3)
    for bar, c, lc in zip(cost_bars, cost_colors, cost_lights):
        _gradient_bar(axes[0], bar, c, lc)
    axes[0].set_title("Total Cost", pad=12, fontsize=13)
    axes[0].set_ylabel("Cost", labelpad=8)
    axes[0].yaxis.set_major_formatter(FuncFormatter(_format_thousands))
    axes[0].tick_params(axis="x", rotation=10)
    axes[0].set_ylim(0, max(costs) * 1.22)
    _style_axis(axes[0])

    for bar, value, c in zip(cost_bars, costs, cost_colors):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(costs) * 0.015,
            f"{value:,.0f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color=c,
        )

    # ── Service-level bars ──
    svc_bars = axes[1].bar(labels, service_levels, width=0.52, color=svc_colors,
                            edgecolor="none", zorder=3)
    for bar, c, lc in zip(svc_bars, svc_colors, cost_lights):
        _gradient_bar(axes[1], bar, c, lc)
    axes[1].set_title("Service Level", pad=12, fontsize=13)
    axes[1].set_ylabel("Service Level", labelpad=8)
    axes[1].set_ylim(0, max(1.0, max(service_levels) * 1.18))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[1].tick_params(axis="x", rotation=10)
    _style_axis(axes[1])

    for bar, value, c in zip(svc_bars, service_levels, svc_colors):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(service_levels) * 0.015,
            f"{value:.1%}",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color=c,
        )

    # Delta annotation between bars
    for ax, vals in [(axes[0], costs), (axes[1], service_levels)]:
        delta_pct = (vals[1] - vals[0]) / vals[0] * 100
        sign      = "+" if delta_pct > 0 else ""
        color     = TEAL if delta_pct > 0 else CORAL
        ax.text(
            0.5, 0.97, f"{sign}{delta_pct:.1f}%",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=10, color=color, fontweight="bold",
        )

    fig.tight_layout()
    return _finish_plot(output_path)
