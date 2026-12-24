"""Matplotlib figures (headless) saved under reports/figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = {"physics_raw": "#8c8c8c", "physics_calibrated": "#5b6770", "dummy": "#c9c9c9", "linear_regression": "#e0a030",
           "random_forest": "#3f8f5a", "xgboost": "#2b6cb0", "lightgbm": "#6b46c1",
           "hybrid_lightgbm": "#d9480f", "hybrid_xgboost": "#c2255c"}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def actual_vs_predicted(y, preds: dict[str, np.ndarray], path, max_points=4000):
    n = len(preds)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4 * rows), squeeze=False)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), size=min(max_points, len(y)), replace=False)
    lim = float(np.quantile(y, 0.995)) * 1.1
    for ax, (name, p) in zip(axes.ravel(), preds.items()):
        ax.scatter(np.asarray(y)[idx], np.asarray(p)[idx], s=4, alpha=0.35, color=PALETTE.get(name, "C0"))
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set(xlim=(0, lim), ylim=(0, lim), title=name, xlabel="observed wear increment [mm]", ylabel="predicted [mm]")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return _save(fig, path)


def residual_plots(y, preds: dict[str, np.ndarray], path):
    names = list(preds)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for n in names:
        r = np.asarray(preds[n]) - np.asarray(y)
        axes[0].hist(r, bins=80, range=(-0.06, 0.06), histtype="step", lw=1.4, label=n, color=PALETTE.get(n))
    axes[0].set(title="Residual distribution (pred - obs)", xlabel="error [mm]", ylabel="count")
    axes[0].legend(fontsize=7)
    for n in names[-3:]:
        axes[1].scatter(preds[n], np.asarray(preds[n]) - np.asarray(y), s=3, alpha=0.2, color=PALETTE.get(n), label=n)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set(title="Residual vs prediction (last 3 models)", xlabel="predicted [mm]", ylabel="error [mm]")
    axes[1].legend(fontsize=7)
    return _save(fig, path)


def model_comparison(metrics: pd.DataFrame, path):
    m = metrics.sort_values("rmse_mm", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, col, ttl in zip(axes, ["mae_mm", "rmse_mm", "r2"], ["MAE [mm]", "RMSE [mm]", "R²"]):
        ax.barh(m["model"], m[col], color=[PALETTE.get(n, "C0") for n in m["model"]])
        ax.set_title(ttl)
    axes[2].axvline(0, color="k", lw=0.8)
    return _save(fig, path)


def feature_importance_plot(imp: pd.DataFrame, title, path, top=15):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(d) + 1))
    ax.barh(d["feature"], d["importance"], color="#2b6cb0")
    ax.set_title(title)
    return _save(fig, path)


def error_by_bins(df: pd.DataFrame, preds: dict[str, np.ndarray], y_col: str, path, by="slip_ratio", bins=8):
    q = pd.qcut(df[by], bins, duplicates="drop")
    fig, ax = plt.subplots(figsize=(7, 4))
    for n, p in preds.items():
        e = pd.Series(np.abs(np.asarray(p) - df[y_col].to_numpy()), index=df.index).groupby(q, observed=True).mean()
        ax.plot(range(len(e)), e.values, marker="o", label=n, color=PALETTE.get(n))
    ax.set_xticks(range(len(e)))
    ax.set_xticklabels([f"{i.mid:.3g}" for i in e.index], rotation=45)
    ax.set(xlabel=f"{by} (quantile bins, bin centre)", ylabel="MAE [mm]", title=f"Error by {by}")
    ax.legend(fontsize=7)
    return _save(fig, path)


def wear_progression(df_test: pd.DataFrame, preds: dict[str, np.ndarray], path, n_tyres=3, seed=1):
    d = df_test.reset_index(drop=True).copy()
    tyres = np.random.default_rng(seed).choice(d["tyre_id"].unique(), size=min(n_tyres, d["tyre_id"].nunique()), replace=False)
    fig, axes = plt.subplots(1, len(tyres), figsize=(5 * len(tyres), 4), squeeze=False)
    for ax, t in zip(axes.ravel(), tyres):
        g = d[d["tyre_id"] == t].sort_values("cumulative_mileage_km")
        end = g["cumulative_mileage_km"] + g["distance_increment_km"]
        h0 = g["initial_tread_depth_mm"].iloc[0]
        ax.plot(end, h0 - g["cumulative_wear_mm"], "k-", lw=2, label="ground truth")
        for n, p in preds.items():
            pp = pd.Series(np.asarray(p), index=d.index).loc[g.index]
            ax.plot(end, h0 - pp.cumsum(), lw=1.2, label=n, color=PALETTE.get(n))
        ax.axhline(1.6, color="r", ls=":", lw=1)
        ax.set(title=str(t), xlabel="mileage [km]", ylabel="tread depth [mm]")
    axes[0, 0].legend(fontsize=6)
    return _save(fig, path)
