"""Leakage-safe splitting: group-based (unseen tyres) and temporal (future usage)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(df: pd.DataFrame, group_col: str, val_size: float, test_size: float, seed: int
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by whole groups so that no group appears in two subsets.

    With ``group_col='vehicle_id'`` both the tyre and its vehicle are unseen at test time.
    """
    if group_col not in df.columns:
        raise KeyError(f"Group column '{group_col}' not in dataframe.")
    if not 0 < val_size + test_size < 1:
        raise ValueError("val_size + test_size must be in (0, 1).")
    groups = np.array(sorted(df[group_col].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_test = max(1, int(round(n * test_size)))
    n_val = max(1, int(round(n * val_size)))
    if n_test + n_val >= n:
        raise ValueError(f"Not enough groups ({n}) for the requested split sizes.")
    g_test, g_val, g_train = groups[:n_test], groups[n_test:n_test + n_val], groups[n_test + n_val:]
    tr, va, te = (df[df[group_col].isin(g)].copy() for g in (g_train, g_val, g_test))
    _assert_disjoint(tr, va, te, df)
    return tr, va, te


def temporal_split(df: pd.DataFrame, train_fraction: float, val_fraction: float
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Within every tyre: first records -> train, next -> validation, last -> test (future usage)."""
    d = df.sort_values(["tyre_id", "cumulative_mileage_km"]).copy()
    rank = d.groupby("tyre_id").cumcount()
    size = d.groupby("tyre_id")["tyre_id"].transform("size")
    pos = rank / size
    tr = d[pos < train_fraction]
    va = d[(pos >= train_fraction) & (pos < train_fraction + val_fraction)]
    te = d[pos >= train_fraction + val_fraction]
    return tr, va, te


def random_row_split(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    """NAIVE row-level split (leaks tyre identity) - used only to demonstrate leakage."""
    d = df.sample(frac=1.0, random_state=seed)
    n = len(d)
    n_te, n_va = int(n * test_size), int(n * val_size)
    return d.iloc[n_te + n_va:], d.iloc[n_te:n_te + n_va], d.iloc[:n_te]


def _assert_disjoint(tr, va, te, full):
    for col in ("tyre_id", "vehicle_id"):
        if col in full.columns:
            sets = [set(x[col]) for x in (tr, va, te)]
            if (sets[0] & sets[1]) or (sets[0] & sets[2]) or (sets[1] & sets[2]):
                raise AssertionError(f"Leakage: '{col}' shared between splits.")
    if len(tr) + len(va) + len(te) != len(full):
        raise AssertionError("Split does not cover the whole dataset.")


def assert_no_group_overlap(a: pd.DataFrame, b: pd.DataFrame, col: str = "tyre_id") -> None:
    shared = set(a[col]) & set(b[col])
    if shared:
        raise AssertionError(f"{len(shared)} '{col}' values shared between subsets (leakage).")
