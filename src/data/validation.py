"""Data validation, quality diagnostics and reporting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import save_json

REQUIRED_COLUMNS = [
    "tyre_id", "vehicle_id", "tyre_type", "tyre_compound", "cumulative_mileage_km", "distance_increment_km",
    "initial_tread_depth_mm", "current_tread_depth_mm", "normal_load_n", "inflation_pressure_kpa", "speed_kmh",
    "ambient_temperature_c", "tyre_temperature_c", "slip_ratio", "observed_wear_increment_mm",
]
NUMERIC_COLUMNS = [c for c in REQUIRED_COLUMNS if c not in ("tyre_id", "vehicle_id", "tyre_type", "tyre_compound")]


class DataValidationError(ValueError):
    """Raised when a dataset fails critical validation."""


def validate_dataframe(df: pd.DataFrame, cfg: dict) -> dict:
    """Run all checks and return a JSON-serialisable report (status: ok | warning | error)."""
    vcfg = cfg["validation"]
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return {"status": "error", "errors": errors, "warnings": warnings, "n_rows": len(df), "n_columns": df.shape[1]}

    # dtypes
    bad_dtype = [c for c in NUMERIC_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if bad_dtype:
        errors.append(f"Non-numeric dtype in numeric columns: {bad_dtype}")

    # missing values
    miss = df.isna().mean()
    miss_report = {c: float(v) for c, v in miss.items() if v > 0}
    for c, v in miss_report.items():
        if c in REQUIRED_COLUMNS and v > vcfg["max_missing_fraction"]:
            errors.append(f"Column '{c}' has {v:.1%} missing values (> {vcfg['max_missing_fraction']:.0%}).")
        elif v > 0:
            warnings.append(f"Column '{c}' has {v:.2%} missing values.")

    # duplicates
    n_dup = int(df.duplicated().sum())
    if n_dup:
        warnings.append(f"{n_dup} fully duplicated rows.")
    key = ["tyre_id", "cumulative_mileage_km"]
    n_dup_key = int(df.duplicated(subset=key).sum())
    if n_dup_key:
        errors.append(f"{n_dup_key} duplicated (tyre_id, cumulative_mileage_km) records.")

    # physical ranges
    range_viol: dict[str, int] = {}
    for col, (lo, hi) in vcfg["ranges"].items():
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            n = int(((df[col] < lo) | (df[col] > hi)).sum())
            if n:
                range_viol[col] = n
                (errors if n / len(df) > 0.01 else warnings).append(
                    f"{n} values of '{col}' outside physical range [{lo}, {hi}].")
    # unit sanity (typical magnitudes betray unit mix-ups)
    unit_warn = []
    if "inflation_pressure_kpa" in df and df["inflation_pressure_kpa"].median() < 10:
        unit_warn.append("inflation_pressure_kpa median < 10: values look like bar, not kPa.")
    if "normal_load_n" in df and df["normal_load_n"].median() < 500:
        unit_warn.append("normal_load_n median < 500: values look like kgf/kN, not N.")
    if "speed_kmh" in df and df["speed_kmh"].median() < 5:
        unit_warn.append("speed_kmh median < 5: values look like m/s.")
    errors.extend(unit_warn)

    # monotonicity inside each tyre
    d = df.sort_values(["tyre_id", "cumulative_mileage_km"])
    mono_violations = 0
    if "cumulative_wear_mm" in d:
        mono_violations = int((d.groupby("tyre_id")["cumulative_wear_mm"].diff() < -1e-9).sum())
        if mono_violations:
            errors.append(f"{mono_violations} decreases of cumulative_wear_mm within a tyre (physically impossible).")
    if (d.groupby("tyre_id")["cumulative_mileage_km"].diff() <= 0).any():
        errors.append("cumulative_mileage_km is not strictly increasing within a tyre.")
    if "observed_wear_increment_mm" in df and (df["observed_wear_increment_mm"] < 0).any():
        errors.append("Negative observed wear increments found.")
    if "remaining_tread_depth_mm" in df and (df["remaining_tread_depth_mm"] > df["initial_tread_depth_mm"] + 1e-9).any():
        errors.append("remaining_tread_depth_mm exceeds initial_tread_depth_mm.")

    # outlier diagnostics (IQR rule)
    outliers = {}
    f = vcfg["outlier_iqr_factor"]
    for c in NUMERIC_COLUMNS:
        if c in df and pd.api.types.is_numeric_dtype(df[c]):
            q1, q3 = df[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                n = int(((df[c] < q1 - f * iqr) | (df[c] > q3 + f * iqr)).sum())
                if n:
                    outliers[c] = n

    status = "error" if errors else ("warning" if warnings else "ok")
    return {
        "status": status, "errors": errors, "warnings": warnings,
        "n_rows": int(len(df)), "n_columns": int(df.shape[1]),
        "n_tyres": int(df["tyre_id"].nunique()), "n_vehicles": int(df["vehicle_id"].nunique()),
        "missing_fraction": miss_report, "n_duplicate_rows": n_dup, "n_duplicate_keys": n_dup_key,
        "range_violations": range_viol, "monotonicity_violations": mono_violations,
        "iqr_outliers_per_column": outliers,
        "categorical_levels": {c: sorted(df[c].dropna().unique().tolist())
                               for c in ("tyre_type", "tyre_compound") if c in df},
    }


def assert_valid(df: pd.DataFrame, cfg: dict) -> dict:
    """Validate and raise :class:`DataValidationError` on critical problems."""
    report = validate_dataframe(df, cfg)
    if report["status"] == "error":
        raise DataValidationError("Dataset validation failed:\n- " + "\n- ".join(report["errors"]))
    return report


def profile_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column descriptive profile (numeric columns)."""
    num = df.select_dtypes("number")
    prof = num.describe(percentiles=[0.01, 0.5, 0.99]).T
    prof["missing"] = num.isna().sum()
    prof["skew"] = num.skew()
    return prof


def write_quality_report(report: dict, path_stem: Path) -> None:
    """Write ``<stem>.json`` and ``<stem>.md``."""
    path_stem = Path(path_stem)
    save_json(report, path_stem.with_suffix(".json"))
    lines = [f"# Data quality report\n", f"**Status:** `{report['status']}`  ",
             f"**Rows:** {report.get('n_rows')} - **Columns:** {report.get('n_columns')} - "
             f"**Tyres:** {report.get('n_tyres')} - **Vehicles:** {report.get('n_vehicles')}\n"]
    for title, key in (("Errors", "errors"), ("Warnings", "warnings")):
        lines.append(f"## {title}")
        lines += [f"- {m}" for m in report.get(key, [])] or ["- none"]
        lines.append("")
    for title, key in (("Missing fraction", "missing_fraction"), ("Range violations", "range_violations"),
                       ("IQR outliers per column", "iqr_outliers_per_column")):
        lines.append(f"## {title}")
        val = report.get(key) or {}
        lines += [f"- `{k}`: {v}" for k, v in val.items()] or ["- none"]
        lines.append("")
    path_stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
