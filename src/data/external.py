"""Optional ingestion of an EXTERNAL tyre wear dataset through a configurable column mapping.

* Never downloads anything and needs no credentials: the user supplies a local file.
* Only explicitly mapped columns are used; nothing is silently treated as equivalent.
* Clear errors are raised for missing files / columns.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.config import ROOT, load_yaml
from src.utils.io import read_table


class ExternalDatasetError(ValueError):
    """Raised when an external dataset cannot be ingested."""


def ingest_external_dataset(mapping_path: str | Path, source_file: str | Path | None = None) -> pd.DataFrame:
    """Load an external file and rename/convert columns according to the YAML mapping."""
    mp = load_yaml(mapping_path)
    src = Path(source_file or mp.get("source_file", ""))
    if not src.is_absolute():
        src = ROOT / src
    if not src.exists():
        raise ExternalDatasetError(
            f"External dataset not found: {src}. Place your own file there (no data is downloaded "
            "automatically); the built-in synthetic dataset remains fully usable.")
    raw = read_table(src)
    required, optional = mp.get("required", {}), mp.get("optional", {}) or {}
    missing = [f"{proj} <- '{col}'" for proj, col in required.items() if col not in raw.columns]
    if missing:
        raise ExternalDatasetError("Required source columns not found: " + "; ".join(missing)
                                   + f". Available columns: {list(raw.columns)}")
    rename = {col: proj for proj, col in {**required, **{p: c for p, c in optional.items() if c in raw.columns}}.items()}
    out = raw[list(rename)].rename(columns=rename).copy()
    for proj, factor in (mp.get("unit_conversions") or {}).items():
        if proj in out.columns:
            out[proj] = pd.to_numeric(out[proj], errors="coerce") * float(factor)
    return out


def check_external_compatibility(df: pd.DataFrame) -> list[str]:
    """Return the project columns that are absent (they will be imputed or the models will refuse)."""
    from src.data.validation import REQUIRED_COLUMNS
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]
