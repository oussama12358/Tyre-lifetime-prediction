#!/usr/bin/env python
"""Generate the self-contained synthetic dataset, metadata and a data-quality report.

Usage:  python scripts/generate_data.py [--n-records 50000] [--seed 42] [--mode fast]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.synthetic import METADATA_MD, generate_synthetic_dataset  # noqa: E402
from src.data.validation import validate_dataframe, write_quality_report  # noqa: E402
from src.utils.config import get_path, load_config, load_physics_parameters, reports_dir  # noqa: E402
from src.utils.io import save_json, write_table  # noqa: E402
from src.utils.logging_utils import get_logger, setup_logging  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-records", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", default=None, choices=["full", "fast"])
    ap.add_argument("--output", default=None, help="output file (.csv/.csv.gz/.parquet)")
    args = ap.parse_args(argv)
    setup_logging()
    log = get_logger("generate_data")
    cfg = load_config(mode=args.mode)
    out = Path(args.output) if args.output else get_path(cfg, "synthetic_file")
    df = generate_synthetic_dataset(cfg, load_physics_parameters(), args.n_records, args.seed)
    write_table(df, out)
    meta_dir = get_path(cfg, "metadata_dir")
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "SYNTHETIC_DATASET_METADATA.md").write_text(METADATA_MD, encoding="utf-8")
    report = validate_dataframe(df, cfg)
    write_quality_report(report, reports_dir(cfg) / "metrics" / "data_quality")
    save_json({
        "file": str(out.name), "n_records": len(df), "n_tyres": int(df.tyre_id.nunique()),
        "n_vehicles": int(df.vehicle_id.nunique()), "seed": args.seed or cfg["project"]["seed"],
        "origin": "SIMULATED - not real measurements, not Michelin data",
        "columns": list(df.columns),
    }, meta_dir / "synthetic_dataset_info.json")
    log.info("Dataset written to %s (%d rows). Validation status: %s", out, len(df), report["status"])
    return 0 if report["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
