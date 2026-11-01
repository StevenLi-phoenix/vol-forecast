"""Download raw data, build data/processed/weekly.csv and pin the version in data/MANIFEST.json.

    .venv/bin/python scripts/build_dataset.py [--force]
"""
import argparse
import logging
from datetime import date
from pathlib import Path

from src.data import build_daily, download_raw, write_manifest
from src.features import CORE_FEATURES, OPTIONAL_FEATURES, TARGET, assert_no_leakage, build_weekly

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "weekly.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download raw files")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("build_dataset")

    download_raw(RAW, force=args.force)
    daily = build_daily(RAW)
    weekly = build_weekly(daily, with_optional=True)
    assert_no_leakage(weekly)
    assert len(weekly) >= 200 and len(CORE_FEATURES) >= 10
    weekly.to_csv(OUT, float_format="%.10g")
    log.info("wrote %s: %d rows x %d cols", OUT, *weekly.shape)

    files = sorted(RAW.glob("*.zip")) + sorted(RAW.glob("*.csv")) + [OUT]
    write_manifest(
        files,
        ROOT / "data" / "MANIFEST.json",
        extra={
            "built_on": date.today().isoformat(),
            "sample_start": weekly.index[0].date().isoformat(),
            "sample_end": weekly.index[-1].date().isoformat(),
            "n_weeks": len(weekly),
            "target": TARGET,
            "core_features": CORE_FEATURES,
            "optional_features": OPTIONAL_FEATURES,
            "french_database": "CRSP 202609 (see header of the Ken French files)",
        },
    )


if __name__ == "__main__":
    main()
