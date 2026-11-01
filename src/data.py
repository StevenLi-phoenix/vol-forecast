"""Download, parse and merge the raw daily inputs (Ken French factors + FRED series)."""
import hashlib
import io
import json
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

FRENCH_FILES = {
    "F-F_Research_Data_5_Factors_2x3_daily": f"{FRENCH_BASE}/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "F-F_Momentum_Factor_daily": f"{FRENCH_BASE}/F-F_Momentum_Factor_daily_CSV.zip",
}
FRED_SERIES = ["VIXCLS", "T10Y3M", "BAA10Y"]

MISSING_SENTINELS = (-99.99, -999.0)
SAMPLE_START = "1990-01-01"


def download_raw(raw_dir: Path, force: bool = False) -> None:
    """Fetch every raw file into raw_dir (idempotent; originals are never rewritten)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    targets = {f"{k}_CSV.zip": u for k, u in FRENCH_FILES.items()}
    targets.update({f"{s}.csv": FRED_BASE + s for s in FRED_SERIES})
    for name, url in targets.items():
        path = raw_dir / name
        if path.exists() and not force:
            log.info("skip %s (exists)", name)
            continue
        log.info("GET %s", url)
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        log.info("saved %s (%d bytes)", name, len(resp.content))
    for name in FRENCH_FILES:
        zpath = raw_dir / f"{name}_CSV.zip"
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(raw_dir)


def parse_french_csv(src) -> pd.DataFrame:
    """Parse a Ken French daily CSV (header text, ',col,col' row, YYYYMMDD rows, blank, footer).

    Returns decimal returns (percent / 100) indexed by date; -99.99/-999 become NaN.
    """
    text = src.read() if hasattr(src, "read") else Path(src).read_text()
    lines = [ln.rstrip("\r") for ln in text.splitlines()]
    start = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    cols = [c.strip() for c in lines[start].split(",")[1:]]
    rows = []
    for ln in lines[start + 1 :]:
        if not ln.strip():
            break
        parts = [p.strip() for p in ln.split(",")]
        rows.append(parts)
    df = pd.DataFrame(rows, columns=["date"] + cols)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").astype(float)
    df = df.where(~df.isin(MISSING_SENTINELS)) / 100.0
    log.info("parsed french csv: %d rows, cols=%s", len(df), cols)
    return df


def parse_fred_csv(src) -> pd.DataFrame:
    df = pd.read_csv(src, index_col=0, parse_dates=True, na_values=["", "."])
    df.index.name = "date"
    df = df.astype(float)
    log.info("parsed fred csv: %d rows, col=%s", len(df), list(df.columns))
    return df


def build_daily(raw_dir: Path, start: str = SAMPLE_START) -> pd.DataFrame:
    """Inner-join factors and VIX on trading days; T10Y3M/BAA10Y are left-joined (optional features)."""
    ff5 = parse_french_csv(raw_dir / "F-F_Research_Data_5_Factors_2x3_daily.csv")
    mom = parse_french_csv(raw_dir / "F-F_Momentum_Factor_daily.csv")
    mom.columns = ["Mom"]
    vix = parse_fred_csv(raw_dir / "VIXCLS.csv")

    daily = ff5.join(mom, how="inner").join(vix, how="inner")
    n_before = len(daily)
    daily = daily.dropna(subset=["Mkt-RF", "RF", "VIXCLS"]).loc[start:]
    log.info("daily panel: %d rows kept of %d joined; %s .. %s", len(daily), n_before, daily.index[0].date(), daily.index[-1].date())
    lost = len(ff5.loc[start:]) - len(daily)
    log.info("trading days dropped by the inner join / missing VIX: %d", lost)

    for s in ("T10Y3M", "BAA10Y"):
        p = raw_dir / f"{s}.csv"
        if p.exists():
            daily = daily.join(parse_fred_csv(p).reindex(daily.index).ffill(), how="left")
    return daily


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(files: list[Path], out: Path, extra: dict | None = None) -> dict:
    """Pin a data version: sha256 + size per file, plus caller-supplied metadata."""
    manifest = {
        "files": {p.name: {"sha256": sha256_of(p), "bytes": p.stat().st_size} for p in sorted(files)},
        **(extra or {}),
    }
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    log.info("wrote manifest %s (%d files)", out, len(files))
    return manifest
