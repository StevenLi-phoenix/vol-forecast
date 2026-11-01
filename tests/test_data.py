import io

import numpy as np
import pandas as pd
import pytest

from src.data import parse_french_csv, parse_fred_csv

FRENCH_TEXT = """This file was created by using the 202609 CRSP database.

,Mkt-RF,SMB,HML,RMW,CMA,RF
20260928,   1.00,    0.50,   -0.33,   -0.01,    0.16,    0.01
20260929,  -99.99,    0.00,   -0.50,   -0.26,   -0.43,    0.01

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

MOM_TEXT = "header\r\n\r\n,Mom\r\n19261103,   0.55\r\n19261104,  -0.51\r\n\r\nCopyright\r\n"


def test_parse_french_scales_to_decimal_and_stops_at_blank():
    df = parse_french_csv(io.StringIO(FRENCH_TEXT))
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert len(df) == 2
    assert df.index[0] == pd.Timestamp("2026-09-28")
    assert df.loc["2026-09-28", "Mkt-RF"] == 0.01


def test_parse_french_missing_sentinel_becomes_nan():
    df = parse_french_csv(io.StringIO(FRENCH_TEXT))
    assert np.isnan(df.loc["2026-09-29", "Mkt-RF"])


def test_parse_french_handles_crlf_and_single_column():
    df = parse_french_csv(io.StringIO(MOM_TEXT))
    assert list(df.columns) == ["Mom"]
    assert df["Mom"].tolist() == pytest.approx([0.0055, -0.0051])


def test_parse_fred_blank_values_are_nan():
    df = parse_fred_csv(io.StringIO("observation_date,VIXCLS\n2026-01-01,\n2026-01-02,17.5\n"))
    assert list(df.columns) == ["VIXCLS"]
    assert np.isnan(df.loc["2026-01-01", "VIXCLS"])
    assert df.loc["2026-01-02", "VIXCLS"] == 17.5
