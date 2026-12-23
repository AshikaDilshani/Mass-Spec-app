"""Reading mass-spec exports (.dat, .xlsx) and PSA pressure logs (.csv)."""
from __future__ import annotations

import io
import re
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from data_processor import parse_dat_file


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def sheets(name: str, raw: bytes) -> List[str]:
    if not name.lower().endswith((".xlsx", ".xlsm")):
        return []
    return pd.ExcelFile(io.BytesIO(raw)).sheet_names


def read_ms(name: str, raw: bytes, sheet: Optional[str] = None) -> Tuple[pd.DataFrame, List[str], Optional[pd.Timestamp]]:
    """(table, signal columns, date and time of t = 0, or None).
    The table's first column is the time in seconds, called 'time_s'."""
    if name.lower().endswith((".xlsx", ".xlsm")):
        df = _read_sheet(raw, sheet)
    else:
        df, _ = parse_dat_file(_decode(raw))
    tcol = next((c for c in df.columns if str(c).lower().startswith("time") and "abs" not in str(c).lower()), None)
    if tcol is None:
        raise ValueError("No time column found (its name should start with 'Time').")
    clock = None
    stamp = next((c for c in df.columns if "Date_Time" in str(c)), None)
    t = pd.to_numeric(df[tcol], errors="coerce")
    if stamp is not None and t.notna().any():
        i = t.first_valid_index()
        when = pd.to_datetime(str(df[stamp][i]), format="%m/%d/%Y_%H:%M:%S.%f", errors="coerce")
        if pd.notna(when):
            clock = when - pd.Timedelta(seconds=float(t[i]))
    amu = [c for c in df.columns if "_amu_" in str(c)]
    cand = amu or [c for c in df.columns if c not in (tcol, stamp) and not str(c).lower().startswith("time")]
    out = pd.DataFrame({"time_s": t})
    for c in cand:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().sum() > 0.5 * t.notna().sum():
            out[str(c).strip()] = v
    out = out.dropna().sort_values("time_s").drop_duplicates("time_s").reset_index(drop=True)
    if len(out) < 20 or out.shape[1] < 2:
        raise ValueError("Fewer than 20 rows with a time and a signal were found.")
    return out, list(out.columns[1:]), clock


def _read_sheet(raw: bytes, sheet: Optional[str]) -> pd.DataFrame:
    g = pd.read_excel(io.BytesIO(raw), sheet_name=sheet or 0, header=None)
    for i in range(min(40, len(g))):
        if any(str(v).strip().lower().startswith("time") for v in g.iloc[i]):
            keep = [j for j, v in enumerate(g.iloc[i]) if pd.notna(v)]
            df = g.iloc[i + 1:, keep].reset_index(drop=True)
            df.columns = [str(g.iloc[i, j]).strip() for j in keep]
            return df
    raise ValueError("No header row with a 'Time' column was found on this sheet.")


def valve_time(psa_raw: bytes, ms_clock: pd.Timestamp, window=(-15.0, 60.0), jump_bar: float = 0.12) -> Optional[float]:
    """Seconds after MS start at which the feed valve opened: the first sudden
    change of a tank pressure. None if the log does not cover the MS start."""
    df = pd.read_csv(io.StringIO(_decode(psa_raw)))
    df.columns = [c.strip() for c in df.columns]
    tanks = [c for c in df.columns if re.match(r"TK-?\s*\d+ bar", c)]
    if not {"Date", "Time"} <= set(df.columns) or not tanks:
        raise ValueError("This is not a PSA log (needs 'Date', 'Time' and 'TK-.. bar' columns).")
    when = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str), errors="coerce")
    t = (when - ms_clock).dt.total_seconds().to_numpy()
    k = (t >= window[0]) & (t <= window[1])
    if k.sum() < 5 or np.nanmin(t) > 0 or np.nanmax(t) < 5:
        return None
    best = None
    for c in tanks:
        p = pd.to_numeric(df[c], errors="coerce").to_numpy()[k]
        d = np.abs(np.diff(p))
        if np.nanmax(d) > jump_bar and (best is None or np.nanmax(d) > best[0]):
            best = (np.nanmax(d), float(t[k][int(np.argmax(d > jump_bar)) + 1]))
    return best[1] if best else None
