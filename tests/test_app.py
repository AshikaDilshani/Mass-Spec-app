import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lag_correction as lc  # noqa: E402
from data_io import read_ms, valve_time  # noqa: E402

T = np.arange(0, 600, 0.5)


def ms_bytes(t, ch4, he=None):
    he = np.ones_like(t) * 1e-10 if he is None else he
    head = "PV MassSpec\n\nTime Relative (sec)\tTime Absolute (UTC)\tTime Absolute (Date_Time)\t4_amu_(Helium_/_He)\t16_amu_(Methane_/_CH4)\n"
    return (head + "\n".join(f"{a:.3f}\t0\t09/22/2026_11:01:{35 + min(a, 24):06.3f}\t{h:.4e}\t{c:.4e}"
                             for a, h, c in zip(t, he, ch4))).encode()


def test_correction_recovers_front_and_rejects_slow_blank():
    slow, fast = (lc.response_from_step(T, lc.outlet_model(T, d, w)) for d, w in ((80, 95), (30, 25)))
    r = lc.correct(T, slow.apply(lc.outlet_model(T, 104, 40)), slow)
    assert r.blank_ok and r.front == pytest.approx(104, abs=1.5)
    assert not lc.correct(T, fast.apply(lc.outlet_model(T, 118, 5)), slow).blank_ok


def test_windows_skip_old_gas_and_feed_switch_off():
    y = 5e-10 * lc.outlet_model(T, 200, 40)
    y[T < 60] += 5e-12
    y[T > 500] *= np.exp(-(T[T > 500] - 500) / 9)
    b, p = lc.suggest_windows(T, y)
    assert 60 < b[0] < b[1] < 180 and 250 < p[0] < p[1] <= 500
    c = lc.normalise(T, y, b, p)
    assert abs(c[T < 150]).max() < 0.01 and np.interp(200, T, c) == pytest.approx(.5, abs=.02)


def test_purge_windows():
    he = 1e-10 * (1 + lc.outlet_model(T, 32, 25)) * np.where(T > 90, .3, 1)
    b, p = lc.suggest_purge_windows(T, he, 140)
    assert b[1] < 25 and 45 < p[0] < p[1] <= 95
    assert lc.response_from_purge(T, he, b, p).mean == pytest.approx(32, abs=2)
    assert lc.suggest_purge_windows(T, np.ones_like(T), 140) is None


def test_capacity_uses_feed_fraction():
    full = lc.capacity(100, 2000, 1.0, 70)
    assert lc.capacity(100, 2000, 0.8, 70) == pytest.approx(0.8 * full)
    assert full == pytest.approx(1.947, abs=.01)          # 2000 sccm at 25 C = 1.3626 mmol/s


def test_reads_dat_and_valve_time():
    df, sig, clock = read_ms("a.dat", ms_bytes(T[:200], np.linspace(1e-12, 5e-10, 200)))
    assert len(df) == 200 and sig[1].startswith("16_amu") and abs((clock - pd.Timestamp("2026-09-22 11:01:35")).total_seconds()) < .01
    log = "Date,Time,TK-11 bar,TK-12 bar\n" + "\n".join(
        f'"2026-09-22","11:01:{s:02d}","{2.99 if s < 41 else 2.70}","1.16"' for s in range(20, 60))
    assert valve_time(log.encode(), clock) == pytest.approx(6)
    assert valve_time(log.replace("09-22", "09-23").encode(), clock) is None   # right time, wrong day


@pytest.mark.parametrize("width", [3, 15, 45])
def test_front_range_contains_the_true_front(width):
    e = lc.response_from_step(T, lc.outlet_model(T, 85, 95))
    true = lc.outlet_model(T, 104, width)
    y = e.apply(true) + np.random.default_rng(1).normal(0, .004, len(T))
    r = lc.front_range(lc.correct(T, y, e), e)
    assert r.widths[0] <= width + 1 and r.widths[1] >= width - 1
    assert r.fronts[0] - 1.5 <= 104 <= r.fronts[1] + 1.5
    assert (true[:len(r.t)] >= r.low - .06).all() and (true[:len(r.t)] <= r.high + .06).all()
    assert any(not row["accepted"] for row in r.table)          # wide fronts are ruled out


def test_point_by_point():
    lag, bed = lc.outlet_model(T, 85, 95), lc.outlet_model(T, 189, 95)
    t, c = lc.point_by_point(T, bed, T, lag)
    assert len(t) == 99 and np.allclose(t, 104, atol=.5) and lc.runs_backwards(t) < 1
    t, _ = lc.point_by_point(T, lc.outlet_model(T, 189, 60), T, lag)      # sharper than the lag curve
    assert lc.runs_backwards(t) > 20
