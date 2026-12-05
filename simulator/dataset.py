"""Loads the public vrAIn dataset and prepares it for the simulator.

Words used in this project
  setting        : one combination of MCS, transmit power and traffic load (the radio and traffic conditions)
  CPU share      : the part of one CPU core a base station may use (10%, 15%, ..., 100%)
  reference rate : the data rate of a setting when CPU is not the limit (median rate with at least 80% CPU)
  rate ratio     : measured data rate / reference rate (1.0 = full speed)
  failure        : a 20-second period whose rate ratio is below 95%
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "srslte_v19.03.csv"

CONTEXT = ["mcs", "txpower", "mean_traffic_load"]   # what a controller can see about a setting
FEATURES = ["cpu"] + CONTEXT                         # inputs of the ML predictor
FAIL_BELOW = 0.95                                    # a period fails if its rate ratio is below this
CPU_LEVELS = np.round(np.arange(0.10, 1.0001, 0.05), 2)   # the 19 CPU shares measured in the dataset
PERIODS_PER_HOUR = 180                               # one period = 20 seconds
MIN_REFERENCE = 0.2                                  # Mb/s; settings with almost no traffic are dropped


def _increasing_fit(cpu, rate):
    """Closest curve that never goes down as CPU grows (isotonic regression).
    Rows that collapsed below half of the curve are ignored, so a rare crash does not pull the curve down."""
    fit = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(cpu, rate).predict(cpu)
    for _ in range(3):
        keep = rate >= 0.5 * fit
        if keep.sum() < 3:
            break
        fit = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(cpu[keep], rate[keep]).predict(cpu)
    return fit


def load_table():
    """Returns one row per (setting, CPU share) with:
    ratio_raw (measured rate ratio), ratio_clean (cleaned curve), bler (decoding error rate, cleaned) and sid
    (setting id)."""
    d = pd.read_csv(DATA_FILE)
    d["cpu"] = d["cpu"].round(2)
    d = (d.groupby(CONTEXT + ["cpu"], as_index=False)              # 43 repeated rows are averaged
           .agg(rate=("mean_gput", "mean"), bler=("mean_bler", "mean")))
    reference = d[d.cpu >= 0.8 - 1e-9].groupby(CONTEXT).rate.median().rename("reference")
    d = d.join(reference, on=CONTEXT)
    d = d[d.reference > MIN_REFERENCE].copy()
    d["sid"] = d.groupby(CONTEXT).ngroup()
    parts = []
    for _, s in d.groupby("sid"):
        s = s.sort_values("cpu").copy()
        s["rate_clean"] = _increasing_fit(s.cpu.to_numpy(), s.rate.to_numpy())
        # more CPU should not raise the decoding error rate: decreasing fit
        s["bler"] = IsotonicRegression(increasing=False).fit(s.cpu, s.bler).predict(s.cpu)
        parts.append(s)
    d = pd.concat(parts, ignore_index=True)
    d["ratio_raw"] = d.rate / d.reference
    d["ratio_clean"] = d.rate_clean / d.reference
    return d


def settings(table):
    """One row per setting (index = sid) with its MCS, transmit power and traffic load."""
    return table.drop_duplicates("sid").set_index("sid")[CONTEXT]


def is_high_demand(table):
    """High demand: high MCS (>= 16) and high traffic load (>= 23 Mb/s). Needs much more CPU."""
    return settings(table).eval("mcs >= 16 and mean_traffic_load >= 23")


def is_low_demand(table):
    """Low demand: low MCS (<= 10) and low traffic load (<= 11.5 Mb/s)."""
    return settings(table).eval("mcs <= 10 and mean_traffic_load <= 11.5")


def needed_share(ratio_curve):
    """Smallest CPU share whose rate ratio reaches 95% (1.0 if none does)."""
    ok = np.where(np.asarray(ratio_curve) >= FAIL_BELOW)[0]
    return float(CPU_LEVELS[ok[0]]) if len(ok) else 1.0


def split_settings(table, seed, hide_high_demand=False):
    """Splits SETTINGS (not rows) 60/20/20 into training, calibration and test, so a test setting is never seen.
    hide_high_demand=True also removes high-demand settings from training and calibration (unseen demand)."""
    rng = np.random.default_rng(seed)
    sids = np.array(sorted(table.sid.unique()))
    rng.shuffle(sids)
    n = len(sids)
    train, cal, test = sids[: int(0.6 * n)], sids[int(0.6 * n): int(0.8 * n)], sids[int(0.8 * n):]
    if hide_high_demand:
        high = is_high_demand(table)
        train = np.array([s for s in train if not high[s]])
        cal = np.array([s for s in cal if not high[s]])
    return train, cal, test


LADDER_MCS = [(0, 2), (4, 6), (8, 10), (12, 14), (16, 18), (20, 22)]   # MCS band paired with each load level


def demand_ladder(table, sids):
    """Groups settings into 6 demand levels: level k = k-th traffic load with the k-th MCS band
    (level 0 = least demand, level 5 = most demand)."""
    st = settings(table)
    loads = sorted(st.mean_traffic_load.unique())
    levels = []
    for load, (m0, m1) in zip(loads, LADDER_MCS):
        pick = [s for s in sids if st.at[s, "mean_traffic_load"] == load and m0 <= st.at[s, "mcs"] <= m1]
        levels.append(pick or [s for s in sids if st.at[s, "mean_traffic_load"] == load])
    return levels
