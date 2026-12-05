"""The ML predictor used by our controllers (a random forest; see select_model.py for why).

What it predicts: the rate ratio of a setting at a given CPU share, from four inputs
(CPU share, MCS, transmit power, traffic load). It is trained only on the TRAINING settings.
For every setting we ask it for all 19 CPU shares; the smallest share whose predicted ratio reaches 95% is
"the share the model picks" (model share).
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from simulator.dataset import CONTEXT, CPU_LEVELS, FAIL_BELOW, FEATURES, needed_share, settings


def make_model(seed):
    """The selected model: a random forest with 300 trees (leaves hold at least 2 rows)."""
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1)


class Predictor:
    def __init__(self, table, train_ids, cal_ids, seed):
        train_rows = table[table.sid.isin(train_ids)]
        self.cal_rows = table[table.sid.isin(cal_ids)]
        self.model = make_model(seed).fit(train_rows[FEATURES].to_numpy(), train_rows.ratio_raw.to_numpy())
        # predicted ratio of every setting at all 19 CPU shares
        st = settings(table)
        grid = np.column_stack([np.repeat(CPU_LEVELS, len(st)), np.tile(st[CONTEXT].to_numpy(float), (19, 1))])
        pred = self.model.predict(grid).reshape(len(CPU_LEVELS), len(st))
        self.curve = {sid: pred[:, i] for i, sid in enumerate(st.index)}
        self.model_share = {sid: needed_share(c) for sid, c in self.curve.items()}
        # true needed share (from the cleaned measurements); inf if even full CPU is not enough
        true = {sid: needed_share(np.interp(CPU_LEVELS, s.cpu, s.ratio_clean)) for sid, s in table.groupby("sid")}
        reach = {sid: s.ratio_clean.max() >= FAIL_BELOW for sid, s in table.groupby("sid")}
        self.extra_cpu_needed = {sid: (true[sid] - self.model_share[sid]) if reach[sid] else np.inf for sid in true}
        self._true = true

    def start_cpu_margin(self, goal):
        """A2 starting buffer: on calibration settings, the extra CPU the model would have needed;
        we take the value that covers all but a `goal` fraction of them (never below 0)."""
        sids = self.cal_rows.sid.unique()
        gap = np.array([self._true[s] - self.model_share[s] for s in sids])
        return float(max(0.0, np.quantile(gap, 1 - goal)))

    def start_rate_margin(self, goal):
        """A1 starting buffer: on calibration rows, how much the model over-predicts the rate ratio;
        we take the value that covers all but a `goal` fraction of rows."""
        err = self.model.predict(self.cal_rows[FEATURES].to_numpy()) - self.cal_rows.ratio_raw.to_numpy()
        return float(np.quantile(err, 1 - goal))
