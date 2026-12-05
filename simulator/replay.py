"""Replay simulator: tells what happens to a base station in one 20-second period.

We cannot run real base stations, so we replay the measurements of the vrAIn dataset.
For a setting and a CPU share, the simulator looks up the measured rate ratio, adds measured noise, and says
whether the period failed. Nothing is invented: both the curve and the noise come from the dataset.

  cleaned curve : for each setting, the rate ratio at each of the 19 CPU shares (never goes down as CPU grows)
  noise         : measured ratio / cleaned ratio of the dataset rows; one value is drawn at random each period
                  from rows with a similar cleaned ratio (run-to-run variation and rare collapses)
"""
import numpy as np

from .dataset import CPU_LEVELS, FAIL_BELOW

NOISE_GROUPS = [0.0, 0.5, 0.8, 0.95, 0.999, 9.0]   # noise is drawn from rows with a similar cleaned ratio


def level_index(share):
    """Index of the CPU level used for a requested share: rounded UP to the next 5% step."""
    return min(int(np.searchsorted(CPU_LEVELS, share - 1e-9)), len(CPU_LEVELS) - 1)


class Replay:
    def __init__(self, table):
        self.curve, self.bler = {}, {}
        for sid, s in table.groupby("sid"):
            self.curve[sid] = np.interp(CPU_LEVELS, s.cpu, s.ratio_clean)
            self.bler[sid] = np.interp(CPU_LEVELS, s.cpu, s.bler)
        rows = table[table.ratio_clean > 0.05]
        factor = (rows.ratio_raw / rows.ratio_clean).to_numpy()
        group = np.clip(np.digitize(rows.ratio_clean.to_numpy(), NOISE_GROUPS) - 1, 0, len(NOISE_GROUPS) - 2)
        self.noise = [factor[group == g] for g in range(len(NOISE_GROUPS) - 1)]

    def _noise_pool(self, clean_ratio):
        g = min(max(int(np.digitize(clean_ratio, NOISE_GROUPS)) - 1, 0), len(self.noise) - 1)
        return self.noise[g]

    def step(self, sid, share, u):
        """One period. u is a random number in [0, 1) that picks the noise value; every method gets the same u
        for the same base station and period, so they face exactly the same luck.
        Returns (CPU share actually used, rate ratio, decoding error rate, failed?)."""
        i = level_index(share)
        clean = self.curve[sid][i]
        pool = self._noise_pool(clean)
        ratio = clean * pool[min(int(u * len(pool)), len(pool) - 1)]
        return float(CPU_LEVELS[i]), float(ratio), float(self.bler[sid][i]), bool(ratio < FAIL_BELOW)
