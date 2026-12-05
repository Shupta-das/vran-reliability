"""Traffic scenarios: which setting each of the 4 base stations sees in every 20-second period.

All settings come from the TEST part of the data, so the ML predictor has never seen them.

  T1 Normal traffic        6 h   every period a random test setting, at every base station
  T2 Sudden heavy traffic  6 h   3 h of low demand, then 3 h of high demand at ALL base stations at once;
                                 high-demand settings are hidden from training (new to every method)
  T3 Hourly busy waves     12 h  each base station switches between a quiet hour and a busy hour; two stations are
                                 busy while the other two are quiet; busy (high-demand) settings are new
  T4 Fast changes          6 h   demand steps up or down every 5 minutes (6 levels, up then down); the stations are
                                 out of step with each other
  T5 One week, hard        7 days  only the 10% of test settings that the ML predictor gets most wrong
                                 (it predicts too little CPU); tests whether the goal holds in the long run
"""
import numpy as np

from .dataset import PERIODS_PER_HOUR, demand_ladder, is_high_demand, is_low_demand

N_BS = 4                                    # number of base stations (always 4)
STEP_PERIODS = 15                           # T4: one demand step = 5 minutes = 15 periods
LADDER_CYCLE = [0, 1, 2, 3, 4, 5, 4, 3, 2, 1]   # T4: demand level of each 5-minute step (50-minute cycle)

SCENARIOS = {
    "T1": dict(title="Normal traffic", hours=6, unseen_heavy=False, budget=3.0),
    "T2": dict(title="Sudden heavy traffic", hours=6, unseen_heavy=True, budget=3.0),
    "T3": dict(title="Hourly busy waves", hours=12, unseen_heavy=True, budget=3.0),
    "T4": dict(title="Fast changes (5 min)", hours=6, unseen_heavy=False, budget=3.0),
    "T5": dict(title="One week of hard traffic", hours=7 * 24, unseen_heavy=False, budget=4.0),
}


def make_traffic(scenario, table, test_ids, seed, extra_cpu_needed=None):
    """Returns an array (4 base stations x periods) of setting ids.
    extra_cpu_needed (T5 only): {sid: true needed share - share the ML predictor picks}."""
    T = SCENARIOS[scenario]["hours"] * PERIODS_PER_HOUR
    low, high = is_low_demand(table), is_high_demand(table)
    quiet = [s for s in test_ids if low[s]]
    busy = [s for s in test_ids if high[s]]
    rows = []
    for bs in range(N_BS):
        rng = np.random.default_rng([seed, bs, int(scenario[1])])
        if scenario == "T1":
            rows.append(rng.choice(test_ids, T))
        elif scenario == "T2":
            half = T // 2
            rows.append(np.concatenate([rng.choice(quiet, half), rng.choice(busy, T - half)]))
        elif scenario == "T3":
            hours = [rng.choice(busy if (h + bs) % 2 == 1 else quiet, PERIODS_PER_HOUR)
                     for h in range(T // PERIODS_PER_HOUR)]
            rows.append(np.concatenate(hours))
        elif scenario == "T4":
            levels = demand_ladder(table, test_ids)
            n_steps = T // STEP_PERIODS
            start = 2 * bs                                   # station bs is 2 steps (10 min) ahead of station bs-1
            steps = [LADDER_CYCLE[(k + start) % len(LADDER_CYCLE)] for k in range(n_steps)]
            rows.append(np.concatenate([rng.choice(levels[lv], STEP_PERIODS) for lv in steps]))
        elif scenario == "T5":
            servable = [s for s in test_ids if np.isfinite(extra_cpu_needed[s])]
            hard = sorted(servable, key=lambda s: extra_cpu_needed[s])[-max(1, len(servable) // 10):]
            rows.append(rng.choice(hard, T))
    return np.array(rows)


def noise_draws(scenario, seed):
    """Random numbers that pick the measurement noise (same for every method)."""
    T = SCENARIOS[scenario]["hours"] * PERIODS_PER_HOUR
    return np.random.default_rng([seed, 99, int(scenario[1])]).random((N_BS, T))
