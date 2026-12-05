"""Step 2: run every method on every traffic scenario (and the CPU-budget sweep), for many random seeds.

For each scenario and seed:
  1. split the settings into training / calibration / test (high-demand settings hidden in T2 and T3);
  2. train the ML predictor (random forest) and pre-train vrAIn on the training settings;
  3. build the traffic of the 4 base stations from test settings;
  4. run the 5 methods on exactly the same traffic and noise;
  5. save one log file per run (results/logs/...) and the compact results (results/runs/...).

Methods: A1-static, A1-dynamic, A2-static, A2-dynamic (ours) and vrAIn (baseline, paper settings).
Budget sweep: scenario T1 again with budgets of 2.0, 2.5, 3.5 and 4.0 cores (3.0 is the main run).

Usage (from the repository folder):
    python -m experiments.run                      # everything, 20 seeds, 7 parallel workers
    python -m experiments.run --tests T1 T2 --seeds 5 --workers 4
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np                                                               # noqa: E402

from controllers.a1_rate_margin import RateMargin                                # noqa: E402
from controllers.a2_cpu_margin import CpuMargin                                  # noqa: E402
from controllers.sharing import SharedServer                                     # noqa: E402
from controllers.vrain import Vrain, pretrain                                    # noqa: E402
from ml_model.predictor import Predictor                                         # noqa: E402
from simulator.dataset import CONTEXT, load_table, settings, split_settings      # noqa: E402
from simulator.replay import Replay                                              # noqa: E402
from simulator.simulate import run                                               # noqa: E402
from simulator.traffic import N_BS, SCENARIOS, make_traffic, noise_draws         # noqa: E402

GOAL = 0.05                                   # operator's goal: at most 5% failed periods
METHODS = ["A1-static", "A1-dynamic", "A2-static", "A2-dynamic", "vrAIn"]
SWEEP_BUDGETS = [2.0, 2.5, 3.5, 4.0]          # extra budgets for T1 (cores)
RESULTS = Path(__file__).resolve().parents[1] / "results"
_TABLE = None


def table():
    """The dataset, loaded once per worker process."""
    global _TABLE
    if _TABLE is None:
        _TABLE = load_table()
    return _TABLE


def make_method(name, predictor, train_rows, scale, xs, budget, seed):
    """Creates one method for the 4 base stations."""
    if name == "vrAIn":
        net = pretrain(train_rows, scale, N_BS, budget, seed)
        return Vrain(net, scale, xs, budget, seed)
    cls = RateMargin if name.startswith("A1") else CpuMargin
    dynamic = name.endswith("dynamic")
    return SharedServer([cls(predictor, GOAL, dynamic) for _ in range(N_BS)], budget, GOAL)


def run_job(job):
    """One scenario, one budget, one seed: all 5 methods."""
    scenario, budget, seed = job
    tag = scenario if budget == SCENARIOS[scenario]["budget"] else f"{scenario}_C{budget:.1f}"
    t = table()
    train, cal, test = split_settings(t, seed, SCENARIOS[scenario]["unseen_heavy"])
    predictor = Predictor(t, train, cal, seed)
    st = settings(t)
    xs = {sid: row.to_numpy(float) for sid, row in st.iterrows()}
    mean, std = st[CONTEXT].to_numpy(float).mean(0), st[CONTEXT].to_numpy(float).std(0)
    scale = lambda x: (x - mean) / std                                          # noqa: E731
    traffic = make_traffic(scenario, t, test, seed, predictor.extra_cpu_needed)
    noise = noise_draws(scenario, seed)
    replay = Replay(t)
    log_dir = RESULTS / "logs" / tag
    log_dir.mkdir(parents=True, exist_ok=True)
    save = {"traffic": traffic.astype(np.int16)}
    lines = []
    for name in METHODS:
        method = make_method(name, predictor, t[t.sid.isin(train)], scale, xs, budget, seed)
        out = run(method, replay, traffic, noise, log_dir / f"{name}_seed{seed}.csv.gz")
        save[f"{name}__failed"] = out["failed"]
        save[f"{name}__given"] = np.round(100 * out["given"]).astype(np.uint8)
        save[f"{name}__asked"] = np.round(100 * out["asked"]).astype(np.uint8)
        save[f"{name}__net"] = out["net"]
        if name != "vrAIn":
            save[f"{name}__buffer"] = out["buffer"].astype(np.float32)
        per_bs = out["failed"].mean(1)
        lines.append(f"{tag} seed {seed:2d} {name:11s} failed {100 * per_bs.mean():5.2f}%  "
                     f"worst station {100 * per_bs.max():5.2f}%  CPU used {out['given'].sum(0).mean():.2f} "
                     f"of {budget:.1f} cores")
    (RESULTS / "runs" / tag).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "runs" / tag / f"seed{seed}.npz", **save)
    return tag, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="*", default=list(SCENARIOS) + ["sweep"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    jobs = [(s, SCENARIOS[s]["budget"], k) for s in a.tests if s in SCENARIOS for k in range(a.seeds)]
    if "sweep" in a.tests:
        jobs += [("T1", b, k) for b in SWEEP_BUDGETS for k in range(a.seeds)]
    jobs.sort(key=lambda j: -SCENARIOS[j[0]]["hours"])                 # long runs first
    t0 = time.time()
    with Pool(a.workers) as pool, open(RESULTS / "logs" / "run_summary.log", "a") as log:
        for i, (tag, lines) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            log.write("\n".join(lines) + "\n")
            log.flush()
            print(f"[{i}/{len(jobs)}] {tag} done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
