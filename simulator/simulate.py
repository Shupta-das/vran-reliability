"""The simulation loop and its log file.

In every 20-second period:
  1. each of the 4 base stations receives its setting from the traffic scenario;
  2. the method under test decides the CPU share of every base station (the sum must fit the CPU budget);
  3. the replay simulator returns each station's rate ratio and whether the period failed;
  4. the method learns from what happened.

A method is any object with
  allocate(settings)                    -> (asked shares, given shares) for the 4 base stations
  learn(settings, asked, given, results)   results = [(rate ratio, decoding errors, failed?)] per station
and, optionally, buffers() and nets() (our controllers) so that the buffer can be logged.

Log file (one per run, gzip-compressed CSV, one row per base station and period):
  period, bs, setting, cpu_asked, cpu_given, ratio, failed, buffer, safety_net
"""
import numpy as np
import pandas as pd


def run(method, replay, traffic, noise, log_file=None):
    """Runs one method on one traffic scenario. Returns a dict of arrays shaped (base stations x periods)."""
    n_bs, T = traffic.shape
    out = {k: np.zeros((n_bs, T), np.float32) for k in ("asked", "given", "ratio", "buffer")}
    out.update({k: np.zeros((n_bs, T), np.uint8) for k in ("failed", "net")})
    has_buffer = hasattr(method, "buffers")
    for t in range(T):
        sids = traffic[:, t]
        if has_buffer:                                       # buffer and safety net BEFORE the decision
            out["buffer"][:, t], out["net"][:, t] = method.buffers(), method.nets()
        asked, given = method.allocate(sids)
        results = [replay.step(sids[i], given[i], noise[i, t])[1:] for i in range(n_bs)]
        method.learn(sids, asked, given, results)
        out["asked"][:, t], out["given"][:, t] = asked, given
        out["ratio"][:, t] = [r[0] for r in results]
        out["failed"][:, t] = [r[2] for r in results]
    if not has_buffer:
        out["buffer"][:] = np.nan
    if log_file is not None:
        write_log(out, traffic, log_file)
    return out


def write_log(out, traffic, log_file):
    n_bs, T = traffic.shape
    pd.DataFrame({
        "period": np.tile(np.arange(T), n_bs),
        "bs": np.repeat(np.arange(1, n_bs + 1), T),
        "setting": traffic.reshape(-1),
        "cpu_asked": np.round(out["asked"].reshape(-1), 2),
        "cpu_given": np.round(out["given"].reshape(-1), 2),
        "ratio": np.round(out["ratio"].reshape(-1), 3),
        "failed": out["failed"].reshape(-1),
        "buffer": np.round(out["buffer"].reshape(-1), 4),
        "safety_net": out["net"].reshape(-1),
    }).to_csv(log_file, index=False, compression="gzip")
