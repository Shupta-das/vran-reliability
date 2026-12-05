"""Step 3: turn the saved runs into tables, statistical tests and summary logs.

Metrics (per run = one scenario, one seed, one method; 4 base stations)
  failed      : share of failed periods, averaged over the 4 base stations (%)
  worst       : failure rate of the worst of the 4 base stations (%)
  goal met    : the worst base station stayed at or below the 5% goal
  worst hour  : highest failure rate of any base station in any 1-hour window (%)
  CPU         : CPU used by the 4 base stations together, averaged over time (cores)
  after rise  : failure rate in the 20 minutes after a base station's demand goes up (T2, T3, T4) (%)

Choosing our best variant: the one with the lowest worst-station failure averaged over the five tests;
if two are within 0.1 points, the one that uses less CPU.

Statistical tests (best variant against vrAIn, and each against the 5% goal)
  * chi-squared test of independence on failed / not failed periods (all runs pooled);
  * chi-squared goodness-of-fit test of the failure count against 5% of the periods;
  * chi-squared test (Fisher's exact test when a cell is small) on how many RUNS met the goal;
  * sign test: in how many of the paired runs (same seed) our worst station failed less than vrAIn's.
  Periods inside one run are not independent, so the run-level tests are the safer ones.

Guarantee check (our controllers): for every base station and every period,
  failures - 0.05 * periods (counting periods in which it got the CPU it asked for)
  - 0.95 * failures while the safety net was on   must stay <= 44.95.

Usage:  python -m experiments.analyze      -> results/tables/*.tex|csv, results/logs/summary_*.log
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.run import GOAL, METHODS, SWEEP_BUDGETS
from simulator.dataset import PERIODS_PER_HOUR as HOUR
from simulator.traffic import LADDER_CYCLE, SCENARIOS, STEP_PERIODS

RESULTS = Path(__file__).resolve().parents[1] / "results"
OURS = [m for m in METHODS if m != "vrAIn"]
NET_BOUND = 44.95


def load(tag):
    """All seeds of one scenario tag (e.g. 'T1' or 'T1_C2.0') -> list of npz files."""
    files = sorted(glob.glob(str(RESULTS / "runs" / tag / "seed*.npz")),
                   key=lambda f: int(re.search(r"seed(\d+)", f).group(1)))
    return [np.load(f) for f in files]


def rise_mask(scenario, T):
    """(4 x T) True in the 20 minutes after a base station's demand goes up."""
    m = np.zeros((4, T), bool)
    w = HOUR // 3
    if scenario == "T2":
        m[:, T // 2: T // 2 + w] = True
    elif scenario == "T3":
        for bs in range(4):
            for h in range(1, T // HOUR):
                if (h + bs) % 2 == 1:                       # busy hour starts
                    m[bs, h * HOUR: h * HOUR + w] = True
    elif scenario == "T4":
        for bs in range(4):
            for k in range(T // STEP_PERIODS):
                lv = LADDER_CYCLE[(k + 2 * bs) % len(LADDER_CYCLE)]
                prev = LADDER_CYCLE[(k - 1 + 2 * bs) % len(LADDER_CYCLE)]
                if k > 0 and lv > prev:                     # this 5-minute step is an increase
                    m[bs, k * STEP_PERIODS: (k + 1) * STEP_PERIODS] = True
    return m


def run_metrics(z, method, scenario):
    f = z[f"{method}__failed"].astype(float)
    given = z[f"{method}__given"].astype(float) / 100
    per_bs = f.mean(1)
    hour = max((np.convolve(r, np.ones(HOUR), "valid") / HOUR).max() for r in f)
    m = dict(failed=per_bs.mean(), worst=per_bs.max(), goal_met=per_bs.max() <= GOAL + 1e-12,
             worst_hour=hour, cpu=given.sum(0).mean(), n_fail=int(f.sum()), n_periods=f.size)
    rise = rise_mask(scenario, f.shape[1])
    m["after_rise"] = f[rise].mean() if rise.any() else np.nan
    if method in OURS:
        asked = z[f"{method}__asked"].astype(float) / 100
        m["cut"] = (given < asked - 1e-9).mean()
        m["net_on"] = z[f"{method}__net"].mean()
        m["guarantee_excess"] = guarantee_excess(f, given, asked, z[f"{method}__net"].astype(float))
    return m


def guarantee_excess(f, given, asked, net):
    """Largest value of the guarantee quantity over all base stations and periods (must be <= 44.95)."""
    learned = (given >= asked - 1e-9).astype(float)
    x = np.cumsum(f * learned - GOAL * learned - (1 - GOAL) * f * learned * net, axis=1)
    return float(x.max())


def collect():
    rows = []
    tags = list(SCENARIOS) + [f"T1_C{b:.1f}" for b in SWEEP_BUDGETS]
    for tag in tags:
        scenario = tag.split("_")[0]
        for seed, z in enumerate(load(tag)):
            for method in METHODS:
                rows.append(dict(tag=tag, scenario=scenario, seed=seed, method=method,
                                 **run_metrics(z, method, scenario)))
    return pd.DataFrame(rows)


def best_variant(d):
    """Our variant with the lowest worst-station failure over the five tests (ties within 0.1 pt: less CPU)."""
    main = d[d.tag.isin(SCENARIOS) & d.method.isin(OURS)].groupby("method")[["worst", "cpu"]].mean()
    lowest = main.worst.min()
    close = main[main.worst <= lowest + 0.001]
    return close.cpu.idxmin(), main


def chi2_tests(d, best):
    """Per scenario: best variant vs vrAIn, and each against the 5% goal."""
    out = []
    for s in SCENARIOS:
        a, b = d[(d.tag == s) & (d.method == best)], d[(d.tag == s) & (d.method == "vrAIn")]
        fa, na, fb, nb = a.n_fail.sum(), a.n_periods.sum(), b.n_fail.sum(), b.n_periods.sum()
        chi_ind = stats.chi2_contingency([[fa, na - fa], [fb, nb - fb]])
        row = dict(scenario=s, ours_rate=fa / na, vrain_rate=fb / nb, chi2_vs_vrain=chi_ind[0], p_vs_vrain=chi_ind[1])
        for lab, f, n in (("ours", fa, na), ("vrain", fb, nb)):
            exp = [GOAL * n, (1 - GOAL) * n]
            row[f"chi2_goal_{lab}"], row[f"p_goal_{lab}"] = stats.chisquare([f, n - f], exp)
        ma, mb = int(a.goal_met.sum()), int(b.goal_met.sum())
        tab = [[ma, len(a) - ma], [mb, len(b) - mb]]
        if min(min(r) for r in tab) < 5:
            row["runs_test"], row["p_runs"] = "Fisher", stats.fisher_exact(tab)[1]
        else:
            row["runs_test"], row["p_runs"] = "chi-squared", stats.chi2_contingency(tab)[1]
        row["ours_runs_met"], row["vrain_runs_met"], row["runs"] = ma, mb, len(a)
        wins = int((a.set_index("seed").worst < b.set_index("seed").worst).sum())
        row["ours_better_runs"], row["p_sign"] = wins, stats.binomtest(wins, len(a), 0.5).pvalue
        out.append(row)
    return pd.DataFrame(out)


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def latex_tables(d, best, tests):
    T = RESULTS / "tables"
    T.mkdir(parents=True, exist_ok=True)
    g = d[d.tag.isin(SCENARIOS)].groupby(["scenario", "method"]).mean(numeric_only=True)
    # 1) our four variants, every test
    lines = [r"\begin{tabular}{@{}l" + "cc" * len(SCENARIOS) + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{s}}}" for s in SCENARIOS) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SCENARIOS))),
             "Variant & " + " & ".join(["Worst & CPU"] * len(SCENARIOS)) + r" \\", r"\midrule"]
    for m in OURS:
        cells = []
        for s in SCENARIOS:
            r = g.loc[(s, m)]
            cells += [f"{100 * r.worst:.1f}", f"{r.cpu:.2f}"]
        name = r"\textbf{" + m + "}" if m == best else m
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / "table_variants.tex").write_text("\n".join(lines) + "\n")
    # 2) best variant vs vrAIn, every test
    lines = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r"Test & Method & Failed & Worst & Worst & After & CPU & Runs \\",
             r" & & (\%) & station (\%) & hour (\%) & rise (\%) & (cores) & met goal \\", r"\midrule"]
    for s in SCENARIOS:
        for m in (best, "vrAIn"):
            r = g.loc[(s, m)]
            runs = d[(d.tag == s) & (d.method == m)]
            rise = "--" if np.isnan(r.after_rise) else f"{100 * r.after_rise:.1f}"
            lines.append(f"{s if m == best else ''} & {m} & {100 * r.failed:.1f} & {100 * r.worst:.1f} & "
                         f"{100 * r.worst_hour:.1f} & {rise} & {r.cpu:.2f} & {int(runs.goal_met.sum())}/{len(runs)} \\\\")
        if s != list(SCENARIOS)[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / "table_main.tex").write_text("\n".join(lines) + "\n")
    # 3) statistical tests
    lines = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r"Test & \multicolumn{2}{c}{Failed (\%)} & Ours vs & \multicolumn{2}{c}{Against 5\% goal} & Runs met & Ours better \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
             r" & Ours & vrAIn & vrAIn $p$ & Ours $p$ & vrAIn $p$ & goal $p$ & (sign $p$) \\", r"\midrule"]
    for _, r in tests.iterrows():
        lines.append(f"{r.scenario} & {100 * r.ours_rate:.2f} & {100 * r.vrain_rate:.2f} & {fmt_p(r.p_vs_vrain)} & "
                     f"{fmt_p(r.p_goal_ours)} & {fmt_p(r.p_goal_vrain)} & {fmt_p(r.p_runs)} & "
                     f"{r.ours_better_runs}/{r.runs} ({fmt_p(r.p_sign)}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (T / "table_tests.tex").write_text("\n".join(lines) + "\n")
    # 4) budget sweep (T1)
    sw = d[d.scenario == "T1"].copy()
    sw["budget"] = sw.tag.map(lambda t: float(t.split("_C")[1]) if "_C" in t else SCENARIOS["T1"]["budget"])
    sw.groupby(["budget", "method"])[["failed", "worst", "cpu", "goal_met"]].mean().to_csv(T / "budget_sweep.csv")


def summary_logs(d, best, main, tests):
    L = RESULTS / "logs"
    pd.set_option("display.width", 200)
    cols = ["failed", "worst", "worst_hour", "after_rise", "cpu", "goal_met", "cut", "net_on", "guarantee_excess"]
    for tag, x in d.groupby("tag"):
        s = x.groupby("method")[cols].mean().reindex(METHODS)
        for c in ("failed", "worst", "worst_hour", "after_rise", "cut", "net_on", "goal_met"):
            s[c] = 100 * s[c]
        s["guarantee_excess"] = x.groupby("method").guarantee_excess.max().reindex(METHODS)
        (L / f"summary_{tag}.log").write_text(
            f"Scenario {tag}: mean over {x.seed.nunique()} seeds (percent columns in %, CPU in cores; "
            f"goal_met = % of runs where every station <= 5%; guarantee_excess = max over runs, must be <= {NET_BOUND})\n"
            + s.round(3).to_string() + "\n")
    worst_excess = d[d.method.isin(OURS)].guarantee_excess.max()
    text = ["Best variant (lowest worst-station failure over T1-T5):", main.round(4).to_string(), f"-> {best}", "",
            "Chi-squared tests (best variant vs vrAIn):", tests.round(5).to_string(), "",
            f"Guarantee check: largest excess over all runs of our controllers = {worst_excess:.2f} "
            f"(bound {NET_BOUND}) -> {'HOLDS' if worst_excess <= NET_BOUND + 1e-9 else 'VIOLATED'}"]
    (L / "summary_overall.log").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    d = collect()
    d.to_csv(RESULTS / "tables" / "all_runs.csv", index=False, float_format="%.5f")
    best, main_tab = best_variant(d)
    tests = chi2_tests(d, best)
    tests.to_csv(RESULTS / "tables" / "chi2_tests.csv", index=False, float_format="%.6g")
    latex_tables(d, best, tests)
    summary_logs(d, best, main_tab, tests)
    (RESULTS / "tables" / "best_variant.txt").write_text(best + "\n")


if __name__ == "__main__":
    main()
