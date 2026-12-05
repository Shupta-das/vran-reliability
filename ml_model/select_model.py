"""Step 1: choose the ML predictor.

Five common models predict the rate ratio from (CPU share, MCS, transmit power, traffic load). Each is trained on the
training settings and judged on the calibration settings (never on test settings), for 5 random splits.
What matters to a controller is the smallest CPU share the model calls safe, so we report
  ratio error : mean absolute error of the predicted rate ratio
  share error : mean distance between the model's smallest safe share and the true one (CPU points)
  share too low: how often the model's share is below the true one (these cause failures)
The model with the lowest share error is selected (it is the random forest).

Usage:  python -m ml_model.select_model     -> results/tables/table_models.tex, results/logs/model_selection.log
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from ml_model.predictor import make_model
from simulator.dataset import CONTEXT, CPU_LEVELS, FEATURES, load_table, needed_share, split_settings

RESULTS = Path(__file__).resolve().parents[1] / "results"


def candidates(seed):
    """The five models we compare."""
    return {
        "Linear regression (degree-2 terms)": make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)),
        "k-nearest neighbours (k = 10)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10)),
        "Neural network (64-64)": make_pipeline(StandardScaler(),
                                                MLPRegressor((64, 64), max_iter=500, random_state=seed)),
        "Random forest (300 trees)": make_model(seed),
        "Gradient-boosted trees": HistGradientBoostingRegressor(max_iter=300, random_state=seed),
    }


def evaluate(model, table, sids):
    """Ratio error, share error and share-too-low rate of a trained model on the given settings."""
    rows = table[table.sid.isin(sids)]
    ratio_err = np.mean(np.abs(model.predict(rows[FEATURES].to_numpy()) - rows.ratio_raw.to_numpy()))
    share_err, too_low = [], []
    for _, s in rows.groupby("sid"):
        x = s[CONTEXT].iloc[0].to_numpy(float)
        picked = needed_share(model.predict(np.column_stack([CPU_LEVELS, np.tile(x, (len(CPU_LEVELS), 1))])))
        true = needed_share(np.interp(CPU_LEVELS, s.cpu, s.ratio_clean))
        share_err.append(abs(picked - true))
        too_low.append(picked < true - 1e-9)
    return ratio_err, np.mean(share_err), np.mean(too_low)


def main():
    table = load_table()
    rows, log = [], []
    for seed in range(5):
        train, cal, _ = split_settings(table, seed)
        tr = table[table.sid.isin(train)]
        for name, model in candidates(seed).items():
            model.fit(tr[FEATURES].to_numpy(), tr.ratio_raw.to_numpy())
            r, e, low = evaluate(model, table, cal)
            rows.append(dict(model=name, seed=seed, ratio_err=r, share_err=e, too_low=low))
            log.append(f"seed {seed} {name:36s} ratio error {r:.3f}  share error {100 * e:4.1f} pts  "
                       f"too low {100 * low:4.1f}%")
            print(log[-1], flush=True)
    d = pd.DataFrame(rows)
    s = d.groupby("model").agg(ratio_err=("ratio_err", "mean"), share_err=("share_err", "mean"),
                               share_sd=("share_err", "std"), too_low=("too_low", "mean")).sort_values("share_err")
    best = s.index[0]
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Model & Ratio error & Share error & Share too low \\",
             r" & (MAE) & (CPU points) & (\% of settings) \\", r"\midrule"]
    for name, r in s.iterrows():
        cells = [name, f"{r.ratio_err:.3f}", f"{100 * r.share_err:.1f} $\\pm$ {100 * r.share_sd:.1f}",
                 f"{100 * r.too_low:.0f}"]
        if name == best:
            cells = [r"\textbf{" + c + "}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "tables" / "table_models.tex").write_text("\n".join(lines) + "\n")
    s.to_csv(RESULTS / "tables" / "model_selection.csv")
    log += ["", "Average over 5 seeds (sorted by share error):", s.round(4).to_string(), "", f"Selected: {best}"]
    (RESULTS / "logs" / "model_selection.log").write_text("\n".join(log) + "\n")
    print(f"\nSelected: {best}")


if __name__ == "__main__":
    main()
