# Reliability-aware CPU sharing for virtualized base stations (vRAN)

In a virtualized radio access network (vRAN), base stations run as software on a shared server, and the operating
system must decide how much CPU each one gets. Too little CPU and the base station's data rate drops; too much and
CPU is wasted. This project builds a simulator from real measurements and tests CPU controllers that try to keep
**at most 5% of 20-second periods failed** (an operator's reliability goal) while using little CPU.

* **Our controllers** = an ML predictor (random forest) + a *buffer adjustor* that adds a safety buffer, raises it
  after a failure and lowers it after a success.
  * **A1, data-rate margin buffer:** the buffer is subtracted from the predicted data rate.
  * **A2, CPU margin buffer:** the buffer is added to the CPU share the predictor picks.
  * Each comes with a **static** step (fixed sizes) or a **dynamic** step (sizes grow when recent failures are far
    from the goal), and with a *safety net* that guarantees the long-run goal.
* **Baseline:** vrAIn (Ayala-Romero et al., MobiCom 2019), deep reinforcement learning, with the paper's settings.
* **Setup:** 4 base stations always share one CPU budget (3 cores in the main tests), five traffic tests (T1-T5).

Everything comes from the public vrAIn dataset (`data/srslte_v19.03.csv`); no numbers are typed in by hand.

---

## 1. Install

You need Python 3.9 or newer.

```bash
cd vran-reliability
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` lists numpy, pandas, scipy, scikit-learn, matplotlib and torch (the versions we used).

Download `srslte_v19.03.csv` from https://github.com/agsaaved/vrain and put it in the `data/` folder.

## 2. Run (always from the `vran-reliability` folder)

| Step | Command | What it does | Time (8-core laptop) |
|---|---|---|---|
| 1 | `python -m ml_model.select_model` | Compares 5 ML models and picks the predictor | ~2 min |
| 2 | `python -m experiments.run` | Runs the 5 methods on tests T1-T5 and the budget sweep, 20 seeds, writes logs | ~25 min |
| 3 | `python -m experiments.analyze` | Tables, chi-squared tests, guarantee check, summary logs | ~1 min |
| 4 | `python -m experiments.figures` | All figures of the report | ~1 min |

Smaller run, e.g. two tests with 5 seeds on 4 workers:
`python -m experiments.run --tests T1 T2 --seeds 5 --workers 4`
(`--tests` takes any of `T1 T2 T3 T4 T5 sweep`).

## 3. Project tree

```
vran-reliability/
├── README.md                  this file
├── requirements.txt           Python packages
├── data/
│   └── srslte_v19.03.csv      public vrAIn dataset (srsLTE uplink measurements)
├── simulator/                 everything about the "world" the controllers act in
│   ├── dataset.py             loads the data; defines setting, rate ratio, failure (< 95% of the reference rate);
│   │                          cleans each setting's curve; splits settings into training/calibration/test
│   ├── replay.py              replay simulator: rate ratio of a setting at a CPU share + measured noise
│   ├── traffic.py             the five tests T1-T5: which setting each of the 4 base stations sees every 20 s
│   └── simulate.py            the simulation loop (traffic -> method -> replay -> learn) and the per-run log file
├── ml_model/                  the ML predictor
│   ├── predictor.py           random forest: predicted rate ratio at all 19 CPU shares; starting buffers
│   └── select_model.py        step 1: compares 5 models on calibration settings
├── controllers/               the CPU controllers
│   ├── buffer_adjustor.py     the buffer: static and dynamic steps, and the safety net
│   ├── a1_rate_margin.py      A1: data-rate margin buffer
│   ├── a2_cpu_margin.py       A2: CPU margin buffer
│   ├── sharing.py             fits the 4 requests into the CPU budget ("debt-first" rule)
│   └── vrain.py               baseline: vrAIn's deep reinforcement learning CPU policy (paper settings)
├── experiments/               scripts that produce the results
│   ├── run.py                 step 2: runs all methods on all tests and seeds
│   ├── analyze.py             step 3: metrics, tables, chi-squared tests, summary logs
│   └── figures.py             step 4: figures
└── results/
    ├── logs/                  run_summary.log, summary_<test>.log, summary_overall.log, model_selection.log,
    │                          and one per-period log file per run in logs/<test>/ (large, not on GitHub)
    ├── tables/                LaTeX tables and CSV files used in the report
    ├── figures/               PDF and PNG figures used in the report
    └── runs/                  compact per-run arrays read by analyze.py (large, not on GitHub)
```

## 4. The tests (all with 4 base stations)

| Test | Length | Traffic | CPU budget |
|---|---|---|---|
| T1 Normal traffic | 6 h | random settings at every base station | 3 cores |
| T2 Sudden heavy traffic | 6 h | 3 h low demand, then 3 h high demand at all stations (high demand never seen in training) | 3 cores |
| T3 Hourly busy waves | 12 h | each station alternates a quiet hour and a busy hour; 2 busy while 2 are quiet | 3 cores |
| T4 Fast changes | 6 h | demand steps up/down every 5 minutes; stations out of step | 3 cores |
| T5 One week of hard traffic | 7 days | only the settings the ML predictor gets most wrong | 4 cores |
| Budget sweep | 6 h | T1 again with 2, 2.5, 3.5 and 4 cores | 2-4 cores |

## 5. How the CPU of a server is simulated

The dataset was measured with one base station on a laptop CPU (Intel i7-5600U) whose CPU share was limited from
10% to 100% of one core. We do not run real base stations: for every period the simulator looks up the measured
result of the chosen share. A server with a budget of *C* cores is modelled as a limit on the **sum** of the
4 shares (each share is at most one core, in 5% steps). On a real Linux server, each share would be a CFS
bandwidth limit (`cpu.cfs_quota_us` / `cpu.cfs_period_us`) on the base station's container, as vrAIn does.
We assume the base stations do not slow each other down beyond their shares. The `--workers` option only runs
several seeds in parallel on your computer to save time; it is not part of the vRAN model.

## 6. Log files

* `results/logs/<test>/<method>_seed<k>.csv.gz`: one row per base station and 20-second period:
  `period, bs, setting, cpu_asked, cpu_given, ratio, failed, buffer, safety_net`.
  Open with `pandas.read_csv(path)`. `setting` is the setting id (`simulator.dataset.load_table()` has its MCS,
  transmit power and load).
* `results/logs/run_summary.log`: one line per run (failure rate, worst station, CPU used).
* `results/logs/summary_<test>.log`: averages per method for each test.
* `results/logs/summary_overall.log`: best variant, chi-squared tests, guarantee check.

## 7. Data source

Ayala-Romero et al., "vrAIn: A deep learning approach tailoring computing and radio resources in virtualized RANs",
ACM MobiCom 2019. Dataset: https://github.com/agsaaved/vrain (file `srslte_v19.03.csv`).
