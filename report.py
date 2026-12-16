"""Generate aggregate evaluation and simulation outputs. No individual scores are saved."""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from cohort import ROOT, TARGET, features, load
from models import fit_and_score, scores
from scenarios import default_counts

OUT = ROOT / "results"


def calibration_table(y, p):
    rows = []
    for i, group in enumerate(np.array_split(np.argsort(p), 10)):
        rows.append([i+1, len(group), p[group].mean(), y[group].mean()])
    return pd.DataFrame(rows, columns=["decile", "records", "mean_probability", "observed_rate"])


def draw(y, predictions, calibration, simulations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    navy, teal, orange = "#20334a", "#007971", "#b54725"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(left=.06, right=.98, bottom=.19, top=.69, wspace=.33)
    fig.text(.045, .88, "Next-month default risk", fontsize=21, color=navy, weight="bold")
    fig.text(.045, .79, f"UCI Taiwan   /   {len(y):,} test records   /   {y.sum():,} observed defaults"
             "   /   10,000 simulations per dependence assumption", color=navy, fontsize=11)
    for name, color in [("Logistic", orange), ("Calibrated trees", teal)]:
        precision, recall, _ = precision_recall_curve(y, predictions[name])
        a.plot(recall, precision, label=name, color=color, lw=1.5)
    a.axhline(y.mean(), ls="--", color=navy, lw=1)
    a.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    a.legend(loc="lower left", frameon=False, fontsize=9)
    b.plot([0, .8], [0, .8], ls="--", lw=1, color=navy)
    b.scatter(calibration.mean_probability, calibration.observed_rate, color=teal, s=35)
    b.set(xlabel="Predicted probability", ylabel="Observed default rate", xlim=(0, .8), ylim=(0, .8))
    for ax in [a, b]:
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    quantiles = np.linspace(.01, .99, 99)
    for (name, counts), color in zip(simulations.items(), [navy, orange]):
        c.plot(quantiles, np.quantile(counts, quantiles, method="inverted_cdf"),
               color=color, lw=2.5, label=name)
    c.set(xlabel="Simulation percentile", ylabel="Defaults across test cohort")
    c.xaxis.set_major_formatter(PercentFormatter(1, 0))
    c.legend(frameon=False, loc="upper left", fontsize=9)
    for ax, title in zip([a, b, c], ["Ranking performance", "Calibration by decile", "Common shock sensitivity"]):
        ax.set_title(title, loc="left", color=navy, weight="bold", pad=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e2e9ee")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=navy)
    fig.savefig(OUT / "default_risk.png", dpi=150)
    plt.close(fig)


def main():
    frame = load()
    with threadpool_limits(limits=1):
        y, predictions, sizes = fit_and_score(features(frame), frame[TARGET].to_numpy())
    metrics = pd.DataFrame([{"model": name, **scores(y, p)} for name, p in predictions.items()])
    p = predictions["Calibrated trees"]
    calibration = calibration_table(y, p)
    scenarios = {"Independent": 0., "10% latent correlation": .10}
    simulations = {key: default_counts(p, rho) for key, rho in scenarios.items()}
    rows = []
    for name, counts in simulations.items():
        quantiles = np.quantile(counts, [.01, .5, .95, .99], method="inverted_cdf")
        rows.append([name, len(counts), p.sum(), counts.mean(), counts.std(ddof=1), *quantiles])
    summary = pd.DataFrame(rows, columns=["scenario", "paths", "expected", "mean", "sd",
                                          "p01", "p50", "p95", "p99"])
    OUT.mkdir(exist_ok=True)
    for name, table in [("metrics", metrics), ("calibration", calibration), ("scenarios", summary)]:
        table.to_csv(OUT / f"{name}.csv", float_format="%.8f", index=False)
    print(sizes)
    print(metrics.to_string(index=False))
    print(summary.to_string(index=False))
    draw(y, predictions, calibration, simulations)


if __name__ == "__main__":
    main()
