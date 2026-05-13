"""Walk-forward evaluation pipeline for SPY 5-day realized-vol forecasts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import build_dataset, fetch_spy
from .evaluate import diebold_mariano, mae, mincer_zarnowitz, qlike, rmse
from .models import GarchModel, HARModel, RFModel

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Walk-forward configuration: train on a 5-year window, predict the next
# quarter, roll forward by a quarter.
TRAIN_YEARS = 5
TEST_DAYS = 63


def walk_forward(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Generate out-of-sample forecasts for each model across the sample."""
    forecasts: dict[str, list[pd.Series]] = {"har": [], "garch": [], "rf": []}
    realized: list[pd.Series] = []

    train_size = TRAIN_YEARS * 252
    start = train_size
    while start + TEST_DAYS <= len(df):
        train = df.iloc[start - train_size : start]
        test = df.iloc[start : start + TEST_DAYS]

        y_train = train["target_rv"]
        y_test = test["target_rv"]

        for name, model in [("har", HARModel()), ("garch", GarchModel()), ("rf", RFModel())]:
            try:
                model.fit(train, y_train)
                forecasts[name].append(model.predict(test))
            except Exception as e:
                print(f"  {name} failed at {test.index[0].date()}: {e}")
                forecasts[name].append(pd.Series(index=test.index, dtype=float))

        realized.append(y_test)
        start += TEST_DAYS

    out = {name: pd.concat(parts).sort_index() for name, parts in forecasts.items()}
    out["realized"] = pd.concat(realized).sort_index()
    return out


def evaluate_all(out: dict[str, pd.Series]) -> pd.DataFrame:
    y = out["realized"]
    rows: list[dict] = []
    for name in ["har", "garch", "rf"]:
        f = out[name]
        rows.append({
            "model": name,
            "rmse": rmse(y, f),
            "mae": mae(y, f),
            "qlike": qlike(y, f),
            **{f"mz_{k}": v for k, v in mincer_zarnowitz(y, f).items()},
        })
    return pd.DataFrame(rows)


def diebold_mariano_matrix(out: dict[str, pd.Series]) -> pd.DataFrame:
    y = out["realized"]
    models = ["har", "garch", "rf"]
    mat = pd.DataFrame(index=models, columns=models, dtype=float)
    for a in models:
        for b in models:
            if a == b:
                mat.loc[a, b] = 0.0
            else:
                dm = diebold_mariano(y, out[a], out[b])
                mat.loc[a, b] = dm["stat"]
    return mat


def main() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    spy = fetch_spy()
    df = build_dataset(spy, horizon=5)
    print(f"Dataset: {df.shape[0]} rows from {df.index.min().date()} to {df.index.max().date()}")

    out = walk_forward(df)
    perf = evaluate_all(out)
    perf.to_csv(RESULTS / "model_performance.csv", index=False)
    dm = diebold_mariano_matrix(out)
    dm.to_csv(RESULTS / "diebold_mariano_tstats.csv")

    fig, ax = plt.subplots(figsize=(11, 5))
    realized_ann = np.sqrt(out["realized"] * 252)
    realized_ann.plot(ax=ax, color="black", lw=0.7, label="realized")
    for name, color in [("har", "tab:blue"), ("garch", "tab:orange"), ("rf", "tab:green")]:
        np.sqrt(out[name].clip(lower=0) * 252).plot(ax=ax, label=name, alpha=0.7)
    ax.set_title("SPY 5-day forward realized vol — annualized, walk-forward OOS")
    ax.set_ylabel("Vol (annualized)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS / "forecasts_vs_realized.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    perf.set_index("model")[["rmse", "mae", "qlike"]].plot.bar(ax=ax, rot=0)
    ax.set_title("OOS loss by model (lower is better)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(RESULTS / "loss_comparison.png", dpi=120); plt.close(fig)

    summary = {
        "performance": perf.to_dict(orient="records"),
        "dm_tstats": dm.to_dict(),
        "sample_start": str(df.index.min().date()),
        "sample_end": str(df.index.max().date()),
        "n_oos_obs": int(out["realized"].shape[0]),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps(s["performance"], indent=2))
    print("\nDM t-stats (row vs column, positive => column better):")
    print(pd.DataFrame(s["dm_tstats"]).round(2))
