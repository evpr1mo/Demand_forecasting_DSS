"""
Generates three synthetic demand datasets exhibiting different patterns,
so the adaptive DSS can be demonstrated immediately (i.e. before locating
a suitable Kaggle dataset), and so the thesis can include a controlled
"known ground-truth pattern" experiment alongside the real-data ones.

Run:  python data/sample/generate_sample_data.py
Output (in this folder):
  - smooth_seasonal_demand.csv   (clear weekly + yearly seasonality, low noise)
  - erratic_demand.csv           (highly volatile daily sales, no clear intermittency)
  - intermittent_demand.csv      (spare-parts-like sparse demand)
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_DAYS = 730  # two years of daily data


def make_smooth_seasonal() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=N_DAYS, freq="D")
    t = np.arange(N_DAYS)
    trend = 50 + 0.02 * t
    weekly = 10 * np.sin(2 * np.pi * t / 7)
    yearly = 15 * np.sin(2 * np.pi * t / 365.25)
    noise = RNG.normal(0, 3, N_DAYS)
    demand = np.clip(trend + weekly + yearly + noise, 0, None).round(1)
    return pd.DataFrame({"date": dates, "sales": demand})


def make_erratic() -> pd.DataFrame:
    # High-volatility demand with no zero periods (ADI stays ~1) but a
    # large squared coefficient of variation (CV^2 >= 0.49), which is the
    # Syntetos-Boylan definition of "erratic" demand.
    dates = pd.date_range("2023-01-01", periods=N_DAYS, freq="D")
    base = 40
    spikes = RNG.choice([0, 1], size=N_DAYS, p=[0.7, 0.3]) * RNG.uniform(80, 350, N_DAYS)
    noise = RNG.normal(0, 20, N_DAYS)
    demand = np.clip(base + spikes + noise, 1, None).round(1)
    return pd.DataFrame({"date": dates, "sales": demand})


def make_intermittent() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=N_DAYS, freq="D")
    occurs = RNG.choice([0, 1], size=N_DAYS, p=[0.85, 0.15])
    sizes = RNG.poisson(lam=4, size=N_DAYS) + 1
    demand = (occurs * sizes).astype(float)
    return pd.DataFrame({"date": dates, "sales": demand})


if __name__ == "__main__":
    make_smooth_seasonal().to_csv("data/sample/smooth_seasonal_demand.csv", index=False)
    make_erratic().to_csv("data/sample/erratic_demand.csv", index=False)
    make_intermittent().to_csv("data/sample/intermittent_demand.csv", index=False)
    print("Generated 3 sample datasets in data/sample/")
