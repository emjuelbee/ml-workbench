"""Generate a synthetic manufacturing dataset for trying out ML Workbench.

The data is entirely made up. It mimics a molding/thermal process where a
small fraction of parts are defective (about 10%), so it exercises the app's
class-imbalance handling, data quality flags and automatic column exclusion.

Usage:
    python data/generate_demo_data.py            # writes data/process_demo.csv
    python data/generate_demo_data.py --n 3000 --seed 7
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_data(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    line = rng.choice(["Line_A", "Line_B", "Line_C"], size=n, p=[0.45, 0.35, 0.20])
    shift = rng.choice(["Day", "Night", "Weekend"], size=n, p=[0.5, 0.35, 0.15])
    material_grade = rng.choice(["Standard", "Premium", "Recycled"], size=n, p=[0.6, 0.25, 0.15])

    temp_c = rng.normal(210, 6, n)
    pressure_bar = rng.normal(85, 7, n)
    cycle_time_s = rng.normal(42, 4, n)
    humidity_pct = rng.uniform(25, 70, n)
    tool_wear_cycles = rng.integers(0, 50_000, n)
    operator_exp_yrs = np.round(rng.gamma(2.0, 2.5, n), 1)

    # Latent defect risk with realistic, partly non-linear drivers
    z = (
        -4.2
        + 0.08 * (temp_c - 210) ** 2 / 6      # too hot or too cold both hurt
        - 0.06 * (pressure_bar - 85)          # low pressure -> short shots
        + 0.000035 * tool_wear_cycles         # worn tooling
        + 0.02 * (humidity_pct - 45)
        - 0.08 * operator_exp_yrs
        + np.where(material_grade == "Recycled", 0.9, 0.0)
        + np.where(material_grade == "Premium", -0.4, 0.0)
        + np.where(shift == "Night", 0.3, 0.0)
        + np.where(line == "Line_C", 0.4, 0.0)
        + rng.normal(0, 0.6, n)
    )
    p_defect = 1 / (1 + np.exp(-z))
    defect = rng.random(n) < p_defect

    df = pd.DataFrame({
        "part_id": [f"P{100000 + i}" for i in range(n)],   # ID column: auto-excluded
        "plant": "Demo Plant",                               # constant: auto-excluded
        "line": line,
        "shift": shift,
        "material_grade": material_grade,
        "temp_c": temp_c.round(1),
        "pressure_bar": pressure_bar.round(1),
        "cycle_time_s": cycle_time_s.round(1),
        "humidity_pct": humidity_pct.round(1),
        "tool_wear_cycles": tool_wear_cycles,
        "operator_exp_yrs": operator_exp_yrs,
        "defect": np.where(defect, "Yes", "No"),
    })

    # Sprinkle in missing values so the data quality flags have something to show
    for col in ["humidity_pct", "pressure_bar"]:
        df.loc[rng.random(n) < 0.02, col] = np.nan

    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).with_name("process_demo.csv")))
    args = ap.parse_args()

    df = make_data(args.n, args.seed)
    df.to_csv(args.out, index=False)
    rate = (df["defect"] == "Yes").mean() * 100
    print(f"Wrote {len(df):,} rows to {args.out}  (defect rate {rate:.1f}%)")


if __name__ == "__main__":
    main()
