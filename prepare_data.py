#!/usr/bin/env python3
"""
Download and prepare the UCI Concrete Compressive Strength dataset.
Source: https://archive.ics.uci.edu/ml/datasets/Concrete+Compressive+Strength
"""

import os
import urllib.request
import numpy as np
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls"
RAW_PATH = "raw_data.xls"

SHORT_NAMES = {
    "Cement (component 1)(kg in a m^3 mixture)": "cement",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "slag",
    "Fly Ash (component 3)(kg in a m^3 mixture)": "fly_ash",
    "Water  (component 4)(kg in a m^3 mixture)": "water",
    "Superplasticizer (component 5)(kg in a m^3 mixture)": "superplasticizer",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "coarse_agg",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)": "fine_agg",
    "Age (day)": "age",
    "Concrete compressive strength(MPa, megapascals) ": "strength",
}


def download_if_needed():
    if not os.path.exists(RAW_PATH):
        print(f"Downloading from {DATA_URL}...")
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    else:
        print(f"Using cached {RAW_PATH}")


def clean_and_split():
    df = pd.read_excel(RAW_PATH)
    df = df.rename(columns=SHORT_NAMES)

    print(f"Loaded {len(df)} samples")
    print(f"Age range: {df['age'].min()}-{df['age'].max()} days")
    print(f"Strength range: {df['strength'].min():.1f}-{df['strength'].max():.1f} MPa")

    # 80/20 split
    np.random.seed(42)
    mask = np.random.rand(len(df)) < 0.8
    train_df = df[mask].reset_index(drop=True)
    eval_df = df[~mask].reset_index(drop=True)

    train_df.to_csv("training_data.csv", index=False)
    eval_df.to_csv("eval.csv", index=False)

    print(f"\nSaved {len(train_df)} training, {len(eval_df)} eval examples")


def main():
    download_if_needed()
    clean_and_split()


if __name__ == "__main__":
    main()
