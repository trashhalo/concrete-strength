#!/usr/bin/env python3
"""
Residual learning demo: PySR discovers the curing curve,
then a small transformer learns the mix recipe effects.

Step 1: PySR finds best curve (age → strength)
Step 2: Compute residuals (actual - curve prediction)
Step 3: Train small transformer on (cement, water, slag, ...) → residual
Step 4: Final prediction = curve(age) + transformer(mix features)
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pysr import PySRRegressor

MIX_FEATURES = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_agg", "fine_agg"]


# --- Step 1: PySR Curve Discovery ---

def discover_curve(df):
    """Use PySR to find the best age→strength curing curve."""
    print("=" * 60)
    print("STEP 1: Discovering curing curve with PySR")
    print("=" * 60)

    X = df[["age"]].values
    y = df["strength"].values

    model = PySRRegressor(
        niterations=40,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["exp", "log", "sqrt"],
        populations=31,
        population_size=50,
        maxsize=20,
        warmup_maxsize_by=0.5,
        elementwise_loss="loss(prediction, target) = (prediction - target)^2",
        temp_equation_file=True,
        verbosity=1,
    )

    model.fit(X, y)

    print("\nPySR Pareto front (complexity vs accuracy):")
    print(model)

    best = model.get_best()
    print(f"\nBest equation: strength = {best['equation']}")
    print(f"  where x0 = age (days)")
    print(f"Loss: {best['loss']:.2f}")

    curve_pred = model.predict(X)
    rmse = np.sqrt(np.mean((y - curve_pred) ** 2))
    print(f"Curve-only RMSE: {rmse:.2f} MPa")

    os.makedirs("concrete-model", exist_ok=True)
    with open("concrete-model/pysr_model.pkl", "wb") as f:
        pickle.dump(model, f)

    return model, curve_pred


# --- Step 2: Normalize Mix Features ---

def prepare_mix_features(df):
    """Normalize mix ingredient features to 0-1 range."""
    # Store normalization constants
    mins = df[MIX_FEATURES].min()
    maxs = df[MIX_FEATURES].max()
    ranges = maxs - mins
    ranges[ranges == 0] = 1  # avoid div by zero

    normed = (df[MIX_FEATURES] - mins) / ranges
    return normed.values, mins.values, maxs.values


# --- Step 3: Small Transformer ---

class ResidualTransformer(nn.Module):
    """Tiny transformer that learns mix recipe effects on strength."""

    def __init__(self, n_features=7, d_model=8, n_heads=1, n_layers=1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=16,
            dropout=0.1, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, n_features) → treat as single token
        x = self.input_proj(x).unsqueeze(1)  # (B, 1, d_model)
        x = self.transformer(x)               # (B, 1, d_model)
        x = x.squeeze(1)                      # (B, d_model)
        return self.head(x).squeeze(-1)       # (B,)


def train_transformer(mix_features, targets, label):
    """Train transformer on targets (either raw prices or residuals)."""
    mix_t = torch.tensor(mix_features, dtype=torch.float32)
    target_t = torch.tensor(targets, dtype=torch.float32)

    target_mean = target_t.mean().item()
    target_std = target_t.std().item()
    target_norm = (target_t - target_mean) / target_std

    dataset = TensorDataset(mix_t, target_norm)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = ResidualTransformer(n_features=mix_features.shape[1])
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Transformer parameters: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(200):
        total_loss = 0
        for mix_b, tgt_b in loader:
            pred = model(mix_b)
            loss = loss_fn(pred, tgt_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d}/200  loss={avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        pred_norm = model(mix_t)
        pred = pred_norm * target_std + target_mean
        rmse = torch.sqrt(torch.mean((target_t - pred) ** 2)).item()
        print(f"  {label} RMSE (train): {rmse:.2f} MPa")

    return model, target_mean, target_std


def evaluate_holdout(eval_df, curve_model, standalone_model, sa_mean, sa_std,
                     residual_model, res_mean, res_std, train_mins, train_maxs):
    """Evaluate all models on holdout data."""
    print("\n" + "=" * 60)
    print("FINAL COMPARISON (on holdout eval.csv)")
    print("=" * 60)

    actual = eval_df["strength"].values
    print(f"Evaluating on {len(eval_df)} holdout examples")

    # Curve on holdout
    eval_curve_pred = curve_model.predict(eval_df[["age"]].values)
    curve_rmse = np.sqrt(np.mean((actual - eval_curve_pred) ** 2))

    # Normalize eval mix features using TRAINING stats
    ranges = train_maxs - train_mins
    ranges[ranges == 0] = 1
    eval_mix = (eval_df[MIX_FEATURES].values - train_mins) / ranges
    eval_mix_t = torch.tensor(eval_mix, dtype=torch.float32)

    # Standalone transformer on holdout
    standalone_model.eval()
    with torch.no_grad():
        sa_pred = standalone_model(eval_mix_t) * sa_std + sa_mean
        standalone_rmse = np.sqrt(np.mean((actual - sa_pred.numpy()) ** 2))

    # Curve + residual transformer on holdout
    residual_model.eval()
    with torch.no_grad():
        res_pred = residual_model(eval_mix_t) * res_std + res_mean
        combined_pred = eval_curve_pred + res_pred.numpy()
    combined_rmse = np.sqrt(np.mean((actual - combined_pred) ** 2))

    print(f"\n{'Model':<30} {'RMSE (MPa)':>10}")
    print("-" * 42)
    print(f"{'Transformer alone':<30} {standalone_rmse:>10.2f}")
    print(f"{'Curve only (PySR)':<30} {curve_rmse:>10.2f}")
    print(f"{'Curve + Transformer':<30} {combined_rmse:>10.2f}")

    improvement = (1 - combined_rmse / standalone_rmse) * 100
    print(f"\nResidual learning vs standalone: {improvement:+.1f}%")

    # Sample predictions
    print(f"\n{'Age':>5} {'Cement':>7} {'Water':>7} {'Actual':>7} {'Curve':>7} {'Combined':>9} {'Error':>6}")
    print("-" * 56)
    np.random.seed(42)
    for i in np.random.choice(len(eval_df), 10, replace=False):
        row = eval_df.iloc[i]
        print(
            f"{row['age']:>5.0f} {row['cement']:>7.0f} {row['water']:>7.0f}"
            f" {actual[i]:>7.1f} {eval_curve_pred[i]:>7.1f} {combined_pred[i]:>9.1f}"
            f" {abs(actual[i] - combined_pred[i]):>6.1f}"
        )

    return standalone_rmse, curve_rmse, combined_rmse


def main():
    print("Loading training data...")
    df = pd.read_csv("training_data.csv")
    print(f"Loaded {len(df)} examples\n")

    # Prepare mix features (training normalization)
    mix_features, train_mins, train_maxs = prepare_mix_features(df)

    # Baseline: transformer alone on raw strength
    print("=" * 60)
    print("BASELINE: Transformer alone (mix → strength)")
    print("=" * 60)
    standalone_model, sa_mean, sa_std = train_transformer(
        mix_features, df["strength"].values, "Standalone"
    )

    # Step 1: PySR curve discovery
    curve_model, curve_pred = discover_curve(df)

    # Step 2: Compute residuals
    residuals = df["strength"].values - curve_pred
    print(f"\nResidual stats: mean={np.mean(residuals):.2f}, std={np.std(residuals):.2f} MPa")

    # Step 3: Train transformer on residuals
    print("\n" + "=" * 60)
    print("STEP 3: Training transformer on residuals")
    print("=" * 60)
    residual_model, res_mean, res_std = train_transformer(
        mix_features, residuals, "Residual"
    )

    # Step 4: Holdout evaluation
    eval_df = pd.read_csv("eval.csv")
    standalone_rmse, curve_rmse, combined_rmse = evaluate_holdout(
        eval_df, curve_model, standalone_model, sa_mean, sa_std,
        residual_model, res_mean, res_std, train_mins, train_maxs,
    )

    # Save all models
    os.makedirs("concrete-model", exist_ok=True)
    torch.save({
        "model_state": standalone_model.state_dict(),
        "target_mean": sa_mean,
        "target_std": sa_std,
        "train_mins": train_mins,
        "train_maxs": train_maxs,
    }, "concrete-model/standalone_transformer.pt")

    torch.save({
        "model_state": residual_model.state_dict(),
        "res_mean": res_mean,
        "res_std": res_std,
        "train_mins": train_mins,
        "train_maxs": train_maxs,
    }, "concrete-model/residual_transformer.pt")

    print("\n" + "=" * 60)
    print("Models saved to ./concrete-model/")
    print("  - pysr_model.pkl              (curing curve)")
    print("  - standalone_transformer.pt   (baseline)")
    print("  - residual_transformer.pt     (residual predictor)")
    print(f"\nKey insight: PySR found how strength grows with age.")
    print(f"The transformer learned what the curve can't see: mix recipe effects.")
    print("=" * 60)


if __name__ == "__main__":
    main()
