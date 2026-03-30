#!/usr/bin/env python3
"""
Weave evaluation script for concrete-strength residual learning model.
Compares curve-only vs transformer-only vs curve+transformer.
"""

import asyncio
import pickle
import numpy as np
import pandas as pd
import torch
import weave

from train_model import ResidualTransformer, MIX_FEATURES

# --- Load models ---

with open("concrete-model/pysr_model.pkl", "rb") as f:
    CURVE_MODEL = pickle.load(f)

checkpoint = torch.load("concrete-model/residual_transformer.pt", weights_only=True)
RESIDUAL_TF = ResidualTransformer(n_features=7)
RESIDUAL_TF.load_state_dict(checkpoint["model_state"])
RESIDUAL_TF.eval()
RES_MEAN = checkpoint["res_mean"]
RES_STD = checkpoint["res_std"]

standalone_ckpt = torch.load("concrete-model/standalone_transformer.pt", weights_only=True)
STANDALONE_TF = ResidualTransformer(n_features=7)
STANDALONE_TF.load_state_dict(standalone_ckpt["model_state"])
STANDALONE_TF.eval()
SA_MEAN = standalone_ckpt["target_mean"]
SA_STD = standalone_ckpt["target_std"]

TRAIN_MINS = checkpoint["train_mins"]
TRAIN_MAXS = checkpoint["train_maxs"]


def _normalize_mix(row):
    vals = np.array([row[f] for f in MIX_FEATURES], dtype=np.float32)
    ranges = TRAIN_MAXS - TRAIN_MINS
    ranges[ranges == 0] = 1
    return (vals - TRAIN_MINS) / ranges


@weave.op()
def predict_combined(
    cement: float, slag: float, fly_ash: float, water: float,
    superplasticizer: float, coarse_agg: float, fine_agg: float, age: float,
) -> dict:
    """Predict concrete strength using curve + transformer."""
    curve_pred = float(CURVE_MODEL.predict(np.array([[age]])))

    mix_normed = _normalize_mix({
        "cement": cement, "slag": slag, "fly_ash": fly_ash, "water": water,
        "superplasticizer": superplasticizer, "coarse_agg": coarse_agg, "fine_agg": fine_agg,
    })
    mix_t = torch.tensor(mix_normed, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        residual = float(RESIDUAL_TF(mix_t) * RES_STD + RES_MEAN)
        standalone = float(STANDALONE_TF(mix_t) * SA_STD + SA_MEAN)

    return {
        "combined": round(curve_pred + residual, 2),
        "curve_only": round(curve_pred, 2),
        "transformer_only": round(standalone, 2),
        "residual": round(residual, 2),
    }


@weave.op()
def rmse_scorer(strength: float, output: dict) -> dict:
    return {
        "combined_error": abs(strength - output["combined"]),
        "curve_error": abs(strength - output["curve_only"]),
        "standalone_error": abs(strength - output["transformer_only"]),
    }


@weave.op()
def pct_error_scorer(strength: float, output: dict) -> dict:
    return {
        "combined_pct": round(abs(strength - output["combined"]) / strength * 100, 1),
        "curve_pct": round(abs(strength - output["curve_only"]) / strength * 100, 1),
        "standalone_pct": round(abs(strength - output["transformer_only"]) / strength * 100, 1),
    }


async def main():
    weave.init("concrete-strength")

    eval_df = pd.read_csv("eval.csv")
    eval_data = eval_df.to_dict("records")
    print(f"Loaded {len(eval_data)} evaluation examples")

    evaluation = weave.Evaluation(
        dataset=eval_data,
        scorers=[rmse_scorer, pct_error_scorer],
        name="concrete-strength-eval",
    )

    results = await evaluation.evaluate(predict_combined)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nResults: {results}")
    print("\nView detailed results in W&B Weave dashboard")


if __name__ == "__main__":
    asyncio.run(main())
