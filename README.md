# Concrete Strength: Hybrid Modeling with PySR + Transformer

A demo of **hybrid modeling** — PySR discovers the curing curve from data, then a small transformer learns what the curve can't capture.

## What is Hybrid Modeling?

Hybrid modeling is a decomposition technique. Instead of asking one model to learn everything, you break the prediction into layers: discovered formulas handle what they can, and a neural network learns what's left (the residuals).

```
prediction = formula_1(x) + formula_2(x) + ... + neural_net(residuals)
```

Each formula you discover removes signal the neural network would otherwise have to learn. The less the network has to figure out, the smaller it can be, the less data it needs, and the better it generalizes.

This is the same idea behind boosting (fit a model, train the next on residuals, repeat) — but instead of stacking trees, you're stacking discovered equations with a neural network on top. In scientific ML this is also called **residual modeling**, **discrepancy modeling**, or **neural correction**.

### Why it works

- **Formulas generalize perfectly.** `10.79 * log(age)` works for any age, even outside the training range. A neural network that memorized the same curve from data will extrapolate poorly.
- **Residuals are simpler.** Once you subtract out the dominant trends, what remains is smaller in magnitude and more structured. A tiny model can handle it.
- **The parts are interpretable.** You can inspect each formula independently. They tell you *what* drives the prediction. The network tells you *what the formulas miss*.

### When to use it

Hybrid modeling helps when your data has learnable structure that can be captured by closed-form expressions — trends over time, known physical laws, diminishing returns curves, saturation effects. You can stack multiple formulas (one per variable, or per group of variables) to progressively peel away signal before the neural network sees it.

If your data is purely unstructured (no clear trends, no known physics), a standard model will do fine on its own.

## The Idea

Concrete compressive strength depends on two things:

1. **Curing time** — strength increases with age following a log curve. PySR discovers this automatically: `strength = 10.79 * log(age)`.

2. **Mix recipe** — cement, water, slag, fly ash, superplasticizer, aggregates all shift the curve up or down. A small transformer (673 parameters) learns these effects from the residuals.

**Neither model alone is great. Together they beat both.**

## Results

| Model | RMSE (MPa) |
|---|---|
| Transformer alone | 11.48 |
| Curve only (PySR) | 15.34 |
| **Curve + Transformer** | **6.44** |

The combined model is **44% better** than the transformer alone on holdout data.

## Quick Start

```bash
# Download + split UCI concrete dataset
uv run prepare_data.py

# Train: PySR curve → transformer on residuals
uv run train_model.py

# Evaluate with W&B Weave
uv run eval.py
```

## How It Works

```
                 ┌─────────────┐
  age (days) ───►│  PySR Curve  │──► curve_strength
                 └─────────────┘
                                          │
                                 actual - curve = residual
                                          │
  cement ──────►┌──────────────┐          ▼
  water ───────►│  Transformer  │──► predicted_residual
  slag ────────►│  (673 params) │
  fly_ash ─────►└──────────────┘
  ...                                     │
                          curve_strength + predicted_residual = final_strength
```

### Step 1: PySR Curve Discovery

[PySR](https://github.com/MilesCranmer/PySR) uses symbolic regression to search for mathematical expressions. Given (age, strength) pairs, it discovers `strength = 10.79 * log(age)` — the well-known logarithmic curing law.

### Step 2: Residual Computation

Subtract the curve's prediction from actual strength. If the curve captured everything, residuals would be noise. They're not — they depend on the mix recipe.

### Step 3: Transformer on Residuals

A tiny transformer takes 7 mix ingredient features and predicts the residual. With only 673 parameters, it can't learn the curing curve on its own — but it doesn't need to. PySR already handled that.

### Step 4: Combined Prediction

`final_strength = curve(age) + transformer(mix_features)`

## Why Residual Learning?

The standalone transformer sees 7 mix features but **not age** — and even if it did, 673 parameters can't learn a log curve from scratch. PySR discovers the dominant relationship (curing time), leaving the transformer with a simpler problem (mix effects).

This mirrors real-world ML: when you know the physics, encode it. Let the neural network learn what's left.

## Applying This to Your Own Data

This repo is a template. To adapt it to your own problem:

### 1. Identify your curve variable and residual features

Split your features into two groups:

- **Curve variable(s):** The 1-2 continuous variables that drive the dominant trend. This is what PySR will model. Examples: time, distance, temperature, dosage.
- **Residual features:** Everything else — categorical variables, secondary measurements, metadata. These go to the transformer.

The split works best when the curve variable explains a large chunk of variance on its own. If no single variable dominates, this approach won't help much.

### 2. Edit `prepare_data.py`

Replace the data loading with your own dataset. Output `training_data.csv` and `eval.csv` with the same structure: one row per observation, columns for all features + target.

### 3. Edit `train_model.py`

Three things to change:

**a) Curve input** — Update `discover_curve()` to pass your curve variable(s) to PySR:

```python
X = df[["your_curve_var"]].values  # or multiple: df[["var1", "var2"]].values
y = df["your_target"].values
```

**b) Residual features** — Update `MIX_FEATURES` to list your residual feature columns:

```python
MIX_FEATURES = ["feature_a", "feature_b", "feature_c"]
```

**c) Transformer size** — Adjust `n_features` in `ResidualTransformer` to match your feature count. If you have more features or more data, increase `d_model` and `n_layers`:

```python
# Small (< 1K samples, < 10 features)
ResidualTransformer(n_features=7, d_model=8, n_heads=1, n_layers=1)

# Medium (1K-10K samples, 10-50 features)
ResidualTransformer(n_features=30, d_model=32, n_heads=2, n_layers=2)
```

### 4. PySR tuning

If PySR isn't finding good curves:

- **Increase `niterations`** (default 40 → try 100-200). More time = better expressions.
- **Add domain operators** via `unary_operators`. For periodic data add `"sin", "cos"`. For decay add `"exp"`.
- **Constrain complexity** with `maxsize`. Smaller = faster + more interpretable.
- **Use `TemplateExpressionSpec`** if you have categories (like brand, species, site) that modify the curve shape. This fits one shared formula with per-category parameters:

```python
from pysr import TemplateExpressionSpec

expression_spec = TemplateExpressionSpec(
    expressions=["f"],
    variable_names=["time", "category"],
    parameters={"p1": n_categories, "p2": n_categories},
    combine="f(time, p1[category], p2[category])",
)
```

### 5. Check that it's working

The key diagnostic: **curve + transformer should beat transformer alone on holdout data.** If it doesn't, either:

- The curve isn't capturing enough (try more PySR iterations or different operators)
- The transformer is too powerful and learns the curve on its own (shrink it)
- There's no clean curve relationship in your data (this approach isn't the right fit)

## Dataset

[UCI Concrete Compressive Strength](https://archive.ics.uci.edu/ml/datasets/Concrete+Compressive+Strength) — 1030 lab measurements of concrete samples with 8 features and compressive strength in MPa.

## See Also

- [food-classifier](https://github.com/trashhalo/food-classifier) — Transfer learning demo with SetFit
