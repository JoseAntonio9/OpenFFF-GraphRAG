"""Training, ablation (Black-Box vs PIML), LOMO evaluation, and SHAP explainability."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from openfff.piml.physics_features import augment_with_physics, get_feature_columns

ModelKind = Literal["xgboost", "mlp"]


@dataclass
class EvaluationMetrics:
    mae: float
    rmse: float
    r2: float
    n_samples: int


def build_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    model_kind: ModelKind = "xgboost",
    random_state: int = 42,
) -> Pipeline:
    """Create preprocessing + regressor pipeline for FFF property prediction."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )

    if model_kind == "xgboost":
        regressor: Any = XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=1,
        )
    else:
        regressor = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=600,
            alpha=1e-2,
            random_state=random_state,
        )

    return Pipeline(steps=[("prep", preprocessor), ("reg", regressor)])


def _prepare_target_df(df: pd.DataFrame, target: str) -> pd.DataFrame:
    clean = df.dropna(subset=[target]).copy()
    return augment_with_physics(clean)


def evaluate_kfold(
    df: pd.DataFrame,
    target: str = "uts_mpa",
    include_physics: bool = True,
    model_kind: ModelKind = "xgboost",
    n_splits: int = 5,
    random_state: int = 42,
) -> EvaluationMetrics:
    """Run K-fold CV and return out-of-fold regression metrics."""
    work = _prepare_target_df(df, target)
    num_cols, cat_cols = get_feature_columns(work, include_physics=include_physics)
    feature_cols = num_cols + cat_cols

    n_splits = min(n_splits, len(work))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_true_all: list[float] = []
    y_pred_all: list[float] = []

    for train_idx, test_idx in kf.split(work):
        train_df = work.iloc[train_idx]
        test_df = work.iloc[test_idx]
        pipe = build_pipeline(num_cols, cat_cols, model_kind=model_kind, random_state=random_state)
        pipe.fit(train_df[feature_cols], train_df[target])
        preds = pipe.predict(test_df[feature_cols])
        y_true_all.extend(test_df[target].tolist())
        y_pred_all.extend(preds.tolist())

    return EvaluationMetrics(
        mae=float(mean_absolute_error(y_true_all, y_pred_all)),
        rmse=float(root_mean_squared_error(y_true_all, y_pred_all)),
        r2=float(r2_score(y_true_all, y_pred_all)),
        n_samples=len(work),
    )


def evaluate_ablation(
    df: pd.DataFrame,
    target: str = "uts_mpa",
    model_kind: ModelKind = "xgboost",
    n_splits: int = 5,
) -> dict[str, Any]:
    """Compare Black-Box (raw features) vs PIML (raw + physics features)."""
    raw_metrics = evaluate_kfold(
        df, target=target, include_physics=False, model_kind=model_kind, n_splits=n_splits
    )
    piml_metrics = evaluate_kfold(
        df, target=target, include_physics=True, model_kind=model_kind, n_splits=n_splits
    )
    mae_gain_pct = (
        ((raw_metrics.mae - piml_metrics.mae) / raw_metrics.mae) * 100.0
        if raw_metrics.mae > 0
        else 0.0
    )
    return {
        "target": target,
        "model_kind": model_kind,
        "raw": raw_metrics.__dict__,
        "piml": piml_metrics.__dict__,
        "mae_reduction_pct": round(mae_gain_pct, 2),
    }


def evaluate_lomo(
    df: pd.DataFrame,
    target: str = "uts_mpa",
    include_physics: bool = True,
    model_kind: ModelKind = "xgboost",
) -> dict[str, dict[str, float]]:
    """Leave-One-Material-Out evaluation for unseen-polymer extrapolation."""
    work = _prepare_target_df(df, target)
    num_cols, cat_cols = get_feature_columns(work, include_physics=include_physics)
    feature_cols = num_cols + cat_cols
    results: dict[str, dict[str, float]] = {}

    for mat, test_df in work.groupby("material"):
        train_df = work[work["material"] != mat]
        if train_df.empty or test_df.empty:
            continue
        pipe = build_pipeline(num_cols, cat_cols, model_kind=model_kind)
        pipe.fit(train_df[feature_cols], train_df[target])
        preds = pipe.predict(test_df[feature_cols])
        results[str(mat)] = {
            "n_test": float(len(test_df)),
            "mae": float(mean_absolute_error(test_df[target], preds)),
            "rmse": float(root_mean_squared_error(test_df[target], preds)),
        }
    return results


def fit_and_save_surrogate(
    df: pd.DataFrame,
    target: str = "uts_mpa",
    model_kind: ModelKind = "xgboost",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Train final PIML surrogate on full data and store background matrix for SHAP."""
    work = _prepare_target_df(df, target)
    num_cols, cat_cols = get_feature_columns(work, include_physics=True)
    feature_cols = num_cols + cat_cols

    pipe = build_pipeline(num_cols, cat_cols, model_kind=model_kind)
    pipe.fit(work[feature_cols], work[target])

    prep = pipe.named_steps["prep"]
    x_bg = np.asarray(prep.transform(work[feature_cols]))
    if len(x_bg) > 100:
        x_bg = x_bg[:100]

    bundle = {
        "pipeline": pipe,
        "feature_cols": feature_cols,
        "transformed_names": list(prep.get_feature_names_out()),
        "background_x": x_bg,
        "target": target,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, out_path)
    return bundle


def predict_with_shap(
    bundle: dict[str, Any],
    row_input: dict[str, Any],
    top_k: int = 5,
) -> dict[str, Any]:
    """Predict target property and compute top-k Shapley feature attributions."""
    raw_df = pd.DataFrame([row_input])
    aug_df = augment_with_physics(raw_df)
    feature_cols: list[str] = bundle["feature_cols"]
    for col in feature_cols:
        if col not in aug_df.columns:
            aug_df[col] = np.nan

    pipe: Pipeline = bundle["pipeline"]
    pred = float(pipe.predict(aug_df[feature_cols])[0])

    prep = pipe.named_steps["prep"]
    reg = pipe.named_steps["reg"]
    x_row = np.asarray(prep.transform(aug_df[feature_cols]))

    explainer = shap.Explainer(reg.predict, bundle["background_x"])
    shap_exp = explainer(x_row)
    values = np.asarray(shap_exp.values[0], dtype=float)
    base_val = float(np.asarray(shap_exp.base_values).ravel()[0])

    names: list[str] = bundle["transformed_names"]
    ranked = sorted(
        zip(names, values, strict=True),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top_k]

    return {
        "target": bundle["target"],
        "prediction": round(pred, 4),
        "base_value": round(base_val, 4),
        "top_contributions": [
            {"feature": name.split("__", maxsplit=1)[-1], "shap_value": round(float(val), 4)}
            for name, val in ranked
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PIML ablation and train final surrogate.")
    parser.add_argument("--data-csv", type=Path, default=Path("data/processed/fff_unified.csv"))
    parser.add_argument("--target", type=str, default="uts_mpa")
    parser.add_argument("--model", choices=["xgboost", "mlp"], default="xgboost")
    parser.add_argument(
        "--out-model",
        type=Path,
        default=Path("data/processed/piml_uts_mpa.joblib"),
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data_csv)
    ablation = evaluate_ablation(df, target=args.target, model_kind=args.model)
    print("Ablation:", ablation)
    fit_and_save_surrogate(df, target=args.target, model_kind=args.model, out_path=args.out_model)
    print(f"Saved model bundle -> {args.out_model}")


if __name__ == "__main__":
    main()
