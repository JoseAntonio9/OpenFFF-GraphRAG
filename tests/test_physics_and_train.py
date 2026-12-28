"""Offline unit tests for physics feature engineering, ablation, LOMO, and SHAP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from openfff.piml.physics_features import PHYSICS_FEATURE_COLS, augment_with_physics
from openfff.piml.train import (
    evaluate_ablation,
    evaluate_lomo,
    fit_and_save_surrogate,
    predict_with_shap,
)


def _make_synthetic_fff_df(n: int = 36) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    materials = np.array(["PLA", "PETG", "ABS"] * (n // 3))
    tg_map = {"PLA": 60.0, "PETG": 80.0, "ABS": 105.0}
    tref_map = {"PLA": 205.0, "PETG": 240.0, "ABS": 245.0}

    h = rng.choice([0.15, 0.20, 0.30], size=n)
    v = rng.uniform(35.0, 80.0, size=n)
    infill = rng.choice([20.0, 50.0, 80.0, 100.0], size=n)
    raster = rng.choice([0.0, 45.0, 90.0], size=n)

    # Synthetic mechanistic signal linking infill, speed, and raster angle to UTS
    uts = (
        18.0
        + 0.32 * infill
        - 0.08 * v
        + 6.0 * np.square(np.cos(np.deg2rad(raster)))
        + rng.normal(0.0, 0.8, size=n)
    )
    return pd.DataFrame(
        {
            "material": materials,
            "chamber_type": "open",
            "infill_pattern": "gyroid",
            "build_orientation": "flat",
            "layer_height_mm": h,
            "nozzle_diameter_mm": 0.4,
            "extrusion_width_mm": 0.4,
            "print_speed_mms": v,
            "glass_transition_c": [tg_map[m] for m in materials],
            "reference_temp_c": [tref_map[m] for m in materials],
            "nozzle_temp_c": [tref_map[m] for m in materials],
            "infill_density_pct": infill,
            "raster_angle_deg": raster,
            "uts_mpa": uts,
        }
    )


def test_physics_features_invariances_and_columns():
    df = _make_synthetic_fff_df(6)
    df.loc[0, "raster_angle_deg"] = np.nan
    aug = augment_with_physics(df)

    for col in PHYSICS_FEATURE_COLS:
        assert col in aug.columns
        assert aug[col].notna().all()

    # Check balanced +/-45 fallback for NaN raster angle: cos^2(45) == 0.5
    assert np.isclose(aug.loc[0, "raster_cos2"], 0.5)
    assert aug.loc[0, "has_explicit_raster"] == 0.0
    # Volumetric flow Q = v * w * h
    expected_q = aug.loc[1, "print_speed_mms"] * 0.4 * aug.loc[1, "layer_height_mm"]
    assert np.isclose(aug.loc[1, "volumetric_flow_mm3s"], expected_q)


def test_ablation_lomo_and_shap_pipeline(tmp_path: Path):
    df = _make_synthetic_fff_df(36)

    ablation = evaluate_ablation(df, target="uts_mpa", model_kind="xgboost", n_splits=3)
    assert "raw" in ablation and "piml" in ablation
    assert ablation["piml"]["mae"] >= 0.0

    lomo = evaluate_lomo(df, target="uts_mpa", include_physics=True, model_kind="xgboost")
    assert set(lomo.keys()) == {"PLA", "PETG", "ABS"}

    bundle_path = tmp_path / "model.joblib"
    bundle = fit_and_save_surrogate(
        df,
        target="uts_mpa",
        model_kind="xgboost",
        out_path=bundle_path,
    )
    assert bundle_path.exists()

    explanation = predict_with_shap(
        bundle,
        {
            "material": "PETG",
            "chamber_type": "open",
            "infill_pattern": "gyroid",
            "build_orientation": "flat",
            "layer_height_mm": 0.2,
            "nozzle_diameter_mm": 0.4,
            "extrusion_width_mm": 0.4,
            "print_speed_mms": 50.0,
            "glass_transition_c": 80.0,
            "reference_temp_c": 240.0,
            "nozzle_temp_c": 240.0,
            "infill_density_pct": 80.0,
            "raster_angle_deg": 0.0,
        },
        top_k=4,
    )
    assert explanation["target"] == "uts_mpa"
    assert len(explanation["top_contributions"]) == 4
