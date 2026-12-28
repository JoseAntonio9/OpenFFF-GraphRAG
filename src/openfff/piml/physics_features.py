"""Physics-informed feature engineering for FFF/FDM process-property modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_NUMERIC_COLS: tuple[str, ...] = (
    "layer_height_mm",
    "nozzle_diameter_mm",
    "extrusion_width_mm",
    "print_speed_mms",
    "nozzle_temp_c",
    "glass_transition_c",
    "reference_temp_c",
    "infill_density_pct",
    "raster_angle_deg",
)

RAW_CATEGORICAL_COLS: tuple[str, ...] = (
    "material",
    "chamber_type",
    "infill_pattern",
    "build_orientation",
)

PHYSICS_FEATURE_COLS: tuple[str, ...] = (
    "volumetric_flow_mm3s",
    "bead_aspect_ratio",
    "layer_to_nozzle_ratio",
    "thermal_energy_index",
    "raster_cos2",
    "raster_sin2",
    "raster_cos2a",
    "has_explicit_raster",
    "effective_infill_density",
)


def augment_with_physics(
    df: pd.DataFrame,
    v_ref_mms: float = 50.0,
    gamma: float = 0.25,
) -> pd.DataFrame:
    """Compute dimensionless and mechanistic FFF descriptors from raw process columns."""
    out = df.copy()

    h = out["layer_height_mm"].astype(float)
    d_n = (
        out["nozzle_diameter_mm"].fillna(0.4).astype(float)
        if "nozzle_diameter_mm" in out.columns
        else pd.Series(0.4, index=out.index)
    )
    w = (
        out["extrusion_width_mm"].fillna(d_n).astype(float)
        if "extrusion_width_mm" in out.columns
        else d_n
    )
    v = out["print_speed_mms"].astype(float).clip(lower=1.0)

    t_g = (
        out["glass_transition_c"].fillna(60.0).astype(float)
        if "glass_transition_c" in out.columns
        else pd.Series(60.0, index=out.index)
    )
    t_ref = (
        out["reference_temp_c"].fillna(210.0).astype(float)
        if "reference_temp_c" in out.columns
        else pd.Series(210.0, index=out.index)
    )
    t_n = (
        out["nozzle_temp_c"].fillna(t_ref).astype(float)
        if "nozzle_temp_c" in out.columns
        else t_ref
    )

    infill_frac = out["infill_density_pct"].astype(float).clip(0.0, 100.0) / 100.0

    # 1. Volumetric extrusion flow rate (mm^3/s)
    out["volumetric_flow_mm3s"] = v * w * h

    # 2. Bead cross-sectional aspect ratio & layer-to-nozzle ratio
    out["bead_aspect_ratio"] = w / h.clip(lower=1e-3)
    out["layer_to_nozzle_ratio"] = h / d_n.clip(lower=1e-3)

    # 3. Dimensionless relative thermal energy index Pi_T
    denom = (t_ref - t_g).clip(lower=10.0)
    out["thermal_energy_index"] = ((t_n - t_g) / denom) * np.power(v_ref_mms / v, gamma)

    # 4. Orthotropic raster decomposition (defaults to balanced +/-45 deg if unspecified)
    if "raster_angle_deg" in out.columns:
        has_raster = out["raster_angle_deg"].notna().astype(float)
        alpha_deg = out["raster_angle_deg"].fillna(45.0).astype(float)
    else:
        has_raster = pd.Series(0.0, index=out.index)
        alpha_deg = pd.Series(45.0, index=out.index)

    alpha_rad = np.deg2rad(alpha_deg)
    out["raster_cos2"] = np.square(np.cos(alpha_rad))
    out["raster_sin2"] = np.square(np.sin(alpha_rad))
    out["raster_cos2a"] = np.cos(2.0 * alpha_rad)
    out["has_explicit_raster"] = has_raster

    # 5. Effective structural infill density penalized by coarse layer-to-nozzle ratio
    out["effective_infill_density"] = infill_frac * (
        1.0 - 0.15 * np.minimum(out["layer_to_nozzle_ratio"], 1.5)
    )

    return out


def get_feature_columns(
    df: pd.DataFrame,
    include_physics: bool = True,
) -> tuple[list[str], list[str]]:
    """Return available (numeric_cols, categorical_cols) for modeling."""
    num_candidates = list(RAW_NUMERIC_COLS)
    if include_physics:
        num_candidates.extend(PHYSICS_FEATURE_COLS)
    num_cols = [c for c in num_candidates if c in df.columns]
    cat_cols = [c for c in RAW_CATEGORICAL_COLS if c in df.columns]
    return num_cols, cat_cols
