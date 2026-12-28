"""Unified FFF/FDM characterization schema inspired by Open3DPP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Nominal thermal constants (C) used as physical priors when not explicitly measured.
POLYMER_THERMAL_PRIORS: dict[str, dict[str, float]] = {
    "PLA": {"tg_c": 60.0, "t_ref_c": 205.0},
    "PLA+": {"tg_c": 62.0, "t_ref_c": 210.0},
    "PLA-CF": {"tg_c": 62.0, "t_ref_c": 215.0},
    "PLA-PHOSPHOR": {"tg_c": 60.0, "t_ref_c": 205.0},
    "PLA-TRANSPARENT": {"tg_c": 60.0, "t_ref_c": 205.0},
    "PETG": {"tg_c": 80.0, "t_ref_c": 240.0},
    "RPET": {"tg_c": 78.0, "t_ref_c": 245.0},
    "ABS": {"tg_c": 105.0, "t_ref_c": 245.0},
    "PP": {"tg_c": 0.0, "t_ref_c": 230.0},
    "TPU": {"tg_c": -35.0, "t_ref_c": 225.0},
}


def normalize_material_name(raw_name: str) -> str:
    """Normalize polymer filament labels across heterogeneous datasets."""
    cleaned = raw_name.strip().upper().replace("_", "-").replace(" ", "-")
    aliases = {
        "PLA-PLUS": "PLA+",
        "PLA-CARBON": "PLA-CF",
        "RPETG": "RPET",
        "RECYCLED-PET": "RPET",
    }
    return aliases.get(cleaned, cleaned)


def get_thermal_priors(material: str) -> tuple[float | None, float | None]:
    """Return nominal (T_g, T_ref) in Celsius for a normalized polymer name."""
    norm = normalize_material_name(material)
    info = POLYMER_THERMAL_PRIORS.get(norm)
    if info is None:
        return None, None
    return info["tg_c"], info["t_ref_c"]


class SpecimenObservation(BaseModel):
    """Canonical record for one FFF/FDM printed specimen observation."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    # Provenance & identity
    record_id: str = Field(..., min_length=1, description="Unique row identifier.")
    source_dataset: Literal["aktepe_2026", "desouky_2024", "avro_2026", "custom"]
    chamber_type: Literal["open", "closed", "unknown"] = "unknown"

    # Polymer identity & thermal priors
    material: str = Field(..., min_length=1, description="Normalized filament family.")
    glass_transition_c: float | None = Field(default=None, description="Polymer Tg (C).")
    reference_temp_c: float | None = Field(default=None, description="Nominal print temp (C).")

    # Process parameters
    layer_height_mm: float = Field(..., gt=0.0, le=2.0, description="Layer thickness h (mm).")
    nozzle_diameter_mm: float = Field(default=0.4, gt=0.0, le=2.0, description="Nozzle d_n (mm).")
    extrusion_width_mm: float | None = Field(default=None, gt=0.0, le=3.0)
    print_speed_mms: float = Field(..., gt=0.0, le=600.0, description="Print speed v (mm/s).")
    nozzle_temp_c: float | None = Field(default=None, ge=150.0, le=400.0)
    bed_temp_c: float | None = Field(default=None, ge=0.0, le=160.0)
    infill_density_pct: float = Field(..., ge=0.0, le=100.0, description="Infill percentage.")
    infill_pattern: str = Field(default="unknown")
    build_orientation: str = Field(default="flat")
    raster_angle_deg: float | None = Field(default=None, ge=-180.0, le=180.0)

    # Specimen geometry
    specimen_width_mm: float | None = Field(default=None, gt=0.0)
    specimen_thickness_mm: float | None = Field(default=None, gt=0.0)

    # Measured mechanical & physical outcomes
    uts_mpa: float | None = Field(default=None, ge=0.0, description="Ultimate tensile strength.")
    yield_strength_mpa: float | None = Field(default=None, ge=0.0)
    elastic_modulus_mpa: float | None = Field(default=None, ge=0.0)
    elongation_at_break_pct: float | None = Field(default=None, ge=0.0)
    peak_load_n: float | None = Field(default=None, ge=0.0)
    surface_roughness_um: float | None = Field(default=None, ge=0.0, description="Ra (um).")
    shore_hardness: float | None = Field(default=None, ge=0.0, le=100.0)

    @field_validator("material")
    @classmethod
    def _normalize_material(cls, value: str) -> str:
        return normalize_material_name(value)

    def model_post_init(self, __context: object) -> None:
        if self.extrusion_width_mm is None:
            self.extrusion_width_mm = self.nozzle_diameter_mm
        tg_default, tref_default = get_thermal_priors(self.material)
        if self.glass_transition_c is None:
            self.glass_transition_c = tg_default
        if self.reference_temp_c is None:
            self.reference_temp_c = tref_default
        if self.nozzle_temp_c is None:
            self.nozzle_temp_c = tref_default


def export_json_schema(output_path: Path) -> Path:
    """Export the Pydantic JSON Schema (Draft 2020-12) to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = SpecimenObservation.model_json_schema()
    output_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return output_path
