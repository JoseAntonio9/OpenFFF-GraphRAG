"""Typed Pydantic contracts for the OpenFFF-GraphRAG agent and baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from openfff.geometry.stl_analyzer import OrientationLabel
from openfff.kg.dfam_graph import RuleEvaluationReport

OptimizationObjective = Literal["max_uts", "min_roughness", "balanced"]
AgentMode = Literal["graphrag", "zero_shot", "text_rag"]


class CopilotRequest(BaseModel):
    """Input request for FFF parameter optimization and DfAM verification."""

    material: str = Field(..., min_length=1)
    objective: OptimizationObjective = "max_uts"
    chamber_type: Literal["open", "closed", "unknown"] = "unknown"
    nozzle_diameter_mm: float = Field(default=0.4, gt=0.0, le=2.0)
    printer_max_flow_mm3s: float | None = Field(default=None, gt=0.0)
    mesh_path: Path | None = None
    user_notes: str = ""


class RecommendedPrintProfile(BaseModel):
    """Structured FFF slicing and process parameters output by an LLM."""

    material: str
    build_orientation: OrientationLabel = "+Z"
    supports_enabled: bool = False
    chamber_type: Literal["open", "closed", "unknown"] = "open"
    layer_height_mm: float = Field(..., gt=0.04, le=1.2)
    nozzle_diameter_mm: float = Field(default=0.4, gt=0.1, le=2.0)
    extrusion_width_mm: float = Field(default=0.4, gt=0.1, le=2.5)
    print_speed_mms: float = Field(..., gt=5.0, le=400.0)
    nozzle_temp_c: float = Field(..., ge=150.0, le=360.0)
    bed_temp_c: float = Field(..., ge=0.0, le=150.0)
    infill_density_pct: float = Field(..., ge=0.0, le=100.0)
    infill_pattern: str = "gyroid"
    raster_angle_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    rationale: str = ""


class KGTraceItem(BaseModel):
    """Single directed triple from the DfAM Knowledge Graph supporting a decision."""

    source: str
    relation: str
    target: str
    note: str = ""


class ShapAttribution(BaseModel):
    """Feature attribution returned by the PIML + SHAP surrogate."""

    feature: str
    shap_value: float


class CopilotResponse(BaseModel):
    """Final verified output returned by OpenFFF-GraphRAG or baseline modes."""

    mode: AgentMode
    profile: RecommendedPrintProfile
    predicted_property_name: str | None = None
    predicted_property_value: float | None = None
    shap_contributions: list[ShapAttribution] = Field(default_factory=list)
    rule_evaluation: RuleEvaluationReport
    kg_traces: list[KGTraceItem] = Field(default_factory=list)
    repair_attempts: int = 0
