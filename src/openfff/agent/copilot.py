"""OpenFFF-GraphRAG orchestrator plus Zero-Shot and Text-RAG evaluation baselines."""

from __future__ import annotations

import json
from typing import Any

import networkx as nx
import trimesh

from openfff.agent.llm_client import LLMClient
from openfff.agent.schemas import (
    CopilotRequest,
    CopilotResponse,
    RecommendedPrintProfile,
    ShapAttribution,
)
from openfff.agent.tools import (
    run_geometry_tool,
    run_kg_context_tool,
    run_kg_validation_tool,
    run_piml_tool,
)
from openfff.geometry.stl_analyzer import GeometryAnalysisReport
from openfff.kg.dfam_graph import build_dfam_graph

TEXT_RAG_CORPUS: str = (
    "FFF DfAM Guidelines (Liu et al., 2018; Wang et al., 2020; Chen et al., 2024): "
    "1) Overhangs > 45 deg require supports or reorientation to minimize support cost. "
    "2) Thin walls should match integer multiples of nozzle diameter d_n (typically 0.4 mm). "
    "3) ABS and PP are prone to warping/delamination and require heated beds and closed "
    "chambers; PLA prints open around 190-220 C; PETG prints around 220-260 C. "
    "4) Higher infill density and 0 deg raster angle aligned with load increase UTS; "
    "smaller layer height decreases surface roughness Ra and improves interlayer bonding. "
    "5) Keep volumetric flow Q = speed * width * height <= 10-15 mm3/s (4.5 mm3/s for TPU)."
)

_SYSTEM_BASE = (
    "You are an additive manufacturing (FFF/FDM) DfAM & process optimization engineer. "
    "Select safe, physically consistent slicing parameters for the requested polymer and goal."
)


def _format_geometry_summary(geom: GeometryAnalysisReport | None) -> str:
    if geom is None:
        return "No STL mesh provided (evaluate standard test specimen assumptions)."
    rec = geom.recommended_orientation
    top3 = [
        {
            "label": o.label,
            "overhang_area_mm2": o.overhang_area_mm2,
            "base_area_mm2": o.base_area_mm2,
            "height_mm": o.height_mm,
        }
        for o in geom.orientation_ranking[:3]
    ]
    payload = {
        "recommended_orientation": rec.label,
        "recommended_overhang_area_mm2": rec.overhang_area_mm2,
        "top_3_orientations": top3,
        "characteristic_wall_mm": geom.wall_thickness.characteristic_wall_mm,
        "bead_discretization_residual": geom.wall_thickness.bead_discretization_residual,
        "discretization_warning": geom.wall_thickness.discretization_warning,
    }
    return json.dumps(payload, indent=2)


def _attach_piml(
    bundle: dict[str, Any] | None,
    graph: nx.MultiDiGraph,
    profile: RecommendedPrintProfile,
) -> tuple[str | None, float | None, list[ShapAttribution]]:
    if bundle is None:
        return None, None, []
    res = run_piml_tool(bundle, graph, profile, top_k=5)
    contribs = [
        ShapAttribution(feature=str(c["feature"]), shap_value=float(c["shap_value"]))
        for c in res.get("top_contributions", [])
    ]
    return str(res["target"]), float(res["prediction"]), contribs


def recommend_zero_shot(
    llm: LLMClient,
    request: CopilotRequest,
    *,
    graph: nx.MultiDiGraph | None = None,
    piml_bundle: dict[str, Any] | None = None,
    mesh_override: trimesh.Trimesh | None = None,
) -> CopilotResponse:
    """Baseline 1: Zero-Shot LLM without KG context, STL analysis, or repair loop."""
    kg = graph or build_dfam_graph()
    geom = None
    if mesh_override is not None or request.mesh_path is not None:
        geom = run_geometry_tool(
            mesh_override or request.mesh_path,  # type: ignore[arg-type]
            nozzle_diameter_mm=request.nozzle_diameter_mm,
        )

    user_prompt = (
        f"Material: {request.material}\n"
        f"Objective: {request.objective}\n"
        f"Printer chamber: {request.chamber_type}\n"
        f"Nozzle diameter (mm): {request.nozzle_diameter_mm}\n"
        f"Notes: {request.user_notes or 'None'}\n"
        "Output the complete RecommendedPrintProfile JSON."
    )
    profile = llm.generate_structured(_SYSTEM_BASE, user_prompt, RecommendedPrintProfile)
    rule_eval = run_kg_validation_tool(
        kg,
        profile,
        geom_report=geom,
        strict_chamber=True,
        printer_max_flow_mm3s=request.printer_max_flow_mm3s,
    )
    prop_name, prop_val, shap_list = _attach_piml(piml_bundle, kg, profile)

    return CopilotResponse(
        mode="zero_shot",
        profile=profile,
        predicted_property_name=prop_name,
        predicted_property_value=prop_val,
        shap_contributions=shap_list,
        rule_evaluation=rule_eval,
    )


def recommend_text_rag(
    llm: LLMClient,
    request: CopilotRequest,
    *,
    graph: nx.MultiDiGraph | None = None,
    piml_bundle: dict[str, Any] | None = None,
    mesh_override: trimesh.Trimesh | None = None,
) -> CopilotResponse:
    """Baseline 2: LLM augmented with static DfAM literature text snippets."""
    kg = graph or build_dfam_graph()
    geom = None
    if mesh_override is not None or request.mesh_path is not None:
        geom = run_geometry_tool(
            mesh_override or request.mesh_path,  # type: ignore[arg-type]
            nozzle_diameter_mm=request.nozzle_diameter_mm,
        )

    user_prompt = (
        f"Retrieved Literature Context:\n{TEXT_RAG_CORPUS}\n\n"
        f"Material: {request.material}\n"
        f"Objective: {request.objective}\n"
        f"Printer chamber: {request.chamber_type}\n"
        f"Nozzle diameter (mm): {request.nozzle_diameter_mm}\n"
        f"Notes: {request.user_notes or 'None'}\n"
        "Output the complete RecommendedPrintProfile JSON."
    )
    profile = llm.generate_structured(_SYSTEM_BASE, user_prompt, RecommendedPrintProfile)
    rule_eval = run_kg_validation_tool(
        kg,
        profile,
        geom_report=geom,
        strict_chamber=True,
        printer_max_flow_mm3s=request.printer_max_flow_mm3s,
    )
    prop_name, prop_val, shap_list = _attach_piml(piml_bundle, kg, profile)

    return CopilotResponse(
        mode="text_rag",
        profile=profile,
        predicted_property_name=prop_name,
        predicted_property_value=prop_val,
        shap_contributions=shap_list,
        rule_evaluation=rule_eval,
    )


def recommend_graphrag(
    llm: LLMClient,
    request: CopilotRequest,
    *,
    graph: nx.MultiDiGraph | None = None,
    piml_bundle: dict[str, Any] | None = None,
    mesh_override: trimesh.Trimesh | None = None,
    max_repairs: int = 2,
) -> CopilotResponse:
    """Proposed OpenFFF-GraphRAG pipeline with STL, KG grounding, PIML+SHAP, and repair."""
    kg = graph or build_dfam_graph()
    geom = None
    if mesh_override is not None or request.mesh_path is not None:
        geom = run_geometry_tool(
            mesh_override or request.mesh_path,  # type: ignore[arg-type]
            nozzle_diameter_mm=request.nozzle_diameter_mm,
        )

    kg_context, kg_traces = run_kg_context_tool(kg, request.material)
    geom_str = _format_geometry_summary(geom)
    kg_str = json.dumps(kg_context, indent=2)

    base_prompt = (
        f"User Request:\n"
        f"- Material: {request.material}\n"
        f"- Objective: {request.objective}\n"
        f"- Printer chamber input: {request.chamber_type}\n"
        f"- Nozzle diameter (mm): {request.nozzle_diameter_mm}\n"
        f"- Printer max flow (mm3/s): {request.printer_max_flow_mm3s or 'material default'}\n"
        f"- Notes: {request.user_notes or 'None'}\n\n"
        f"Tool 1 (STL Geometry Report):\n{geom_str}\n\n"
        f"Tool 2 (DfAM Knowledge Graph Subgraph):\n{kg_str}\n\n"
        "Generate a valid RecommendedPrintProfile strictly obeying all KG constraints "
        "(thermal windows, chamber requirements, volumetric flow, and overhang supports)."
    )

    profile = llm.generate_structured(_SYSTEM_BASE, base_prompt, RecommendedPrintProfile)
    rule_eval = run_kg_validation_tool(
        kg,
        profile,
        geom_report=geom,
        strict_chamber=True,
        printer_max_flow_mm3s=request.printer_max_flow_mm3s,
    )

    repairs = 0
    while not rule_eval.passed and repairs < max_repairs:
        errors = [v.model_dump() for v in rule_eval.violations if v.severity == "error"]
        repair_prompt = (
            f"{base_prompt}\n\n"
            f"Previous candidate profile failed DfAM KG verification:\n"
            f"{profile.model_dump_json(indent=2)}\n\n"
            f"Violations to fix:\n{json.dumps(errors, indent=2)}\n\n"
            "Repair the profile so all error violations are resolved."
        )
        profile = llm.generate_structured(_SYSTEM_BASE, repair_prompt, RecommendedPrintProfile)
        rule_eval = run_kg_validation_tool(
            kg,
            profile,
            geom_report=geom,
            strict_chamber=True,
            printer_max_flow_mm3s=request.printer_max_flow_mm3s,
        )
        repairs += 1

    prop_name, prop_val, shap_list = _attach_piml(piml_bundle, kg, profile)

    return CopilotResponse(
        mode="graphrag",
        profile=profile,
        predicted_property_name=prop_name,
        predicted_property_value=prop_val,
        shap_contributions=shap_list,
        rule_evaluation=rule_eval,
        kg_traces=kg_traces,
        repair_attempts=repairs,
    )
