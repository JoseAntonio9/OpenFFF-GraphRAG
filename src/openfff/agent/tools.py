"""Deterministic tool wrappers bridging geometry, DfAM Knowledge Graph, and PIML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import networkx as nx
import trimesh

from openfff.agent.schemas import KGTraceItem, RecommendedPrintProfile
from openfff.geometry.stl_analyzer import GeometryAnalysisReport, analyze_stl
from openfff.kg.dfam_graph import (
    RuleEvaluationReport,
    evaluate_design_rules,
    get_applicable_rules,
    get_material_defects,
    get_material_info,
    get_mitigations,
    get_parameter_influences,
)
from openfff.piml.train import predict_with_shap

_PARAM_NODES = (
    "PARAM_LAYER_HEIGHT",
    "PARAM_PRINT_SPEED",
    "PARAM_NOZZLE_TEMP",
    "PARAM_BED_TEMP",
    "PARAM_INFILL_DENSITY",
    "PARAM_RASTER_ANGLE",
    "PARAM_BUILD_ORIENTATION",
)


def run_geometry_tool(
    mesh_input: str | Path | trimesh.Trimesh,
    *,
    nozzle_diameter_mm: float = 0.4,
    overhang_angle_deg: float = 45.0,
) -> GeometryAnalysisReport:
    """Analyze an STL file or in-memory Trimesh using Module 1."""
    return analyze_stl(
        mesh_input,
        nozzle_diameter_mm=nozzle_diameter_mm,
        overhang_angle_deg=overhang_angle_deg,
    )


def run_kg_context_tool(
    graph: nx.MultiDiGraph,
    material: str,
) -> tuple[dict[str, Any], list[KGTraceItem]]:
    """Retrieve material profile, defects, rules, and influences from Module 2."""
    mat_info = get_material_info(graph, material)
    defects = get_material_defects(graph, material)
    rules = get_applicable_rules(graph, material=material, include_geometry_rules=True)

    traces: list[KGTraceItem] = []
    defect_summaries: list[dict[str, Any]] = []
    for defect in defects:
        d_id = defect["id"]
        mits = [m["name"] for m in get_mitigations(graph, d_id)]
        defect_summaries.append({"name": defect["name"], "mitigated_by": mits})
        traces.append(
            KGTraceItem(
                source=mat_info["id"],
                relation="SUSCEPTIBLE_TO",
                target=d_id,
                note=defect.get("mechanism", ""),
            )
        )

    for rule in rules:
        if rule.get("category") not in {"overhang", "min_wall", "discretization"}:
            traces.append(
                KGTraceItem(
                    source=mat_info["id"],
                    relation="REQUIRES",
                    target=rule["id"],
                    note=rule.get("condition", ""),
                )
            )

    influences: list[dict[str, str]] = []
    for p_id in _PARAM_NODES:
        if p_id not in graph:
            continue
        p_name = str(graph.nodes[p_id].get("name", p_id))
        for inf in get_parameter_influences(graph, p_id):
            edge = inf.get("edge", {})
            influences.append(
                {
                    "parameter": p_name,
                    "property": str(inf.get("name", inf["id"])),
                    "direction": str(edge.get("direction", "unknown")),
                    "note": str(edge.get("note", "")),
                }
            )
            traces.append(
                KGTraceItem(
                    source=p_id,
                    relation="INFLUENCES",
                    target=inf["id"],
                    note=str(edge.get("note", "")),
                )
            )

    context = {
        "material_profile": mat_info,
        "defects": defect_summaries,
        "rules": [
            {
                "id": r["id"],
                "severity": r["severity"],
                "condition": r["condition"],
            }
            for r in rules
        ],
        "parameter_influences": influences,
    }
    return context, traces


def run_kg_validation_tool(
    graph: nx.MultiDiGraph,
    profile: RecommendedPrintProfile,
    *,
    geom_report: GeometryAnalysisReport | None = None,
    strict_chamber: bool = True,
    printer_max_flow_mm3s: float | None = None,
) -> RuleEvaluationReport:
    """Validate a candidate print profile against DfAM KG and geometry metrics."""
    overhang_area = 0.0
    wall_mm: float | None = None
    if geom_report is not None:
        by_label = {o.label: o for o in geom_report.orientation_ranking}
        chosen = by_label.get(profile.build_orientation, geom_report.recommended_orientation)
        overhang_area = chosen.overhang_area_mm2
        wall_mm = geom_report.wall_thickness.characteristic_wall_mm

    return evaluate_design_rules(
        graph,
        material=profile.material,
        nozzle_temp_c=profile.nozzle_temp_c,
        bed_temp_c=profile.bed_temp_c,
        chamber_type=profile.chamber_type,
        strict_chamber=strict_chamber,
        overhang_area_mm2=overhang_area,
        supports_enabled=profile.supports_enabled,
        wall_thickness_mm=wall_mm,
        nozzle_diameter_mm=profile.nozzle_diameter_mm,
        layer_height_mm=profile.layer_height_mm,
        print_speed_mms=profile.print_speed_mms,
        extrusion_width_mm=profile.extrusion_width_mm,
        printer_max_flow_mm3s=printer_max_flow_mm3s,
    )


def run_piml_tool(
    bundle: dict[str, Any],
    graph: nx.MultiDiGraph,
    profile: RecommendedPrintProfile,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run PIML + SHAP surrogate inference for a candidate print profile."""
    mat_info = get_material_info(graph, profile.material)
    row_input = {
        "material": mat_info["name"],
        "chamber_type": profile.chamber_type,
        "infill_pattern": profile.infill_pattern,
        "build_orientation": profile.build_orientation,
        "layer_height_mm": profile.layer_height_mm,
        "nozzle_diameter_mm": profile.nozzle_diameter_mm,
        "extrusion_width_mm": profile.extrusion_width_mm,
        "print_speed_mms": profile.print_speed_mms,
        "nozzle_temp_c": profile.nozzle_temp_c,
        "glass_transition_c": mat_info["tg_c"],
        "reference_temp_c": mat_info["t_ref_c"],
        "infill_density_pct": profile.infill_density_pct,
        "raster_angle_deg": profile.raster_angle_deg,
    }
    return predict_with_shap(bundle, row_input, top_k=top_k)


def resolve_chamber_constraint(
    requested: Literal["open", "closed", "unknown"],
    requires_closed: bool,
) -> str:
    """Summarize chamber guidance string for prompts."""
    if requested != "unknown":
        return requested
    return "closed (recommended for this polymer)" if requires_closed else "open"
