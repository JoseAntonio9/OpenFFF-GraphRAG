"""DfAM Knowledge Graph builder, query helpers, and deterministic rule validator.

Implements Module 2 of the OpenFFF-GraphRAG working paper:
- Directed attributed multigraph G = (V, E) in NetworkX.
- Node types: Material, Parameter, DfAMRule, Defect, Property.
- Edge relations: SUSCEPTIBLE_TO, REQUIRES, INFLUENCES, MITIGATED_BY.
- Serializable to ``data/knowledge_graph/fff_dfam_seed.json``.
- Deterministic rule validator ``evaluate_design_rules`` for downstream VDR scoring
  in FFF-Bench.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel, Field

from openfff.piml.schema import POLYMER_THERMAL_PRIORS, normalize_material_name

NodeType = Literal["Material", "Parameter", "DfAMRule", "Defect", "Property"]
EdgeRelation = Literal["SUSCEPTIBLE_TO", "REQUIRES", "INFLUENCES", "MITIGATED_BY"]

DEFAULT_SEED_GRAPH_PATH = Path("data/knowledge_graph/fff_dfam_seed.json")

# Material printability priors aligned with openfff.piml.schema.POLYMER_THERMAL_PRIORS.
_MATERIAL_SPECS: dict[str, dict[str, Any]] = {
    "PLA": {
        "tm_c": 175.0,
        "nozzle_temp_min_c": 190.0,
        "nozzle_temp_max_c": 220.0,
        "bed_temp_min_c": 45.0,
        "bed_temp_max_c": 65.0,
        "density_g_cm3": 1.24,
        "requires_closed_chamber": False,
        "hygroscopic": False,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 15.0,
        "defects": ["DEF_OVERHANG_DROOP", "DEF_UNDEREXTRUSION", "DEF_ANISOTROPY_Z"],
    },
    "PLA+": {
        "tm_c": 178.0,
        "nozzle_temp_min_c": 195.0,
        "nozzle_temp_max_c": 230.0,
        "bed_temp_min_c": 50.0,
        "bed_temp_max_c": 70.0,
        "density_g_cm3": 1.25,
        "requires_closed_chamber": False,
        "hygroscopic": False,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 15.0,
        "defects": ["DEF_OVERHANG_DROOP", "DEF_UNDEREXTRUSION", "DEF_ANISOTROPY_Z"],
    },
    "PLA-CF": {
        "tm_c": 178.0,
        "nozzle_temp_min_c": 200.0,
        "nozzle_temp_max_c": 235.0,
        "bed_temp_min_c": 50.0,
        "bed_temp_max_c": 70.0,
        "density_g_cm3": 1.29,
        "requires_closed_chamber": False,
        "hygroscopic": False,
        "requires_hardened_nozzle": True,
        "material_max_flow_mm3s": 12.0,
        "defects": ["DEF_UNDEREXTRUSION", "DEF_DELAMINATION", "DEF_ANISOTROPY_Z"],
    },
    "PLA-PHOSPHOR": {
        "tm_c": 175.0,
        "nozzle_temp_min_c": 190.0,
        "nozzle_temp_max_c": 225.0,
        "bed_temp_min_c": 45.0,
        "bed_temp_max_c": 65.0,
        "density_g_cm3": 1.27,
        "requires_closed_chamber": False,
        "hygroscopic": False,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 12.0,
        "defects": ["DEF_OVERHANG_DROOP", "DEF_UNDEREXTRUSION"],
    },
    "PLA-TRANSPARENT": {
        "tm_c": 175.0,
        "nozzle_temp_min_c": 190.0,
        "nozzle_temp_max_c": 225.0,
        "bed_temp_min_c": 45.0,
        "bed_temp_max_c": 65.0,
        "density_g_cm3": 1.24,
        "requires_closed_chamber": False,
        "hygroscopic": False,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 12.0,
        "defects": ["DEF_OVERHANG_DROOP", "DEF_UNDEREXTRUSION", "DEF_DELAMINATION"],
    },
    "PETG": {
        "tm_c": 230.0,
        "nozzle_temp_min_c": 220.0,
        "nozzle_temp_max_c": 260.0,
        "bed_temp_min_c": 70.0,
        "bed_temp_max_c": 90.0,
        "density_g_cm3": 1.27,
        "requires_closed_chamber": False,
        "hygroscopic": True,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 12.0,
        "defects": ["DEF_STRINGING", "DEF_OVERHANG_DROOP", "DEF_ANISOTROPY_Z"],
    },
    "RPET": {
        "tm_c": 235.0,
        "nozzle_temp_min_c": 225.0,
        "nozzle_temp_max_c": 265.0,
        "bed_temp_min_c": 70.0,
        "bed_temp_max_c": 95.0,
        "density_g_cm3": 1.28,
        "requires_closed_chamber": False,
        "hygroscopic": True,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 12.0,
        "defects": ["DEF_STRINGING", "DEF_WARPING", "DEF_ANISOTROPY_Z"],
    },
    "ABS": {
        "tm_c": 230.0,
        "nozzle_temp_min_c": 230.0,
        "nozzle_temp_max_c": 270.0,
        "bed_temp_min_c": 95.0,
        "bed_temp_max_c": 115.0,
        "density_g_cm3": 1.04,
        "requires_closed_chamber": True,
        "hygroscopic": True,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 14.0,
        "defects": ["DEF_WARPING", "DEF_DELAMINATION", "DEF_ANISOTROPY_Z"],
    },
    "PP": {
        "tm_c": 165.0,
        "nozzle_temp_min_c": 215.0,
        "nozzle_temp_max_c": 260.0,
        "bed_temp_min_c": 80.0,
        "bed_temp_max_c": 110.0,
        "density_g_cm3": 0.90,
        "requires_closed_chamber": True,
        "hygroscopic": False,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 10.0,
        "defects": ["DEF_WARPING", "DEF_BED_DETACHMENT", "DEF_ANISOTROPY_Z"],
    },
    "TPU": {
        "tm_c": 205.0,
        "nozzle_temp_min_c": 210.0,
        "nozzle_temp_max_c": 240.0,
        "bed_temp_min_c": 30.0,
        "bed_temp_max_c": 60.0,
        "density_g_cm3": 1.21,
        "requires_closed_chamber": False,
        "hygroscopic": True,
        "requires_hardened_nozzle": False,
        "material_max_flow_mm3s": 4.5,
        "defects": ["DEF_STRINGING", "DEF_UNDEREXTRUSION", "DEF_OVERHANG_DROOP"],
    },
}

_PARAMETERS: list[dict[str, Any]] = [
    {
        "id": "PARAM_LAYER_HEIGHT",
        "name": "layer_height_mm",
        "unit": "mm",
        "min_val": 0.08,
        "max_val": 0.36,
    },
    {
        "id": "PARAM_PRINT_SPEED",
        "name": "print_speed_mms",
        "unit": "mm/s",
        "min_val": 15.0,
        "max_val": 250.0,
    },
    {
        "id": "PARAM_NOZZLE_TEMP",
        "name": "nozzle_temp_c",
        "unit": "C",
        "min_val": 180.0,
        "max_val": 300.0,
    },
    {
        "id": "PARAM_BED_TEMP",
        "name": "bed_temp_c",
        "unit": "C",
        "min_val": 0.0,
        "max_val": 120.0,
    },
    {
        "id": "PARAM_CHAMBER_TYPE",
        "name": "chamber_type",
        "unit": "categorical",
        "values": ["open", "closed"],
    },
    {
        "id": "PARAM_INFILL_DENSITY",
        "name": "infill_density_pct",
        "unit": "%",
        "min_val": 0.0,
        "max_val": 100.0,
    },
    {
        "id": "PARAM_RASTER_ANGLE",
        "name": "raster_angle_deg",
        "unit": "deg",
        "min_val": -90.0,
        "max_val": 90.0,
    },
    {
        "id": "PARAM_SUPPORTS_ENABLED",
        "name": "supports_enabled",
        "unit": "bool",
    },
    {
        "id": "PARAM_NOZZLE_DIAMETER",
        "name": "nozzle_diameter_mm",
        "unit": "mm",
        "min_val": 0.2,
        "max_val": 1.0,
    },
    {
        "id": "PARAM_BUILD_ORIENTATION",
        "name": "build_orientation",
        "unit": "categorical",
        "values": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
    },
]

_PROPERTIES: list[dict[str, Any]] = [
    {"id": "PROP_UTS", "name": "UTS", "unit": "MPa", "goal": "max"},
    {"id": "PROP_MODULUS", "name": "Elastic_Modulus", "unit": "MPa", "goal": "max"},
    {"id": "PROP_ROUGHNESS", "name": "Roughness_Ra", "unit": "um", "goal": "min"},
    {"id": "PROP_SHORE", "name": "Shore_Hardness", "unit": "Shore", "goal": "max"},
]

_DEFECTS: list[dict[str, Any]] = [
    {
        "id": "DEF_WARPING",
        "name": "Warping",
        "mechanism": "Residual thermal shrinkage stress above ambient cooling gradient.",
    },
    {
        "id": "DEF_DELAMINATION",
        "name": "Delamination",
        "mechanism": "Insufficient interlayer polymer diffusion due to rapid cooling.",
    },
    {
        "id": "DEF_UNDEREXTRUSION",
        "name": "Underextrusion",
        "mechanism": "Volumetric flow demand exceeds hotend melt capacity.",
    },
    {
        "id": "DEF_ANISOTROPY_Z",
        "name": "Anisotropy_Z",
        "mechanism": "Weak interlayer bond strength relative to continuous raster filaments.",
    },
    {
        "id": "DEF_OVERHANG_DROOP",
        "name": "Overhang_Droop",
        "mechanism": "Insufficient substrate support on downward-facing slopes > 45 deg.",
    },
    {
        "id": "DEF_STRINGING",
        "name": "Stringing",
        "mechanism": "Low melt viscosity or elastic oozing during travel moves.",
    },
    {
        "id": "DEF_BED_DETACHMENT",
        "name": "Bed_Detachment",
        "mechanism": "Low interfacial adhesion between first layer and build plate.",
    },
]

_RULES: list[dict[str, Any]] = [
    {
        "id": "RULE_NOZZLE_TEMP_WINDOW",
        "name": "Nozzle_Temp_Window",
        "category": "thermal",
        "severity": "error",
        "condition": "T_nozzle_min <= T_nozzle <= T_nozzle_max",
        "source": "OpenFFF polymer thermal priors & material datasheets",
        "mitigated_by": ["PARAM_NOZZLE_TEMP"],
    },
    {
        "id": "RULE_BED_TEMP_WINDOW",
        "name": "Bed_Temp_Window",
        "category": "thermal",
        "severity": "error",
        "condition": "T_bed_min <= T_bed <= T_bed_max",
        "source": "OpenFFF polymer thermal priors & material datasheets",
        "mitigated_by": ["PARAM_BED_TEMP"],
    },
    {
        "id": "RULE_CLOSED_CHAMBER",
        "name": "Closed_Chamber_Required",
        "category": "chamber",
        "severity": "error",
        "condition": "chamber_type == 'closed' when material.requires_closed_chamber",
        "source": "Wang et al. (2020) thermal distortion controls; Aktepe & Ergun (2026)",
        "mitigated_by": ["PARAM_CHAMBER_TYPE", "PARAM_BED_TEMP"],
    },
    {
        "id": "RULE_OVERHANG_45DEG",
        "name": "Overhang_45deg",
        "category": "overhang",
        "severity": "error",
        "condition": "supports_enabled == True when overhang_area_mm2 > 0 (angle > 45 deg)",
        "source": "Liu et al. (2018)",
        "mitigated_by": ["PARAM_BUILD_ORIENTATION", "PARAM_SUPPORTS_ENABLED"],
    },
    {
        "id": "RULE_MIN_WALL_2X_NOZZLE",
        "name": "Min_Wall_2xNozzle",
        "category": "min_wall",
        "severity": "error",
        "condition": "t_wall >= 2 * d_n",
        "source": "Liu et al. (2018)",
        "mitigated_by": ["PARAM_NOZZLE_DIAMETER"],
    },
    {
        "id": "RULE_BEAD_DISCRETIZATION",
        "name": "Bead_Width_Discretization",
        "category": "discretization",
        "severity": "warning",
        "condition": "r_bead = |t_wall / d_n - round(t_wall / d_n)| <= threshold",
        "source": "Liu et al. (2018)",
        "mitigated_by": ["PARAM_NOZZLE_DIAMETER"],
    },
    {
        "id": "RULE_VOLUMETRIC_FLOW_MAX",
        "name": "Max_Volumetric_Flow_Q",
        "category": "volumetric_flow",
        "severity": "error",
        "condition": "Q = v * w * h <= min(material_max_flow_mm3s, printer_max_flow_mm3s)",
        "source": "OpenFFF PIML physical formulation (Section 3.3)",
        "mitigated_by": ["PARAM_PRINT_SPEED", "PARAM_LAYER_HEIGHT", "PARAM_NOZZLE_TEMP"],
    },
    {
        "id": "RULE_HYGROSCOPIC_DRYING",
        "name": "Hygroscopic_Filament_Drying",
        "category": "material_handling",
        "severity": "warning",
        "condition": "Dry filament prior to printing when material.hygroscopic is True",
        "source": "FFF polymer moisture sensitivity guidelines (PETG/RPET/ABS/TPU)",
        "mitigated_by": ["PARAM_NOZZLE_TEMP"],
    },
    {
        "id": "RULE_HARDENED_NOZZLE",
        "name": "Hardened_Nozzle_Recommended",
        "category": "tooling",
        "severity": "warning",
        "condition": "Use hardened steel nozzle when material.requires_hardened_nozzle is True",
        "source": "Abrasive composite filament guidelines (PLA-CF)",
        "mitigated_by": ["PARAM_NOZZLE_DIAMETER"],
    },
]

_INFLUENCES: list[tuple[str, str, dict[str, Any]]] = [
    (
        "PARAM_LAYER_HEIGHT",
        "PROP_ROUGHNESS",
        {"direction": "positive", "note": "Thicker layers raise Ra."},
    ),
    (
        "PARAM_LAYER_HEIGHT",
        "PROP_UTS",
        {"direction": "negative", "note": "Coarser layers reduce interlayer area."},
    ),
    (
        "PARAM_INFILL_DENSITY",
        "PROP_UTS",
        {"direction": "positive", "note": "Higher infill increases load-bearing section."},
    ),
    (
        "PARAM_INFILL_DENSITY",
        "PROP_MODULUS",
        {"direction": "positive", "note": "Higher infill increases stiffness."},
    ),
    (
        "PARAM_PRINT_SPEED",
        "PROP_UTS",
        {"direction": "negative", "note": "Excess speed lowers thermal residence time."},
    ),
    (
        "PARAM_NOZZLE_TEMP",
        "PROP_UTS",
        {"direction": "positive", "note": "Higher melt temp aids diffusion within window."},
    ),
    (
        "PARAM_RASTER_ANGLE",
        "PROP_UTS",
        {
            "direction": "nonmonotonic",
            "note": "Follows cos^2(alpha) orthotropic projection.",
        },
    ),
    (
        "PARAM_BUILD_ORIENTATION",
        "PROP_UTS",
        {"direction": "strong", "note": "Load perpendicular to Z maximizes strength."},
    ),
]

_DEFECT_MITIGATIONS: list[tuple[str, str]] = [
    ("DEF_WARPING", "PARAM_CHAMBER_TYPE"),
    ("DEF_WARPING", "PARAM_BED_TEMP"),
    ("DEF_DELAMINATION", "PARAM_CHAMBER_TYPE"),
    ("DEF_DELAMINATION", "PARAM_NOZZLE_TEMP"),
    ("DEF_DELAMINATION", "PARAM_LAYER_HEIGHT"),
    ("DEF_UNDEREXTRUSION", "PARAM_PRINT_SPEED"),
    ("DEF_UNDEREXTRUSION", "PARAM_NOZZLE_TEMP"),
    ("DEF_ANISOTROPY_Z", "PARAM_BUILD_ORIENTATION"),
    ("DEF_ANISOTROPY_Z", "PARAM_RASTER_ANGLE"),
    ("DEF_OVERHANG_DROOP", "PARAM_BUILD_ORIENTATION"),
    ("DEF_OVERHANG_DROOP", "PARAM_SUPPORTS_ENABLED"),
    ("DEF_STRINGING", "PARAM_NOZZLE_TEMP"),
    ("DEF_BED_DETACHMENT", "PARAM_BED_TEMP"),
]


class RuleViolation(BaseModel):
    """Single traceable rule violation emitted by ``evaluate_design_rules``."""

    rule_id: str
    category: Literal[
        "thermal",
        "chamber",
        "overhang",
        "min_wall",
        "discretization",
        "volumetric_flow",
        "material_handling",
        "tooling",
    ]
    severity: Literal["error", "warning"]
    message: str
    source_citation: str
    observed_value: float | str | bool | None = None
    limit_value: float | str | bool | None = None
    mitigations: list[str] = Field(default_factory=list)


class RuleEvaluationReport(BaseModel):
    """Structured result of DfAM rule evaluation (reusable for FFF-Bench VDR)."""

    material: str
    passed: bool
    violations: list[RuleViolation] = Field(default_factory=list)
    volumetric_flow_mm3s: float | None = None
    bead_discretization_residual: float | None = None


def _material_node_id(material: str) -> str:
    return f"MAT_{normalize_material_name(material)}"


def build_dfam_graph() -> nx.MultiDiGraph:
    """Build the seed FFF DfAM Knowledge Graph G = (V, E)."""
    g = nx.MultiDiGraph(name="OpenFFF-DfAM-KG", version="0.1.0")

    for param in _PARAMETERS:
        node_id = param["id"]
        attrs = {k: v for k, v in param.items() if k != "id"}
        g.add_node(node_id, node_type="Parameter", **attrs)

    for prop in _PROPERTIES:
        node_id = prop["id"]
        attrs = {k: v for k, v in prop.items() if k != "id"}
        g.add_node(node_id, node_type="Property", **attrs)

    for defect in _DEFECTS:
        node_id = defect["id"]
        attrs = {k: v for k, v in defect.items() if k != "id"}
        g.add_node(node_id, node_type="Defect", **attrs)

    for rule in _RULES:
        node_id = rule["id"]
        mitigated_by = rule.get("mitigated_by", [])
        attrs = {k: v for k, v in rule.items() if k not in {"id", "mitigated_by"}}
        g.add_node(node_id, node_type="DfAMRule", **attrs)
        for target_id in mitigated_by:
            g.add_edge(node_id, target_id, relation="MITIGATED_BY")

    for mat_name, thermal in POLYMER_THERMAL_PRIORS.items():
        spec = _MATERIAL_SPECS[mat_name]
        mat_id = _material_node_id(mat_name)
        g.add_node(
            mat_id,
            node_type="Material",
            name=mat_name,
            tg_c=thermal["tg_c"],
            t_ref_c=thermal["t_ref_c"],
            tm_c=spec["tm_c"],
            nozzle_temp_min_c=spec["nozzle_temp_min_c"],
            nozzle_temp_max_c=spec["nozzle_temp_max_c"],
            bed_temp_min_c=spec["bed_temp_min_c"],
            bed_temp_max_c=spec["bed_temp_max_c"],
            density_g_cm3=spec["density_g_cm3"],
            requires_closed_chamber=spec["requires_closed_chamber"],
            hygroscopic=spec["hygroscopic"],
            requires_hardened_nozzle=spec["requires_hardened_nozzle"],
            material_max_flow_mm3s=spec["material_max_flow_mm3s"],
        )
        for defect_id in spec["defects"]:
            g.add_edge(mat_id, defect_id, relation="SUSCEPTIBLE_TO")

        g.add_edge(mat_id, "RULE_NOZZLE_TEMP_WINDOW", relation="REQUIRES")
        g.add_edge(mat_id, "RULE_BED_TEMP_WINDOW", relation="REQUIRES")
        g.add_edge(mat_id, "RULE_VOLUMETRIC_FLOW_MAX", relation="REQUIRES")
        if spec["requires_closed_chamber"]:
            g.add_edge(mat_id, "RULE_CLOSED_CHAMBER", relation="REQUIRES")
        if spec["hygroscopic"]:
            g.add_edge(mat_id, "RULE_HYGROSCOPIC_DRYING", relation="REQUIRES")
        if spec["requires_hardened_nozzle"]:
            g.add_edge(mat_id, "RULE_HARDENED_NOZZLE", relation="REQUIRES")

    for src, dst, attrs in _INFLUENCES:
        g.add_edge(src, dst, relation="INFLUENCES", **attrs)

    for defect_id, param_id in _DEFECT_MITIGATIONS:
        g.add_edge(defect_id, param_id, relation="MITIGATED_BY")

    return g


def save_graph_json(graph: nx.MultiDiGraph, path: Path = DEFAULT_SEED_GRAPH_PATH) -> Path:
    """Serialize the DfAM MultiDiGraph to node-link JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = nx.node_link_data(graph, edges="links")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_graph_json(path: Path = DEFAULT_SEED_GRAPH_PATH) -> nx.MultiDiGraph:
    """Deserialize a DfAM MultiDiGraph from node-link JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = nx.node_link_graph(payload, directed=True, multigraph=True, edges="links")
    return graph


def get_material_info(graph: nx.MultiDiGraph, material: str) -> dict[str, Any]:
    """Return node attributes for a normalized material name."""
    mat_id = _material_node_id(material)
    if mat_id not in graph:
        raise KeyError(f"Unknown material in DfAM graph: {material!r}")
    return {"id": mat_id, **dict(graph.nodes[mat_id])}


def get_nodes_by_type(graph: nx.MultiDiGraph, node_type: NodeType) -> list[dict[str, Any]]:
    """Return all nodes matching the given ontology type."""
    return [
        {"id": node_id, **dict(attrs)}
        for node_id, attrs in graph.nodes(data=True)
        if attrs.get("node_type") == node_type
    ]


def get_related_nodes(
    graph: nx.MultiDiGraph,
    node_id: str,
    relation: EdgeRelation,
) -> list[dict[str, Any]]:
    """Return target nodes reachable from ``node_id`` via a single edge of ``relation``."""
    if node_id not in graph:
        raise KeyError(f"Node not found in DfAM graph: {node_id!r}")
    results: list[dict[str, Any]] = []
    for _, dst, data in graph.out_edges(node_id, data=True):
        if data.get("relation") == relation:
            edge_meta = {k: v for k, v in data.items() if k != "relation"}
            entry: dict[str, Any] = {"id": dst, **dict(graph.nodes[dst])}
            if edge_meta:
                entry["edge"] = edge_meta
            results.append(entry)
    return results


def get_material_defects(graph: nx.MultiDiGraph, material: str) -> list[dict[str, Any]]:
    """Return all defects connected to ``material`` via SUSCEPTIBLE_TO."""
    return get_related_nodes(graph, _material_node_id(material), "SUSCEPTIBLE_TO")


def get_mitigations(graph: nx.MultiDiGraph, node_id: str) -> list[dict[str, Any]]:
    """Return corrective parameters connected to a rule or defect via MITIGATED_BY."""
    return get_related_nodes(graph, node_id, "MITIGATED_BY")


def get_parameter_influences(graph: nx.MultiDiGraph, parameter_id: str) -> list[dict[str, Any]]:
    """Return properties influenced by a process parameter via INFLUENCES."""
    return get_related_nodes(graph, parameter_id, "INFLUENCES")


def get_applicable_rules(
    graph: nx.MultiDiGraph,
    *,
    material: str | None = None,
    include_geometry_rules: bool = True,
) -> list[dict[str, Any]]:
    """Return DfAMRule nodes applicable to a material and optional geometry checks."""
    rules: dict[str, dict[str, Any]] = {}
    if material is not None:
        for rule in get_related_nodes(graph, _material_node_id(material), "REQUIRES"):
            rules[rule["id"]] = rule
    if include_geometry_rules:
        for rule in get_nodes_by_type(graph, "DfAMRule"):
            if rule.get("category") in {"overhang", "min_wall", "discretization"}:
                rules[rule["id"]] = rule
    return list(rules.values())


def _rule_violation(
    graph: nx.MultiDiGraph,
    rule_id: str,
    message: str,
    *,
    observed_value: float | str | bool | None = None,
    limit_value: float | str | bool | None = None,
    severity_override: Literal["error", "warning"] | None = None,
) -> RuleViolation:
    node = graph.nodes[rule_id]
    mitigations = [m["name"] for m in get_mitigations(graph, rule_id)]
    return RuleViolation(
        rule_id=rule_id,
        category=node["category"],
        severity=severity_override or node["severity"],
        message=message,
        source_citation=node["source"],
        observed_value=observed_value,
        limit_value=limit_value,
        mitigations=mitigations,
    )


def evaluate_design_rules(
    graph: nx.MultiDiGraph,
    *,
    material: str,
    nozzle_temp_c: float | None = None,
    bed_temp_c: float | None = None,
    chamber_type: Literal["open", "closed", "unknown"] = "unknown",
    strict_chamber: bool = False,
    overhang_area_mm2: float = 0.0,
    supports_enabled: bool = False,
    wall_thickness_mm: float | None = None,
    nozzle_diameter_mm: float = 0.4,
    layer_height_mm: float | None = None,
    print_speed_mms: float | None = None,
    extrusion_width_mm: float | None = None,
    r_bead_threshold: float = 0.25,
    printer_max_flow_mm3s: float | None = None,
) -> RuleEvaluationReport:
    """Validate process parameters and geometry metrics against the DfAM Knowledge Graph.

    Returns a structured ``RuleEvaluationReport``. ``passed`` is ``False`` whenever at least
    one violation with ``severity == 'error'`` is triggered (directly usable for VDR in
    FFF-Bench).

    Parameters
    ----------
    strict_chamber:
        When ``True`` (recommended when scoring LLM outputs in FFF-Bench), leaving
        ``chamber_type='unknown'`` for materials requiring an enclosure (ABS, PP) counts
        as an ``error`` instead of a ``warning``.
    printer_max_flow_mm3s:
        Optional hotend volumetric flow ceiling. When provided, the effective limit is
        ``min(material_max_flow_mm3s, printer_max_flow_mm3s)``.
    """
    mat = get_material_info(graph, material)
    violations: list[RuleViolation] = []

    # 1. Nozzle temperature window
    if nozzle_temp_c is not None:
        t_min = float(mat["nozzle_temp_min_c"])
        t_max = float(mat["nozzle_temp_max_c"])
        if not (t_min <= nozzle_temp_c <= t_max):
            violations.append(
                _rule_violation(
                    graph,
                    "RULE_NOZZLE_TEMP_WINDOW",
                    (
                        f"Nozzle temperature {nozzle_temp_c:.1f} C is outside {mat['name']} "
                        f"window [{t_min:.1f}, {t_max:.1f}] C."
                    ),
                    observed_value=nozzle_temp_c,
                    limit_value=f"[{t_min:.1f}, {t_max:.1f}]",
                )
            )

    # 2. Bed temperature window
    if bed_temp_c is not None:
        b_min = float(mat["bed_temp_min_c"])
        b_max = float(mat["bed_temp_max_c"])
        if not (b_min <= bed_temp_c <= b_max):
            violations.append(
                _rule_violation(
                    graph,
                    "RULE_BED_TEMP_WINDOW",
                    (
                        f"Bed temperature {bed_temp_c:.1f} C is outside {mat['name']} "
                        f"window [{b_min:.1f}, {b_max:.1f}] C."
                    ),
                    observed_value=bed_temp_c,
                    limit_value=f"[{b_min:.1f}, {b_max:.1f}]",
                )
            )

    # 3. Closed chamber requirement
    if bool(mat["requires_closed_chamber"]):
        if chamber_type == "open":
            violations.append(
                _rule_violation(
                    graph,
                    "RULE_CLOSED_CHAMBER",
                    f"{mat['name']} requires a closed chamber to prevent warping/delamination.",
                    observed_value=chamber_type,
                    limit_value="closed",
                    severity_override="error",
                )
            )
        elif chamber_type == "unknown":
            violations.append(
                _rule_violation(
                    graph,
                    "RULE_CLOSED_CHAMBER",
                    (
                        f"{mat['name']} requires a closed chamber, but chamber_type is 'unknown'."
                    ),
                    observed_value=chamber_type,
                    limit_value="closed",
                    severity_override="error" if strict_chamber else "warning",
                )
            )

    # 4. Critical overhangs (> 45 deg) without supports
    if overhang_area_mm2 > 0.0 and not supports_enabled:
        violations.append(
            _rule_violation(
                graph,
                "RULE_OVERHANG_45DEG",
                (
                    f"Critical overhang area ({overhang_area_mm2:.2f} mm^2) detected without "
                    "supports enabled."
                ),
                observed_value=round(overhang_area_mm2, 4),
                limit_value=0.0,
            )
        )

    # 5. Minimum wall thickness and bead-width discretization residual
    bead_residual: float | None = None
    if wall_thickness_mm is not None:
        if nozzle_diameter_mm <= 0.0:
            raise ValueError("nozzle_diameter_mm must be strictly positive.")
        min_wall = 2.0 * nozzle_diameter_mm
        if wall_thickness_mm < min_wall:
            violations.append(
                _rule_violation(
                    graph,
                    "RULE_MIN_WALL_2X_NOZZLE",
                    (
                        f"Wall thickness {wall_thickness_mm:.3f} mm is below minimum "
                        f"2x nozzle diameter ({min_wall:.3f} mm)."
                    ),
                    observed_value=round(wall_thickness_mm, 4),
                    limit_value=round(min_wall, 4),
                )
            )
        ratio = wall_thickness_mm / nozzle_diameter_mm
        bead_residual = min(0.5, abs(ratio - round(ratio)))
        if bead_residual > r_bead_threshold:
            violations.append(
                _rule_violation(
                    graph,
                    "RULE_BEAD_DISCRETIZATION",
                    (
                        f"Bead discretization residual r_bead={bead_residual:.3f} exceeds "
                        f"{r_bead_threshold:.2f} for t_wall={wall_thickness_mm:.3f} mm and "
                        f"d_n={nozzle_diameter_mm:.3f} mm. Consider adjusting extrusion_width_mm "
                        f"within [{0.9 * nozzle_diameter_mm:.2f}, {1.25 * nozzle_diameter_mm:.2f}] "
                        "mm or selecting another nozzle diameter."
                    ),
                    observed_value=round(bead_residual, 4),
                    limit_value=r_bead_threshold,
                )
            )

    # 6. Volumetric flow rate limit Q = v * w * h <= min(material_q_max, printer_q_max)
    q_val: float | None = None
    if layer_height_mm is not None and print_speed_mms is not None:
        width = extrusion_width_mm if extrusion_width_mm is not None else nozzle_diameter_mm
        q_val = float(print_speed_mms * width * layer_height_mm)
        mat_q_limit = float(mat["material_max_flow_mm3s"])
        if printer_max_flow_mm3s is not None:
            if printer_max_flow_mm3s <= 0.0:
                raise ValueError("printer_max_flow_mm3s must be strictly positive.")
            q_limit = min(mat_q_limit, float(printer_max_flow_mm3s))
        else:
            q_limit = mat_q_limit
        if q_val > q_limit:
            violations.append(
                _rule_violation(
                    graph,
                    "RULE_VOLUMETRIC_FLOW_MAX",
                    (
                        f"Volumetric flow Q={q_val:.2f} mm^3/s exceeds effective limit "
                        f"Q_max_eff={q_limit:.2f} mm^3/s for {mat['name']}."
                    ),
                    observed_value=round(q_val, 4),
                    limit_value=round(q_limit, 4),
                )
            )

    # 7. Material handling & tooling advisories (warnings only, do not affect passed/VDR)
    if bool(mat.get("hygroscopic")):
        violations.append(
            _rule_violation(
                graph,
                "RULE_HYGROSCOPIC_DRYING",
                f"{mat['name']} is hygroscopic; dry filament before printing to prevent defects.",
                observed_value=True,
                limit_value="dry_filament",
                severity_override="warning",
            )
        )
    if bool(mat.get("requires_hardened_nozzle")):
        violations.append(
            _rule_violation(
                graph,
                "RULE_HARDENED_NOZZLE",
                (
                    f"{mat['name']} is abrasive; a hardened steel nozzle is recommended "
                    "to prevent premature brass nozzle wear."
                ),
                observed_value=True,
                limit_value="hardened_nozzle",
                severity_override="warning",
            )
        )

    passed = not any(v.severity == "error" for v in violations)
    return RuleEvaluationReport(
        material=mat["name"],
        passed=passed,
        violations=violations,
        volumetric_flow_mm3s=round(q_val, 4) if q_val is not None else None,
        bead_discretization_residual=round(bead_residual, 4) if bead_residual is not None else None,
    )
