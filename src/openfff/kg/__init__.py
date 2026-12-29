"""Module 2: DfAM Knowledge Graph and deterministic rule validator."""

from openfff.kg.dfam_graph import (
    DEFAULT_SEED_GRAPH_PATH,
    RuleEvaluationReport,
    RuleViolation,
    build_dfam_graph,
    evaluate_design_rules,
    get_applicable_rules,
    get_material_defects,
    get_material_info,
    get_mitigations,
    get_nodes_by_type,
    get_parameter_influences,
    get_related_nodes,
    load_graph_json,
    save_graph_json,
)

__all__ = [
    "DEFAULT_SEED_GRAPH_PATH",
    "RuleEvaluationReport",
    "RuleViolation",
    "build_dfam_graph",
    "evaluate_design_rules",
    "get_applicable_rules",
    "get_material_defects",
    "get_material_info",
    "get_mitigations",
    "get_nodes_by_type",
    "get_parameter_influences",
    "get_related_nodes",
    "load_graph_json",
    "save_graph_json",
]
