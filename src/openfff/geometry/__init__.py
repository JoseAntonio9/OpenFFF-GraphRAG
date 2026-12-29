"""Module 1: Deterministic STL geometry analyzer for FFF/FDM."""

from openfff.geometry.stl_analyzer import (
    CANDIDATE_ORIENTATIONS,
    GeometryAnalysisReport,
    OrientationMetrics,
    WallThicknessReport,
    analyze_stl,
    estimate_wall_thickness,
    evaluate_orientation,
    load_mesh,
    moller_trumbore_nearest_hits,
    rank_orientations,
)

__all__ = [
    "CANDIDATE_ORIENTATIONS",
    "GeometryAnalysisReport",
    "OrientationMetrics",
    "WallThicknessReport",
    "analyze_stl",
    "estimate_wall_thickness",
    "evaluate_orientation",
    "load_mesh",
    "moller_trumbore_nearest_hits",
    "rank_orientations",
]
