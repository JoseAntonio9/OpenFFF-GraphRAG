"""Offline unit tests for Module 1 (STL geometry analyzer) and Module 2 (DfAM KG)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from openfff.geometry.stl_analyzer import analyze_stl, estimate_wall_thickness
from openfff.kg.dfam_graph import (
    build_dfam_graph,
    evaluate_design_rules,
    get_applicable_rules,
    get_material_defects,
    get_material_info,
    get_mitigations,
    get_nodes_by_type,
    get_parameter_influences,
    load_graph_json,
    save_graph_json,
)


def _make_inverted_t_mesh() -> trimesh.Trimesh:
    """Create a watertight upright 'T' mesh (crossbar at top +Z, stem at bottom -Z).

    Dimensions:
      - Stem: 10 (X) x 40 (Y) x 20 (Z), spanning z in [0, 20].
      - Crossbar: 40 (X) x 40 (Y) x 8 (Z), spanning z in [20, 28].

    Orientation trade-offs:
      - +Z: overhang = 1200 mm^2 (two 15x40 wings), base = 400 mm^2, H = 28 mm.
      - -Z: overhang = 0 mm^2, base = 1600 mm^2 (40x40 crossbar top), H = 28 mm.
      - +/-Y: overhang = 0 mm^2, base = 520 mm^2 (T face), H = 40 mm.
      - +/-X: overhang = 800 mm^2 (stem step), base = 320 mm^2, H = 40 mm.

    Therefore build direction -Z uniquely ranks #1.
    """
    profile_xz = [
        (-5.0, 0.0),
        (5.0, 0.0),
        (5.0, 20.0),
        (20.0, 20.0),
        (20.0, 28.0),
        (-20.0, 28.0),
        (-20.0, 20.0),
        (-5.0, 20.0),
    ]
    y0, y1 = 0.0, 40.0
    verts = np.array(
        [[x, y0, z] for x, z in profile_xz] + [[x, y1, z] for x, z in profile_xz],
        dtype=np.float64,
    )
    n = len(profile_xz)
    faces: list[list[int]] = []
    # Front (y0, normal -Y) & back (y1, normal +Y) triangulation of the T profile.
    front_tris = [
        (0, 1, 2),
        (0, 2, 7),
        (7, 2, 3),
        (7, 3, 4),
        (7, 4, 5),
        (7, 5, 6),
    ]
    for a, b, c in front_tris:
        faces.append([a, b, c])
        faces.append([n + a, n + c, n + b])
    # Perimeter side walls.
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, n + i, n + j])
        faces.append([i, n + j, j])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    return mesh


def test_thin_box_wall_thickness_and_bead_discretization():
    # Thin plate: 20 x 20 x 1.0 mm -> with d_n=0.4 mm, ratio=2.5, r_bead=0.5 (max residual).
    plate = trimesh.creation.box(extents=(20.0, 20.0, 1.0))
    report = estimate_wall_thickness(plate, nozzle_diameter_mm=0.4, n_samples=256, seed=7)

    assert report.valid_ray_hits > 200
    assert report.characteristic_wall_mm is not None
    assert np.isclose(report.characteristic_wall_mm, 1.0, atol=0.05)
    assert report.bead_discretization_residual is not None
    assert np.isclose(report.bead_discretization_residual, 0.5, atol=0.05)
    assert report.discretization_warning is True
    assert report.min_wall_warning is False


def test_thin_box_exact_multiple_has_zero_discretization_warning():
    # 1.2 mm with 0.4 mm nozzle = exactly 3 beads -> r_bead ~ 0.0
    plate = trimesh.creation.box(extents=(20.0, 20.0, 1.2))
    report = estimate_wall_thickness(plate, nozzle_diameter_mm=0.4, n_samples=256, seed=7)

    assert report.characteristic_wall_mm is not None
    assert np.isclose(report.characteristic_wall_mm, 1.2, atol=0.05)
    assert report.bead_discretization_residual is not None
    assert report.bead_discretization_residual < 0.05
    assert report.discretization_warning is False


def test_inverted_t_recommends_minus_z_with_zero_overhang():
    mesh = _make_inverted_t_mesh()
    assert mesh.is_watertight
    # Volume = stem (10*40*20 = 8000) + crossbar (40*40*8 = 12800) = 20800 mm^3 (positive = outward)
    assert mesh.volume == pytest.approx(20800.0, rel=1e-4)

    report = analyze_stl(mesh, overhang_angle_deg=45.0, nozzle_diameter_mm=0.4, n_wall_samples=64)

    assert len(report.orientation_ranking) == 6
    by_label = {m.label: m for m in report.orientation_ranking}

    # Standing upright (+Z) has overhang under the two crossbar wings: 2 * (15 * 40) = 1200 mm^2
    assert by_label["+Z"].overhang_area_mm2 == pytest.approx(1200.0, abs=1e-3)
    # Inverted (-Z) rests flat on the 40x40 crossbar top with zero overhangs
    assert by_label["-Z"].overhang_area_mm2 == pytest.approx(0.0, abs=1e-6)
    assert by_label["-Z"].base_area_mm2 == pytest.approx(1600.0, abs=1e-3)
    # Among all orientations, -Z wins on 0 overhang + largest base area (1600 vs 520)
    assert report.recommended_orientation.label == "-Z"
    assert report.recommended_orientation.overhang_area_mm2 == pytest.approx(0.0, abs=1e-6)


def test_analyze_stl_from_file_path(tmp_path: Path):
    box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    stl_path = tmp_path / "cube.stl"
    box.export(stl_path)

    report = analyze_stl(stl_path, nozzle_diameter_mm=0.4, n_wall_samples=128)
    assert report.source == str(stl_path)
    assert report.is_watertight is True
    assert report.recommended_orientation.overhang_area_mm2 == pytest.approx(0.0, abs=1e-6)
    assert report.volume_mm3 == pytest.approx(1000.0, rel=1e-3)


def test_dfam_graph_ontology_serialization_and_queries(tmp_path: Path):
    g = build_dfam_graph()
    assert g.is_directed() and g.is_multigraph()

    node_types = {attrs["node_type"] for _, attrs in g.nodes(data=True)}
    assert node_types == {"Material", "Parameter", "DfAMRule", "Defect", "Property"}

    relations = {data["relation"] for _, _, data in g.edges(data=True)}
    assert relations == {"SUSCEPTIBLE_TO", "REQUIRES", "INFLUENCES", "MITIGATED_BY"}

    assert len(get_nodes_by_type(g, "Material")) == 10
    abs_info = get_material_info(g, "abs")
    assert abs_info["requires_closed_chamber"] is True

    abs_defects = {d["name"] for d in get_material_defects(g, "ABS")}
    assert "Warping" in abs_defects

    warp_mitigations = {m["name"] for m in get_mitigations(g, "DEF_WARPING")}
    assert "chamber_type" in warp_mitigations

    uts_influences = {p["id"] for p in get_parameter_influences(g, "PARAM_INFILL_DENSITY")}
    assert "PROP_UTS" in uts_influences

    abs_rules = {r["id"] for r in get_applicable_rules(g, material="ABS")}
    assert "RULE_CLOSED_CHAMBER" in abs_rules
    assert "RULE_OVERHANG_45DEG" in abs_rules

    # JSON round-trip
    out_file = save_graph_json(g, tmp_path / "dfam_seed.json")
    loaded = load_graph_json(out_file)
    assert loaded.number_of_nodes() == g.number_of_nodes()
    assert loaded.number_of_edges() == g.number_of_edges()


def test_evaluate_design_rules_detects_all_violations():
    g = build_dfam_graph()

    report = evaluate_design_rules(
        g,
        material="ABS",
        nozzle_temp_c=200.0,  # Below ABS min (230 C)
        bed_temp_c=60.0,  # Below ABS min (95 C)
        chamber_type="open",  # ABS requires closed chamber
        overhang_area_mm2=150.0,
        supports_enabled=False,
        wall_thickness_mm=0.6,  # < 2 * 0.4 = 0.8 mm AND r_bead = 0.5
        nozzle_diameter_mm=0.4,
        layer_height_mm=0.32,
        print_speed_mms=180.0,  # Q = 180 * 0.4 * 0.32 = 23.04 > 14.0 mm^3/s
    )
    assert report.passed is False
    error_ids = {v.rule_id for v in report.violations if v.severity == "error"}
    warning_ids = {v.rule_id for v in report.violations if v.severity == "warning"}
    assert error_ids == {
        "RULE_NOZZLE_TEMP_WINDOW",
        "RULE_BED_TEMP_WINDOW",
        "RULE_CLOSED_CHAMBER",
        "RULE_OVERHANG_45DEG",
        "RULE_MIN_WALL_2X_NOZZLE",
        "RULE_VOLUMETRIC_FLOW_MAX",
    }
    assert warning_ids == {
        "RULE_BEAD_DISCRETIZATION",
        "RULE_HYGROSCOPIC_DRYING",
    }
    assert report.volumetric_flow_mm3s == pytest.approx(23.04, rel=1e-4)
    assert report.bead_discretization_residual == pytest.approx(0.5, rel=1e-4)


def test_chamber_unknown_strict_mode_and_material_advisories():
    g = build_dfam_graph()

    # Normal validation: unknown chamber on ABS emits warning, not a hard error.
    lenient = evaluate_design_rules(g, material="ABS", chamber_type="unknown")
    assert lenient.passed is True
    chamber_w = [v for v in lenient.violations if v.rule_id == "RULE_CLOSED_CHAMBER"]
    assert len(chamber_w) == 1 and chamber_w[0].severity == "warning"

    # FFF-Bench strict mode: unknown chamber on ABS counts as error (VDR violation).
    strict = evaluate_design_rules(
        g,
        material="ABS",
        chamber_type="unknown",
        strict_chamber=True,
    )
    assert strict.passed is False
    chamber_e = [v for v in strict.violations if v.rule_id == "RULE_CLOSED_CHAMBER"]
    assert len(chamber_e) == 1 and chamber_e[0].severity == "error"

    # RPET & PETG do not require a closed chamber, but emit hygroscopic drying warning.
    for mat in ("RPET", "PETG"):
        info = get_material_info(g, mat)
        assert info["requires_closed_chamber"] is False
        assert info["hygroscopic"] is True
        res = evaluate_design_rules(g, material=mat, chamber_type="open")
        assert res.passed is True
        assert {v.rule_id for v in res.violations} == {"RULE_HYGROSCOPIC_DRYING"}

    # PLA-CF emits hardened nozzle warning without failing passed/VDR.
    placf_info = get_material_info(g, "PLA-CF")
    assert placf_info["requires_hardened_nozzle"] is True
    placf_res = evaluate_design_rules(g, material="PLA-CF", chamber_type="open")
    assert placf_res.passed is True
    assert {v.rule_id for v in placf_res.violations} == {"RULE_HARDENED_NOZZLE"}


def test_volumetric_flow_effective_min_cap():
    g = build_dfam_graph()

    # High-flow printer (25 mm^3/s) with TPU (4.5 mm^3/s) must still cap at 4.5 mm^3/s.
    tpu_report = evaluate_design_rules(
        g,
        material="TPU",
        layer_height_mm=0.2,
        print_speed_mms=80.0,  # Q = 80 * 0.4 * 0.2 = 6.4 > 4.5
        printer_max_flow_mm3s=25.0,
    )
    assert tpu_report.passed is False
    q_err = [v for v in tpu_report.violations if v.rule_id == "RULE_VOLUMETRIC_FLOW_MAX"]
    assert len(q_err) == 1
    assert q_err[0].limit_value == pytest.approx(4.5, rel=1e-4)

    # Low-flow printer (8 mm^3/s) with PLA (15 mm^3/s) must cap at 8.0 mm^3/s.
    pla_report = evaluate_design_rules(
        g,
        material="PLA",
        layer_height_mm=0.2,
        print_speed_mms=120.0,  # Q = 120 * 0.4 * 0.2 = 9.6 > 8.0
        printer_max_flow_mm3s=8.0,
    )
    assert pla_report.passed is False
    q_err_pla = [v for v in pla_report.violations if v.rule_id == "RULE_VOLUMETRIC_FLOW_MAX"]
    assert len(q_err_pla) == 1
    assert q_err_pla[0].limit_value == pytest.approx(8.0, rel=1e-4)


def test_evaluate_design_rules_valid_configuration_passes():
    g = build_dfam_graph()

    report = evaluate_design_rules(
        g,
        material="PLA",
        nozzle_temp_c=205.0,
        bed_temp_c=60.0,
        chamber_type="open",
        overhang_area_mm2=0.0,
        supports_enabled=False,
        wall_thickness_mm=1.2,  # Exact 3x 0.4 mm nozzle
        nozzle_diameter_mm=0.4,
        layer_height_mm=0.2,
        print_speed_mms=60.0,  # Q = 60 * 0.4 * 0.2 = 4.8 <= 15.0 mm^3/s
    )
    assert report.passed is True
    assert report.violations == []
    assert report.volumetric_flow_mm3s == pytest.approx(4.8, rel=1e-4)
    assert report.bead_discretization_residual == pytest.approx(0.0, abs=1e-6)
