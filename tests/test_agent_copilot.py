"""Offline unit tests for OpenFFF-GraphRAG agent, tool wiring, and KG self-repair."""

from __future__ import annotations

import numpy as np
import pandas as pd
import trimesh

from openfff.agent.copilot import (
    recommend_graphrag,
    recommend_text_rag,
    recommend_zero_shot,
)
from openfff.agent.llm_client import MockLLMClient
from openfff.agent.schemas import CopilotRequest
from openfff.kg.dfam_graph import build_dfam_graph
from openfff.piml.train import fit_and_save_surrogate


def _make_piml_bundle() -> dict:
    rng = np.random.default_rng(7)
    n = 24
    mats = np.array(["PLA", "PETG", "ABS"] * 8)
    tg = {"PLA": 60.0, "PETG": 80.0, "ABS": 105.0}
    tref = {"PLA": 205.0, "PETG": 240.0, "ABS": 245.0}
    infill = rng.choice([20.0, 60.0, 100.0], size=n)
    speed = rng.uniform(35.0, 75.0, size=n)
    uts = 20.0 + 0.3 * infill - 0.05 * speed
    df = pd.DataFrame(
        {
            "material": mats,
            "chamber_type": "closed",
            "infill_pattern": "gyroid",
            "build_orientation": "+Z",
            "layer_height_mm": 0.2,
            "nozzle_diameter_mm": 0.4,
            "extrusion_width_mm": 0.4,
            "print_speed_mms": speed,
            "glass_transition_c": [tg[m] for m in mats],
            "reference_temp_c": [tref[m] for m in mats],
            "nozzle_temp_c": [tref[m] for m in mats],
            "infill_density_pct": infill,
            "raster_angle_deg": 0.0,
            "uts_mpa": uts,
        }
    )
    return fit_and_save_surrogate(df, target="uts_mpa", model_kind="xgboost")


def _make_inverted_t_mesh() -> trimesh.Trimesh:
    stem = trimesh.creation.box(extents=[4.0, 4.0, 6.0])
    stem.apply_translation([0.0, 0.0, 3.0])
    cap = trimesh.creation.box(extents=[16.0, 8.0, 2.0])
    cap.apply_translation([0.0, 0.0, 7.0])
    return trimesh.util.concatenate([stem, cap])


def test_graphrag_self_repairs_violations_and_attaches_shap():
    kg = build_dfam_graph()
    bundle = _make_piml_bundle()
    mesh = _make_inverted_t_mesh()

    # First proposal has 3 errors: open chamber for ABS, excessive flow, and +Z w/o supports
    bad_proposal = {
        "material": "ABS",
        "build_orientation": "+Z",
        "supports_enabled": False,
        "chamber_type": "open",
        "layer_height_mm": 0.3,
        "nozzle_diameter_mm": 0.4,
        "extrusion_width_mm": 0.4,
        "print_speed_mms": 180.0,
        "nozzle_temp_c": 245.0,
        "bed_temp_c": 100.0,
        "infill_density_pct": 80.0,
        "infill_pattern": "gyroid",
        "raster_angle_deg": 0.0,
        "rationale": "Initial fast guess.",
    }
    # Second proposal fixes orientation (-Z has 0 overhang), closed chamber, and speed
    repaired_proposal = {
        "material": "ABS",
        "build_orientation": "-Z",
        "supports_enabled": False,
        "chamber_type": "closed",
        "layer_height_mm": 0.2,
        "nozzle_diameter_mm": 0.4,
        "extrusion_width_mm": 0.4,
        "print_speed_mms": 50.0,
        "nozzle_temp_c": 245.0,
        "bed_temp_c": 105.0,
        "infill_density_pct": 80.0,
        "infill_pattern": "gyroid",
        "raster_angle_deg": 0.0,
        "rationale": "Repaired using KG constraints and optimal -Z orientation.",
    }

    mock_llm = MockLLMClient([bad_proposal, repaired_proposal])
    req = CopilotRequest(material="ABS", objective="max_uts", chamber_type="closed")
    resp = recommend_graphrag(
        mock_llm,
        req,
        graph=kg,
        piml_bundle=bundle,
        mesh_override=mesh,
        max_repairs=2,
    )

    assert resp.mode == "graphrag"
    assert resp.repair_attempts == 1
    assert resp.rule_evaluation.passed is True
    assert resp.predicted_property_name == "uts_mpa"
    assert resp.predicted_property_value is not None
    assert len(resp.shap_contributions) > 0
    assert len(resp.kg_traces) > 0


def test_zero_shot_and_text_rag_detect_violations_for_bench():
    kg = build_dfam_graph()
    mesh = _make_inverted_t_mesh()
    flawed = {
        "material": "ABS",
        "build_orientation": "+Z",
        "supports_enabled": False,
        "chamber_type": "open",
        "layer_height_mm": 0.2,
        "nozzle_diameter_mm": 0.4,
        "extrusion_width_mm": 0.4,
        "print_speed_mms": 60.0,
        "nozzle_temp_c": 245.0,
        "bed_temp_c": 100.0,
        "infill_density_pct": 50.0,
    }
    req = CopilotRequest(material="ABS", objective="max_uts")

    z_resp = recommend_zero_shot(MockLLMClient([flawed]), req, graph=kg, mesh_override=mesh)
    r_resp = recommend_text_rag(MockLLMClient([flawed]), req, graph=kg, mesh_override=mesh)

    assert z_resp.rule_evaluation.passed is False
    assert r_resp.rule_evaluation.passed is False
    err_ids = {v.rule_id for v in z_resp.rule_evaluation.violations if v.severity == "error"}
    assert "RULE_CLOSED_CHAMBER" in err_ids
    assert "RULE_OVERHANG_45DEG" in err_ids
