"""Offline unit tests for schema validation, API parsers, and dataset ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from openfff.piml.download import parse_mendeley_files, parse_zenodo_files
from openfff.piml.ingest import normalize_aktepe_dataframe, normalize_desouky_dataframe
from openfff.piml.schema import SpecimenObservation, export_json_schema


def test_specimen_observation_populates_thermal_priors():
    obs = SpecimenObservation(
        record_id="test_1",
        source_dataset="aktepe_2026",
        material="pla carbon",
        layer_height_mm=0.2,
        print_speed_mms=60.0,
        infill_density_pct=50.0,
        uts_mpa=48.5,
    )
    assert obs.material == "PLA-CF"
    assert obs.glass_transition_c == 62.0
    assert obs.reference_temp_c == 215.0
    assert obs.nozzle_temp_c == 215.0
    assert obs.extrusion_width_mm == 0.4


def test_specimen_observation_rejects_invalid_bounds():
    with pytest.raises(ValidationError):
        SpecimenObservation(
            record_id="bad_1",
            source_dataset="custom",
            material="PLA",
            layer_height_mm=-0.1,
            print_speed_mms=50.0,
            infill_density_pct=120.0,
        )


def test_normalize_aktepe_dataframe_filters_invalid_rows():
    df = pd.DataFrame(
        [
            {
                "Printer Type": "Closed",
                "Material": "PETG",
                "Layer Thickness": 0.2,
                "Infill Density": 40,
                "Infill Pattern": "Gyroid",
                "Printing Speed": 55,
                "Roughness AVG": 8.4,
                "Peak Stress": 42.1,
                "Elastic Modulus": 1850.0,
            },
            {
                "Printer Type": "Open",
                "Material": "ABS",
                "Layer Thickness": -0.5,  # Invalid
                "Infill Density": 20,
                "Infill Pattern": "Grid",
                "Printing Speed": 50,
                "Roughness AVG": 10.0,
                "Peak Stress": 30.0,
                "Elastic Modulus": 1500.0,
            },
        ]
    )
    records, dropped = normalize_aktepe_dataframe(df)
    assert len(records) == 1
    assert dropped == 1
    assert records[0].chamber_type == "closed"
    assert records[0].material == "PETG"
    assert records[0].uts_mpa == 42.1


def test_normalize_desouky_dataframe():
    df = pd.DataFrame(
        [
            {
                "Print Orientation": "On-Edge",
                "Raster Angle": 45,
                "Infill Pattern": "Rectilinear",
                "InFill Density": 80,
                "UTS": 46.2,
                "Modulus": 1920.0,
            }
        ]
    )
    records, dropped = normalize_desouky_dataframe(df)
    assert dropped == 0
    assert len(records) == 1
    assert records[0].material == "PETG"
    assert records[0].raster_angle_deg == 45.0


def test_api_parsers_and_json_schema_export(tmp_path: Path):
    mendeley_payload = {
        "files": [
            {
                "filename": "3d printing parametres dataset.xlsx",
                "content_details": {"download_url": "https://example.org/file.xlsx"},
            }
        ]
    }
    zenodo_payload = {
        "files": [
            {
                "key": "thermal_data.zip",
                "checksum": "md5:abc123",
                "links": {"self": "https://zenodo.org/api/files/1/thermal_data.zip"},
            }
        ]
    }
    assert parse_mendeley_files(mendeley_payload)[0]["filename"].endswith(".xlsx")
    assert parse_zenodo_files(zenodo_payload)[0]["md5"] == "abc123"

    schema_file = export_json_schema(tmp_path / "schema.json")
    loaded = json.loads(schema_file.read_text(encoding="utf-8"))
    assert "layer_height_mm" in loaded["properties"]
