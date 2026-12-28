"""Data cleaning and harmonization into the unified SpecimenObservation schema."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from openfff.piml.schema import SpecimenObservation, export_json_schema


def _find_col(
    columns: list[str],
    candidates: tuple[str, ...],
    exclude: tuple[str, ...] = (),
) -> str | None:
    lowered = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    for col_low, orig in lowered.items():
        if any(ex in col_low for ex in exclude):
            continue
        if any(cand in col_low for cand in candidates):
            return orig
    return None


def _to_float(val: Any) -> float | None:
    if pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_chamber(raw_val: Any) -> str:
    raw = str(raw_val).strip().lower()
    if "clos" in raw:
        return "closed"
    if "open" in raw:
        return "open"
    return "unknown"


def normalize_aktepe_dataframe(df: pd.DataFrame) -> tuple[list[SpecimenObservation], int]:
    """Map Aktepe & Ergun (2026) raw columns to validated SpecimenObservation records."""
    cols = list(df.columns)
    c_mat = _find_col(cols, ("material", "filament"))
    c_chamber = _find_col(cols, ("printer type", "chamber", "printer"))
    c_layer = _find_col(cols, ("layer thickness", "layer_height", "layer"))
    c_infill_d = _find_col(cols, ("infill density", "density"))
    c_infill_p = _find_col(cols, ("infill pattern", "pattern"))
    c_speed = _find_col(cols, ("printing speed", "print speed", "speed"))
    c_width = _find_col(cols, ("specimen width", "width"), exclude=("extrusion", "line"))
    c_thick = _find_col(cols, ("specimen thickness", "thickness"), exclude=("layer",))
    c_rough = _find_col(cols, ("roughness",))
    c_hard = _find_col(cols, ("hardness",))
    c_load = _find_col(cols, ("peak load", "load"))
    c_stress = _find_col(cols, ("peak stress", "tensile strength", "uts", "stress"))
    c_strain = _find_col(cols, ("strain at break", "elongation", "strain"))
    c_mod = _find_col(cols, ("elastic modulus", "modulus"))

    valid: list[SpecimenObservation] = []
    dropped = 0
    for idx, row in df.iterrows():
        chamber = _parse_chamber(row[c_chamber]) if c_chamber else "unknown"
        pattern = str(row[c_infill_p]).strip().lower() if c_infill_p else "unknown"
        payload = {
            "record_id": f"aktepe_{idx}",
            "source_dataset": "aktepe_2026",
            "chamber_type": chamber,
            "material": str(row[c_mat]) if c_mat else "",
            "layer_height_mm": _to_float(row[c_layer]) if c_layer else None,
            "print_speed_mms": _to_float(row[c_speed]) if c_speed else None,
            "infill_density_pct": _to_float(row[c_infill_d]) if c_infill_d else None,
            "infill_pattern": pattern,
            "specimen_width_mm": _to_float(row[c_width]) if c_width else None,
            "specimen_thickness_mm": _to_float(row[c_thick]) if c_thick else None,
            "surface_roughness_um": _to_float(row[c_rough]) if c_rough else None,
            "shore_hardness": _to_float(row[c_hard]) if c_hard else None,
            "peak_load_n": _to_float(row[c_load]) if c_load else None,
            "uts_mpa": _to_float(row[c_stress]) if c_stress else None,
            "elongation_at_break_pct": _to_float(row[c_strain]) if c_strain else None,
            "elastic_modulus_mpa": _to_float(row[c_mod]) if c_mod else None,
        }
        try:
            valid.append(SpecimenObservation(**payload))
        except ValidationError:
            dropped += 1
    return valid, dropped


def normalize_desouky_dataframe(df: pd.DataFrame) -> tuple[list[SpecimenObservation], int]:
    """Map Desouky et al. (2024) PETG factorial columns to SpecimenObservation records."""
    cols = list(df.columns)
    c_orient = _find_col(cols, ("print orientation", "orientation"))
    c_raster = _find_col(cols, ("raster angle", "raster"))
    c_pattern = _find_col(cols, ("infill pattern", "pattern"))
    c_density = _find_col(cols, ("infill density", "density"))
    c_layer = _find_col(cols, ("layer height", "layer thickness"))
    c_speed = _find_col(cols, ("print speed", "speed"))
    c_uts = _find_col(cols, ("uts", "tensile strength"))
    c_yield = _find_col(cols, ("yield strength", "yield"))
    c_mod = _find_col(cols, ("modulus",))
    c_elong = _find_col(cols, ("fracture elongation", "elongation"))

    valid: list[SpecimenObservation] = []
    dropped = 0
    for idx, row in df.iterrows():
        payload = {
            "record_id": f"desouky_{idx}",
            "source_dataset": "desouky_2024",
            "chamber_type": "open",
            "material": "PETG",
            "layer_height_mm": (_to_float(row[c_layer]) if c_layer else None) or 0.2,
            "print_speed_mms": (_to_float(row[c_speed]) if c_speed else None) or 45.0,
            "infill_density_pct": _to_float(row[c_density]) if c_density else None,
            "infill_pattern": str(row[c_pattern]).strip().lower() if c_pattern else "unknown",
            "build_orientation": str(row[c_orient]).strip().lower() if c_orient else "flat",
            "raster_angle_deg": _to_float(row[c_raster]) if c_raster else None,
            "uts_mpa": _to_float(row[c_uts]) if c_uts else None,
            "yield_strength_mpa": _to_float(row[c_yield]) if c_yield else None,
            "elastic_modulus_mpa": _to_float(row[c_mod]) if c_mod else None,
            "elongation_at_break_pct": _to_float(row[c_elong]) if c_elong else None,
        }
        try:
            valid.append(SpecimenObservation(**payload))
        except ValidationError:
            dropped += 1
    return valid, dropped


def run_ingestion(raw_dir: Path, out_csv: Path, schema_path: Path) -> dict[str, Any]:
    """Ingest available raw datasets, validate rows, and write unified CSV + JSON Schema."""
    export_json_schema(schema_path)
    all_records: list[SpecimenObservation] = []
    dropped_total = 0

    aktepe_files = list((raw_dir / "aktepe").glob("*.xlsx"))
    if aktepe_files:
        df_ak = pd.read_excel(aktepe_files[0])
        recs, dropped = normalize_aktepe_dataframe(df_ak)
        all_records.extend(recs)
        dropped_total += dropped

    desouky_files = list((raw_dir / "desouky").glob("*.xlsx"))
    if desouky_files:
        xl = pd.ExcelFile(desouky_files[0])
        sheet = "Results" if "Results" in xl.sheet_names else xl.sheet_names[0]
        df_de = xl.parse(sheet)
        recs, dropped = normalize_desouky_dataframe(df_de)
        all_records.extend(recs)
        dropped_total += dropped

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame([r.model_dump() for r in all_records])
    out_df.to_csv(out_csv, index=False)

    return {
        "valid_records": len(all_records),
        "dropped_records": dropped_total,
        "output_csv": str(out_csv),
        "schema_json": str(schema_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Harmonize FFF datasets into unified schema.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/processed/fff_unified.csv"))
    parser.add_argument(
        "--schema-out",
        type=Path,
        default=Path("data/schemas/open3dpp_lite.schema.json"),
    )
    args = parser.parse_args()
    summary = run_ingestion(args.raw_dir, args.out_csv, args.schema_out)
    print(summary)


if __name__ == "__main__":
    main()
