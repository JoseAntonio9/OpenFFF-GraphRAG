"""Deterministic STL geometry analyzer for FFF/FDM build orientation and DfAM checks.

Implements Module 1 of the OpenFFF-GraphRAG working paper:
1. Evaluates the 6 orthogonal candidate build directions (+/-X, +/-Y, +/-Z), computing
   critical overhang area (> threshold, excluding bed-contact faces), basal contact area,
   and print height, returning the optimal orientation ranking.
2. Estimates characteristic wall thickness t_wall and nozzle bead-width discretization
   residual r_bead = |t_wall / d_n - round(t_wall / d_n)| (Liu et al., 2018) using a pure
   NumPy Moller-Trumbore ray tracer to avoid optional C dependencies (rtree/pyembree).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
from pydantic import BaseModel, Field

OrientationLabel = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]

CANDIDATE_ORIENTATIONS: tuple[tuple[OrientationLabel, tuple[float, float, float]], ...] = (
    ("+X", (1.0, 0.0, 0.0)),
    ("-X", (-1.0, 0.0, 0.0)),
    ("+Y", (0.0, 1.0, 0.0)),
    ("-Y", (0.0, -1.0, 0.0)),
    ("+Z", (0.0, 0.0, 1.0)),
    ("-Z", (0.0, 0.0, -1.0)),
)


class OrientationMetrics(BaseModel):
    """Manufacturability metrics for a single candidate build direction vector b."""

    label: OrientationLabel
    build_direction: tuple[float, float, float]
    overhang_area_mm2: float = Field(..., ge=0.0)
    overhang_ratio: float = Field(..., ge=0.0, le=1.0)
    base_area_mm2: float = Field(..., ge=0.0)
    height_mm: float = Field(..., ge=0.0)
    rank: int = Field(..., ge=1)


class WallThicknessReport(BaseModel):
    """Characteristic wall thickness and bead-width discretization residual."""

    nozzle_diameter_mm: float = Field(..., gt=0.0)
    characteristic_wall_mm: float | None = Field(default=None, ge=0.0)
    min_wall_mm: float | None = Field(default=None, ge=0.0)
    bead_count_estimate: float | None = Field(default=None, ge=0.0)
    bead_discretization_residual: float | None = Field(default=None, ge=0.0, le=0.5)
    discretization_warning: bool = False
    min_wall_warning: bool = False
    valid_ray_hits: int = Field(default=0, ge=0)
    total_rays: int = Field(default=0, ge=0)


class GeometryAnalysisReport(BaseModel):
    """Complete deterministic geometry report produced by Module 1."""

    source: str
    is_watertight: bool
    num_faces: int = Field(..., ge=0)
    surface_area_mm2: float = Field(..., ge=0.0)
    volume_mm3: float | None = None
    bounding_box_mm: tuple[float, float, float]
    overhang_angle_deg: float = Field(..., gt=0.0, lt=90.0)
    recommended_orientation: OrientationMetrics
    orientation_ranking: list[OrientationMetrics]
    wall_thickness: WallThicknessReport


def load_mesh(mesh_input: str | Path | trimesh.Trimesh) -> tuple[trimesh.Trimesh, str]:
    """Load an STL/mesh path or validate an in-memory Trimesh object."""
    if isinstance(mesh_input, trimesh.Trimesh):
        return mesh_input, "<in-memory>"

    path = Path(mesh_input)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    loaded = trimesh.load(path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"Mesh scene is empty: {path}")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))

    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh after loading {path}, got {type(loaded).__name__}")
    return loaded, str(path)


def evaluate_orientation(
    mesh: trimesh.Trimesh,
    label: OrientationLabel,
    direction: tuple[float, float, float],
    *,
    overhang_angle_deg: float = 45.0,
    bed_tolerance_mm: float = 0.05,
    base_contact_angle_deg: float = 10.0,
) -> OrientationMetrics:
    """Evaluate overhang area, base contact area, and height for build direction b."""
    b_vec = np.asarray(direction, dtype=np.float64)
    b_vec = b_vec / np.linalg.norm(b_vec)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)

    # Project vertices and face centroids along build direction b.
    z_verts = vertices @ b_vec
    z_min = float(np.min(z_verts))
    z_max = float(np.max(z_verts))
    height_mm = max(0.0, z_max - z_min)

    z_cent = centroids @ b_vec
    n_dot_b = normals @ b_vec

    # Exclude faces resting directly on the build platform z = z_min.
    on_bed = z_cent <= (z_min + bed_tolerance_mm)
    cos_overhang = math.cos(math.radians(overhang_angle_deg))
    is_overhang = (n_dot_b < -cos_overhang) & (~on_bed)

    cos_contact = math.cos(math.radians(base_contact_angle_deg))
    is_base = (n_dot_b < -cos_contact) & on_bed

    overhang_area = float(np.sum(areas[is_overhang]))
    base_area = float(np.sum(areas[is_base]))
    total_area = float(np.sum(areas))
    overhang_ratio = overhang_area / total_area if total_area > 0.0 else 0.0

    return OrientationMetrics(
        label=label,
        build_direction=(float(b_vec[0]), float(b_vec[1]), float(b_vec[2])),
        overhang_area_mm2=overhang_area,
        overhang_ratio=min(1.0, max(0.0, overhang_ratio)),
        base_area_mm2=base_area,
        height_mm=height_mm,
        rank=1,
    )


def rank_orientations(
    mesh: trimesh.Trimesh,
    *,
    overhang_angle_deg: float = 45.0,
    bed_tolerance_mm: float = 0.05,
    base_contact_angle_deg: float = 10.0,
) -> list[OrientationMetrics]:
    """Evaluate and rank the 6 orthogonal build orientations.

    Priority:
      1. Minimize critical overhang area (rounded to 1e-4 mm^2 to avoid float noise).
      2. Maximize basal contact area A_base for print bed stability.
      3. Minimize total build height H(b) to reduce print time and lever arm.
    """
    candidates = [
        evaluate_orientation(
            mesh,
            label,
            direction,
            overhang_angle_deg=overhang_angle_deg,
            bed_tolerance_mm=bed_tolerance_mm,
            base_contact_angle_deg=base_contact_angle_deg,
        )
        for label, direction in CANDIDATE_ORIENTATIONS
    ]
    candidates.sort(
        key=lambda m: (
            round(m.overhang_area_mm2, 4),
            -round(m.base_area_mm2, 4),
            round(m.height_mm, 4),
        )
    )
    return [m.model_copy(update={"rank": idx}) for idx, m in enumerate(candidates, start=1)]


def _sample_area_weighted_points(
    mesh: trimesh.Trimesh,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample surface points and outward normals proportional to triangle area."""
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = float(np.sum(areas))
    if len(areas) == 0 or total_area <= 0.0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    rng = np.random.default_rng(seed)
    probs = areas / total_area
    face_indices = rng.choice(len(areas), size=n_samples, replace=True, p=probs)

    triangles = np.asarray(mesh.triangles[face_indices], dtype=np.float64)
    normals = np.asarray(mesh.face_normals[face_indices], dtype=np.float64)

    # Uniform barycentric sampling inside each chosen triangle (avoiding edges).
    r1 = np.sqrt(rng.uniform(0.02, 0.98, size=n_samples))
    r2 = rng.uniform(0.02, 0.98, size=n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    points = (
        w0[:, None] * triangles[:, 0, :]
        + w1[:, None] * triangles[:, 1, :]
        + w2[:, None] * triangles[:, 2, :]
    )
    return points, normals


def moller_trumbore_nearest_hits(
    origins: np.ndarray,
    directions: np.ndarray,
    triangles: np.ndarray,
    triangle_normals: np.ndarray,
    *,
    t_min: float = 1e-4,
    eps: float = 1e-9,
    require_same_hemisphere_normal: bool = True,
    chunk_size: int = 64,
) -> np.ndarray:
    """Compute nearest positive ray-triangle hit distances using pure NumPy Moller-Trumbore.

    Parameters
    ----------
    origins:
        Array of shape ``(R, 3)`` with ray origins.
    directions:
        Array of shape ``(R, 3)`` with unit ray directions.
    triangles:
        Array of shape ``(F, 3, 3)`` with mesh triangle vertices.
    triangle_normals:
        Array of shape ``(F, 3)`` with outward unit triangle normals.
    require_same_hemisphere_normal:
        If True, accept only hits where ``dot(n_hit, direction) > 0`` (exiting the solid
        through an opposing surface), filtering back-to-back internal artifacts.
    chunk_size:
        Number of rays processed per vectorized batch to keep memory bounded.

    Returns
    -------
    np.ndarray
        Array of shape ``(R,)`` with nearest valid hit distance, or ``np.nan`` if no hit.
    """
    n_rays = len(origins)
    n_faces = len(triangles)
    nearest = np.full(n_rays, np.nan, dtype=np.float64)
    if n_rays == 0 or n_faces == 0:
        return nearest

    v0 = triangles[:, 0, :]  # (F, 3)
    e1 = triangles[:, 1, :] - v0  # (F, 3)
    e2 = triangles[:, 2, :] - v0  # (F, 3)

    for start in range(0, n_rays, chunk_size):
        end = min(start + chunk_size, n_rays)
        o_chunk = origins[start:end]  # (C, 3)
        d_chunk = directions[start:end]  # (C, 3)

        # h = d x e2 -> (C, F, 3)
        h = np.cross(d_chunk[:, None, :], e2[None, :, :])
        # a = e1 . h -> (C, F)
        a = np.einsum("fd,cfd->cf", e1, h)
        valid = np.abs(a) > eps

        inv_a = np.zeros_like(a)
        inv_a[valid] = 1.0 / a[valid]

        # s = o - v0 -> (C, F, 3)
        s = o_chunk[:, None, :] - v0[None, :, :]
        u = inv_a * np.einsum("cfd,cfd->cf", s, h)
        valid &= (u >= -eps) & (u <= 1.0 + eps)

        # q = s x e1 -> (C, F, 3)
        q = np.cross(s, e1[None, :, :])
        v = inv_a * np.einsum("cd,cfd->cf", d_chunk, q)
        valid &= (v >= -eps) & ((u + v) <= 1.0 + eps)

        t = inv_a * np.einsum("fd,cfd->cf", e2, q)
        valid &= t > t_min

        if require_same_hemisphere_normal:
            cos_exit = np.einsum("cd,fd->cf", d_chunk, triangle_normals)
            valid &= cos_exit > 0.0

        t_masked = np.where(valid, t, np.inf)
        min_t = np.min(t_masked, axis=1)
        has_hit = np.isfinite(min_t)
        chunk_out = np.full(end - start, np.nan, dtype=np.float64)
        chunk_out[has_hit] = min_t[has_hit]
        nearest[start:end] = chunk_out

    return nearest


def estimate_wall_thickness(
    mesh: trimesh.Trimesh,
    *,
    nozzle_diameter_mm: float = 0.4,
    n_samples: int = 256,
    discretization_threshold: float = 0.25,
    min_wall_factor: float = 2.0,
    seed: int = 42,
) -> WallThicknessReport:
    """Estimate characteristic wall thickness and nozzle discretization residual."""
    if nozzle_diameter_mm <= 0.0:
        raise ValueError("nozzle_diameter_mm must be strictly positive.")

    points, normals = _sample_area_weighted_points(mesh, n_samples=n_samples, seed=seed)
    if len(points) == 0:
        return WallThicknessReport(nozzle_diameter_mm=nozzle_diameter_mm)

    # Slight inward offset prevents self-intersection with the origin triangle.
    bbox_diag = float(np.linalg.norm(mesh.extents)) if len(mesh.extents) == 3 else 1.0
    eps_offset = max(1e-5, min(1e-3, bbox_diag * 1e-5))
    directions = -normals
    origins = points + directions * eps_offset

    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)

    distances = moller_trumbore_nearest_hits(
        origins,
        directions,
        triangles,
        face_normals,
        t_min=eps_offset,
        require_same_hemisphere_normal=True,
    )
    # Account for the inward offset applied before casting.
    valid_hits = distances[np.isfinite(distances)] + eps_offset
    if len(valid_hits) == 0:
        return WallThicknessReport(
            nozzle_diameter_mm=nozzle_diameter_mm,
            valid_ray_hits=0,
            total_rays=len(points),
        )

    t_wall = float(np.median(valid_hits))
    t_min_wall = float(np.percentile(valid_hits, 5))
    ratio = t_wall / nozzle_diameter_mm
    r_bead = abs(ratio - round(ratio))

    return WallThicknessReport(
        nozzle_diameter_mm=nozzle_diameter_mm,
        characteristic_wall_mm=t_wall,
        min_wall_mm=t_min_wall,
        bead_count_estimate=ratio,
        bead_discretization_residual=min(0.5, float(r_bead)),
        discretization_warning=bool(r_bead > discretization_threshold),
        min_wall_warning=bool(t_wall < (min_wall_factor * nozzle_diameter_mm)),
        valid_ray_hits=int(len(valid_hits)),
        total_rays=int(len(points)),
    )


def analyze_stl(
    mesh_input: str | Path | trimesh.Trimesh,
    *,
    overhang_angle_deg: float = 45.0,
    nozzle_diameter_mm: float = 0.4,
    n_wall_samples: int = 256,
    discretization_threshold: float = 0.25,
    bed_tolerance_mm: float = 0.05,
    seed: int = 42,
) -> GeometryAnalysisReport:
    """Run full deterministic STL geometry analysis (Module 1)."""
    mesh, source = load_mesh(mesh_input)
    if len(mesh.faces) == 0:
        raise ValueError("Mesh contains no triangular faces.")

    ranking = rank_orientations(
        mesh,
        overhang_angle_deg=overhang_angle_deg,
        bed_tolerance_mm=bed_tolerance_mm,
    )
    wall = estimate_wall_thickness(
        mesh,
        nozzle_diameter_mm=nozzle_diameter_mm,
        n_samples=n_wall_samples,
        discretization_threshold=discretization_threshold,
        seed=seed,
    )
    extents = tuple(float(x) for x in mesh.extents)
    volume = float(mesh.volume) if mesh.is_watertight else None

    return GeometryAnalysisReport(
        source=source,
        is_watertight=bool(mesh.is_watertight),
        num_faces=int(len(mesh.faces)),
        surface_area_mm2=float(mesh.area),
        volume_mm3=volume,
        bounding_box_mm=(extents[0], extents[1], extents[2]),
        overhang_angle_deg=overhang_angle_deg,
        recommended_orientation=ranking[0],
        orientation_ranking=ranking,
        wall_thickness=wall,
    )
