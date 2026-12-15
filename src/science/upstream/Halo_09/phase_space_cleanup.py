#!/usr/bin/env python3
"""Blind particle-level cleanup of a PCA + velocity-rescue catalogue.

The same rule is applied to every halo. It uses only x, y, z, vx, vy, vz.
No halo-specific region, reviewed mask, progenitor ID, chemistry, or PyMGC3
membership enters the decision. Orbit-compatible local neighbours describe
each particle. Dense, broad, low-coherence cores seed candidate regions.
A second, global shape veto protects elongated candidate regions, while
coherent thin streams crossing broad regions are protected particle by particle.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

VERSION = "3.0.0"
METHOD = "blind_orbit_conditioned_particle_cleanup_with_global_shape_veto"
EPS = 1.0e-12
XYZ = ["x_kpc", "y_kpc", "z_kpc"]
VEL = ["vx_kms", "vy_kms", "vz_kms"]


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--halo-id", required=True)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("."))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=4000)
    p.add_argument("--spatial-neighbours", type=int, default=128)
    p.add_argument("--max-pole-angle-deg", type=float, default=18.0)
    p.add_argument("--max-velocity-angle-deg", type=float, default=45.0)
    p.add_argument("--max-velocity-difference-kms", type=float, default=80.0)
    p.add_argument("--minimum-compatible-neighbours", type=int, default=12)
    p.add_argument("--core-min-radius-kpc", type=float, default=2.0)
    p.add_argument("--core-max-tangent-alignment", type=float, default=0.75)
    p.add_argument("--core-max-velocity-coherence", type=float, default=0.998)
    p.add_argument("--core-support-neighbours", type=int, default=8)
    p.add_argument("--core-support-radius-kpc", type=float, default=4.0)
    p.add_argument("--expansion-radius-kpc", type=float, default=4.0)
    p.add_argument("--expansion-min-local-radius-kpc", type=float, default=1.5)
    p.add_argument("--expansion-max-tangent-alignment", type=float, default=0.90)
    p.add_argument("--expansion-max-velocity-coherence", type=float, default=0.9995)
    p.add_argument("--region-link-kpc", type=float, default=4.0)
    p.add_argument("--region-min-particles", type=int, default=100)
    p.add_argument("--region-max-axis-ratio", type=float, default=3.0)
    p.add_argument("--plot-dpi", type=int, default=190)
    p.add_argument("--no-csv", action="store_true",
                   help="Make summaries and plots without large catalogues.")
    return p.parse_args()


def unit_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), EPS)


def orbit_conditioned_features(
    xyz: np.ndarray,
    velocity: np.ndarray,
    *,
    neighbours: int,
    pole_angle_deg: float,
    velocity_angle_deg: float,
    max_velocity_difference: float,
    batch_size: int,
    workers: int,
) -> dict[str, np.ndarray]:
    """Measure morphology using orbit-compatible spatial neighbours."""
    count = len(xyz)
    query_k = min(neighbours, count)
    tree = cKDTree(xyz)
    velocity_unit = unit_rows(velocity)
    orbital_pole = unit_rows(np.cross(xyz, velocity))
    names = (
        "compatible_neighbour_count", "local_linearity_f1",
        "local_axis_ratio_1_to_2", "velocity_tangent_alignment",
        "local_radius_q90_kpc", "orbital_pole_coherence",
        "velocity_direction_coherence",
    )
    result = {name: np.empty(count, np.float32) for name in names}
    pole_cut = math.cos(math.radians(pole_angle_deg))
    velocity_cut = math.cos(math.radians(velocity_angle_deg))
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        distance, group = tree.query(xyz[start:stop], k=query_k, workers=workers)
        if query_k == 1:
            distance, group = distance[:, None], group[:, None]
        pole_cos = np.einsum("bki,bi->bk", orbital_pole[group], orbital_pole[start:stop])
        velocity_cos = np.einsum(
            "bki,bi->bk", velocity_unit[group], velocity_unit[start:stop]
        )
        dv = np.linalg.norm(velocity[group] - velocity[start:stop, None, :], axis=2)
        accepted = (
            (pole_cos >= pole_cut) & (velocity_cos >= velocity_cut)
            & (dv <= max_velocity_difference)
        )
        compatible_count = accepted.sum(axis=1)
        safe_count = np.maximum(compatible_count, 1)
        local_xyz = xyz[group]
        center = np.einsum("bk,bki->bi", accepted, local_xyz) / safe_count[:, None]
        centered = local_xyz - center[:, None, :]
        covariance = np.einsum(
            "bk,bki,bkj->bij", accepted, centered, centered, optimize=True
        ) / np.maximum(safe_count - 1, 1)[:, None, None]
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, 0.0)
        tangent = vectors[:, :, -1]
        valid = compatible_count >= 6
        f1 = values[:, -1] / np.maximum(values.sum(axis=1), EPS)
        ar12 = np.sqrt(values[:, -1] / np.maximum(values[:, -2], EPS))
        alignment = np.abs(np.einsum("bi,bi->b", tangent, velocity_unit[start:stop]))
        f1[~valid], ar12[~valid], alignment[~valid] = 0.0, 1.0, 0.0
        local_radius = np.nanquantile(np.where(accepted, distance, np.nan), .90, axis=1)
        pole_mean = np.einsum("bk,bki->bi", accepted, orbital_pole[group]) / safe_count[:, None]
        velocity_mean = np.einsum(
            "bk,bki->bi", accepted, velocity_unit[group]
        ) / safe_count[:, None]
        result["compatible_neighbour_count"][start:stop] = compatible_count
        result["local_linearity_f1"][start:stop] = f1
        result["local_axis_ratio_1_to_2"][start:stop] = ar12
        result["velocity_tangent_alignment"][start:stop] = alignment
        result["local_radius_q90_kpc"][start:stop] = local_radius
        result["orbital_pole_coherence"][start:stop] = np.linalg.norm(pole_mean, axis=1)
        result["velocity_direction_coherence"][start:stop] = np.linalg.norm(
            velocity_mean, axis=1
        )
        print(f"    local features: {stop:,}/{count:,}", flush=True)
    return result


def supported_core_mask(
    xyz: np.ndarray, core: np.ndarray, *, support_neighbours: int,
    support_radius: float, workers: int,
) -> np.ndarray:
    """Require each removable-core particle to have nearby core support."""
    supported = np.zeros(len(xyz), bool)
    core_index = np.flatnonzero(core)
    required_k = support_neighbours + 1
    if len(core_index) < required_k:
        return supported
    tree = cKDTree(xyz[core_index])
    distance, _ = tree.query(xyz[core_index], k=required_k, workers=workers)
    supported[core_index[distance[:, -1] <= support_radius]] = True
    return supported


def expand_from_core(
    xyz: np.ndarray, supported_core: np.ndarray,
    features: dict[str, np.ndarray], args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    nearest = np.full(len(xyz), np.inf, np.float32)
    core_index = np.flatnonzero(supported_core)
    if len(core_index):
        nearest[:] = cKDTree(xyz[core_index]).query(
            xyz, k=1, workers=args.workers
        )[0]
    expansion = (
        (nearest <= args.expansion_radius_kpc)
        & (features["compatible_neighbour_count"] >= args.minimum_compatible_neighbours)
        & (features["local_radius_q90_kpc"] >= args.expansion_min_local_radius_kpc)
        & (features["velocity_tangent_alignment"] < args.expansion_max_tangent_alignment)
        & (features["velocity_direction_coherence"] < args.expansion_max_velocity_coherence)
    )
    return supported_core | expansion, nearest


def removed_region_labels(
    xyz: np.ndarray, remove: np.ndarray, *, link_radius: float, workers: int,
) -> np.ndarray:
    """Label removal regions for audit; labels do not decide removal."""
    labels = np.full(len(xyz), -1, np.int32)
    removed_index = np.flatnonzero(remove)
    if not len(removed_index):
        return labels
    points = xyz[removed_index]
    k = min(17, len(points))
    distance, neighbour = cKDTree(points).query(points, k=k, workers=workers)
    if k == 1:
        labels[removed_index] = 0
        return labels
    left = np.repeat(np.arange(len(points)), k - 1)
    right = neighbour[:, 1:].reshape(-1)
    separation = distance[:, 1:].reshape(-1)
    allowed = (right > left) & (separation <= link_radius)
    left, right = left[allowed], right[allowed]
    graph = coo_matrix(
        (np.ones(2 * len(left), np.int8),
         (np.concatenate((left, right)), np.concatenate((right, left)))),
        shape=(len(points), len(points)),
    ).tocsr()
    labels[removed_index] = connected_components(graph, directed=False)[1].astype(np.int32)
    return labels


def region_metrics(
    xyz: np.ndarray, labels: np.ndarray, features: dict[str, np.ndarray],
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    unique, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = unique[np.argsort(counts)[::-1]] if len(unique) else []
    for rank, label in enumerate(order, 1):
        mask = labels == label
        points = xyz[mask]
        centered = points - np.median(points, axis=0)
        if len(points) >= 3:
            values = np.maximum(np.linalg.eigvalsh(np.cov(centered, rowvar=False))[::-1], 0)
            ar12 = math.sqrt(values[0] / max(values[1], EPS))
        else:
            ar12 = 1.0
        records.append({
            "removal_region_id": int(label), "size_rank": rank, "N": int(mask.sum()),
            "x_median_kpc": float(np.median(points[:, 0])),
            "y_median_kpc": float(np.median(points[:, 1])),
            "z_median_kpc": float(np.median(points[:, 2])),
            "global_axis_ratio_1_to_2": float(ar12),
            "velocity_tangent_alignment_median": float(np.median(
                features["velocity_tangent_alignment"][mask])),
            "velocity_direction_coherence_median": float(np.median(
                features["velocity_direction_coherence"][mask])),
            "local_radius_q90_kpc_median": float(np.median(
                features["local_radius_q90_kpc"][mask])),
        })
    return pd.DataFrame.from_records(records)


def configure_axis(axis: plt.Axes, title: str) -> None:
    axis.set(xlim=(-300, 300), ylim=(-300, 300), zlim=(-300, 300))
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=30, azim=-60, roll=0)
    axis.set_xlabel("x [kpc]")
    axis.set_ylabel("y [kpc]")
    axis.set_zlabel("z [kpc]")
    axis.set_title(title, pad=18)


def scatter(axis: plt.Axes, points: np.ndarray, color: str) -> None:
    if len(points):
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=.30,
                     c=color, alpha=.54, linewidths=0, rasterized=True)


def save_plot(path: Path, points: np.ndarray, title: str, color: str, dpi: int) -> None:
    figure = plt.figure(figsize=(10, 10))
    axis = figure.add_subplot(111, projection="3d")
    scatter(axis, points, color)
    configure_axis(axis, title)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def main() -> int:
    args = arguments()
    halo = str(args.halo_id).zfill(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/7] Reading Halo {halo} combined PCA + velocity catalogue...", flush=True)
    frame = pd.read_csv(args.input)
    missing = {"phase_row_index", *XYZ, *VEL} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame["phase_row_index"].duplicated().any():
        raise ValueError("phase_row_index must be unique before cleanup")
    xyz = frame[XYZ].to_numpy(float, copy=True)
    velocity = frame[VEL].to_numpy(float, copy=True)
    if not np.isfinite(np.column_stack((xyz, velocity))).all():
        raise ValueError("Non-finite phase-space values found")

    print("[2/7] Computing blind orbit-conditioned particle features...", flush=True)
    features = orbit_conditioned_features(
        xyz, velocity, neighbours=args.spatial_neighbours,
        pole_angle_deg=args.max_pole_angle_deg,
        velocity_angle_deg=args.max_velocity_angle_deg,
        max_velocity_difference=args.max_velocity_difference_kms,
        batch_size=args.batch_size, workers=args.workers,
    )
    print("[3/7] Finding dense low-coherence cores with one fixed rule...", flush=True)
    raw_core = (
        (features["compatible_neighbour_count"] >= args.minimum_compatible_neighbours)
        & (features["local_radius_q90_kpc"] >= args.core_min_radius_kpc)
        & (features["velocity_tangent_alignment"] < args.core_max_tangent_alignment)
        & (features["velocity_direction_coherence"] < args.core_max_velocity_coherence)
    )
    supported_core = supported_core_mask(
        xyz, raw_core, support_neighbours=args.core_support_neighbours,
        support_radius=args.core_support_radius_kpc, workers=args.workers,
    )
    candidate_remove, distance_to_core = expand_from_core(
        xyz, supported_core, features, args
    )
    candidate_labels = removed_region_labels(
        xyz, candidate_remove, link_radius=args.region_link_kpc, workers=args.workers
    )
    metrics = region_metrics(xyz, candidate_labels, features)
    if len(metrics):
        metrics["removed_by_global_shape_rule"] = (
            (metrics["N"] >= args.region_min_particles)
            & (metrics["global_axis_ratio_1_to_2"] < args.region_max_axis_ratio)
        )
        accepted_region_ids = metrics.loc[
            metrics["removed_by_global_shape_rule"], "removal_region_id"
        ].to_numpy(np.int32)
    else:
        metrics["removed_by_global_shape_rule"] = pd.Series(dtype=bool)
        accepted_region_ids = np.empty(0, np.int32)
    remove = candidate_remove & np.isin(candidate_labels, accepted_region_ids)
    keep = ~remove
    labels = np.where(remove, candidate_labels, -1).astype(np.int32)

    print("[4/7] Writing reversible catalogues and particle audit fields...", flush=True)
    decision = np.full(len(frame), "keep_stream_candidate", object)
    reason = np.full(len(frame), "protected_or_not_low_coherence", object)
    reason[candidate_remove] = "protected_by_global_shape_or_minimum_size_veto"
    decision[remove] = "removed_broad_low_coherence_structure"
    reason[remove] = "blind_broad_low_coherence_region"
    reason[supported_core & ~remove] = "core_protected_by_global_region_shape_veto"
    reason[supported_core & remove] = "blind_dense_low_coherence_core_in_broad_region"
    annotated = frame.copy()
    for name, values in features.items():
        annotated[f"cleanup_{name}"] = values
    annotated["cleanup_raw_core"] = raw_core
    annotated["cleanup_supported_core"] = supported_core
    annotated["cleanup_candidate_remove_before_global_shape_veto"] = candidate_remove
    annotated["cleanup_distance_to_supported_core_kpc"] = distance_to_core
    annotated["cleanup_candidate_region_id"] = candidate_labels
    annotated["cleanup_removal_region_id"] = labels
    annotated["cleanup_decision"] = decision
    annotated["cleanup_reason"] = reason
    annotated["cleanup_version"] = VERSION
    prefix = f"halo{halo}"
    final_path = args.output_dir / f"{prefix}_PCA_PLUS_VELOCITY_FINAL_STREAMS.csv.gz"
    removed_path = args.output_dir / f"{prefix}_REMOVED_TIDAL_DEBRIS.csv.gz"
    metrics_path = args.output_dir / f"{prefix}_cleanup_removal_region_metrics.csv"
    if not args.no_csv:
        annotated.loc[keep].to_csv(final_path, index=False, compression="gzip")
        annotated.loc[remove].to_csv(removed_path, index=False, compression="gzip")
    metrics.to_csv(metrics_path, index=False)

    print("[5/7] Producing matched spatial plots...", flush=True)
    before_plot = args.output_dir / f"{prefix}_PCA_PLUS_VELOCITY_BEFORE_CLEANUP.png"
    final_plot = args.output_dir / f"{prefix}_PCA_PLUS_VELOCITY_FINAL_STREAMS.png"
    removed_plot = args.output_dir / f"{prefix}_REMOVED_TIDAL_DEBRIS.png"
    save_plot(before_plot, xyz,
              f"Halo {halo} PCA + velocity before blind cleanup, 50 < R <= 300 kpc (N={len(frame):,})",
              "#1f77b4", args.plot_dpi)
    save_plot(final_plot, xyz[keep],
              f"Halo {halo} final PCA + velocity stream catalogue, 50 < R <= 300 kpc (N={int(keep.sum()):,})",
              "#1f77b4", args.plot_dpi)
    save_plot(removed_plot, xyz[remove],
              f"Halo {halo} blindly separated broad low-coherence structures, 50 < R <= 300 kpc (N={int(remove.sum()):,})",
              "#d62728", args.plot_dpi)
    panel_path = args.output_dir / f"{prefix}_CLEANUP_BEFORE_AFTER_REMOVED.png"
    figure = plt.figure(figsize=(21, 7))
    panels = ((xyz, "Before cleanup", "#1f77b4"),
              (xyz[keep], "Final stream candidates", "#1f77b4"),
              (xyz[remove], "Broad low-coherence structures", "#d62728"))
    for number, (points, title, color) in enumerate(panels, 1):
        axis = figure.add_subplot(1, 3, number, projection="3d")
        scatter(axis, points, color)
        configure_axis(axis, f"{title}\nN={len(points):,}")
    figure.suptitle(f"Halo {halo}: identical blind particle-level cleanup", fontsize=17, y=.985)
    figure.tight_layout(rect=(0, 0, 1, .91))
    figure.savefig(panel_path, dpi=args.plot_dpi)
    plt.close(figure)

    print("[6/7] Validating the partition and recording thresholds...", flush=True)
    if np.any(keep & remove) or int(keep.sum() + remove.sum()) != len(frame):
        raise RuntimeError("Final and removed catalogues do not form an exact partition")
    summary = {
        "status": "VALIDATION_PASSED_BLIND_IDENTICAL_RULE_WITH_SHAPE_VETO",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version": VERSION, "method": METHOD, "halo_id": halo,
        "scientific_scope": "cleanup_of_original_PCA_plus_velocity_rescue_catalogue",
        "detector_inputs_used": [*XYZ, *VEL],
        "explicitly_not_used": ["halo_specific_location", "human_reviewed_mask",
            "progenitor_id", "metallicity", "alpha_fe", "age", "mass",
            "PyMGC3_membership"],
        "input_rows": int(len(frame)), "raw_core_rows": int(raw_core.sum()),
        "supported_core_rows": int(supported_core.sum()),
        "candidate_rows_before_global_shape_veto": int(candidate_remove.sum()),
        "final_stream_rows": int(keep.sum()), "removed_rows": int(remove.sum()),
        "removed_fraction_of_input_pct": float(100 * remove.mean()),
        "removal_regions": int(len(accepted_region_ids)),
        "thresholds": {
            "spatial_neighbours": args.spatial_neighbours,
            "max_pole_angle_deg": args.max_pole_angle_deg,
            "max_velocity_angle_deg": args.max_velocity_angle_deg,
            "max_velocity_difference_kms": args.max_velocity_difference_kms,
            "minimum_compatible_neighbours": args.minimum_compatible_neighbours,
            "core_min_radius_kpc": args.core_min_radius_kpc,
            "core_max_tangent_alignment": args.core_max_tangent_alignment,
            "core_max_velocity_coherence": args.core_max_velocity_coherence,
            "core_support_neighbours": args.core_support_neighbours,
            "core_support_radius_kpc": args.core_support_radius_kpc,
            "expansion_radius_kpc": args.expansion_radius_kpc,
            "expansion_min_local_radius_kpc": args.expansion_min_local_radius_kpc,
            "expansion_max_tangent_alignment": args.expansion_max_tangent_alignment,
            "expansion_max_velocity_coherence": args.expansion_max_velocity_coherence,
            "region_link_kpc": args.region_link_kpc,
            "region_min_particles": args.region_min_particles,
            "region_max_axis_ratio": args.region_max_axis_ratio,
        },
        "outputs": {
            "final_stream_catalogue": None if args.no_csv else str(final_path.resolve()),
            "removed_catalogue": None if args.no_csv else str(removed_path.resolve()),
            "removal_region_metrics": str(metrics_path.resolve()),
            "before_plot": str(before_plot.resolve()), "final_plot": str(final_plot.resolve()),
            "removed_plot": str(removed_plot.resolve()), "comparison_panel": str(panel_path.resolve()),
        },
    }
    (args.output_dir / f"{prefix}_cleanup_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("[7/7] COMPLETE", flush=True)
    print(json.dumps({"halo": halo, "input": len(frame),
        "final_streams": int(keep.sum()), "removed": int(remove.sum()),
        "removed_pct": round(100 * remove.mean(), 4),
        "candidate_before_shape_veto": int(candidate_remove.sum()),
        "supported_core": int(supported_core.sum()),
        "output": str(args.output_dir.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
