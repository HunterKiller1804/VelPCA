"""Adapter around the byte-for-byte existing V3 cleanup, with atomic outputs.

No thresholds or selection rules are changed here. The original source is in
phase_space_cleanup.py. Naming removed rows 'removed by cleanup' is deliberate:
it does not prove that they are non-streams.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

import phase_space_cleanup as legacy
from pipeline_io import XYZ, VEL


def partition(frame, settings, workers=6, batch_size=3000, checkpoint=None):
    xyz = frame[XYZ].to_numpy(np.float64)
    vel = frame[VEL].to_numpy(np.float64)
    args = SimpleNamespace(**settings, workers=workers)
    if not len(frame):
        return frame.copy(), frame.copy(), pd.DataFrame(columns=["removal_region_id"]), {
            "input_rows": 0, "final_rows": 0, "removed_rows": 0,
            "original_removed": 0, "velocity_additions_removed": 0}
    saved = checkpoint.load("cleanup_features") if checkpoint else None
    required = {"compatible_neighbour_count", "local_radius_q90_kpc", "velocity_tangent_alignment",
                "velocity_direction_coherence", "local_axis_ratio_1_to_2", "local_linearity_f1", "orbital_pole_coherence"}
    if saved is not None and required.issubset(saved) and all(len(a) == len(frame) for a in saved.values()):
        features = saved
        print("[resume] Existing V3 cleanup features", flush=True)
    else:
        features = legacy.orbit_conditioned_features(
            xyz, vel, neighbours=args.spatial_neighbours,
            pole_angle_deg=args.max_pole_angle_deg, velocity_angle_deg=args.max_velocity_angle_deg,
            max_velocity_difference=args.max_velocity_difference_kms,
            batch_size=batch_size, workers=workers)
        if checkpoint:
            checkpoint.save("cleanup_features", **features)
    raw_core = ((features["compatible_neighbour_count"] >= args.minimum_compatible_neighbours)
                & (features["local_radius_q90_kpc"] >= args.core_min_radius_kpc)
                & (features["velocity_tangent_alignment"] < args.core_max_tangent_alignment)
                & (features["velocity_direction_coherence"] < args.core_max_velocity_coherence))
    core = legacy.supported_core_mask(xyz, raw_core, support_neighbours=args.core_support_neighbours,
                                     support_radius=args.core_support_radius_kpc, workers=workers)
    candidate, distance = legacy.expand_from_core(xyz, core, features, args)
    labels = legacy.removed_region_labels(xyz, candidate, link_radius=args.region_link_kpc, workers=workers)
    metrics = legacy.region_metrics(xyz, labels, features)
    if len(metrics):
        accepted = ((metrics["N"] >= args.region_min_particles)
                    & (metrics["global_axis_ratio_1_to_2"] < args.region_max_axis_ratio))
        metrics["removed_by_global_shape_rule"] = accepted
        accepted_ids = metrics.loc[accepted, "removal_region_id"].to_numpy(np.int32)
    else:
        metrics = pd.DataFrame(columns=["removal_region_id", "N", "removed_by_global_shape_rule"])
        accepted_ids = np.empty(0, np.int32)
    removed = candidate & np.isin(labels, accepted_ids)
    annotated = frame.copy()
    for name, value in features.items():
        annotated["cleanup_" + name] = value
    annotated["cleanup_raw_core"] = raw_core
    annotated["cleanup_supported_core"] = core
    annotated["cleanup_candidate_remove"] = candidate
    annotated["cleanup_distance_to_core_kpc"] = distance
    annotated["cleanup_region_id"] = np.where(removed, labels, -1)
    annotated["cleanup_removed"] = removed
    annotated["cleanup_version"] = legacy.VERSION
    final, rejected = annotated.loc[~removed].copy(), annotated.loc[removed].copy()
    original = frame["is_original_pca"].to_numpy(bool)
    audit = {"input_rows": len(frame), "final_rows": len(final), "removed_rows": len(rejected),
             "original_removed": int(np.sum(original & removed)),
             "velocity_additions_removed": int(np.sum(~original & removed)),
             "original_retained": int(np.sum(original & ~removed)),
             "velocity_additions_retained": int(np.sum(~original & ~removed)),
             "cleanup_version": legacy.VERSION,
             "interpretation": "Existing heuristic cleanup; removals are not ground-truth non-stream labels."}
    a = set(final["phase_row_index"])
    b = set(rejected["phase_row_index"])
    if a & b or a | b != set(frame["phase_row_index"]):
        raise AssertionError("Cleanup did not form an exact reversible partition.")
    return final, rejected, metrics, audit
