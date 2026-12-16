"""Local track support for velocity-v2 additions, not a replacement XYZ PCA.

The existing velocity-v2 stage supplies candidates. This independent gate
uses XYZ and VXYZ from the FULL shell to test the surroundings of each new
candidate. Original PCA members are always preserved by this stage.

Moments are compressed into small XYZ/velocity cells for speed. Full counts,
means and within-cell spatial covariance are retained. Cells are numerical
quadrature, not discovered streams. No progenitor, abundance, halo number,
external stream catalogue or hand-drawn boundary enters this algorithm.

For the local track check, the surrounding annulus and central cylinder have
the same length. The annular count is divided by the annulus-to-centre volume
ratio. The contrast is (central count + 1) / (rescaled annular count + 1).

The thresholds are explicit exploratory choices, NOT calibrated probabilities.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

VERSION = "2.1.0-local-track-guard-experimental"
FIELDS = ["passes", "passing_scales", "axis_ratio", "tube_contrast", "radius_kpc",
          "rms_span_kpc", "perpendicular_offset_sigma", "coherent_cells",
          "center_x", "center_y", "center_z", "tangent_x", "tangent_y", "tangent_z",
          "width_kpc"]
COL = {key: i for i, key in enumerate(FIELDS)}
DEFAULTS = {
    "position_cell_kpc": 1.0,
    "velocity_cell_kms": 10.0,
    "patch_radii_kpc": [8.0, 16.0, 28.0],
    "maximum_neighbour_cells": 2048,
    "minimum_coherent_cells": 8,
    "minimum_coherent_particles": 24,
    "maximum_velocity_difference_kms": 90.0,
    "minimum_velocity_cosine": 0.5,
    "minimum_axis_ratio": 1.55,
    "minimum_rms_span_kpc": 8.0,
    "minimum_tube_contrast": 2.0,
    "tube_inner_radius_fraction": 0.35,
    "tube_outer_radius_fraction": 0.70,
    "tube_half_length_fraction": 0.70,
    "maximum_perpendicular_sigma": 2.5,
    "minimum_width_kpc": 0.25,
    "batch_size": 128,
    "workers": 6,
}


def validate_settings(c):
    if set(c) != set(DEFAULTS):
        raise ValueError("Guard settings differ from the documented keys.")
    radii = c["patch_radii_kpc"]
    if len(radii) < 2 or list(radii) != sorted(set(radii)) or min(radii) <= 0:
        raise ValueError("Use at least two positive, increasing physical radii.")
    for key in ("maximum_neighbour_cells", "minimum_coherent_cells",
                "minimum_coherent_particles", "batch_size", "workers"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key, value in c.items():
        if isinstance(value, (int, float)) and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"Invalid guard setting {key}.")
    if not 0 < c["minimum_velocity_cosine"] < 1:
        raise ValueError("Velocity cosine must be strictly between zero and one.")
    inner, outer, half = [c[k] for k in ("tube_inner_radius_fraction",
                                       "tube_outer_radius_fraction", "tube_half_length_fraction")]
    if not 0 < inner < outer or outer**2 + half**2 >= 1:
        raise ValueError("Comparison cylinders must fit entirely within the query sphere.")
    if c["minimum_axis_ratio"] <= 1 or c["minimum_tube_contrast"] <= 1:
        raise ValueError("Elongation and contrast must exceed unity.")


def compress_cells(xyz, velocity, c):
    """Preserve raw spatial moments inside each small six-dimensional cell."""
    xyz = np.asarray(xyz, np.float64)
    velocity = np.asarray(velocity, np.float64)
    if xyz.shape != velocity.shape or xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Expected matched N-by-3 position and velocity arrays.")
    if not np.isfinite(xyz).all() or not np.isfinite(velocity).all():
        raise ValueError("Non-finite position or velocity.")
    # Recentring makes the compression independent of a rigid translation.
    origin = np.min(xyz, axis=0)
    v_origin = np.min(velocity, axis=0)
    keys = np.c_[np.floor((xyz-origin) / c["position_cell_kpc"]),
                 np.floor((velocity-v_origin) / c["velocity_cell_kms"])].astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = np.bincount(inverse).astype(np.float64)
    n = len(count)
    x_mean = np.column_stack([np.bincount(inverse, weights=xyz[:, j], minlength=n) / count
                              for j in range(3)])
    v_mean = np.column_stack([np.bincount(inverse, weights=velocity[:, j], minlength=n) / count
                              for j in range(3)])
    # Centred residuals avoid loss of precision in E[x*x] - E[x]E[x].
    residual = xyz - x_mean[inverse]
    covariance = np.empty((n, 3, 3), np.float64)
    for i in range(3):
        for j in range(i, 3):
            covariance[:, i, j] = covariance[:, j, i] = (
                np.bincount(inverse, weights=residual[:, i] * residual[:, j], minlength=n) / count)
    return {"x": x_mean, "v": v_mean, "count": count, "covariance": covariance,
            "inverse": inverse.astype(np.int32)}


def evaluate_patches(cells, centers, c, checkpoint=None, log=print):
    """Each new section must pass locally; component anchor counts give no waiver.

    Spatial covariance is computed only among kinematically compatible cells.
    A central cylinder is compared with a same-length surrounding annular
    cylinder. Counts are divided by their volumes; both fit inside the actual
    query sphere, including when the neighbour-count cap clips a large radius.
    This is a density contrast diagnostic, not statistical significance.
    """
    validate_settings(c)
    x, v, count, within = (cells[k] for k in ("x", "v", "count", "covariance"))
    centers = np.asarray(centers, np.int64)
    result = np.zeros((len(centers), len(FIELDS)), np.float32)
    if len(x) < c["minimum_coherent_cells"]:
        return result
    tree = cKDTree(x)
    # The extra neighbour tells us whether the count cap truncates the sphere.
    k = min(c["maximum_neighbour_cells"] + 1, len(x))
    batch_size = c["batch_size"]
    for start in range(0, len(centers), batch_size):
        end = min(start + batch_size, len(centers))
        name = f"track_batch_{start:09d}_{end:09d}"
        saved = checkpoint.load(name) if checkpoint else None
        if saved is not None and saved.get("metrics", np.empty(0)).shape == (end-start, len(FIELDS)):
            result[start:end] = saved["metrics"]
            if start == 0 or end == len(centers) or start % (10*batch_size) == 0:
                log(f"[resume] track patches {end:,}/{len(centers):,}")
            continue
        query = centers[start:end]
        dist, idx = tree.query(x[query], k=k, workers=c["workers"])
        if k == 1:
            dist, idx = dist[:, None], idx[:, None]
        # Limit the sphere at the first omitted cell, not the requested radius.
        cap = (dist[:, -1] * (1.0 - 1e-10)
               if len(x) > c["maximum_neighbour_cells"] else np.full(len(query), np.inf))
        idx, dist = idx[:, :c["maximum_neighbour_cells"]], dist[:, :c["maximum_neighbour_cells"]]
        dx = x[idx] - x[query, None, :]
        dv = np.linalg.norm(v[idx] - v[query, None, :], axis=2)
        vn = np.linalg.norm(v[idx], axis=2) * np.linalg.norm(v[query], axis=1)[:, None]
        cosine = np.einsum("bki,bi->bk", v[idx], v[query]) / np.maximum(vn, 1e-12)
        compatible = (dv <= c["maximum_velocity_difference_kms"]) & (
            (cosine >= c["minimum_velocity_cosine"]) | (vn < 1e-12))
        # Each row keeps the best passing scale, or best diagnostic if none pass.
        chosen = np.zeros((len(query), len(FIELDS)), np.float64)
        best_score = np.full(len(query), -np.inf)
        best_pass_score = np.full(len(query), -np.inf)
        n_pass = np.zeros(len(query), np.int16)
        prior_radius = np.zeros(len(query))
        for requested in c["patch_radii_kpc"]:
            radius = np.minimum(requested, cap)
            valid = compatible & (dist <= radius[:, None])
            weights = valid * count[idx]
            total = np.maximum(weights.sum(axis=1), 1)
            mean = np.einsum("bk,bki->bi", weights, dx) / total[:, None]
            centered = dx - mean[:, None, :]
            cov = (np.einsum("bk,bki,bkj->bij", weights, centered, centered, optimize=True)
                   + np.einsum("bk,bkij->bij", weights, within[idx], optimize=True)) / total[:, None, None]
            eigen, vectors = np.linalg.eigh(cov)
            eigen = np.maximum(eigen, 0)
            axis = vectors[:, :, 2]
            ar = np.sqrt(eigen[:, 2] / np.maximum(eigen[:, 1], 1e-12))
            # Four principal RMS lengths is a scale diagnostic, not an exact
            # geometric length or an assumption that the profile is Gaussian.
            span = 4 * np.sqrt(eigen[:, 2])
            width = np.maximum(np.sqrt(eigen[:, 1]), c["minimum_width_kpc"])
            axial_offset = np.sum(mean * axis, axis=1)
            perp_offset = np.sqrt(np.maximum(0, np.sum(mean*mean, axis=1) - axial_offset**2)) / width
            longitudinal = np.einsum("bki,bi->bk", dx, axis)
            transverse2 = np.maximum(0, np.sum(dx*dx, axis=2) - longitudinal**2)
            length_mask = np.abs(longitudinal) <= (c["tube_half_length_fraction"] * radius)[:, None]
            inner2 = (c["tube_inner_radius_fraction"] * radius)[:, None]**2
            outer2 = (c["tube_outer_radius_fraction"] * radius)[:, None]**2
            central = valid & length_mask & (transverse2 <= inner2)
            surround = valid & length_mask & (transverse2 > inner2) & (transverse2 <= outer2)
            n_inner = np.sum(count[idx] * central, axis=1)
            n_outer = np.sum(count[idx] * surround, axis=1)
            volume_ratio = (c["tube_outer_radius_fraction"]**2 - c["tube_inner_radius_fraction"]**2) / c["tube_inner_radius_fraction"]**2
            # Rescale the annular count to the central volume before adding one to both counts.
            contrast = (n_inner + 1.0) / (n_outer / volume_ratio + 1.0)
            n_cells = valid.sum(axis=1)
            ok = ((n_cells >= c["minimum_coherent_cells"])
                  & (total >= c["minimum_coherent_particles"])
                  & (ar >= c["minimum_axis_ratio"])
                  & (span >= c["minimum_rms_span_kpc"])
                  & (contrast >= c["minimum_tube_contrast"])
                  & (perp_offset <= c["maximum_perpendicular_sigma"]))
            # A capped sphere repeated at later requested radii is not a new
            # scale confirmation. It may still have a useful model.
            n_pass += ok & (radius > prior_radius * 1.1)
            prior_radius = radius
            score = np.minimum(ar, 20) * np.log1p(contrast) / (1 + perp_offset)
            use = (ok & (score > best_pass_score)) | ((best_pass_score == -np.inf) & (score > best_score))
            candidate = np.column_stack((ok, n_pass, ar, contrast, radius, span,
                                         perp_offset, n_cells, x[query] + mean, axis, width))
            chosen[use] = candidate[use]
            best_score = np.maximum(best_score, score)
            best_pass_score = np.maximum(best_pass_score, np.where(ok, score, -np.inf))
        chosen[:, COL["passes"]] = np.isfinite(best_pass_score)
        chosen[:, COL["passing_scales"]] = n_pass
        result[start:end] = chosen
        if checkpoint:
            checkpoint.save(name, metrics=result[start:end])
        if start == 0 or end == len(centers) or start % (10*batch_size) == 0:
            log(f"[saved] track patches {end:,}/{len(centers):,}; passing={int(result[:end, COL['passes']].sum()):,}")
    return result


def screen_additions(xyz, velocity, candidate_ids, original_mask, c=None, checkpoint=None, log=print):
    """Return the retained NEW candidate IDs and one audit row per candidate.

    Inputs use array indices. Persistent output identity remains the separately
    checked phase_row_index. Candidates must be a unique subset of new rows.
    """
    c = dict(DEFAULTS) if c is None else c
    validate_settings(c)
    ids = np.asarray(candidate_ids, np.int64)
    original_mask = np.asarray(original_mask, bool)
    if len(original_mask) != len(xyz) or np.any(ids < 0) or np.any(ids >= len(xyz)):
        raise ValueError("Candidate index or original mask does not match the shell.")
    if len(np.unique(ids)) != len(ids) or np.any(original_mask[ids]):
        raise ValueError("The guard accepts unique NEW candidate indices, never original rows.")
    if not len(ids):
        return ids.copy(), np.empty((0, len(FIELDS)), np.float32)
    log("[guard] Compressing full-shell XYZ/VXYZ moments; no abundance/progenitor labels used.")
    cells = compress_cells(xyz, velocity, c)
    centers, maps = np.unique(cells["inverse"][ids], return_inverse=True)
    log(f"[guard] {len(xyz):,} shell rows -> {len(cells['x']):,} moment cells; {len(centers):,} candidate locations")
    patch = evaluate_patches(cells, centers, c, checkpoint, log)
    metrics = patch[maps].copy()
    # Enforce the fitted transverse width on each actual particle, rather than
    # assuming that every particle in a passing moment cell passes as well.
    residual = np.asarray(xyz)[ids] - metrics[:, COL["center_x"]:COL["center_x"]+3]
    tangent = metrics[:, COL["tangent_x"]:COL["tangent_x"]+3]
    along = np.sum(residual*tangent, axis=1)
    perpendicular = np.sqrt(np.maximum(0, np.sum(residual*residual, axis=1)-along*along))
    normalized = perpendicular / np.maximum(metrics[:, COL["width_kpc"]], c["minimum_width_kpc"])
    metrics[:, COL["perpendicular_offset_sigma"]] = normalized
    metrics[:, COL["passes"]] *= normalized <= c["maximum_perpendicular_sigma"]
    return ids[metrics[:, COL["passes"]] > 0], metrics
