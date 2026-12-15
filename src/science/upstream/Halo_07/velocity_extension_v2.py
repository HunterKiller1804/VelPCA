"""Experimental cross-validated local-flow extension of an UNCHANGED PCA set.

Only XYZ, VXYZ and original membership affect selection. No orbital-pole map,
chemistry, progenitor label or external catalogue is used. This is not PyMGC3.
The numerical evidence fields are diagnostics, not calibrated probabilities.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

VERSION = "2.0.0-experimental-local-flow"
SCALAR_FIELDS = ["support", "seed", "valid_scales", "chosen_k", "sigma_kms",
                 "cv_fraction", "center_error_kms", "radius_kpc", "local_axis_ratio", "evidence"]
MODEL_FIELDS = [f"b{i}" for i in range(3)] + [f"a{i}{j}" for i in range(3) for j in range(3)]
FIELDS = SCALAR_FIELDS + MODEL_FIELDS
COL = {name: i for i, name in enumerate(FIELDS)}


def validate_settings(c):
    scales = c["neighbour_scales"]
    if (len(scales) < 2 or any(type(k) is not int for k in scales)
            or scales != sorted(set(scales)) or min(scales) < 24):
        raise ValueError("Use at least two increasing, distinct neighbour scales, all >=24.")
    integer_fields = ["robust_iterations", "minimum_validation_count", "seed_minimum_scales",
                      "graph_query_neighbours", "graph_keep_neighbours", "max_growth_hops",
                      "minimum_support_degree", "extension_minimum_anchors",
                      "standalone_minimum_particles", "standalone_minimum_seeds"]
    if any(type(c[name]) is not int for name in integer_fields):
        raise ValueError("Neighbour counts, iterations, hop counts and component counts must be integers.")
    for name, value in c.items():
        if isinstance(value, (int, float)) and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"Velocity setting {name} must be finite and positive.")
    if not 0 < c["minimum_validation_fraction"] <= c["seed_validation_fraction"] <= 1:
        raise ValueError("Validation fractions must satisfy 0 < support <= seed <= 1.")
    if not 2 <= c["seed_minimum_scales"] <= len(scales):
        raise ValueError("Strong seeds need at least two scales, no more than the number supplied.")
    if c["seed_max_sigma_kms"] > c["max_sigma_kms"]:
        raise ValueError("Seed sigma must not be looser than support sigma.")
    if c["graph_keep_neighbours"] > c["graph_query_neighbours"]:
        raise ValueError("graph_keep_neighbours cannot exceed graph_query_neighbours.")


def fold_ids(ids):
    """Stable, label-free split keyed only by particle row ID, not row order."""
    z = np.asarray(ids, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> np.uint64(31))) & np.uint64(1)).astype(bool)


def masked_median(value, valid, fallback):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        answer = np.nanmedian(np.where(valid, value, np.nan), axis=1)
    return np.where(np.isfinite(answer), answer, fallback)


def tukey(norm, cutoff):
    ratio = norm / np.maximum(cutoff[:, None], 1e-12)
    return np.square(np.maximum(0.0, 1.0 - ratio * ratio)) * (ratio < 1.0)


def fit_velocity_field(design, v_neighbour, v_center, train, space_weight, c):
    """Robust affine fit on one fold; query particle is not among its rows.

    Initial velocity gating locates a mode. Subsequent weights follow model
    residuals, so a resolved gradient need not stay within the initial window.
    Ridge regularizes unconstrained transverse slopes of a thin stream.
    """
    batch = len(design)
    dv = np.linalg.norm(v_neighbour - v_center[:, None, :], axis=2)
    weights = train * space_weight * tukey(dv, np.full(batch, c["initial_velocity_window_kms"]))
    beta = np.zeros((batch, 4, 3), np.float64)
    sigma = np.full(batch, c["noise_floor_kms"])
    for iteration in range(c["robust_iterations"] + 1):
        sw = weights.sum(axis=1)
        lhs = np.einsum("bki,bk,bkj->bij", design, weights, design, optimize=True)
        rhs = np.einsum("bki,bk,bkj->bij", design, weights, v_neighbour, optimize=True)
        regularizer = c["ridge"] * np.maximum(sw, 1.0)
        lhs[:, 0, 0] += 1e-9
        for axis in range(1, 4):
            lhs[:, axis, axis] += regularizer
        beta = np.linalg.solve(lhs, rhs)
        residual = np.linalg.norm(v_neighbour - np.einsum("bki,bij->bkj", design, beta), axis=2)
        # A robust working 1D scale (Gaussian norm median / chi_3 median).
        # It is not asserted to be an unbiased population-dispersion estimator.
        active = train & (weights > 0.02)
        sigma = np.maximum(masked_median(residual, active, np.inf) / 1.538172254,
                           c["noise_floor_kms"])
        if iteration < c["robust_iterations"]:
            cutoff = np.minimum(3.5 * sigma, 3.5 * c["max_sigma_kms"])
            weights = train * space_weight * tukey(residual, cutoff)
    sw = weights.sum(axis=1)
    neff = sw * sw / np.maximum(np.square(weights).sum(axis=1), 1e-12)
    return beta, sigma, neff


def validate_fold(beta, sigma, design, neighbour_velocity, validation, c):
    """All spatially held-out neighbours are tested, not just velocity-preselected ones."""
    predicted = np.einsum("bki,bij->bkj", design, beta)
    residual = np.linalg.norm(neighbour_velocity - predicted, axis=2)
    followers = validation & (residual <= (c["member_sigma"] * sigma)[:, None])
    n_test, n_follow = validation.sum(axis=1), followers.sum(axis=1)
    fraction = n_follow / np.maximum(n_test, 1)
    cv_sigma = np.sqrt(np.sum(np.where(followers, residual * residual, 0.0), axis=1)
                       / (3.0 * np.maximum(n_follow, 1)))
    good = ((n_follow >= c["minimum_validation_count"])
            & (fraction >= c["minimum_validation_fraction"])
            & (cv_sigma <= c["max_validation_to_training_ratio"] * sigma))
    return good, fraction, cv_sigma, followers


def scale_features(x0, v0, neighbours_x, neighbours_v, distance, valid, fold, c):
    radius = np.max(np.where(valid, distance, 0), axis=1)
    scale = np.maximum(radius, 1e-6)
    dx = neighbours_x - x0[:, None, :]
    design = np.concatenate((np.ones((*distance.shape, 1)), dx / scale[:, None, None]), axis=2)
    space_weight = np.exp(-0.5 * np.square(distance / scale[:, None])) * valid
    train_a, train_b = valid & ~fold, valid & fold
    a, sa, na = fit_velocity_field(design, neighbours_v, v0, train_a, space_weight, c)
    b, sb, nb = fit_velocity_field(design, neighbours_v, v0, train_b, space_weight, c)
    ga, fa, ca, followers_a = validate_fold(a, sa, design, neighbours_v, train_b, c)
    gb, fb, cb, followers_b = validate_fold(b, sb, design, neighbours_v, train_a, c)
    ea = np.linalg.norm(v0 - a[:, 0, :], axis=1)
    eb = np.linalg.norm(v0 - b[:, 0, :], axis=1)
    sigma = np.maximum.reduce([sa, sb, ca, cb])
    fraction = np.minimum(fa, fb)
    center_error = np.maximum(ea, eb)
    agreement = np.linalg.norm(a[:, 0, :] - b[:, 0, :], axis=1)
    valid_model = (ga & gb & (na >= c["minimum_training_effective"])
                   & (nb >= c["minimum_training_effective"])
                   & (sigma <= c["max_sigma_kms"])
                   & (ea <= c["member_sigma"] * sa)
                   & (eb <= c["member_sigma"] * sb)
                   & (agreement <= c["member_sigma"] * np.maximum(sa, sb)))
    beta = 0.5 * (a + b)
    gradient = beta[:, 1:, :] / scale[:, None, None]  # position-axis, velocity-axis
    followers = followers_a | followers_b
    count = np.maximum(followers.sum(axis=1), 1)
    mean = np.einsum("bk,bki->bi", followers, dx) / count[:, None]
    d = dx - mean[:, None, :]
    cov = np.einsum("bk,bki,bkj->bij", followers, d, d, optimize=True) / count[:, None, None]
    ev = np.maximum(np.linalg.eigvalsh(cov), 0)
    shape = np.sqrt(ev[:, 2] / np.maximum(ev[:, 1], 1e-12))
    shape = np.where(followers.sum(axis=1) >= 6, np.minimum(shape, 1e4), 1.0)
    evidence = fraction / ((1 + sigma / c["seed_max_sigma_kms"])
                           * (1 + center_error / np.maximum(sigma, 1e-9)))
    evidence[~valid_model] = -1.0
    strong = valid_model & (sigma <= c["seed_max_sigma_kms"]) & (fraction >= c["seed_validation_fraction"])
    return valid_model, strong, sigma, fraction, center_error, radius, shape, evidence, beta[:, 0, :], gradient


def compute_features(xyz, velocity, row_ids, c, batch_size=1200, workers=6, checkpoint=None, log=print):
    validate_settings(c)
    n = len(xyz)
    result = np.zeros((n, len(FIELDS)), np.float32)
    result[:, COL["sigma_kms"]] = np.inf
    result[:, COL["center_error_kms"]] = np.inf
    result[:, COL["evidence"]] = -1
    if n < min(c["neighbour_scales"]) + 1:
        return result
    tree = cKDTree(xyz)
    all_folds = fold_ids(row_ids)
    query_k = min(max(c["neighbour_scales"]) + 1, n)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        name = f"velocity_batch_{start:09d}_{end:09d}"
        saved = checkpoint.load(name) if checkpoint else None
        if saved is not None and saved.get("features", np.empty(0)).shape == (end-start, len(FIELDS)):
            result[start:end] = saved["features"]
            log(f"[resume] velocity neighbours {end:,}/{n:,}")
            continue
        dist, index = tree.query(xyz[start:end], k=query_k, workers=workers)
        # Explicit self exclusion; do not assume the nearest item is the query
        # in catalogues with coincident positions but distinct row identifiers.
        dist[index == np.arange(start, end)[:, None]] = np.inf
        order = np.lexsort((row_ids[index], dist), axis=1)
        index = np.take_along_axis(index, order, axis=1)[:, :query_k-1]
        dist = np.take_along_axis(dist, order, axis=1)[:, :query_k-1]
        available = np.isfinite(dist) & (dist <= c["max_patch_radius_kpc"])
        safe_dist = np.where(np.isfinite(dist), dist, c["max_patch_radius_kpc"] * 10)
        local = result[start:end].copy()
        strong_scales = np.zeros(end-start, np.int16)
        for k in c["neighbour_scales"]:
            take = min(k, index.shape[1])
            # A clipped neighbourhood is permitted at the spatial radius cap,
            # but never count two requested scales using identical neighbour sets.
            if k > index.shape[1] or (k != c["neighbour_scales"][0] and take <= c["neighbour_scales"][0]):
                continue
            idx = index[:, :take]
            val = available[:, :take]
            output = scale_features(xyz[start:end], velocity[start:end], xyz[idx], velocity[idx],
                                    safe_dist[:, :take], val, all_folds[idx], c)
            good, strong, sigma, frac, error, radius, shape, evidence, b, a = output
            # Nested radii with no newly admitted neighbours are not independent
            # scale confirmation. Require >=25% more valid neighbours than the
            # preceding requested scale for a second strong-scale vote.
            previous_k = c["neighbour_scales"][c["neighbour_scales"].index(k)-1] if k != c["neighbour_scales"][0] else 0
            distinct = np.ones(end-start, bool) if previous_k == 0 else (
                val.sum(axis=1) >= np.maximum(1, available[:, :previous_k].sum(axis=1)) * 1.25)
            local[:, COL["valid_scales"]] += (good & distinct)
            strong_scales += (strong & distinct)
            use = evidence > local[:, COL["evidence"]]
            for name_, values in (("chosen_k", np.full(end-start, k)), ("sigma_kms", sigma),
                                  ("cv_fraction", frac), ("center_error_kms", error), ("radius_kpc", radius),
                                  ("local_axis_ratio", shape), ("evidence", evidence)):
                local[use, COL[name_]] = values[use]
            local[use, COL["b0"]:COL["b0"]+3] = b[use]
            local[use, COL["a00"]:COL["a00"]+9] = a[use].reshape(-1, 9)
        local[:, COL["support"]] = local[:, COL["valid_scales"]] >= 1
        local[:, COL["seed"]] = strong_scales >= c["seed_minimum_scales"]
        result[start:end] = local
        if checkpoint:
            checkpoint.save(name, features=local)
        log(f"[saved] velocity neighbours {end:,}/{n:,}; support in batch={int(local[:, COL['support']].sum()):,}")
    return result


def accepted_edges(xyz, velocity, features, c, batch_size=1200, workers=6):
    """Symmetric UNION of approved directed kNN proposals, never right>left filtering."""
    n = len(xyz)
    if n < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    tree = cKDTree(xyz)
    k = min(c["graph_query_neighbours"] + 1, n)
    b = features[:, COL["b0"]:COL["b0"]+3].astype(np.float64)
    a = features[:, COL["a00"]:COL["a00"]+9].astype(np.float64).reshape(-1, 3, 3)
    noise = features[:, COL["sigma_kms"]].astype(np.float64)
    radius = features[:, COL["radius_kpc"]]
    left_chunks, right_chunks = [], []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        distance, other = tree.query(xyz[start:end], k=k, workers=workers)
        left = np.broadcast_to(np.arange(start, end)[:, None], other.shape)
        dx = xyz[other] - xyz[start:end, None, :]
        predicted_other = b[start:end, None, :] + np.einsum("bki,bij->bkj", dx, a[start:end])
        predicted_self = b[other] - np.einsum("bki,bkij->bkj", dx, a[other])
        err_other = np.linalg.norm(velocity[other] - predicted_other, axis=2)
        err_self = np.linalg.norm(velocity[start:end, None, :] - predicted_self, axis=2)
        tol_i = (c["graph_sigma"] * noise[start:end])[:, None]
        tol_j = c["graph_sigma"] * noise[other]
        allowed = ((left != other) & (distance <= c["max_graph_link_kpc"])
                   & (distance <= radius[start:end, None]) & (distance <= radius[other])
                   & (err_other <= tol_i) & (err_self <= tol_j))
        # Retain the closest approved edges, not the closest unfiltered velocities.
        allowed &= np.cumsum(allowed, axis=1) <= c["graph_keep_neighbours"]
        left_chunks.append(left[allowed])
        right_chunks.append(other[allowed])
    left, right = np.concatenate(left_chunks), np.concatenate(right_chunks)
    if not len(left):
        return left, right
    pairs = np.column_stack((np.minimum(left, right), np.maximum(left, right)))
    pairs = np.unique(pairs, axis=0)
    return pairs[:, 0], pairs[:, 1]


def component_shape(points):
    if len(points) < 3:
        return 0.0, 1.0
    centered = points - np.mean(points, axis=0)
    eigen, vectors = np.linalg.eigh(centered.T @ centered / max(len(points)-1, 1))
    extent = np.diff(np.quantile(centered @ vectors, [0.01, 0.99], axis=0), axis=0)[0]
    return float(np.max(extent)), float(np.sqrt(max(eigen[-1], 0) / max(eigen[-2], 1e-12)))


def select_additions(xyz, velocity, is_original, features, c, batch_size=1200, workers=6):
    n = len(xyz)
    additions = np.zeros(n, bool)
    labels = np.full(n, -1, np.int32)
    reason = np.zeros(n, np.int8)  # 0=not added, 1=anchored extension, 2=standalone
    nodes = np.flatnonzero(features[:, COL["support"]] > 0)
    records = []
    if not len(nodes):
        return additions, labels, reason, pd.DataFrame(columns=["component_id", "decision"])
    f, x, v, original = features[nodes], xyz[nodes], velocity[nodes], is_original[nodes]
    left, right = accepted_edges(x, v, f, c, batch_size, workers)
    graph = coo_matrix((np.ones(2*len(left), np.float64),
                        (np.r_[left, right], np.r_[right, left])), shape=(len(nodes), len(nodes))).tocsr()
    strong = f[:, COL["seed"]] > 0
    seed_nodes = np.flatnonzero(strong | original)
    if len(seed_nodes):
        hops = dijkstra(graph, directed=False, indices=seed_nodes, min_only=True,
                        unweighted=True, limit=c["max_growth_hops"])
    else:
        hops = np.full(len(nodes), np.inf)
    degree = np.diff(graph.indptr)
    usable = (np.isfinite(hops) & ((degree >= c["minimum_support_degree"]) | original | strong))
    usable_ids = np.flatnonzero(usable)
    if not len(usable_ids):
        return additions, labels, reason, pd.DataFrame(columns=["component_id", "decision"])
    subgraph = graph[usable_ids][:, usable_ids]
    _, component = connected_components(subgraph, directed=False)
    # Group once: avoid an O(N * number_of_components) repeated scan.
    order = np.argsort(component, kind="stable")
    breaks = np.r_[0, np.flatnonzero(np.diff(component[order])) + 1, len(order)]
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        members = usable_ids[order[lo:hi]]
        label = int(component[order[lo]])
        full = nodes[members]
        labels[full] = label
        anchors = int(original[members].sum())
        seeds = int(strong[members].sum())
        novel = full[~is_original[full]]
        extent, axis_ratio = component_shape(xyz[full])
        local_shape = float(np.median(features[full, COL["local_axis_ratio"]]))
        extension = anchors >= c["extension_minimum_anchors"]
        standalone = (len(full) >= c["standalone_minimum_particles"]
                      and seeds >= c["standalone_minimum_seeds"]
                      and extent >= c["standalone_minimum_extent_kpc"]
                      and (axis_ratio >= c["standalone_minimum_axis_ratio"]
                           or local_shape >= c["standalone_minimum_local_axis_ratio"]))
        accepted = extension or standalone
        if accepted:
            additions[novel] = True
            reason[novel] = 1 if extension else 2
        records.append({"component_id": label, "particles": len(full), "original_anchors": anchors,
                        "strong_seeds": seeds, "new_particles": len(novel),
                        "extent_q01_q99_kpc": extent, "global_axis_ratio": axis_ratio,
                        "median_local_axis_ratio": local_shape,
                        "median_cv_sigma_kms": float(np.median(features[full, COL["sigma_kms"]])),
                        "decision": "anchored_extension" if extension else "standalone_candidate" if standalone else "not_added"})
    if np.any(additions & is_original):
        raise AssertionError("Velocity stage attempted to re-add an original particle.")
    return additions, labels, reason, pd.DataFrame(records)


def make_union(phase, is_original, additions, labels, reason, features):
    keep = is_original | additions
    frame = phase.loc[keep].copy().reset_index(drop=True)
    frame["is_original_pca"] = is_original[keep].astype(np.int8)
    frame["is_velocity_addition"] = additions[keep].astype(np.int8)
    frame["velocity_component_id"] = labels[keep]
    provenance = np.array(["not_added", "velocity_extension", "new_velocity_candidate"])[reason[keep]]
    provenance[is_original[keep]] = "original_pca_unchanged"
    frame["selection_source"] = provenance
    for field in SCALAR_FIELDS:
        frame["velocity_" + field] = features[keep, COL[field]]
    frame["velocity_version"] = VERSION
    if frame["phase_row_index"].duplicated().any() or int(frame["is_original_pca"].sum()) != int(is_original.sum()):
        raise AssertionError("Union did not preserve original membership uniquely.")
    return frame
