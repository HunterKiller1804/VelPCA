#!/usr/bin/env python3
"""
halo_pca.py

Local PCA labelling for x,y,z stellar-halo point clouds.

The spatial PCA stage in Sections 3.1 and 3.2 uses:

1. Multiscale PCA classification
2. Radius-dependent gap12 and ratio12 thresholds
3. A rule to combine the two scales
4. Dense-stream hardening using f1 >= 0.78 in the published recipe
5. A compact-component veto on the stream-candidate graph

The compact-component veto is added to remove compact blob-like stream-labelled
components without globally punishing real outer stellar streams.
"""

from __future__ import annotations

import math
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


EPS = 1e-30
BATCH = 50_000
EIG_CHUNK = 20_000


def parse_args() -> Namespace:
    ap = ArgumentParser(description="Local PCA labelling for x,y,z point clouds")

    ap.add_argument("inp", help="Input CSV with x,y,z columns")
    ap.add_argument("--out", default="halo_pca_results.csv", help="Output CSV")

    ap.add_argument("--multiscale", action="store_true")
    ap.add_argument("--k-small", type=int, default=20)
    ap.add_argument("--k-big", type=int, default=64)
    ap.add_argument("--weighting", choices=["uniform", "gaussian"], default="gaussian")
    ap.add_argument("--weighting-scale-small", type=float, default=0.30)
    ap.add_argument("--weighting-scale-big", type=float, default=0.55)
    ap.add_argument("--labeling-mode", choices=["variance"], default="variance")


    ap.add_argument("--dense-stream-hardening", action="store_true")
    ap.add_argument("--dense-stream-quantile", type=float, default=0.85)
    ap.add_argument("--dense-stream-f1-min", type=float, default=0.78)
    ap.add_argument(
        "--dense-stream-demote-to",
        choices=["cluster_3D"],
        default="cluster_3D",
    )

    ap.add_argument("--stream-component-gate", action="store_true")
    ap.add_argument("--component-neighbor-k", type=int, default=8)
    ap.add_argument(
        "--component-demote-to",
        choices=["cluster_3D"],
        default="cluster_3D",
    )

    ap.add_argument(
        "--compact-component-veto",
        action="store_true",
        help="Demote compact blob-like stream-labelled components.",
    )
    ap.add_argument(
        "--compact-veto-min-r",
        type=float,
        default=80.0,
        help="Apply compact veto only to components with mean radius >= this value.",
    )
    ap.add_argument(
        "--compact-veto-min-points",
        type=int,
        default=20,
        help="Apply compact veto only to components with at least this many points.",
    )
    ap.add_argument(
        "--compact-veto-max-extent",
        type=float,
        default=25.0,
        help="Demote if component principal-axis extent is <= this value.",
    )
    ap.add_argument(
        "--compact-veto-max-axis-ratio",
        type=float,
        default=1.90,
        help="Demote if component axis ratio is <= this value.",
    )
    ap.add_argument(
        "--compact-veto-max-f1",
        type=float,
        default=0.70,
        help="Demote if component global f1 is <= this value.",
    )

    ap.add_argument("--radial-adaptive", action="store_true")
    ap.add_argument("--radial-r0", type=float, default=55.0)
    ap.add_argument("--radial-r1", type=float, default=120.0)
    ap.add_argument("--gap12-inner", type=float, default=0.16)
    ap.add_argument("--gap12-outer", type=float, default=0.08)
    ap.add_argument("--ratio12-inner", type=float, default=1.55)
    ap.add_argument("--ratio12-outer", type=float, default=1.30)

    ap.add_argument("--adaptive-combine", action="store_true")
    ap.add_argument("--combine-r0", type=float, default=90.0)
    ap.add_argument("--combine-r1", type=float, default=150.0)
    ap.add_argument("--mid-single-stream-margin", type=float, default=0.08)

    ap.add_argument("--write-counts", action="store_true")

    return ap.parse_args()


def neighbour_weights(
    dist: np.ndarray,
    rk: np.ndarray,
    mode: str,
    scale: float,
) -> np.ndarray:
    if mode == "uniform":
        return np.ones_like(dist)

    sigma = np.maximum(rk[:, None] * scale, EPS)
    return np.exp(-0.5 * (dist / sigma) ** 2) + EPS


def radial_ramp(
    r: np.ndarray,
    r0: float,
    r1: float,
    inner: float,
    outer: float,
) -> np.ndarray:
    tau = np.clip((r - r0) / max(r1 - r0, 1e-6), 0.0, 1.0)
    return (inner * (1.0 - tau) + outer * tau).astype(np.float32)


def per_radial_bin_quantile(
    values: np.ndarray,
    r: np.ndarray,
    q: float,
) -> np.ndarray:
    bins = np.array([50, 60, 80, 120, 160, 220, 300], dtype=float)

    rb = np.digitize(r, bins)
    out = np.zeros_like(values, dtype=np.float32)

    q = float(np.clip(q, 0.0, 0.999))

    for b in range(0, len(bins) + 1):
        m = rb == b
        if m.any():
            out[m] = np.quantile(values[m], q)

    return out


def infer_labels_variance(
    f: np.ndarray,
    gap12_req: np.ndarray | float,
    ratio12_req: np.ndarray | float,
) -> np.ndarray:
    """Stream vote: gap12 OR ratio12; no absolute-f1 or sheet branch."""
    f1, f2 = f[:, 0], f[:, 1]
    gap12 = f1 - f2
    ratio12 = f1 / np.maximum(f2, EPS)
    one_d = (gap12 >= np.asarray(gap12_req)) | (ratio12 >= np.asarray(ratio12_req))
    labels = np.full(len(f), "cluster_3D", dtype=object)
    labels[one_d] = "stream_1D"
    return labels


def stream_margin_variance(
    f: np.ndarray,
    gap12_req: np.ndarray | float,
    ratio12_req: np.ndarray | float,
) -> np.ndarray:
    """Margin of the same two remaining votes used by the classifier."""
    f1, f2 = f[:, 0], f[:, 1]
    gap_margin = (f1 - f2) - np.asarray(gap12_req)
    ratio_margin = f1 / np.maximum(f2, EPS) - np.asarray(ratio12_req)
    return np.maximum(gap_margin, ratio_margin).astype(np.float32)


def combine_multiscale_adaptive(
    lab_s: np.ndarray,
    lab_b: np.ndarray,
    r_rem: np.ndarray,
    stream_margin_s: np.ndarray,
    stream_margin_b: np.ndarray,
    r0: float,
    r1: float,
    mid_single_stream_margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Retain the existing inner/middle/outer stream-combination rules."""
    inner = r_rem <= r0
    outer = r_rem >= r1
    middle = ~(inner | outer)
    s_stream = lab_s == "stream_1D"
    b_stream = lab_b == "stream_1D"
    stream_support = s_stream.astype(np.int32) + b_stream.astype(np.int32)
    strong_single_stream = (
        (s_stream & (stream_margin_s >= mid_single_stream_margin))
        | (b_stream & (stream_margin_b >= mid_single_stream_margin))
    )
    stream_mask = np.zeros(len(lab_s), dtype=bool)
    stream_mask[inner] = stream_support[inner] == 2
    stream_mask[outer] = stream_support[outer] >= 1
    stream_mask[middle] = (
        (stream_support[middle] == 2)
        | ((stream_support[middle] == 1) & strong_single_stream[middle])
    )
    return stream_mask, stream_support


def eig_from_cov(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, v = np.linalg.eigh(cov)
    idx = np.argsort(w)[::-1]
    return w[idx], v[:, idx]


def do_local_pca(
    x: np.ndarray,
    idx_all: np.ndarray,
    dist_all: np.ndarray,
    weighting: str,
    weighting_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = idx_all.shape

    lam = np.zeros((n, 3), dtype=np.float32)
    v1 = np.zeros((n, 3), dtype=np.float32)
    v3 = np.zeros((n, 3), dtype=np.float32)

    rk = dist_all[:, -1]
    weights_all = neighbour_weights(dist_all, rk, weighting, weighting_scale)

    for s in range(0, n, EIG_CHUNK):
        sl = slice(s, min(s + EIG_CHUNK, n))

        neigh = x[idx_all[sl]]
        weights = weights_all[sl]

        if weighting == "uniform":
            loc = np.median(neigh, axis=1, keepdims=True)
            a = neigh - loc
            cov = np.einsum("nki,nkj->nij", a, a) / max(k - 1, 1)

        else:
            norm = weights.sum(axis=1, keepdims=True) + EPS
            mu = np.einsum("nk,nkd->nd", weights, neigh) / norm[:, 0][:, None]

            a = neigh - mu[:, None, :]
            wnorm = weights / norm

            cov = np.einsum("nk,nki,nkj->nij", wnorm, a, a)

        # Same LAPACK eigensolver, descending argsort and per-vector sign rule,
        # evaluated on this bounded chunk of 3x3 covariance matrices at once.
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        order = np.argsort(eigenvalues, axis=1)[:, ::-1]
        eigenvalues = np.take_along_axis(eigenvalues, order, axis=1)
        eigenvectors = np.take_along_axis(eigenvectors, order[:, None, :], axis=2)
        first = eigenvectors[:, :, 0]
        third = eigenvectors[:, :, 2]
        first = np.where(first[:, 2, None] < 0, -first, first)
        third = np.where(third[:, 2, None] < 0, -third, third)
        lam[sl] = eigenvalues.astype(np.float32)
        v1[sl] = first.astype(np.float32)
        v3[sl] = third.astype(np.float32)

        print(f"eigs chunk {s:,}-{sl.stop:,}")

    return lam, v1, v3


def apply_stream_component_gate(
    x: np.ndarray,
    labels: np.ndarray,
    idx_small: np.ndarray,
    r: np.ndarray,
    neighbor_k: int,
    demote_to: str,
    compact_component_veto: bool = False,
    compact_veto_min_r: float = 80.0,
    compact_veto_min_points: int = 20,
    compact_veto_max_extent: float = 25.0,
    compact_veto_max_axis_ratio: float = 1.90,
    compact_veto_max_f1: float = 0.70,
) -> dict[str, np.ndarray | int]:
    n = len(labels)
    is_stream = labels == "stream_1D"

    component_id = np.full(n, -1, dtype=np.int32)
    component_points = np.zeros(n, dtype=np.int32)
    component_extent = np.full(n, np.nan, dtype=np.float32)
    component_axis_ratio = np.full(n, np.nan, dtype=np.float32)
    component_f1 = np.full(n, np.nan, dtype=np.float32)
    component_demoted = np.zeros(n, dtype=np.int32)
    component_mean_r = np.full(n, np.nan, dtype=np.float32)
    component_compact_vetoed = np.zeros(n, dtype=np.int32)

    stream_idx = np.flatnonzero(is_stream)

    if stream_idx.size == 0:
        return {
            "component_id": component_id,
            "component_points": component_points,
            "component_extent": component_extent,
            "component_axis_ratio": component_axis_ratio,
            "component_f1": component_f1,
            "component_demoted": component_demoted,
            "component_mean_r": component_mean_r,
            "component_compact_vetoed": component_compact_vetoed,
            "n_components": 0,
            "n_demoted_components": 0,
            "n_demoted_points": 0,
            "n_compact_vetoed_components": 0,
            "n_compact_vetoed_points": 0,
        }

    # Identical directed links interpreted as an undirected partition.
    # Isolated stream points remain singleton components. Numeric component
    # labels may be renumbered; member sets and per-point decisions are stable.
    kk = int(max(1, min(neighbor_k, idx_small.shape[1])))
    left = np.repeat(stream_idx, kk)
    right = idx_small[stream_idx, :kk].ravel()
    linked = is_stream[right]
    local = np.full(n, -1, dtype=np.int64)
    local[stream_idx] = np.arange(len(stream_idx))
    graph = coo_matrix((np.ones(int(linked.sum()), dtype=np.bool_),
                        (local[left[linked]], local[right[linked]])),
                       shape=(len(stream_idx), len(stream_idx))).tocsr()
    n_components, inv = connected_components(graph, directed=False)
    n_components = int(n_components)
    component_id[stream_idx] = inv.astype(np.int32)
    # Stable grouping preserves the original ascending particle order within
    # each component, including the order used by means/covariances/quantiles.
    grouped = np.argsort(inv, kind="stable")
    boundaries = np.r_[0, np.cumsum(np.bincount(inv, minlength=n_components))]


    n_demoted_components = 0
    n_demoted_points = 0
    n_compact_vetoed_components = 0
    n_compact_vetoed_points = 0

    for cid in range(n_components):
        pts = stream_idx[grouped[boundaries[cid]:boundaries[cid+1]]]
        m = int(pts.size)

        component_points[pts] = m

        xc = x[pts]

        mean_r = float(np.mean(r[pts])) if m > 0 else 0.0

        component_mean_r[pts] = mean_r

        if m < 3:
            extent1 = 0.0
            axis_ratio = 0.0
            f1_global = 0.0

        else:
            mu = xc.mean(axis=0)
            a = xc - mu

            cov = (a.T @ a) / max(m - 1, 1)

            w, v = np.linalg.eigh(cov)
            order = np.argsort(w)[::-1]

            w = w[order]
            v = v[:, order]

            f = w / (w.sum() + EPS)
            f1_global = float(f[0])

            proj = a @ v

            ext = (
                np.percentile(proj, 95, axis=0)
                - np.percentile(proj, 5, axis=0)
            )

            extent1 = float(ext[0])
            transverse = float(max(ext[1], ext[2], EPS))
            axis_ratio = extent1 / transverse

        component_extent[pts] = extent1
        component_axis_ratio[pts] = axis_ratio
        component_f1[pts] = f1_global

        compact_veto_component = (
            bool(compact_component_veto)
            and (mean_r >= float(compact_veto_min_r))
            and (m >= int(compact_veto_min_points))
            and (extent1 <= float(compact_veto_max_extent))
            and (
                (axis_ratio <= float(compact_veto_max_axis_ratio))
                or (f1_global <= float(compact_veto_max_f1))
            )
        )

        if compact_veto_component:
            labels[pts] = demote_to
            component_demoted[pts] = 1

            n_demoted_components += 1
            n_demoted_points += m

            if compact_veto_component:
                component_compact_vetoed[pts] = 1
                n_compact_vetoed_components += 1
                n_compact_vetoed_points += m

    return {
        "component_id": component_id,
        "component_points": component_points,
        "component_extent": component_extent,
        "component_axis_ratio": component_axis_ratio,
        "component_f1": component_f1,
        "component_demoted": component_demoted,
        "component_mean_r": component_mean_r,
        "component_compact_vetoed": component_compact_vetoed,
        "n_components": n_components,
        "n_demoted_components": n_demoted_components,
        "n_demoted_points": n_demoted_points,
        "n_compact_vetoed_components": n_compact_vetoed_components,
        "n_compact_vetoed_points": n_compact_vetoed_points,
    }


def main() -> None:
    args = parse_args()

    if not args.multiscale:
        raise ValueError("This version expects --multiscale.")

    if args.labeling_mode != "variance":
        raise ValueError("This version only supports --labeling-mode variance.")

    inp = Path(args.inp)

    df = pd.read_csv(inp)

    if {"x", "y", "z"} - set(df.columns):
        raise KeyError("Input CSV must have x,y,z columns.")

    x = df[["x", "y", "z"]].to_numpy(dtype=float)

    n = len(x)
    print(f"Loaded {n:,} points from {inp.name}")

    k_small = int(args.k_small)
    k_big = int(args.k_big)
    k_fit = max(k_small, k_big)

    if k_fit < 2:
        raise ValueError("k-small and k-big must be >= 2.")

    nbrs = NearestNeighbors(n_neighbors=k_fit + 1, algorithm="ball_tree", n_jobs=-1).fit(x)

    idx_big = np.empty((n, k_fit), dtype=np.int64)
    dist_big = np.empty((n, k_fit), dtype=np.float64)

    for s in range(0, n, BATCH):
        xi = x[s:s + BATCH]

        dist, idx = nbrs.kneighbors(xi, return_distance=True)

        dist = dist[:, 1:]
        idx = idx[:, 1:]

        idx_big[s:s + len(xi)] = idx[:, :k_fit]
        dist_big[s:s + len(xi)] = dist[:, :k_fit]

        print(f"kNN chunk {s:,}-{min(s + BATCH, n):,}")


    idx_small = idx_big[:, :k_small]
    dist_small = dist_big[:, :k_small]

    rk_big = dist_big[:, -1]
    vol = (4.0 / 3.0) * math.pi * (rk_big ** 3)
    rho_local = k_big / np.maximum(vol, EPS)

    lam_s, v1_s, v3_s = do_local_pca(
        x=x,
        idx_all=idx_small,
        dist_all=dist_small,
        weighting=args.weighting,
        weighting_scale=args.weighting_scale_small,
    )

    lam_b, _, _ = do_local_pca(
        x=x,
        idx_all=idx_big,
        dist_all=dist_big,
        weighting=args.weighting,
        weighting_scale=args.weighting_scale_big,
    )

    f_s = lam_s / (lam_s.sum(axis=1, keepdims=True) + EPS)
    f_b = lam_b / (lam_b.sum(axis=1, keepdims=True) + EPS)

    r = np.sqrt((x ** 2).sum(axis=1)).astype(np.float32)

    if args.radial_adaptive:
        gap12_eff = radial_ramp(r, args.radial_r0, args.radial_r1,
                               args.gap12_inner, args.gap12_outer)
        ratio12_eff = radial_ramp(r, args.radial_r0, args.radial_r1,
                                 args.ratio12_inner, args.ratio12_outer)
        print("\n[Radial adaptive stream thresholds ON]")
        print(f"  r0={args.radial_r0:.2f}, r1={args.radial_r1:.2f}")
        print(f"  gap12  : inner={args.gap12_inner:.3f}, outer={args.gap12_outer:.3f}")
        print(f"  ratio12: inner={args.ratio12_inner:.3f}, outer={args.ratio12_outer:.3f}")
    else:
        gap12_eff = np.full(n, args.gap12_outer, dtype=np.float32)
        ratio12_eff = np.full(n, args.ratio12_outer, dtype=np.float32)

    # Every input point reaches the two-scale vote. The round-cluster precheck
    # and all d-dependent absolute-f1/sheet tests have been removed.
    lab_s = infer_labels_variance(f_s, gap12_eff, ratio12_eff)
    lab_b = infer_labels_variance(f_b, gap12_eff, ratio12_eff)
    stream_margin_small_full = stream_margin_variance(f_s, gap12_eff, ratio12_eff)
    stream_margin_big_full = stream_margin_variance(f_b, gap12_eff, ratio12_eff)
    if not args.adaptive_combine:
        raise ValueError("This version expects --adaptive-combine.")
    print("\n[Adaptive multiscale stream combine ON]")
    print(f"  inner strict AND at r <= {args.combine_r0:.2f}")
    print(f"  outer permissive OR at r >= {args.combine_r1:.2f}")
    print(f"  mid single-stream margin >= {args.mid_single_stream_margin:.3f}")
    stream_mask, stream_support_full = combine_multiscale_adaptive(
        lab_s=lab_s, lab_b=lab_b, r_rem=r,
        stream_margin_s=stream_margin_small_full,
        stream_margin_b=stream_margin_big_full,
        r0=float(args.combine_r0), r1=float(args.combine_r1),
        mid_single_stream_margin=float(args.mid_single_stream_margin),
    )
    labels = np.full(n, "cluster_3D", dtype=object)
    labels[stream_mask] = "stream_1D"
    combine_zone_full = np.where(r <= args.combine_r0, "inner",
                                 np.where(r >= args.combine_r1, "outer", "middle"))
    labels_raw = labels.copy()

    dense_stream_candidate = np.zeros(n, dtype=np.int32)
    dense_stream_strong = np.zeros(n, dtype=np.int32)
    dense_stream_demoted = np.zeros(n, dtype=np.int32)

    if args.dense_stream_hardening:
        rho_q_dense = per_radial_bin_quantile(
            rho_local,
            r,
            float(args.dense_stream_quantile),
        )

        dense = rho_local >= rho_q_dense

        # Only the requested f1 condition hardens dense candidates.
        strong_1d_dense = f_b[:, 0] >= float(args.dense_stream_f1_min)

        candidate = (labels == "stream_1D") & dense
        demote = candidate & (~strong_1d_dense)

        dense_stream_candidate[candidate] = 1
        dense_stream_strong[candidate & strong_1d_dense] = 1
        dense_stream_demoted[demote] = 1

        labels[demote] = args.dense_stream_demote_to

        print("\n[Dense stream hardening ON: PCA-only, no DBSCAN]")
        print(f"  dense threshold: per radial bin q={args.dense_stream_quantile:.3f}")
        print(f"  dense stream requires f1 >= {args.dense_stream_f1_min:.3f}")
        print(f"  dense stream candidates: {int(candidate.sum()):,}")
        print(f"  dense stream demoted to {args.dense_stream_demote_to}: {int(demote.sum()):,}")

    comp = {
        "component_id": np.full(n, -1, dtype=np.int32),
        "component_points": np.zeros(n, dtype=np.int32),
        "component_extent": np.full(n, np.nan, dtype=np.float32),
        "component_axis_ratio": np.full(n, np.nan, dtype=np.float32),
        "component_f1": np.full(n, np.nan, dtype=np.float32),
        "component_demoted": np.zeros(n, dtype=np.int32),
        "component_mean_r": np.full(n, np.nan, dtype=np.float32),
        "component_compact_vetoed": np.zeros(n, dtype=np.int32),
        "n_components": 0,
        "n_demoted_components": 0,
        "n_demoted_points": 0,
        "n_compact_vetoed_components": 0,
        "n_compact_vetoed_points": 0,
    }

    if args.stream_component_gate:
        comp = apply_stream_component_gate(
            x=x,
            labels=labels,
            idx_small=idx_small,
            r=r,
            neighbor_k=int(args.component_neighbor_k),
            demote_to=str(args.component_demote_to),
            compact_component_veto=bool(args.compact_component_veto),
            compact_veto_min_r=float(args.compact_veto_min_r),
            compact_veto_min_points=int(args.compact_veto_min_points),
            compact_veto_max_extent=float(args.compact_veto_max_extent),
            compact_veto_max_axis_ratio=float(args.compact_veto_max_axis_ratio),
            compact_veto_max_f1=float(args.compact_veto_max_f1),
        )

        print("\n[Stream component graph ON: compact veto only]")
        print(f"  neighbour links per stream point: {args.component_neighbor_k}")
        print(f"  stream components found: {int(comp['n_components']):,}")
        print(f"  compact components demoted: {int(comp['n_demoted_components']):,}")
        print(f"  stream points demoted by compact veto: {int(comp['n_demoted_points']):,}")

        if args.compact_component_veto:
            print("\n[Compact component veto ON]")
            print(f"  compact veto mean radius >= {args.compact_veto_min_r:.3f}")
            print(f"  compact veto N >= {args.compact_veto_min_points}")
            print(f"  compact veto extent <= {args.compact_veto_max_extent:.3f}")
            print(
                f"  compact veto axis ratio <= {args.compact_veto_max_axis_ratio:.3f} "
                f"OR f1 <= {args.compact_veto_max_f1:.3f}"
            )
            print(
                f"  compact-veto components demoted: "
                f"{int(comp['n_compact_vetoed_components']):,}"
            )
            print(
                f"  compact-veto points demoted: "
                f"{int(comp['n_compact_vetoed_points']):,}"
            )

    out_path = Path(args.out)

    out = pd.DataFrame({
        "x": x[:, 0].astype(np.float32),
        "y": x[:, 1].astype(np.float32),
        "z": x[:, 2].astype(np.float32),

        "lambda1": lam_b[:, 0],
        "lambda2": lam_b[:, 1],
        "lambda3": lam_b[:, 2],

        "f1": f_b[:, 0],
        "f2": f_b[:, 1],
        "f3": f_b[:, 2],

        "rk": rk_big.astype(np.float32),
        "rho_local": rho_local.astype(np.float32),
        "r": r,

        "gap12_req_used": gap12_eff.astype(np.float32),
        "ratio12_req_used": ratio12_eff.astype(np.float32),

        "label_raw": labels_raw,
        "label": labels,

        "stream_support": stream_support_full,
        "stream_margin_small": stream_margin_small_full,
        "stream_margin_big": stream_margin_big_full,
        "combine_zone": combine_zone_full,

        "dense_stream_candidate": dense_stream_candidate,
        "dense_stream_strong": dense_stream_strong,
        "dense_stream_demoted": dense_stream_demoted,

        "stream_component_id": comp["component_id"],
        "stream_component_points": comp["component_points"],
        "stream_component_extent": comp["component_extent"],
        "stream_component_axis_ratio": comp["component_axis_ratio"],
        "stream_component_f1": comp["component_f1"],
        "stream_component_demoted": comp["component_demoted"],
        "stream_component_mean_r": comp["component_mean_r"],
        "stream_component_compact_vetoed": comp["component_compact_vetoed"],

        "v1x": v1_s[:, 0],
        "v1y": v1_s[:, 1],
        "v1z": v1_s[:, 2],

        "v3x": v3_s[:, 0],
        "v3y": v3_s[:, 1],
        "v3z": v3_s[:, 2],
    })

    out.to_csv(out_path, index=False)

    print(f"Saved per-point results -> {out_path.name}")

    vc = out["label"].value_counts().rename_axis("label").reset_index(name="count")
    vc["fraction"] = vc["count"] / len(out)

    print("\nCounts (final labels):")
    print(vc)

    if args.write_counts:
        counts_path = out_path.with_name(out_path.stem + "_counts.csv")
        vc.to_csv(counts_path, index=False)
        print(f"Wrote counts CSV -> {counts_path.name}")


if __name__ == "__main__":
    main()
