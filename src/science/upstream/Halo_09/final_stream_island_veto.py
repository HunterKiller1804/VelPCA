#!/usr/bin/env python3
from __future__ import annotations

import math
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


EPS = 1e-30


def parse_args() -> Namespace:
    ap = ArgumentParser(
        description="Final post-kNN island veto for PCA-selected stellar-halo stream catalogues."
    )

    ap.add_argument("--inp", required=True, help="Input stream CSV after kNN cleanup.")
    ap.add_argument("--out", required=True, help="Output cleaned stream CSV.")

    ap.add_argument(
        "--components-out",
        default="",
        help="Optional component-summary CSV. Default: <out>_components.csv",
    )

    ap.add_argument(
        "--removed-out",
        default="",
        help="Optional CSV containing removed blob/island points.",
    )

    ap.add_argument(
        "--neighbor-k",
        type=int,
        default=8,
        help="Number of neighbours used to build connected components.",
    )

    ap.add_argument(
        "--max-link",
        type=float,
        default=10.0,
        help="Maximum physical link length allowed between stream points.",
    )

    ap.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="CPU workers for sklearn NearestNeighbors. Use -1 for all cores.",
    )

    ap.add_argument(
        "--min-r",
        type=float,
        default=0.0,
        help="Only remove components with mean radius >= this. Use 0 to avoid radial bias.",
    )

    ap.add_argument(
        "--min-points",
        type=int,
        default=20,
        help="Minimum component size eligible for removal.",
    )

    ap.add_argument(
        "--max-points",
        type=int,
        default=1000,
        help="Maximum component size eligible for removal. Use 0 for no upper limit.",
    )

    ap.add_argument(
        "--max-extent",
        type=float,
        default=35.0,
        help="Remove only if principal-axis extent <= this value.",
    )

    ap.add_argument(
        "--max-axis-ratio",
        type=float,
        default=2.30,
        help="Blob-like if axis ratio <= this value.",
    )

    ap.add_argument(
        "--max-f1",
        type=float,
        default=0.80,
        help="Blob-like if global PCA f1 <= this value.",
    )

    ap.add_argument(
        "--shape-rule",
        choices=["or", "and"],
        default="or",
        help="Use OR or AND between axis-ratio and f1 blob tests.",
    )

    ap.add_argument(
        "--keep-diagnostics",
        action="store_true",
        help="Keep island-component diagnostic columns in the output CSV.",
    )

    return ap.parse_args()


def find_root(parent: np.ndarray, a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = int(parent[a])
    return int(a)


def union(parent: np.ndarray, rank: np.ndarray, a: int, b: int) -> None:
    ra = find_root(parent, int(a))
    rb = find_root(parent, int(b))

    if ra == rb:
        return

    if rank[ra] < rank[rb]:
        parent[ra] = rb
    elif rank[ra] > rank[rb]:
        parent[rb] = ra
    else:
        parent[rb] = ra
        rank[ra] += 1


def component_shape(x: np.ndarray) -> tuple[float, float, float, float, float, float]:
    n = len(x)

    r = np.sqrt((x ** 2).sum(axis=1))
    mean_r = float(np.mean(r))

    if n < 3:
        return mean_r, 0.0, 0.0, 0.0, 0.0, 0.0

    mu = x.mean(axis=0)
    a = x - mu

    cov = (a.T @ a) / max(n - 1, 1)

    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]

    w = w[order]
    v = v[:, order]

    f = w / (w.sum() + EPS)
    f1 = float(f[0])

    proj = a @ v

    ext = np.percentile(proj, 95, axis=0) - np.percentile(proj, 5, axis=0)

    extent1 = float(ext[0])
    extent2 = float(ext[1])
    extent3 = float(ext[2])

    transverse = float(max(extent2, extent3, EPS))
    axis_ratio = extent1 / transverse

    return mean_r, extent1, extent2, extent3, axis_ratio, f1


def main() -> None:
    args = parse_args()

    inp = Path(args.inp)
    out = Path(args.out)

    df = pd.read_csv(inp)

    required = {"x", "y", "z"}
    missing = required - set(df.columns)

    if missing:
        raise KeyError(f"Input CSV must contain x,y,z columns. Missing: {sorted(missing)}")

    x = df[["x", "y", "z"]].to_numpy(dtype=np.float64)

    n = len(df)

    if n == 0:
        df.to_csv(out, index=False)
        print("Input points: 0")
        print(f"Wrote empty output -> {out.name}")
        return

    if n == 1:
        if args.keep_diagnostics:
            df["island_component_id"] = 0
            df["island_component_points"] = 1
            df["island_component_mean_r"] = float(np.sqrt((x[0] ** 2).sum()))
            df["island_component_extent"] = 0.0
            df["island_component_axis_ratio"] = 0.0
            df["island_component_f1"] = 0.0
            df["island_component_removed"] = 0

        df.to_csv(out, index=False)
        print("Input points: 1")
        print("Kept points : 1")
        print(f"Wrote -> {out.name}")
        return

    k = int(max(1, args.neighbor_k))
    k_query = min(k + 1, n)

    print("\n[Final stream island veto]")
    print(f"  input file      : {inp.name}")
    print(f"  input points    : {n:,}")
    print(f"  neighbor-k      : {k}")
    print(f"  max-link        : {args.max_link:.3f}")
    print(f"  min-r           : {args.min_r:.3f}")
    print(f"  min-points      : {args.min_points}")
    print(f"  max-points      : {args.max_points}")
    print(f"  max-extent      : {args.max_extent:.3f}")
    print(f"  max-axis-ratio  : {args.max_axis_ratio:.3f}")
    print(f"  max-f1          : {args.max_f1:.3f}")
    print(f"  shape-rule      : {args.shape_rule}")

    nbrs = NearestNeighbors(
        n_neighbors=k_query,
        algorithm="ball_tree",
        n_jobs=args.n_jobs,
    ).fit(x)

    dist, idx = nbrs.kneighbors(x, return_distance=True)

    dist = dist[:, 1:]
    idx = idx[:, 1:]

    parent = np.arange(n, dtype=np.int32)
    rank = np.zeros(n, dtype=np.int8)

    max_link = float(args.max_link)

    n_edges = 0

    for i in range(n):
        for d, j in zip(dist[i], idx[i]):
            if d <= max_link:
                union(parent, rank, i, int(j))
                n_edges += 1

    roots = np.array([find_root(parent, i) for i in range(n)], dtype=np.int32)

    unique_roots, comp_inv = np.unique(roots, return_inverse=True)

    n_components = int(len(unique_roots))

    component_id = comp_inv.astype(np.int32)

    comp_points = np.zeros(n, dtype=np.int32)
    comp_mean_r = np.full(n, np.nan, dtype=np.float32)
    comp_extent = np.full(n, np.nan, dtype=np.float32)
    comp_extent2 = np.full(n, np.nan, dtype=np.float32)
    comp_extent3 = np.full(n, np.nan, dtype=np.float32)
    comp_axis_ratio = np.full(n, np.nan, dtype=np.float32)
    comp_f1 = np.full(n, np.nan, dtype=np.float32)
    removed = np.zeros(n, dtype=bool)

    rows = []

    for cid in range(n_components):
        pts = np.flatnonzero(component_id == cid)
        m = int(len(pts))

        mean_r, extent1, extent2, extent3, axis_ratio, f1 = component_shape(x[pts])

        comp_points[pts] = m
        comp_mean_r[pts] = mean_r
        comp_extent[pts] = extent1
        comp_extent2[pts] = extent2
        comp_extent3[pts] = extent3
        comp_axis_ratio[pts] = axis_ratio
        comp_f1[pts] = f1

        if args.max_points > 0:
            size_ok = (m >= int(args.min_points)) and (m <= int(args.max_points))
        else:
            size_ok = m >= int(args.min_points)

        radius_ok = mean_r >= float(args.min_r)
        compact_ok = extent1 <= float(args.max_extent)

        axis_bad = axis_ratio <= float(args.max_axis_ratio)
        f1_bad = f1 <= float(args.max_f1)

        if args.shape_rule == "or":
            shape_bad = axis_bad or f1_bad
        else:
            shape_bad = axis_bad and f1_bad

        remove_component = bool(size_ok and radius_ok and compact_ok and shape_bad)

        if remove_component:
            removed[pts] = True

        rows.append(
            {
                "component_id": cid,
                "N": m,
                "mean_r": mean_r,
                "extent1": extent1,
                "extent2": extent2,
                "extent3": extent3,
                "axis_ratio": axis_ratio,
                "f1": f1,
                "size_ok": int(size_ok),
                "radius_ok": int(radius_ok),
                "compact_ok": int(compact_ok),
                "axis_bad": int(axis_bad),
                "f1_bad": int(f1_bad),
                "shape_bad": int(shape_bad),
                "removed": int(remove_component),
            }
        )

    comp_df = pd.DataFrame(rows)

    kept_mask = ~removed

    out_df = df.loc[kept_mask].copy()

    if args.keep_diagnostics:
        diag = pd.DataFrame(
            {
                "island_component_id": component_id,
                "island_component_points": comp_points,
                "island_component_mean_r": comp_mean_r,
                "island_component_extent": comp_extent,
                "island_component_extent2": comp_extent2,
                "island_component_extent3": comp_extent3,
                "island_component_axis_ratio": comp_axis_ratio,
                "island_component_f1": comp_f1,
                "island_component_removed": removed.astype(np.int32),
            }
        )

        full_with_diag = pd.concat([df.reset_index(drop=True), diag], axis=1)
        out_df = full_with_diag.loc[kept_mask].copy()

    out_df.to_csv(out, index=False)

    if args.components_out:
        components_out = Path(args.components_out)
    else:
        components_out = out.with_name(out.stem + "_components.csv")

    comp_df.to_csv(components_out, index=False)

    if args.removed_out:
        removed_out = Path(args.removed_out)

        if args.keep_diagnostics:
            removed_df = full_with_diag.loc[removed].copy()
        else:
            removed_df = df.loc[removed].copy()

        removed_df.to_csv(removed_out, index=False)
        print(f"  removed file    : {removed_out.name}")

    n_removed_components = int(comp_df["removed"].sum())
    n_removed_points = int(removed.sum())
    n_kept = int(kept_mask.sum())

    print("\nResult:")
    print(f"  graph edges used          : {n_edges:,}")
    print(f"  components found          : {n_components:,}")
    print(f"  components removed        : {n_removed_components:,}")
    print(f"  points removed            : {n_removed_points:,}")
    print(f"  points kept               : {n_kept:,}")
    print(f"  output file               : {out.name}")
    print(f"  component summary         : {components_out.name}")

    print("\nLargest removed components:")
    removed_components = comp_df[comp_df["removed"] == 1].sort_values("N", ascending=False)

    if len(removed_components) == 0:
        print("  none")
    else:
        print(
            removed_components[
                [
                    "component_id",
                    "N",
                    "mean_r",
                    "extent1",
                    "axis_ratio",
                    "f1",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )

    print("\nLargest kept components:")
    kept_components = comp_df[comp_df["removed"] == 0].sort_values("N", ascending=False)

    print(
        kept_components[
            [
                "component_id",
                "N",
                "mean_r",
                "extent1",
                "axis_ratio",
                "f1",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
