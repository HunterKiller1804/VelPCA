#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def parse_args():
    ap = argparse.ArgumentParser(description="Light kNN isolation cleanup on PCA stream_1D points only.")
    ap.add_argument("--inp", required=True, help="Input PCA CSV (must contain x,y,z,label)")
    ap.add_argument("--out", required=True, help="Output cleaned CSV")
    ap.add_argument("--k", type=int, default=8, help="k-th nearest neighbor to use")
    ap.add_argument("--percentile", type=float, default=97.0,
                    help="Remove most isolated tail above this percentile of kNN distance")
    ap.add_argument("--radial-shells", action="store_true",
                    help="Apply percentile cut separately in radial shells")
    ap.add_argument("--n-shells", type=int, default=4,
                    help="Number of radial shells if --radial-shells is used")
    return ap.parse_args()


def knn_distances(X, k):
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", n_jobs=-1)
    nbrs.fit(X)
    dists, _ = nbrs.kneighbors(X)
    # first column is self-distance = 0
    return dists[:, k]


def main():
    args = parse_args()

    inp = Path(args.inp)
    out = Path(args.out)

    df = pd.read_csv(inp)

    need = {"x", "y", "z", "label"}
    if not need.issubset(df.columns):
        raise ValueError(f"Input must contain columns: {sorted(need)}")

    s = df[df["label"] == "stream_1D"].copy()
    if len(s) == 0:
        raise ValueError("No stream_1D points found in input file.")

    X = s[["x", "y", "z"]].to_numpy(float)

    # radial distance from origin
    r = np.sqrt((X ** 2).sum(axis=1))
    s["r"] = r

    keep = np.zeros(len(s), dtype=bool)
    s["knn_dist"] = np.nan
    s["iso_thresh"] = np.nan

    if args.radial_shells:
        edges = np.quantile(r, np.linspace(0, 1, args.n_shells + 1))
        # protect against repeated edges
        edges[0] -= 1e-9
        edges[-1] += 1e-9

        for i in range(args.n_shells):
            m = (r > edges[i]) & (r <= edges[i + 1])
            idx = np.where(m)[0]
            if len(idx) == 0:
                continue

            Xi = X[idx]
            # if shell is too small, keep all
            if len(idx) <= args.k + 2:
                keep[idx] = True
                s.loc[s.index[idx], "knn_dist"] = 0.0
                s.loc[s.index[idx], "iso_thresh"] = np.inf
                continue

            di = knn_distances(Xi, args.k)
            thr = np.percentile(di, args.percentile)

            keep[idx] = di <= thr
            s.loc[s.index[idx], "knn_dist"] = di
            s.loc[s.index[idx], "iso_thresh"] = thr
    else:
        if len(s) <= args.k + 2:
            raise ValueError("Not enough stream_1D points for chosen k.")

        d = knn_distances(X, args.k)
        thr = np.percentile(d, args.percentile)

        keep = d <= thr
        s["knn_dist"] = d
        s["iso_thresh"] = thr

    cleaned = s[keep].copy()

    cleaned.to_csv(out, index=False)

    print(f"Input stream_1D points : {len(s):,}")
    print(f"Kept after kNN filter  : {len(cleaned):,}")
    print(f"Removed as isolated    : {len(s) - len(cleaned):,}")
    print(f"k                      : {args.k}")
    print(f"percentile             : {args.percentile}")
    print(f"radial_shells          : {args.radial_shells}")
    if args.radial_shells:
        print(f"n_shells               : {args.n_shells}")
    print(f"Wrote                  : {out}")


if __name__ == "__main__":
    main()
