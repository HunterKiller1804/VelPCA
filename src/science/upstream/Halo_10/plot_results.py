"""Matched PCA/PyMGC3-style spatial plots. Plotting never changes membership."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pipeline_io import XYZ, atomic_json, read_frame

STYLE = {"figure_inches": [10, 10], "dpi": 200, "point_size": 0.5, "alpha": 0.7,
         "color": "#1f77b4", "limits_kpc": [-300, 300], "elevation": 30, "azimuth": -60, "roll": 0}


def make_figure(xyz, halo, label):
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if not np.isfinite(xyz).all():
        raise ValueError("Cannot plot non-finite coordinates.")
    if len(xyz) and np.any(np.abs(xyz) > 300.0005):
        raise ValueError("Plot would hide out-of-range particles; verify the input shell.")
    with plt.rc_context({"font.size": 10}):
        fig = plt.figure(figsize=STYLE["figure_inches"])
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=STYLE["point_size"], alpha=STYLE["alpha"],
                   color=STYLE["color"], edgecolors="none", rasterized=True)
        ax.set(xlim=(-300, 300), ylim=(-300, 300), zlim=(-300, 300), xlabel="x", ylabel="y", zlabel="z")
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=30, azim=-60, roll=0)
        ax.set_title(f"Halo {halo}: {label}\n50 < R ≤ 300 kpc (N = {len(xyz):,})")
        fig.tight_layout()
    return fig, ax


def save_plot(xyz, halo, label, path):
    path = Path(path)
    fig, ax = make_figure(xyz, halo, label)
    tmp = path.with_name(path.name + ".tmp.png")
    try:
        fig.savefig(tmp, dpi=STYLE["dpi"])
    finally:
        plt.close(fig)
    with Image.open(tmp) as im:
        if im.size != (2000, 2000):
            raise AssertionError("Unexpected plot dimensions.")
        im.verify()
    os.replace(tmp, path)


def plot_all_stages(folder, halo):
    folder = Path(folder)
    definitions = [
        (f"halo{halo}_stream1d_R50to300_knn84_global.csv", "original PCA catalogue", f"halo{halo}_ORIGINAL_PCA.png"),
        (f"halo{halo}_PCA_VELOCITY_BEFORE_CLEANUP.csv.gz", "PCA + velocity v2 candidates, before cleanup", f"halo{halo}_PCA_VELOCITY_BEFORE_CLEANUP.png"),
        (f"halo{halo}_FINAL.csv.gz", "PCA + velocity v2 candidates, after cleanup", f"halo{halo}_FINAL.png")]
    counts = {}
    for source, label, destination in definitions:
        frame = read_frame(folder / source)
        xyz = frame[XYZ if set(XYZ).issubset(frame.columns) else ["x", "y", "z"]].to_numpy(float)
        save_plot(xyz, halo, label, folder / destination)
        counts[destination] = len(frame)
        print(f"[plot] {destination}: all {len(frame):,} particles", flush=True)
    atomic_json(folder / f"halo{halo}_plot_manifest.json", {"style": STYLE, "rows_plotted": counts,
                                                          "downsampling": "none", "coordinate_units": "kpc"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--halo", help="Defaults to the Halo_XX directory name.")
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    plot_all_stages(args.folder, (args.halo or args.folder.name.split("_")[-1]).zfill(2))
