# Internal module. The standalone command requires archived research inputs.
# Use run.py for the supported detection workflow.
"""Create 3D top-component galleries and color-coded final spatial plots.

This is a plotting-only companion to split_final_candidate_structures.py.
It reads the already-audited derived catalogues and never changes selections.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import hsv_to_rgb, to_hex, to_rgb
import numpy as np
import pandas as pd


HALOS = ("02", "05", "07", "08", "09", "10", "12", "14", "15", "17", "20")
METHODS = ("PCA_PLUS_VELOCITY",)
LIMIT = (-300.0, 300.0)
MIN_COMPONENT_PARTICLES = 1000
COLOR_HEX = (
    # Distinct rank colors, with separate marker shapes for each block of 8.
    # The first 16 retain the previous improved palette.
    "#0061c2", "#e9560c", "#008f5f", "#c20041",
    "#b8b80a", "#791569", "#0cc4e9", "#795815",
    "#f500f5", "#25d025", "#0000f5", "#8e5af6",
    "#f500a3", "#155879", "#a34500", "#f5a300",
    "#e689b0", "#517703", "#89a8e6", "#f1a57e",
    "#2bca6d", "#9600a3", "#fb7474", "#1d8787",
    "#f17ef1", "#242fa8", "#00ccbb", "#ef062d",
    "#a889e6", "#871d40", "#86c705", "#a300f5",
)
COLORS = tuple(to_rgb(value) for value in COLOR_HEX)
MARKER_SHAPES = ("o", "^", "s", "D", "P", "X")
OTHER_COLOR = "#111111"
SINGLE_COLOR_HEX = "#0061c2"


def color_for_rank(index: int) -> tuple[float, float, float]:
    if index < len(COLORS):
        return COLORS[index]
    # Keep the plotting rule usable if a future catalogue has >32 components
    # above the threshold; marker shapes also continue to change by block.
    hue = ((index - len(COLORS)) * 0.61803398875) % 1.0
    return tuple(hsv_to_rgb((hue, 0.83, 0.78)))


def marker_for_rank(index: int) -> str:
    return MARKER_SHAPES[(index // 8) % len(MARKER_SHAPES)]


def save_png(fig, path: Path, dpi: int) -> None:
    """Finish the new PNG before replacing an existing Windows-mounted file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as handle:
        pending = Path(handle.name)
    try:
        fig.savefig(pending, dpi=dpi, facecolor="white")
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def set_equal_cube(ax, xyz: np.ndarray, *, global_limits: bool = False) -> None:
    if global_limits:
        for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setlim(*LIMIT)
    else:
        lo = np.min(xyz, axis=0)
        hi = np.max(xyz, axis=0)
        center = (hi + lo) / 2.0
        half = max(float(np.max(hi - lo)) * 0.58, 4.0)
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=30, azim=-60, roll=0)


def make_gallery(folder: Path, halo: str, method: str, top: pd.DataFrame,
                 colors: dict[str, tuple], *, single_color: bool = False) -> Path:
    rows = max(1, math.ceil(len(top) / 4))
    fig = plt.figure(figsize=(16, 4.2 * rows + 0.2), dpi=160, facecolor="white")
    display = "PCA + velocity" if method == "PCA_PLUS_VELOCITY" else "PyMGC3"
    for rank, row in enumerate(top.itertuples(index=False), 1):
        cid = str(row.candidate_id)
        path = folder / "candidates" / f"{cid}.csv.gz"
        component = pd.read_csv(path, usecols=["x_kpc", "y_kpc", "z_kpc"])
        xyz = component[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=np.float64)
        if len(xyz) != int(row.n_particles):
            raise ValueError(f"{halo} {method} {cid}: summary count does not match CSV")
        ax = fig.add_subplot(rows, 4, rank, projection="3d")
        point_color = SINGLE_COLOR_HEX if single_color else colors[cid]
        point_marker = "o" if single_color else marker_for_rank(rank - 1)
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=0.55 if len(xyz) > 500 else 1.2,
                   alpha=0.88, c=[point_color], linewidths=0, depthshade=False,
                   marker=point_marker, rasterized=True)
        set_equal_cube(ax, xyz)
        ax.set_title(f"{rank}. {cid}\nN={len(xyz):,}", fontsize=9, pad=2)
        ax.set_xlabel("x [kpc]", fontsize=7, labelpad=-3)
        ax.set_ylabel("y [kpc]", fontsize=7, labelpad=-3)
        ax.set_zlabel("z [kpc]", fontsize=7, labelpad=-3)
        ax.tick_params(labelsize=6, pad=-1)
        ax.grid(alpha=0.28)
    style = " (single color)" if single_color else ""
    fig.suptitle(f"Halo {halo}: {display} candidate components with N >= {MIN_COMPONENT_PARTICLES:,}{style}",
                 fontsize=17, y=0.995)
    note = (f"All {len(top)} candidates with at least {MIN_COMPONENT_PARTICLES:,} particles, ranked by membership; "
            "each panel uses its own equal-scale local zoom. ")
    note += ("One blue color for every panel. " if single_color
             else "Colors and marker shapes match the full-halo plot. ")
    note += "Algorithmic candidates, not confirmed streams."
    fig.text(0.5, 0.007, note, ha="center", fontsize=8.5, color="#42484c")
    fig.subplots_adjust(left=0.025, right=0.98, bottom=0.025,
                        top=0.93, wspace=0.12, hspace=0.23)
    suffix = "_single_color" if single_color else ""
    path = folder / f"halo{halo}_largest_components_3d_gallery{suffix}.png"
    save_png(fig, path, 160)
    plt.close(fig)
    return path


def load_final(folder: Path, method: str, top_ids: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    if method == "PCA_PLUS_VELOCITY":
        final = pd.read_csv(folder / "final_catalogue_with_candidate_ids.csv.gz",
                            usecols=["x_kpc", "y_kpc", "z_kpc", "candidate_id"])
        xyz = final[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=np.float64)
        category = final["candidate_id"].to_numpy(dtype=object)
        colored = {cid: int(np.sum(category == cid)) for cid in top_ids}
        original_memberships = colored.copy()
    else:
        final = pd.read_csv(folder / "final_plotted_union_with_peak_ids.csv.gz",
                            usecols=["x", "y", "z", "peak_ids"])
        xyz = final[["x", "y", "z"]].to_numpy(dtype=np.float64)
        # A unique particle may belong to several peaks. The highest-ranked
        # (largest) peak wins its one color in the final-union spatial plot.
        rank_by_peak = {int(cid.rsplit("P", 1)[1]): i for i, cid in enumerate(top_ids)}
        rank = np.full(len(final), len(top_ids), dtype=np.int16)
        member_count = np.zeros(len(top_ids), dtype=np.int64)
        for i, encoded in enumerate(final["peak_ids"].to_numpy(dtype=str)):
            choices = [rank_by_peak[int(pid)] for pid in encoded.split(";") if int(pid) in rank_by_peak]
            for j in choices:
                member_count[j] += 1
            if choices:
                rank[i] = min(choices)
        category = np.empty(len(rank), dtype=object)
        category[:] = "other"
        for i, cid in enumerate(top_ids):
            category[rank == i] = cid
        colored = {cid: int(np.sum(rank == i)) for i, cid in enumerate(top_ids)}
        original_memberships = {cid: int(member_count[i]) for i, cid in enumerate(top_ids)}
    if len(xyz) != len(category) or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid final spatial catalogue in {folder}")
    return xyz, category, colored, original_memberships


def make_colored_final(folder: Path, halo: str, method: str, xyz: np.ndarray,
                       category: np.ndarray, top: pd.DataFrame, colors: dict[str, tuple]) -> tuple[Path, int]:
    display = "PCA + velocity" if method == "PCA_PLUS_VELOCITY" else "PyMGC3"
    legend_columns = 2 if len(top) > 18 else 1
    fig = plt.figure(figsize=(17.8, 11.0) if legend_columns == 2 else (13.2, 10.3),
                     dpi=170, facecolor="white")
    ax = fig.add_axes([0.015, 0.075, 0.62, 0.84] if legend_columns == 2
                      else [0.025, 0.075, 0.71, 0.84], projection="3d")
    other = category == "other" if method == "PyMGC3" else ~np.isin(category, top["candidate_id"].to_numpy())
    if other.any():
        q = xyz[other]
        ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=0.62, alpha=0.48, c=OTHER_COLOR,
                   linewidths=0, depthshade=False, rasterized=True)
    handles: list[Line2D] = []
    for rank, row in enumerate(top.itertuples(index=False), 1):
        cid = str(row.candidate_id)
        q = xyz[category == cid]
        if len(q):
            ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=0.68, alpha=0.82,
                       c=[colors[cid]], linewidths=0, depthshade=False,
                       marker=marker_for_rank(rank - 1), rasterized=True)
        handles.append(Line2D([0], [0], marker=marker_for_rank(rank - 1), linestyle="", markersize=6,
                              markerfacecolor=colors[cid], markeredgecolor="none",
                              label=f"{rank:>2}. {cid}  ({int(row.n_particles):,})"))
    set_equal_cube(ax, xyz, global_limits=True)
    ax.set_xlabel("x [kpc]", fontsize=10)
    ax.set_ylabel("y [kpc]", fontsize=10)
    ax.set_zlabel("z [kpc]", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.35)
    if other.any():
        handles.append(Line2D([0], [0], marker="o", linestyle="", markersize=6,
                              markerfacecolor=OTHER_COLOR, markeredgecolor="none",
                              label=f"Other selected particles  ({int(other.sum()):,})"))
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=(0.64, 0.5) if legend_columns == 2 else (0.75, 0.5),
               ncol=legend_columns, columnspacing=0.9, handletextpad=0.4,
               frameon=False, title=f"Components with N >= {MIN_COMPONENT_PARTICLES:,}",
               title_fontsize=10, fontsize=8.2, labelspacing=0.85)
    fig.suptitle(f"Halo {halo}: {display} candidate components",
                 fontsize=17, y=0.98)
    note = (f"All {len(xyz):,} distinct selected particles; 50 < R <= 300 kpc; fixed [-300, 300] kpc axes. "
            "Black = selected particles outside the highlighted components when present.")
    if method == "PyMGC3":
        note += " Multi-peak particles take their largest peak's color here."
    fig.text(0.5, 0.025, note, ha="center", va="center", fontsize=8.7, color="#42484c")
    path = folder / f"halo{halo}_final_spatial_top_components_colored_3d.png"
    save_png(fig, path, 170)
    plt.close(fig)
    return path, int(other.sum())


def render_one(output: Path, halo: str, method: str) -> dict:
    folder = output / method / f"Halo_{halo}"
    summary = pd.read_csv(folder / "candidate_summary.csv")
    summary = summary.sort_values(["n_particles", "candidate_id"], ascending=[False, True])
    top = summary.loc[summary["n_particles"] >= MIN_COMPONENT_PARTICLES].reset_index(drop=True)
    ids = top["candidate_id"].astype(str).tolist()
    colors = {cid: color_for_rank(i) for i, cid in enumerate(ids)}
    xyz, category, colored, original_memberships = load_final(folder, method, ids)
    for row in top.itertuples(index=False):
        cid = str(row.candidate_id)
        if int(row.n_particles) != original_memberships[cid]:
            raise ValueError(f"{halo} {method} {cid}: gallery membership differs from final union")
    gallery = make_gallery(folder, halo, method, top, colors)
    full, other_count = make_colored_final(folder, halo, method, xyz, category, top, colors)
    if sum(colored.values()) + other_count != len(xyz):
        raise AssertionError(f"{halo} {method}: colors do not partition final plot")
    result = {
        "halo": halo, "method": method, "final_distinct_particles": len(xyz),
        "minimum_component_particles": MIN_COMPONENT_PARTICLES,
        "highlighted_component_count": len(ids),
        "gallery_png": str(gallery), "colored_final_png": str(full),
        "fixed_global_limits_kpc": list(LIMIT), "elevation_deg": 30, "azimuth_deg": -60,
        "plot_all_points_no_downsampling": True,
        "other_selected_particles": other_count,
        "other_color_hex": OTHER_COLOR,
        "py_overlap_color_policy": "largest-ranked matching peak wins" if method == "PyMGC3" else None,
        "components": [
            {"rank": i + 1, "candidate_id": cid, "color_hex": to_hex(colors[cid]),
             "rgb": list(colors[cid]), "marker": marker_for_rank(i),
             "candidate_membership_n": int(top.iloc[i]["n_particles"]),
             "unique_particles_colored_in_final": colored[cid]}
            for i, cid in enumerate(ids)
        ],
    }
    (folder / f"halo{halo}_3d_overview_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def render_single_color_one(output: Path, halo: str, method: str) -> tuple[Path, int]:
    folder = output / method / f"Halo_{halo}"
    summary = pd.read_csv(folder / "candidate_summary.csv")
    summary = summary.sort_values(["n_particles", "candidate_id"], ascending=[False, True])
    selected = summary.loc[summary["n_particles"] >= MIN_COMPONENT_PARTICLES].reset_index(drop=True)
    colors = {str(cid): to_rgb(SINGLE_COLOR_HEX) for cid in selected["candidate_id"]}
    path = make_gallery(folder, halo, method, selected, colors, single_color=True)
    return path, len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--halos", nargs="*", default=list(HALOS))
    parser.add_argument("--methods", nargs="*", choices=METHODS, default=list(METHODS))
    parser.add_argument("--single-color-gallery-only", action="store_true",
                        help="Create only the new blue galleries; leave existing plots and manifests unchanged")
    args = parser.parse_args()
    output = args.output_root.resolve()
    if args.single_color_gallery_only:
        for halo in args.halos:
            if halo not in HALOS:
                raise ValueError(f"Unknown halo {halo}")
            for method in args.methods:
                path, count = render_single_color_one(output, halo, method)
                print(f"Rendered single-color gallery {method} Halo {halo}: {count} panels -> {path}", flush=True)
        print("Finished single-color galleries; existing colored plots unchanged", flush=True)
        return
    results = []
    for halo in args.halos:
        if halo not in HALOS:
            raise ValueError(f"Unknown halo {halo}")
        for method in args.methods:
            result = render_one(output, halo, method)
            results.append(result)
            print(f"Rendered {method} Halo {halo}: {result['highlighted_component_count']} panels, {result['final_distinct_particles']:,} final particles", flush=True)
    (output / "all_3d_overviews_manifest.json").write_text(
        json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    print("Finished 3D overviews", flush=True)


if __name__ == "__main__":
    main()
