# Internal module. The standalone command expects archived comparison inputs.
# Use run.py for the supported detection workflow.
"""Export algorithmic components of the *final plotted* stellar-halo catalogues.

This prepares component exports from existing catalogues and writes them to a
separate output folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


HALOS = ("02", "05", "07", "08", "09", "10", "12", "14", "15", "17", "20")
PHASE_COLUMNS = (
    "l_rad", "b_rad", "parallax_uas", "mu_lstar_uasyr", "mu_b_uasyr",
    "vr_kms", "Rgal_kpc", "progenitor_id", "satellite_file_number",
    "source_particle_row", "x_kpc", "y_kpc", "z_kpc", "vx_kms",
    "vy_kms", "vz_kms", "feh", "alpha_fe", "age", "mass",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def xyz_plot(xyz: np.ndarray, title: str, out: Path, subtitle: str) -> None:
    """All points, no visual subsampling. Three orthogonal local projections."""
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.9), dpi=120)
    axes = ((0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z"))
    lo = np.min(xyz, axis=0)
    hi = np.max(xyz, axis=0)
    span = max(float(np.max(hi - lo)), 8.0)
    center = (lo + hi) / 2
    half = 0.58 * span
    for ax, (i, j, xi, yj) in zip(axs, axes):
        ax.scatter(xyz[:, i], xyz[:, j], s=0.35 if len(xyz) > 100 else 5,
                   c="#1769aa", alpha=0.58, linewidths=0, rasterized=True)
        ax.set_xlim(center[i] - half, center[i] + half)
        ax.set_ylim(center[j] - half, center[j] + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"{xi} [kpc]")
        ax.set_ylabel(f"{yj} [kpc]")
        ax.grid(alpha=0.2)
    fig.suptitle(f"{title}  |  N={len(xyz):,}", fontsize=11)
    fig.text(0.5, 0.01, subtitle, ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.055, 1, 0.91))
    fig.savefig(out, dpi=120)
    plt.close(fig)


def candidate_metrics(frame: pd.DataFrame, id_col: str, source_col: str) -> pd.DataFrame:
    result = []
    for candidate_id, g in frame.groupby(id_col, sort=True):
        xyz = g[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=np.float64)
        centered = xyz - xyz.mean(axis=0)
        if len(g) >= 3:
            eig = np.linalg.eigvalsh(centered.T @ centered / len(g))
            axis_ratio = float(np.sqrt(max(eig[-1], 0) / max(eig[-2], 1e-12)))
        else:
            axis_ratio = np.nan
        vel = g[["vx_kms", "vy_kms", "vz_kms"]].to_numpy(dtype=np.float64)
        source_id_col = "progenitor_id" if "progenitor_id" in g else "sat_id"
        progenitor = g[source_id_col].value_counts(dropna=False)
        top_progenitor = progenitor.index[0]
        result.append({
            "candidate_id": candidate_id,
            "n_particles": len(g),
            "assignment_bases": ";".join(sorted(g[source_col].astype(str).unique())),
            "x_min_kpc": float(xyz[:, 0].min()), "x_max_kpc": float(xyz[:, 0].max()),
            "y_min_kpc": float(xyz[:, 1].min()), "y_max_kpc": float(xyz[:, 1].max()),
            "z_min_kpc": float(xyz[:, 2].min()), "z_max_kpc": float(xyz[:, 2].max()),
            "spatial_axis_ratio": axis_ratio,
            "velocity_rms_about_mean_kms": float(np.sqrt(np.mean(np.sum((vel - vel.mean(axis=0)) ** 2, axis=1)))),
            "median_feh": float(g["feh"].median()),
            "median_alpha_fe": float(g["alpha_fe"].median()),
            "source_id_column": source_id_col,
            "top_source_id_diagnostic_only": int(top_progenitor),
            "top_source_fraction_diagnostic_only": float(progenitor.iloc[0] / len(g)),
            "interpretation_flag": "tiny_unresolved" if len(g) < 10 else ("broad_or_mixed_check" if axis_ratio < 2 and len(g) >= 100 else "candidate_not_confirmed_stream"),
        })
    return pd.DataFrame(result).sort_values(["n_particles", "candidate_id"], ascending=[False, True])


def residual_graph_labels(xyz: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Auxiliary partition only for originals lacking both native labels."""
    n = len(xyz)
    parent = np.arange(n)

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    tree = cKDTree(xyz)
    d, neighbors = tree.query(xyz, k=min(25, n), distance_upper_bound=12.0)
    if n == 1:
        neighbors = np.asarray([[0]])
        d = np.asarray([[0.0]])
    for i in range(n):
        for j, dist in zip(np.atleast_1d(neighbors[i]), np.atleast_1d(d[i])):
            if j >= n or j == i or dist > 12:
                continue
            if np.linalg.norm(vel[i] - vel[j]) > 90:
                continue
            ri, rj = root(i), root(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([root(i) for i in range(n)])
    # First appearance order is stable because source catalogue order is stable.
    _, inv = np.unique(roots, return_inverse=True)
    return inv


def pca_islands_for_final(root: Path, halo: str, final: pd.DataFrame) -> np.ndarray:
    pca_path = root / "PCA_BASELINES" / f"Halo_{halo}" / f"halo{halo}_stream1d_R50to300_knn84_global.csv"
    original = pd.read_csv(pca_path)
    labels = np.full(len(final), -1, dtype=np.int64)
    if "island_component_id" not in original:
        return labels
    pca_xyz = pd.MultiIndex.from_arrays([original[c].to_numpy(dtype=np.float32) for c in ("x", "y", "z")])
    if not pca_xyz.is_unique:
        raise ValueError(f"{halo}: original PCA XYZ is not unique")
    positions = np.flatnonzero(final["is_original_pca"].to_numpy(dtype=bool))
    final_xyz = pd.MultiIndex.from_arrays([final.iloc[positions][c].to_numpy(dtype=np.float32) for c in ("x_kpc", "y_kpc", "z_kpc")])
    loc = pca_xyz.get_indexer(final_xyz)
    if (loc < 0).any():
        raise ValueError(f"{halo}: {(loc < 0).sum()} original PCA particles do not map to the original file")
    labels[positions] = original.iloc[loc]["island_component_id"].to_numpy(dtype=np.int64)
    return labels


def add_full_shell_metadata(root: Path, halo: str, final: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    """Join chemistry/IDs by verified source row, without changing membership."""
    path = (root / "PCA_BASELINES" / "50_to_300kpc_joint_metal_PDF"
            / f"Halo_{halo}" / f"halo{halo}_R50to300_with_feh_ids.csv")
    meta = pd.read_csv(path, usecols=["sat_id", "sat_file", "part_id", "x", "y", "z", "r", "feh", "alpha_fe"])
    row = final["phase_row_index"].to_numpy(dtype=np.int64)
    if np.any(row < 0) or np.any(row >= len(meta)):
        raise ValueError(f"{halo}: final phase row outside full-shell metadata table")
    chosen = meta.iloc[row].reset_index(drop=True)
    matched = np.all(
        final[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=np.float32)
        == chosen[["x", "y", "z"]].to_numpy(dtype=np.float32), axis=1)
    if not np.all(matched):
        raise ValueError(f"{halo}: {np.sum(~matched)} source-row XYZ mismatches in full-shell metadata")
    for col in ("sat_id", "sat_file", "part_id", "r", "feh", "alpha_fe"):
        if col not in final:
            final[col] = chosen[col].to_numpy()
    from portable_progenitor_mapping import source_progenitors
    mapping,_ = source_progenitors(root,halo,set(meta.sat_id.unique()))
    actual_ids = final.sat_id.map(mapping).to_numpy(dtype=np.int64)
    if 'progenitor_id' in final:
        assert np.array_equal(final.progenitor_id.to_numpy(dtype=np.int64),actual_ids)
    else:
        final['progenitor_id'] = actual_ids
    return final, path


def export_pca_velocity(root: Path, output: Path, halo: str) -> dict:
    source = root / "PIPELINE" / f"Halo_{halo}" / f"halo{halo}_V21_FINAL.csv.gz"
    final = pd.read_csv(source)
    final, metadata_path = add_full_shell_metadata(root, halo, final)
    if not final["phase_row_index"].is_unique:
        raise ValueError(f"{halo}: duplicate phase_row_index in final PCA+velocity catalogue")
    out = output / "PCA_PLUS_VELOCITY" / f"Halo_{halo}"
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    vcomp = final["velocity_component_id"].to_numpy(dtype=np.int64)
    is_original = final["is_original_pca"].to_numpy(dtype=bool)
    if np.any((vcomp < 0) & ~is_original):
        raise ValueError(f"{halo}: some velocity additions lack component IDs")
    candidate = np.array([f"PV{halo}_V{v:04d}" if v >= 0 else "" for v in vcomp], dtype=object)
    basis = np.array(["native_velocity_graph" if v >= 0 else "" for v in vcomp], dtype=object)
    unlinked = np.flatnonzero(vcomp < 0)
    island = pca_islands_for_final(root, halo, final)
    for isl in sorted(set(island[unlinked]) - {-1}):
        missing = unlinked[island[unlinked] == isl]
        linked = vcomp[(island == isl) & (vcomp >= 0)]
        if len(linked):
            vals, counts = np.unique(linked, return_counts=True)
            top = int(vals[np.argmax(counts)])
            share = float(counts.max() / len(linked))
        else:
            top, share = -1, 0
        if len(linked) >= 10 and share >= 0.9:
            candidate[missing] = f"PV{halo}_V{top:04d}"
            basis[missing] = "pca_island_dominant_native_graph"
        else:
            candidate[missing] = f"PV{halo}_I{isl:04d}"
            basis[missing] = "pca_island_separate_ambiguous_or_unlinked"
    still = np.flatnonzero(candidate == "")
    if len(still):
        sub = final.iloc[still]
        group = residual_graph_labels(sub[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=float),
                                      sub[["vx_kms", "vy_kms", "vz_kms"]].to_numpy(dtype=float))
        for pos, gid in zip(still, group):
            candidate[pos] = f"PV{halo}_R{gid:04d}"
            basis[pos] = "supplementary_residual_phase_space_graph"
    if np.any(candidate == ""):
        raise AssertionError(f"{halo}: unassigned PCA+velocity rows")
    final["candidate_id"] = candidate
    final["assignment_basis"] = basis
    final["original_pca_island_id_when_available"] = island
    final.to_csv(out / "final_catalogue_with_candidate_ids.csv.gz", index=False, compression="gzip")
    summary = candidate_metrics(final, "candidate_id", "assignment_basis")
    summary.to_csv(out / "candidate_summary.csv", index=False)
    for cid, group in final.groupby("candidate_id", sort=True):
        group.to_csv(out / "candidates" / f"{cid}.csv.gz", index=False, compression="gzip")
        xyz_plot(group[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=float),
                 f"Halo {halo} | PCA + velocity | {cid}", out / "plots" / f"{cid}.png",
                 "Orthogonal spatial projections. Algorithmic candidate, not a confirmed physical stream.")
    counted = int(summary["n_particles"].sum())
    result = {
        "method": "PCA_PLUS_VELOCITY", "halo": halo, "source_file": str(source),
        "source_sha256": sha256(source), "final_plotted_rows": len(final),
        "full_shell_metadata_source_file": str(metadata_path),
        "full_shell_metadata_source_sha256": sha256(metadata_path),
        "metadata_join": "phase_row_index; every selected XYZ verified equal at float32 precision",
        "candidate_count": len(summary), "sum_per_candidate_rows": counted,
        "native_velocity_graph_rows": int((basis == "native_velocity_graph").sum()),
        "pca_island_assigned_rows": int(np.char.startswith(basis.astype(str), "pca_island").sum()),
        "supplementary_residual_rows": int((basis == "supplementary_residual_phase_space_graph").sum()),
        "residual_candidate_count": int(summary["candidate_id"].str.contains("_R").sum()),
        "count_verified": counted == len(final),
        "interpretation": "Disjoint algorithmic components of the exact final plotted union; not ground-truth individual streams.",
    }
    if not result["count_verified"]:
        raise AssertionError(f"{halo}: PCA+velocity count mismatch")
    write_json(out / "validation.json", result)
    return result


def export_pymgc3(root: Path, output: Path, halo: str) -> dict:
    base = root / "PCA_BASELINES" / "PyMGC3_Spatial_Benchmark" / "50_to_300kpc_joint_metal_PDF" / f"Halo_{halo}"
    pst_path = base / f"halo{halo}_R50to300_grid1_U5_by_peak.mgc3.peak.pst"
    selected_path = base / f"halo{halo}_pymgc3_selected_catalogue.csv"
    out = output / "PyMGC3" / f"Halo_{halo}"
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    pst = pd.read_csv(pst_path, sep=r"\s+", comment="#", header=None,
                      names=list(PHASE_COLUMNS) + ["peak_id"])
    for col in ("satellite_file_number", "source_particle_row", "peak_id", "progenitor_id"):
        pst[col] = pst[col].astype(np.int64)
    if pst.duplicated(["satellite_file_number", "source_particle_row", "peak_id"]).any():
        raise ValueError(f"{halo}: duplicate particle in same PyMGC3 peak")
    selected = pd.read_csv(selected_path)
    sel_key = pd.MultiIndex.from_frame(selected[["sat_id", "part_id"]])
    pst_key = pd.MultiIndex.from_frame(pst[["satellite_file_number", "source_particle_row"]])
    if not sel_key.is_unique:
        raise ValueError(f"{halo}: final PyMGC3 selected file has duplicate particle IDs")
    distinct = pst_key.unique()
    missing = sel_key.difference(distinct)
    extra = distinct.difference(sel_key)
    if len(missing) or len(extra):
        raise ValueError(f"{halo}: PST/final union mismatch: missing {len(missing)}, extra {len(extra)}")
    # Preserve final plotted CSV order while adding every true peak membership.
    membership = pst[["satellite_file_number", "source_particle_row", "peak_id"]].copy()
    membership.rename(columns={"satellite_file_number": "sat_id", "source_particle_row": "part_id"}, inplace=True)
    membership.to_csv(out / "all_peak_memberships.csv.gz", index=False, compression="gzip")
    joined = membership.groupby(["sat_id", "part_id"], sort=False)["peak_id"].agg(
        lambda ids: ";".join(map(str, sorted(ids.astype(int).unique()))))
    selected["peak_ids"] = joined.reindex(sel_key).to_numpy()
    selected["n_peaks"] = selected["peak_ids"].str.count(";") + 1
    if selected["peak_ids"].isna().any():
        raise AssertionError(f"{halo}: missing peak membership after join")
    selected.to_csv(out / "final_plotted_union_with_peak_ids.csv.gz", index=False, compression="gzip")
    pst["candidate_id"] = pst["peak_id"].map(lambda pid: f"PM{halo}_P{pid:04d}")
    pst["assignment_basis"] = "native_pymgc3_peak_id"
    summary = candidate_metrics(pst, "candidate_id", "assignment_basis")
    summary.to_csv(out / "candidate_summary.csv", index=False)
    for cid, group in pst.groupby("candidate_id", sort=True):
        group.to_csv(out / "candidates" / f"{cid}.csv.gz", index=False, compression="gzip")
        xyz_plot(group[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=float),
                 f"Halo {halo} | PyMGC3 | {cid}", out / "plots" / f"{cid}.png",
                 "Orthogonal spatial projections. Peaks can share particles; candidate, not confirmed stream.")
    total = int(summary["n_particles"].sum())
    result = {
        "method": "PyMGC3", "halo": halo, "peak_assignment_source_file": str(pst_path),
        "peak_assignment_source_sha256": sha256(pst_path),
        "final_selected_source_file": str(selected_path),
        "final_selected_source_sha256": sha256(selected_path),
        "final_plotted_distinct_particles": len(selected),
        "candidate_peak_count": len(summary), "sum_per_peak_rows": total,
        "source_peak_assignment_rows": len(pst),
        "extra_assignments_from_overlapping_peaks": total - len(selected),
        "particles_in_multiple_peaks": int((selected["n_peaks"] > 1).sum()),
        "union_matches_final_plot": len(distinct) == len(selected) and len(missing) == len(extra) == 0,
        "interpretation": "Native peak memberships of the exact final plotted union; peaks may overlap and are not ground-truth individual streams.",
    }
    if total != len(pst):
        raise AssertionError(f"{halo}: PyMGC3 peak assignment count mismatch")
    write_json(out / "validation.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--halos", nargs="*", default=list(HALOS))
    parser.add_argument("--method", choices=("both", "pca", "pymgc3"), default="pca")
    args = parser.parse_args()
    root = args.source_root.resolve()
    output = args.output_root.resolve()
    if output == root or output.is_relative_to(root / "PIPELINE") or output.is_relative_to(root / "PCA_BASELINES"):
        raise ValueError("Output must be a separate downstream folder")
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for halo in args.halos:
        if halo not in HALOS:
            raise ValueError(f"Unknown halo {halo}")
        if args.method in ("both", "pca"):
            result = export_pca_velocity(root, output, halo)
            results.append(result)
            print(f"PCA+velocity Halo {halo}: {result['final_plotted_rows']:,} rows, {result['candidate_count']} groups", flush=True)
        if args.method in ("both", "pymgc3"):
            result = export_pymgc3(root, output, halo)
            results.append(result)
            print(f"PyMGC3 Halo {halo}: {result['final_plotted_distinct_particles']:,} unique, {result['candidate_peak_count']} peaks", flush=True)
        write_json(output / "all_halos_validation.json", {"results": results})
    print("Completed all requested methods and halos", flush=True)


if __name__ == "__main__":
    main()
