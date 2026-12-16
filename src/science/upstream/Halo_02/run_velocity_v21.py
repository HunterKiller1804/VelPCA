# Internal module. The standalone command expects a prepared stage folder.
# Use run.py for the supported detection workflow.
"""Apply the local track check to V2 additions, then run phase-space cleanup.

The track check and cleanup use V21 filenames. The full standalone command
can also generate the earlier PCA and V2 outputs if they are missing.
Run this file inside a prepared Halo_XX folder. Repeat after interruption to
resume completed batches. --restart resets only this revision's cached stages.
"""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def guard_stage(folder, halo, config, restart, phase_path, pca_path, union_path):
    import numpy as np
    import pandas as pd
    import scipy
    import velocity_track_guard as guard
    from pipeline_io import Checkpoint, atomic_csv, atomic_json, load_inputs, read_frame, sha256
    payload = {"phase_sha256": sha256(phase_path), "pca_sha256": sha256(pca_path),
               "v2_union_sha256": sha256(union_path), "settings": config,
               "code": {name: sha256(folder / name) for name in
                        ("velocity_track_guard.py", "run_velocity_v21.py", "pipeline_io.py")},
               "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}}
    cp = Checkpoint(folder / ".checkpoints" / "velocity_v21", payload, restart=restart)
    report_path = folder / f"halo{halo}_V21_velocity_summary.json"
    outputs = {"union": folder / f"halo{halo}_V21_BEFORE_CLEANUP.csv.gz",
               "rejected": folder / f"halo{halo}_V21_REJECTED_ADDITIONS.csv.gz",
               "audit": folder / f"halo{halo}_V21_addition_checks.csv.gz"}
    if report_path.is_file() and not restart:
        old = json.loads(report_path.read_text())
        if old.get("checkpoint_signature") == cp.key and all(
                p.is_file() and old.get("output_hashes", {}).get(k) == sha256(p) for k, p in outputs.items()):
            print("[resume] Local-track gate complete; output hashes verified.", flush=True)
            return outputs["union"]
    phase, xyz, vel, original, input_audit = load_inputs(phase_path, pca_path)
    candidate = read_frame(union_path)
    if candidate.phase_row_index.duplicated().any():
        raise ValueError("Duplicate phase IDs in the v2 union.")
    shell_ids = phase.phase_row_index.to_numpy(np.int64)
    candidate_ids = candidate.phase_row_index.to_numpy(np.int64)
    positions = pd.Index(shell_ids).get_indexer(candidate_ids)
    if (positions < 0).any():
        raise ValueError("A v2 row is absent from the phase-space input.")
    if not np.array_equal(original[positions], candidate.is_original_pca.to_numpy(bool)):
        raise ValueError("Original PCA labels differ between the input and the v2 catalogue.")
    if not set(shell_ids[original]).issubset(set(candidate_ids)):
        raise ValueError("The v2 union lacks original PCA members.")
    new = ~original[positions]
    print(f"[guard] Original PCA: {original.sum():,}; proposed v2 additions: {new.sum():,}", flush=True)
    retained, metrics = guard.screen_additions(xyz, vel, positions[new], original, config, cp,
                                                log=lambda s: print(s, flush=True))
    accepted_mask = np.zeros(len(phase), bool)
    accepted_mask[retained] = True
    keep = original[positions] | accepted_mask[positions]
    union = candidate.loc[keep].copy()
    rejected = candidate.loc[~keep].copy()
    union["velocity_gate_version"] = guard.VERSION
    rejected["velocity_gate_version"] = guard.VERSION
    audit = pd.DataFrame(metrics, columns=guard.FIELDS)
    audit.insert(0, "phase_row_index", candidate_ids[new])
    audit.insert(1, "v2_velocity_component", candidate.loc[new, "velocity_component_id"].to_numpy())
    assert int(union.is_original_pca.sum()) == int(original.sum())
    assert not rejected.is_original_pca.any()
    assert len(union) + len(rejected) == len(candidate)
    atomic_csv(outputs["union"], union)
    atomic_csv(outputs["rejected"], rejected)
    atomic_csv(outputs["audit"], audit)
    for path, key in ((phase_path, "phase_sha256"), (pca_path, "pca_sha256"), (union_path, "v2_union_sha256")):
        if sha256(path) != payload[key]:
            raise RuntimeError("An input changed during the run; results are not certified.")
    report = {"halo": halo, "version": guard.VERSION, "status": "EXPERIMENTAL_NOT_TRUTH_CALIBRATED",
              "created_utc": datetime.now(timezone.utc).isoformat(), "checkpoint_signature": cp.key,
              "input_validation": input_audit, "original_particles": int(original.sum()),
              "proposed_v2_additions": int(new.sum()), "accepted_additions": len(retained),
              "rejected_additions": len(rejected), "before_cleanup_particles": len(union),
              "original_particles_removed_by_velocity": 0, "settings": config,
              "output_hashes": {k: sha256(p) for k, p in outputs.items()},
              "limits": ["Local track-like morphology is a heuristic, not proof of a tidal stream.",
                         "No chemical abundances, progenitor labels or PyMGC3 selections enter the gate.",
                         "Moment cells approximate neighbourhoods; final output contains actual input particles.",
                         "Existing cleanup is a separate stage and may remove original members."]}
    atomic_json(report_path, report)
    atomic_json(cp.folder / "complete.json", {"status": "complete", "output_hashes": report["output_hashes"]})
    print(f"[guard complete] {int(original.sum()):,} original + {len(retained):,} additions = {len(union):,}; "
          f"{len(rejected):,} rejected additions saved separately.", flush=True)
    return outputs["union"]


def cleanup_stage(folder, halo, settings, union_path, restart):
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    from pipeline_io import Checkpoint, atomic_csv, atomic_json, read_frame, sha256
    from run_existing_cleanup import partition
    payload = {"union_sha256": sha256(union_path), "cleanup_settings": settings["cleanup"],
               "code": {n: sha256(folder / n) for n in
                        ("phase_space_cleanup.py", "run_existing_cleanup.py", "pipeline_io.py", "run_velocity_v21.py")},
               "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                            "sklearn": sklearn.__version__}}
    cp = Checkpoint(folder / ".checkpoints" / "cleanup_v21", payload, restart=restart)
    final_path = folder / f"halo{halo}_V21_FINAL.csv.gz"
    removed_path = folder / f"halo{halo}_V21_REMOVED_BY_CLEANUP.csv.gz"
    summary_path = folder / f"halo{halo}_V21_cleanup_summary.json"
    if summary_path.is_file() and not restart:
        old = json.loads(summary_path.read_text())
        if (old.get("checkpoint_signature") == cp.key and final_path.is_file() and removed_path.is_file()
                and old.get("final_sha256") == sha256(final_path) and old.get("removed_sha256") == sha256(removed_path)):
            print("[resume] V3 cleanup complete; output hashes verified.", flush=True)
            return final_path
    frame = read_frame(union_path)
    if frame.phase_row_index.duplicated().any():
        raise ValueError("Duplicate IDs in the new union.")
    final, removed, regions, audit = partition(frame, settings["cleanup"], settings["execution"]["workers"],
                                               settings["execution"]["cleanup_batch_size"], cp)
    atomic_csv(final_path, final)
    atomic_csv(removed_path, removed)
    atomic_csv(folder / f"halo{halo}_V21_cleanup_regions.csv", regions)
    if sha256(union_path) != payload["union_sha256"]:
        raise RuntimeError("Input union changed during cleanup.")
    audit.update(checkpoint_signature=cp.key, settings=settings["cleanup"],
                 final_sha256=sha256(final_path), removed_sha256=sha256(removed_path))
    atomic_json(summary_path, audit)
    print(f"[cleanup complete] Final={len(final):,}; removed={len(removed):,}, saved reversibly.", flush=True)
    return final_path


def plot_stage(folder, halo, final_path, comparison):
    from pipeline_io import XYZ, atomic_json, read_frame, sha256
    from plot_results import STYLE, save_plot
    # Plot contract: actual unique particle positions, all rows, common +/-300
    # kpc axes, camera, marker size/opacity/colour and equal 3D box aspect.
    entries = [(final_path, "PCA + Velocity Stream Candidates", f"halo{halo}_V21_FINAL.png")]
    if comparison:
        entries.append((folder / f"halo{halo}_FINAL.csv.gz", "PCA + velocity v2 candidates, after cleanup",
                        f"halo{halo}_V21_COMPARE_V2.png"))
        old = folder.parent.parent / "PCA_on_Stellar_Halo_4" / folder.name / "final_cleanup" / f"halo{halo}_PCA_PLUS_VELOCITY_FINAL_STREAMS.csv.gz"
        if old.is_file():
            entries.append((old, "Earlier PCA + velocity catalogue, after cleanup", f"halo{halo}_V21_COMPARE_EARLIER.png"))
    manifest = []
    for source, title, name in entries:
        frame = read_frame(source)
        columns = XYZ if set(XYZ).issubset(frame.columns) else ["x", "y", "z"]
        save_plot(frame[columns].to_numpy(float), halo, title, folder / name)
        manifest.append({"source": str(source), "source_sha256": sha256(source), "plot": name, "rows": len(frame)})
        print(f"[plot] {name}: all {len(frame):,} particles.", flush=True)
    atomic_json(folder / f"halo{halo}_V21_plot_manifest.json", {"style": STYLE, "downsampling": "none", "plots": manifest})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--halo", help="Inferred from Halo_XX folder unless supplied.")
    p.add_argument("--stage", choices=["all", "guard", "cleanup", "plot"], default="all")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--restart", action="store_true", help="Recompute v2.1 stages only, not original PCA or v2.")
    p.add_argument("--comparison-plots", action="store_true", help="Also plot the two saved baselines with identical styling.")
    args = p.parse_args()
    folder = args.folder.resolve()
    halo = str(int(args.halo or folder.name.split("_")[-1])).zfill(2)
    sys.path.insert(0, str(folder))
    import velocity_track_guard as guard
    import run_pipeline as base
    from pipeline_io import atomic_json, run_lock
    if args.workers < 1:
        p.error("Use a positive number of workers.")
    settings = json.loads((folder / "settings.json").read_text())
    settings["execution"]["workers"] = args.workers
    guard_path = folder / "velocity_v21_settings.json"
    config = json.loads(guard_path.read_text()) if guard_path.is_file() else dict(guard.DEFAULTS)
    config["workers"] = args.workers
    guard.validate_settings(config)
    phase_path = folder / f"halo{halo}_R50to300_phase_space.csv"
    pca_path = folder / f"halo{halo}_stream1d_R50to300_knn84_global.csv"
    status_path = folder / f"halo{halo}_V21_status.json"
    with run_lock(folder / ".checkpoints"):
        atomic_json(status_path, {"status": "running", "stage": args.stage, "halo": halo})
        try:
            union_path = folder / f"halo{halo}_V21_BEFORE_CLEANUP.csv.gz"
            final_path = folder / f"halo{halo}_V21_FINAL.csv.gz"
            if args.stage in ("all", "guard"):
                base.original_stage(folder, halo, rerun=False)
                v2_path = base.velocity_stage(folder, halo, settings, False, phase_path, pca_path)
                union_path = guard_stage(folder, halo, config, args.restart, phase_path, pca_path, v2_path)
            if args.stage in ("all", "cleanup"):
                final_path = cleanup_stage(folder, halo, settings, union_path, args.restart)
            if args.stage in ("all", "plot"):
                plot_stage(folder, halo, final_path, args.comparison_plots)
            atomic_json(status_path, {"status": "complete", "stage": args.stage, "halo": halo,
                                      "completed_utc": datetime.now(timezone.utc).isoformat()})
        except BaseException as exc:
            atomic_json(status_path, {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                      "halo": halo, "error": str(exc), "resume": "Repeat the same command."})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
