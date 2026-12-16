# Internal module. The standalone command expects a prepared stage folder.
# Use run.py for the supported detection workflow.
"""Run one manually prepared Halo_XX folder. Does not touch other halo folders."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Set before importing numerical libraries; six tree-query workers are separate
# from BLAS threads. This is not an MPI application.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import scipy

from pipeline_io import (Checkpoint, atomic_csv, atomic_json, load_inputs, read_frame,
                         run_lock, sha256, signature)
import velocity_extension_v2 as velocity


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["check", "original", "velocity", "cleanup", "plot", "all"], default="all")
    p.add_argument("--halo", help="Two-digit halo number; inferred from the Halo_XX folder.")
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--settings", type=Path, help="Defaults to settings.json in this halo folder.")
    p.add_argument("--workers", type=int, help="Override neighbour-query workers (normally 6).")
    p.add_argument("--restart", action="store_true", help="Rebuild owned checkpoints after intentional changes; inputs are never deleted.")
    p.add_argument("--rerun-original", action="store_true", help="Explicitly regenerate XYZ-PCA outputs inside this NEW folder before stage all/original.")
    return p


def ensure_local(path, folder):
    result = (folder / path).resolve()
    if result.parent != folder.resolve():
        raise ValueError("Original commands must use flat, local files in this Halo_XX folder.")
    return result


def original_stage(folder, halo, rerun):
    final = folder / f"halo{halo}_stream1d_R50to300_knn84_global.csv"
    state_path = folder / ".checkpoints" / "original" / "status.json"
    saved = json.loads(state_path.read_text()) if state_path.exists() else None
    incomplete = saved is not None and saved.get("status") != "complete"
    if final.exists() and not rerun and not incomplete:
        if saved and saved.get("final_sha256") != sha256(final):
            raise ValueError("The PCA output changed after its saved rebuild. Use --rerun-original to rebuild it deliberately.")
        print("[original] Existing PCA catalogue retained byte-for-byte. Use --rerun-original only to regenerate it.", flush=True)
        return
    steps_path = folder / "original_steps.json"
    steps = json.loads(steps_path.read_text())
    shell = folder / f"halo{halo}_xyz_R50to300kpc.csv"
    if not shell.is_file():
        raise FileNotFoundError(f"Copy the original XYZ shell CSV first: {shell.name}")
    import sklearn
    key = signature({"xyz_sha256": sha256(shell), "steps_sha256": sha256(steps_path),
                     "scripts": {s["script"]: sha256(ensure_local(s["script"], folder)) for s in steps["steps"]},
                     "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__})
    if incomplete and not rerun and saved.get("signature") != key:
        raise ValueError("Original-stage inputs/settings/code changed during an interrupted rebuild. Use --rerun-original.")
    completed = [] if rerun or not saved or saved.get("signature") != key else saved.get("completed_steps", [])
    state = {"status": "running", "signature": key, "completed_steps": completed}
    atomic_json(state_path, state)
    for number, step in enumerate(steps["steps"]):
        outputs = [ensure_local(name, folder) for name in step["outputs"]]
        if number < len(completed) and all(p.is_file() and completed[number]["outputs"].get(p.name) == sha256(p) for p in outputs):
            print(f"[resume] Original PCA step {number + 1}: output hashes verified.", flush=True)
            continue
        # If a step is incomplete, repeat it and all downstream original steps.
        del completed[number:]
        atomic_json(state_path, state)
        cmd = [sys.executable, str(ensure_local(step["script"], folder)), *step["arguments"]]
        # Source arguments are preserved, but commands are run without a shell,
        # and their file paths were checked when the distribution was built.
        print("[original] " + " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=folder, check=True)
        if not all(p.is_file() for p in outputs):
            raise RuntimeError(f"Original step {number + 1} did not produce its expected output files.")
        completed.append({"script": step["script"], "outputs": {p.name: sha256(p) for p in outputs}})
        atomic_json(state_path, state)
    if not final.is_file():
        raise RuntimeError("Original commands did not create the expected final PCA CSV.")
    state.update(status="complete", final_sha256=sha256(final))
    atomic_json(state_path, state)


def build_key(folder, settings, phase_path, pca_path, include_cleanup=False):
    names = ["pipeline_io.py", "velocity_extension_v2.py", "run_pipeline.py"]
    if include_cleanup:
        names += ["phase_space_cleanup.py", "run_existing_cleanup.py"]
    return {"input_phase_sha256": sha256(phase_path), "input_pca_sha256": sha256(pca_path),
            "velocity_settings": settings["velocity"],
            "batch_size": settings["execution"]["batch_size"],
            "cleanup_settings": settings["cleanup"] if include_cleanup else None,
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
            "code": {name: sha256(folder / name) for name in names}}


def velocity_stage(folder, halo, settings, restart, phase_path, pca_path):
    payload = build_key(folder, settings, phase_path, pca_path)
    checkpoint = Checkpoint(folder / ".checkpoints" / "velocity", payload, restart=restart)
    union_path = folder / f"halo{halo}_PCA_VELOCITY_BEFORE_CLEANUP.csv.gz"
    addition_path = folder / f"halo{halo}_VELOCITY_ADDITIONS.csv.gz"
    report_path = folder / f"halo{halo}_velocity_summary.json"
    if not restart and report_path.exists() and union_path.exists() and addition_path.exists():
        old = json.loads(report_path.read_text())
        if (old.get("checkpoint_signature") == checkpoint.key
                and old.get("union_sha256") == sha256(union_path)
                and old.get("additions_sha256") == sha256(addition_path)):
            print("[resume] Velocity stage already complete and hashes verified.", flush=True)
            return union_path
    print("[1/4] Validating the two input catalogues and exact PCA membership...", flush=True)
    phase, xyz, vel, original, audit = load_inputs(phase_path, pca_path)
    print(f"       shell={len(phase):,}; original PCA={int(original.sum()):,}", flush=True)
    print("[2/4] Cross-validated, multiscale local velocity fields...", flush=True)
    execution = settings["execution"]
    features = velocity.compute_features(xyz, vel, phase["phase_row_index"].to_numpy(np.int64),
                                         settings["velocity"], execution["batch_size"], execution["workers"], checkpoint)
    print("[3/4] Reciprocal velocity-prediction links and anchored/independent candidates...", flush=True)
    added, labels, reason, components = velocity.select_additions(
        xyz, vel, original, features, settings["velocity"], execution["batch_size"], execution["workers"])
    union = velocity.make_union(phase, original, added, labels, reason, features)
    print("[4/4] Saving union and additions; checking original preservation...", flush=True)
    atomic_csv(union_path, union)
    atomic_csv(addition_path, union.loc[union["is_velocity_addition"] == 1])
    atomic_csv(folder / f"halo{halo}_velocity_component_decisions.csv", components)
    report = {"status": "SOFTWARE_VALIDATED_EXPERIMENTAL_CANDIDATES", "halo": halo,
              "velocity_version": velocity.VERSION, "checkpoint_signature": checkpoint.key,
              "created_utc": datetime.now(timezone.utc).isoformat(), "input_validation": audit,
              "original_particles": int(original.sum()), "velocity_additions": int(added.sum()),
              "before_cleanup_particles": len(union), "original_particles_removed_by_velocity": 0,
              "strong_seed_particles": int(features[:, velocity.COL["seed"]].sum()),
              "support_particles": int(features[:, velocity.COL["support"]].sum()),
              "union_sha256": sha256(union_path), "additions_sha256": sha256(addition_path),
              "selection_inputs": ["x_kpc", "y_kpc", "z_kpc", "vx_kms", "vy_kms", "vz_kms", "original_PCA_membership"],
              "settings": settings["velocity"],
              "scientific_limit": "No calibrated stream probabilities or real-halo accuracy estimate."}
    if sha256(phase_path) != payload["input_phase_sha256"] or sha256(pca_path) != payload["input_pca_sha256"]:
        raise RuntimeError("An input changed during this run. Results are not certified; restore a stable input and restart.")
    atomic_json(report_path, report)
    atomic_json(checkpoint.folder / "complete.json", {"status": "complete", "union_sha256": report["union_sha256"]})
    print(f"[velocity complete] {int(original.sum()):,} original + {int(added.sum()):,} additions = {len(union):,}", flush=True)
    return union_path


def cleanup_stage(folder, halo, settings, restart, union_path):
    from run_existing_cleanup import partition
    if not union_path.exists():
        raise FileNotFoundError("Run the velocity stage first.")
    velocity_report = json.loads((folder / f"halo{halo}_velocity_summary.json").read_text())
    if velocity_report["union_sha256"] != sha256(union_path):
        raise ValueError("The pre-cleanup CSV differs from its saved velocity-stage result. Rerun velocity first.")
    payload = {"union_sha256": sha256(union_path), "cleanup": settings["cleanup"],
               "code": {n: sha256(folder / n) for n in ["phase_space_cleanup.py", "run_existing_cleanup.py", "pipeline_io.py", "run_pipeline.py"]},
               "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}
    checkpoint = Checkpoint(folder / ".checkpoints" / "cleanup", payload, restart=restart)
    final_path = folder / f"halo{halo}_FINAL.csv.gz"
    removed_path = folder / f"halo{halo}_REMOVED_BY_CLEANUP.csv.gz"
    summary_path = folder / f"halo{halo}_cleanup_summary.json"
    if not restart and summary_path.exists() and final_path.exists() and removed_path.exists():
        saved = json.loads(summary_path.read_text())
        if (saved.get("checkpoint_signature") == checkpoint.key and saved.get("final_sha256") == sha256(final_path)
                and saved.get("removed_sha256") == sha256(removed_path)):
            print("[resume] Cleanup already complete and hashes verified.", flush=True)
            return
    frame = read_frame(union_path)
    if frame["phase_row_index"].duplicated().any():
        raise ValueError("Duplicate particle rows in the union.")
    final, removed, metrics, audit = partition(frame, settings["cleanup"], settings["execution"]["workers"],
                                               settings["execution"]["cleanup_batch_size"], checkpoint)
    atomic_csv(final_path, final)
    atomic_csv(removed_path, removed)
    atomic_csv(folder / f"halo{halo}_cleanup_regions.csv", metrics)
    audit.update({"checkpoint_signature": checkpoint.key, "settings": settings["cleanup"],
                  "final_sha256": sha256(final_path), "removed_sha256": sha256(removed_path)})
    atomic_json(summary_path, audit)
    print(f"[cleanup complete] final={len(final):,}; removed={len(removed):,} (all saved reversibly)", flush=True)


def main(argv=None):
    args = args_parser().parse_args(argv)
    folder = args.folder.resolve()
    halo = str(int(args.halo or folder.name.split("_")[-1])).zfill(2)
    settings = json.loads((args.settings or folder / "settings.json").read_text())
    if args.workers is not None:
        settings["execution"]["workers"] = args.workers
    for name in ("workers", "batch_size", "cleanup_batch_size"):
        if type(settings["execution"][name]) is not int or settings["execution"][name] < 1:
            raise ValueError("Use positive integer workers and batch sizes.")
    velocity.validate_settings(settings["velocity"])
    phase_path = folder / f"halo{halo}_R50to300_phase_space.csv"
    pca_path = folder / f"halo{halo}_stream1d_R50to300_knn84_global.csv"
    if args.stage == "plot":
        from plot_results import plot_all_stages
        plot_all_stages(folder, halo)
        return 0
    if args.stage == "check":
        _, _, _, _, audit = load_inputs(phase_path, pca_path)
        print(json.dumps(audit, indent=2))
        print("INPUT CHECK PASSED. No detector was run; no catalogue was changed.")
        return 0
    with run_lock(folder / ".checkpoints"):
        state_path = folder / f"halo{halo}_run_status.json"
        atomic_json(state_path, {"status": "running", "stage": args.stage, "halo": halo})
        try:
            if args.stage in ("original", "all"):
                original_stage(folder, halo, args.rerun_original)
            union_path = folder / f"halo{halo}_PCA_VELOCITY_BEFORE_CLEANUP.csv.gz"
            if args.stage in ("velocity", "all"):
                union_path = velocity_stage(folder, halo, settings, args.restart, phase_path, pca_path)
            if args.stage in ("cleanup", "all"):
                cleanup_stage(folder, halo, settings, args.restart, union_path)
            if args.stage == "all":
                from plot_results import plot_all_stages
                plot_all_stages(folder, halo)
            atomic_json(state_path, {"status": "complete", "stage": args.stage, "halo": halo,
                                     "completed_utc": datetime.now(timezone.utc).isoformat()})
        except BaseException as exc:
            atomic_json(state_path, {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                     "stage": args.stage, "halo": halo, "error": str(exc),
                                     "note": "Completed checkpoint batches remain available. Repeat the command after resolving the error."})
            raise
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped. Completed velocity batches are saved. Repeat the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
