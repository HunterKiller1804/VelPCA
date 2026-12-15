"""Validate a saved halo v2.1 run; no detection or catalogue editing."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    halo = f"{int(folder.name.split('_')[-1]):02d}"
    prefix = f"halo{halo}"
    sys.path.insert(0, str(folder))
    from pipeline_io import XYZ, VEL, atomic_json, load_inputs, sha256
    from plot_results import STYLE
    read_json = lambda name: json.loads((folder / name).read_text())
    velocity = read_json(prefix + "_V21_velocity_summary.json")
    cleanup = read_json(prefix + "_V21_cleanup_summary.json")
    settings = read_json("settings.json")
    guard_settings = read_json("velocity_v21_settings.json")
    require(velocity["settings"] == guard_settings, "Velocity settings mismatch")
    require(cleanup["settings"] == settings["cleanup"], "Cleanup settings mismatch")
    cols = ["phase_row_index", "is_original_pca", *XYZ, *VEL]
    names = {"v2": prefix + "_PCA_VELOCITY_BEFORE_CLEANUP.csv.gz",
             "union": prefix + "_V21_BEFORE_CLEANUP.csv.gz",
             "rejected": prefix + "_V21_REJECTED_ADDITIONS.csv.gz",
             "final": prefix + "_V21_FINAL.csv.gz",
             "removed": prefix + "_V21_REMOVED_BY_CLEANUP.csv.gz"}
    frames = {key: pd.read_csv(folder / name, usecols=cols).set_index("phase_row_index")
              for key, name in names.items()}
    ids = {key: set(frame.index) for key, frame in frames.items()}
    for key, frame in frames.items():
        require(frame.index.is_unique, f"Duplicate IDs in {key}")
        require(frame.is_original_pca.isin([0, 1, False, True]).all(), f"Invalid PCA flag in {key}")
        frame["is_original_pca"] = frame.is_original_pca.astype(bool)
        require(np.isfinite(frame[XYZ + VEL].to_numpy()).all(), f"Nonfinite data in {key}")
    require(not ids["union"] & ids["rejected"], "Velocity partitions overlap")
    require(ids["union"] | ids["rejected"] == ids["v2"], "Velocity partition mismatch")
    require(not ids["final"] & ids["removed"], "Cleanup partitions overlap")
    require(ids["final"] | ids["removed"] == ids["union"], "Cleanup partition mismatch")
    phase_path = folder / (prefix + "_R50to300_phase_space.csv")
    pca_path = folder / (prefix + "_stream1d_R50to300_knn84_global.csv")
    phase, xyz, vel, original, audit_input = load_inputs(phase_path, pca_path)
    original_ids = set(phase.loc[original, "phase_row_index"])
    require(original_ids == set(frames["v2"].index[frames["v2"].is_original_pca]), "Original membership mismatch")
    require(original_ids.issubset(ids["union"]), "Velocity stage removed original PCA particles")
    require(not frames["rejected"].is_original_pca.any(), "Rejected additions contain original particles")
    source = phase.set_index("phase_row_index")
    require(ids["v2"].issubset(set(source.index)), "V2 invented particle IDs")
    for key, frame in frames.items():
        require(np.allclose(frame[XYZ + VEL], source.loc[frame.index, XYZ + VEL], rtol=0, atol=2e-10),
                f"XYZ/VXYZ differ from source in {key}")
        require(np.array_equal(frame.is_original_pca, frame.index.isin(original_ids)), f"Wrong PCA flags in {key}")
    radius = np.linalg.norm(frames["final"][XYZ], axis=1)
    require(((radius > 50 - 5e-4) & (radius <= 300 + 5e-4)).all(), "Out-of-shell final particles")
    audit_path = folder / (prefix + "_V21_addition_checks.csv.gz")
    addition_audit = pd.read_csv(audit_path, usecols=["phase_row_index", "passes"])
    require(addition_audit.phase_row_index.is_unique, "Duplicate audit IDs")
    require(set(addition_audit.phase_row_index) == ids["v2"] - original_ids, "Audit coverage mismatch")
    require(set(addition_audit.loc[addition_audit.passes > 0, "phase_row_index"]) == ids["union"] - original_ids,
            "Audit decisions differ from catalogue")
    require(len(original_ids) == velocity["original_particles"], "Original count mismatch")
    require(len(ids["union"]) == velocity["before_cleanup_particles"], "Union count mismatch")
    require(len(ids["final"]) == cleanup["final_rows"], "Final count mismatch")
    require(len(ids["removed"]) == cleanup["removed_rows"], "Cleanup removal count mismatch")
    require(len(ids["rejected"]) == velocity["rejected_additions"], "Rejection count mismatch")
    require(len(ids["union"] - original_ids) == velocity["accepted_additions"], "Addition count mismatch")
    checksums = {names["union"]: velocity["output_hashes"]["union"],
                 names["rejected"]: velocity["output_hashes"]["rejected"],
                 audit_path.name: velocity["output_hashes"]["audit"],
                 names["final"]: cleanup["final_sha256"], names["removed"]: cleanup["removed_sha256"]}
    for name, expected in checksums.items():
        require(sha256(folder / name) == expected, f"Output hash mismatch: {name}")
    for stage, report in (("velocity_v21", velocity), ("cleanup_v21", cleanup)):
        checkpoint = read_json(f".checkpoints/{stage}/manifest.json")
        payload = checkpoint["payload"]
        signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        require(signature == checkpoint["signature"], "Checkpoint payload/signature mismatch")
        require(checkpoint["signature"] == report["checkpoint_signature"], "Checkpoint/report signature mismatch")
        for name, expected in payload["code"].items():
            require(sha256(folder / name) == expected, f"Code changed after calculation: {name}")
        if stage == "velocity_v21":
            for path, key in ((phase_path, "phase_sha256"), (pca_path, "pca_sha256"),
                              (folder / names["v2"], "v2_union_sha256")):
                require(sha256(path) == payload[key], f"Input changed: {path.name}")
            require(payload["settings"] == velocity["settings"], "Guard settings provenance mismatch")
        else:
            require(sha256(folder / names["union"]) == payload["union_sha256"], "Cleanup input changed")
            require(payload["cleanup_settings"] == cleanup["settings"], "Cleanup settings provenance mismatch")
    deployment_path = folder.parent / "v21_batch_manifest.json"
    if deployment_path.exists():
        deployed = json.loads(deployment_path.read_text())
        for name, expected in deployed["shared_code_sha256"].items():
            require(sha256(folder / name) == expected, f"Not the shared v2.1 code/settings: {name}")
        for name, expected in deployed["halos"].get(halo, {}).get("protected_file_sha256", {}).items():
            require(sha256(folder / name) == expected, f"Protected file changed: {name}")
    plot_manifest = read_json(prefix + "_V21_plot_manifest.json")
    require(plot_manifest["downsampling"] == "none", "Unexpected plot subsampling")
    require(plot_manifest["style"] == STYLE, "Plot style mismatch")
    entry = next(item for item in plot_manifest["plots"] if item["plot"] == prefix + "_V21_FINAL.png")
    require(Path(entry["source"]).resolve() == (folder / names["final"]).resolve(), "Wrong plotted catalogue")
    require(entry["source_sha256"] == cleanup["final_sha256"], "Plot catalogue hash mismatch")
    require(entry["rows"] == len(ids["final"]), "Plot count mismatch")
    with Image.open(folder / entry["plot"]) as im:
        require(im.size == (2000, 2000), "Unexpected PNG dimensions")
        im.verify()
    result = {"status": "PASSED", "halo": halo, "checked_utc": datetime.now(timezone.utc).isoformat(),
              "shell_particles": len(phase), "original_particles": len(original_ids),
              "proposed_v2_additions": len(ids["v2"] - original_ids),
              "accepted_additions_before_cleanup": len(ids["union"] - original_ids),
              "before_cleanup_particles": len(ids["union"]), "cleanup_removed": len(ids["removed"]),
              "final_particles": len(ids["final"]),
              "original_particles_after_cleanup": int(frames["final"].is_original_pca.sum()),
              "input_validation": audit_input, "final_csv": str(folder / names["final"]),
              "final_plot": str(folder / entry["plot"]), "final_sha256": cleanup["final_sha256"],
              "checks": ["source membership", "unchanged XYZ/VXYZ", "unique IDs", "exact reversible partitions",
                         "original PCA protected in velocity stage", "addition audit", "shared settings/code",
                         "unchanged source files", "output hashes", "plot count, source and dimensions"],
              "limitation": "Integrity checks are not a measurement of stream purity or completeness."}
    if not args.no_write:
        atomic_json(folder / (prefix + "_V21_validation.json"), result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
