"""Check the saved Halo 02 v2.1 partitions and provenance, without rerunning detection."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pipeline_io import atomic_json, sha256


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    folder = Path(__file__).resolve().parent
    read_json = lambda name: json.loads((folder / name).read_text())
    velocity = read_json("halo02_V21_velocity_summary.json")
    cleanup = read_json("halo02_V21_cleanup_summary.json")
    older_cleanup = read_json("halo02_cleanup_summary.json")
    columns = ["phase_row_index", "is_original_pca", "x_kpc", "y_kpc", "z_kpc", "vx_kms", "vy_kms", "vz_kms"]
    names = {
        "v2": "halo02_PCA_VELOCITY_BEFORE_CLEANUP.csv.gz",
        "union": "halo02_V21_BEFORE_CLEANUP.csv.gz",
        "rejected": "halo02_V21_REJECTED_ADDITIONS.csv.gz",
        "final": "halo02_V21_FINAL.csv.gz",
        "removed": "halo02_V21_REMOVED_BY_CLEANUP.csv.gz",
    }
    frames = {key: pd.read_csv(folder / name, usecols=columns).set_index("phase_row_index")
              for key, name in names.items()}
    ids = {key: set(frame.index) for key, frame in frames.items()}
    for key, frame in frames.items():
        require(frame.index.is_unique, f"Duplicate particle IDs: {key}")
        require(frame.is_original_pca.isin([0, 1, False, True]).all(), f"Invalid original-PCA flag: {key}")
        frame["is_original_pca"] = frame.is_original_pca.astype(bool)
        require(np.isfinite(frame[columns[2:]].to_numpy()).all(), f"Nonfinite coordinates: {key}")
    require(not (ids["union"] & ids["rejected"]), "Velocity partitions overlap")
    require(ids["union"] | ids["rejected"] == ids["v2"], "Velocity partitions lose or invent rows")
    require(not (ids["final"] & ids["removed"]), "Cleanup partitions overlap")
    require(ids["final"] | ids["removed"] == ids["union"], "Cleanup partitions lose or invent rows")
    original_ids = set(frames["v2"].index[frames["v2"].is_original_pca])
    require(original_ids.issubset(ids["union"]), "The velocity gate removed original PCA members")
    require(not frames["rejected"].is_original_pca.any(), "Rejected additions contain original members")
    for key in ("union", "rejected", "final", "removed"):
        frame = frames[key]
        reference = frames["v2"].loc[frame.index]
        require(np.array_equal(frame.is_original_pca, reference.is_original_pca), "PCA membership labels changed")
        require(np.allclose(frame[columns[2:]], reference[columns[2:]], rtol=0, atol=2e-10),
                f"Particle coordinates or velocities changed: {key}")
    radii = np.linalg.norm(frames["final"][["x_kpc", "y_kpc", "z_kpc"]], axis=1)
    require(((radii > 50) & (radii <= 300)).all(), "Final particles are outside the shell")
    audit_path = folder / "halo02_V21_addition_checks.csv.gz"
    audit = pd.read_csv(audit_path, usecols=["phase_row_index", "passes"])
    require(audit.phase_row_index.is_unique, "Duplicate addition-audit IDs")
    require(set(audit.phase_row_index) == ids["v2"] - original_ids, "Audit does not cover exactly the proposed additions")
    require(set(audit.loc[audit.passes > 0, "phase_row_index"]) == ids["union"] - original_ids,
            "Audit pass flags disagree with the accepted additions")
    require(len(original_ids) == velocity["original_particles"], "Original count differs from summary")
    require(len(frames["union"]) == velocity["before_cleanup_particles"], "Union count differs from summary")
    require(len(frames["final"]) == cleanup["final_rows"], "Final count differs from summary")
    require(len(frames["removed"]) == cleanup["removed_rows"], "Removed count differs from summary")
    require(cleanup["settings"] == older_cleanup["settings"], "Cleanup thresholds changed from the v2 control")
    checksums = {
        names["union"]: velocity["output_hashes"]["union"],
        names["rejected"]: velocity["output_hashes"]["rejected"],
        audit_path.name: velocity["output_hashes"]["audit"],
        names["final"]: cleanup["final_sha256"],
        names["removed"]: cleanup["removed_sha256"],
        "halo02_FINAL.csv.gz": older_cleanup["final_sha256"],
        "halo02_stream1d_R50to300_knn84_global.csv": "1aad2e49b3922112fc7c3897cdae6706344e80134579166b23849847b5d9c15e",
        "halo02_R50to300_phase_space.csv": "aedeb440d6e99829fa611a8f2b85093a09e8360a6733fd80763306abfee42e02",
        "pipeline_io.py": "491dc5ef703724ba0ee9195f44580cd66311522a7d8cece7b19b91d2b1c576be",
        "velocity_extension_v2.py": "9cb577b085f9a1bed32a747b21405b2a3eace9cdbca191395c9b0bd293708012",
        "run_pipeline.py": "31c39070badfe5cd2335c02e032bf247c7b17b81860cce303dac249ebe71ff2b",
    }
    for filename, expected in checksums.items():
        require(sha256(folder / filename) == expected, f"Checksum mismatch: {filename}")
    manifest = read_json("halo02_V21_plot_manifest.json")
    require(manifest["downsampling"] == "none", "Unexpected plot sampling")
    plot_sizes = {}
    for entry in manifest["plots"]:
        source = Path(entry["source"])
        require(sha256(source) == entry["source_sha256"], f"Plot source changed: {source.name}")
        with Image.open(folder / entry["plot"]) as image:
            plot_sizes[entry["plot"]] = list(image.size)
            require(image.size == (2000, 2000), "Unexpected plot dimensions")
            image.verify()
    report = {
        "status": "PASSED", "checked_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {key: len(value) for key, value in frames.items()},
        "original_pca_members_at_velocity_stage": len(original_ids),
        "accepted_new_members_before_cleanup": len(ids["union"] - original_ids),
        "rejected_new_members_saved": len(ids["rejected"]),
        "original_pca_members_after_cleanup": int(frames["final"].is_original_pca.sum()),
        "checks": ["unique IDs", "exact reversible partitions", "unchanged XYZ/VXYZ", "valid radial cut",
                   "original membership protected at velocity stage", "per-addition audit agrees", "input/output hashes",
                   "unchanged cleanup settings", "matching plot sizes and recorded sources"],
        "plot_sizes": plot_sizes,
        "limitation": "Integrity checks and synthetic tests do not measure real-stream precision or completeness.",
    }
    atomic_json(folder / "halo02_V21_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
