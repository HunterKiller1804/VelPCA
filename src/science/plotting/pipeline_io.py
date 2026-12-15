"""Input validation and atomic, resumable I/O shared by the manual pipeline."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

XYZ = ["x_kpc", "y_kpc", "z_kpc"]
VEL = ["vx_kms", "vy_kms", "vz_kms"]
HALOS = ("02", "05", "07", "08", "09", "10", "12", "14", "15", "17", "20")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path, frame):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    compression = {"method": "gzip", "mtime": 0} if path.name.endswith(".gz") else None
    frame.to_csv(tmp, index=False, compression=compression)
    # Flush the completed file before committing its name.
    # Windows FlushFileBuffers requires a writable handle.
    with tmp.open("r+b") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def run_lock(folder):
    """Kernel lock is released on process termination/power loss, not a PID file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = (folder / "running.lock").open("a+b")
    try:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        f.close()
        raise RuntimeError("This halo already has a running pipeline. Use one run per halo.") from exc
    try:
        yield
    finally:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


class Checkpoint:
    """A single visible manifest; only known cache files can be reset."""
    def __init__(self, folder, payload, restart=False):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.key = signature(payload)
        manifest = self.folder / "manifest.json"
        previous = json.loads(manifest.read_text()) if manifest.exists() else None
        if previous and previous["signature"] != self.key and not restart:
            raise ValueError(
                "Inputs, settings, code or library versions differ from this checkpoint. "
                "Use --restart after intentionally changing them. Existing result CSVs are untouched."
            )
        if restart:
            # No recursive deletion; never delete a result or an input catalogue.
            for p in self.folder.iterdir():
                if p.is_file() and (p.name.startswith(("velocity_batch_", "velocity_result", "cleanup_features"))
                                    or p.name in ("manifest.json", "complete.json")):
                    p.unlink()
        if not manifest.exists() or restart:
            atomic_json(manifest, {"signature": self.key, "payload": payload})

    def load(self, name):
        p = self.folder / (name + ".npz")
        if not p.exists():
            return None
        try:
            with np.load(p, allow_pickle=False) as saved:
                if str(saved["checkpoint_signature"].item()) != self.key:
                    return None
                return {k: saved[k] for k in saved.files if k != "checkpoint_signature"}
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            return None  # Incomplete/corrupt batch is recomputed, never trusted.

    def save(self, name, **arrays):
        atomic_npz(self.folder / (name + ".npz"), checkpoint_signature=np.array(self.key), **arrays)


def read_frame(path):
    frame = pd.read_csv(path)
    frame.columns = [str(c).lstrip("# ").strip() for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names after normalizing the CSV header.")
    return frame


def packed_xyz(xyz):
    value = np.ascontiguousarray(xyz, dtype="<f4")
    value[value == 0] = 0.0  # normalize -0.0
    return value.view(np.dtype((np.void, 12))).ravel()


def map_original(phase, original):
    """Prefer an explicit row ID; otherwise require a unique exact float32 XYZ join."""
    columns = XYZ if set(XYZ).issubset(original.columns) else ["x", "y", "z"]
    if not set(columns).issubset(original.columns):
        raise ValueError("Original PCA CSV must contain x,y,z (or x_kpc,y_kpc,z_kpc).")
    selected_xyz = original[columns].to_numpy(np.float64)
    if not np.isfinite(selected_xyz).all():
        raise ValueError("Original PCA coordinates contain non-finite values.")
    phase_xyz = phase[XYZ].to_numpy(np.float64)
    if len(original) == 0:
        return np.empty(0, dtype=np.int64), "empty_original"
    if "phase_row_index" in original:
        index = pd.Index(phase["phase_row_index"])
        ids = checked_integer_ids(original["phase_row_index"], "original phase_row_index")
        matched = index.get_indexer(ids)
        if (matched < 0).any() or not np.array_equal(packed_xyz(phase_xyz[matched]), packed_xyz(selected_xyz)):
            raise ValueError("Original row IDs or XYZ do not match the phase-space catalogue.")
        return matched, "row_id_and_exact_float32_xyz"
    full_keys, sub_keys = packed_xyz(phase_xyz), packed_xyz(selected_xyz)
    order = np.argsort(full_keys, kind="stable")
    sorted_keys = full_keys[order]
    if np.any(sorted_keys[1:] == sorted_keys[:-1]):
        raise ValueError("Duplicate float32 XYZ in phase input: coordinate-only membership is ambiguous. Supply validated row IDs.")
    sub_sorted = np.sort(sub_keys)
    if np.any(sub_sorted[1:] == sub_sorted[:-1]):
        raise ValueError("Original PCA selection has duplicate float32 XYZ rows.")
    loc = np.searchsorted(sorted_keys, sub_keys)
    valid = loc < len(sorted_keys)
    valid &= sorted_keys[np.minimum(loc, len(sorted_keys) - 1)] == sub_keys
    if not valid.all():
        raise ValueError(f"{int((~valid).sum())} original particles have no exact float32 XYZ match. No nearest-neighbour guess was made.")
    return order[loc].astype(np.int64), "exact_float32_xyz"


def checked_integer_ids(values, label):
    numeric = pd.to_numeric(values, errors="raise").to_numpy()
    if not np.isfinite(numeric).all() or np.any(numeric < 0) or np.any(numeric != np.floor(numeric)):
        raise ValueError(f"{label} must be unique nonnegative integer IDs.")
    # A float cannot represent every integer beyond 2**53. Reject such input
    # instead of rounding distinct particle identifiers into the same value.
    if np.issubdtype(numeric.dtype, np.floating) and np.any(numeric >= 2**53):
        raise ValueError(f"{label} contains floating-point IDs too large to represent exactly.")
    if any(int(value) > np.iinfo(np.int64).max for value in numeric):
        raise ValueError(f"{label} exceeds the supported signed 64-bit range.")
    ids = numeric.astype(np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate {label} values.")
    return ids


def load_inputs(phase_path, original_path):
    phase, original = read_frame(phase_path), read_frame(original_path)
    if not set(XYZ + VEL).issubset(phase.columns):
        raise ValueError("Phase CSV needs x_kpc,y_kpc,z_kpc,vx_kms,vy_kms,vz_kms in Galactocentric kpc and km/s.")
    if not len(phase):
        raise ValueError("The full shell phase-space input is empty.")
    values = phase[XYZ + VEL].to_numpy(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite XYZ/velocity entries; no particle was silently discarded.")
    radius = np.linalg.norm(values[:, :3], axis=1)
    # Input is already shell-selected. Tiny tolerance accounts for float32 CSV
    # roundoff; do not impose a new selection or move shell boundaries.
    if np.any((radius < 50.0 - 5e-4) | (radius > 300.0 + 5e-4)):
        raise ValueError("Phase CSV is not the existing 50<R<=300 kpc shell (XYZ norm check).")
    if "phase_row_index" in phase:
        phase["phase_row_index"] = checked_integer_ids(phase["phase_row_index"], "phase_row_index")
    else:
        phase["phase_row_index"] = np.arange(len(phase), dtype=np.int64)
    if {"satellite_file_number", "source_particle_row"}.issubset(phase.columns):
        if phase.duplicated(["satellite_file_number", "source_particle_row"]).any():
            raise ValueError("Duplicate source-particle identifiers in phase CSV.")
    indices, mapping = map_original(phase, original)
    is_original = np.zeros(len(phase), bool)
    is_original[indices] = True
    if int(is_original.sum()) != len(original):
        raise ValueError("Original PCA membership did not map one-to-one.")
    audit = {"shell_rows": len(phase), "original_rows": len(original), "membership_mapping": mapping,
             "zero_velocity_rows": int(np.sum(np.linalg.norm(values[:, 3:], axis=1) == 0)),
             "radius_min_kpc": float(radius.min()), "radius_max_kpc": float(radius.max()),
             "input_rows_changed_or_dropped": 0}
    return phase, values[:, :3].copy(), values[:, 3:].copy(), is_original, audit
