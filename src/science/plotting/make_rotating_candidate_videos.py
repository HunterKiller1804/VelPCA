# Internal module. The standalone command requires archived research inputs.
# Use run.py for the supported detection workflow.
"""Render rotating MP4s for every final-catalogue candidate, plus large-group overviews.

Outputs live in Halo_XX/rotating_3d, beside (not inside) Halo_XX/plots.
The existing CSV catalogues and static plots are read-only inputs.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from make_component_3d_overviews import (
    HALOS, METHODS, MIN_COMPONENT_PARTICLES, color_for_rank, load_final,
)


SIZE = 512
FPS = 12
FRAMES = 36
ELEVATION_DEG = 30.0
START_AZIMUTH_DEG = -60.0
POINT_BLUE = np.array((0, 97, 194), dtype=np.uint8)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT_PATH = str(Path(__file__).resolve().parent / "fonts" / "DejaVuSans.ttf")
FONT_BOLD_PATH = str(Path(__file__).resolve().parent / "fonts" / "DejaVuSans-Bold.ttf")
FONT_TITLE = ImageFont.truetype(FONT_BOLD_PATH, 17)
FONT_BODY = ImageFont.truetype(FONT_PATH, 12)
FONT_SMALL = ImageFont.truetype(FONT_PATH, 11)


def project(points: np.ndarray, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = math.radians(azimuth_deg)
    el = math.radians(ELEVATION_DEG)
    right = np.array((-math.sin(az), math.cos(az), 0.0), dtype=np.float32)
    up = np.array((-math.sin(el) * math.cos(az),
                   -math.sin(el) * math.sin(az), math.cos(el)), dtype=np.float32)
    x = 256.0 + 135.0 * (points @ right)
    y = 270.0 - 135.0 * (points @ up)
    return x, y, np.stack((right, up))


def frame_image(points: np.ndarray, point_rgb: np.ndarray | None,
                title: str, subtitle: str, footer: str, azimuth_deg: float) -> Image.Image:
    im = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(im)
    x, y, basis = project(points, azimuth_deg)

    # An equal-scale cube makes the depth and rotation legible without
    # rescaling the cloud between frames.
    corners = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1)
                        for c in (-1, 1)], dtype=np.float32)
    cx, cy, _ = project(corners, azimuth_deg)
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(corners[i] != corners[j]) == 1:
                draw.line((float(cx[i]), float(cy[i]), float(cx[j]), float(cy[j])),
                          fill=(211, 216, 220), width=1)

    ix = np.rint(x).astype(np.int32)
    iy = np.rint(y).astype(np.int32)
    inside = (ix >= 0) & (ix < SIZE) & (iy >= 0) & (iy < SIZE)
    ix, iy = ix[inside], iy[inside]
    if len(ix) < 250:
        rgb = point_rgb[inside] if point_rgb is not None else None
        for k, (px, py) in enumerate(zip(ix, iy)):
            color = tuple(int(v) for v in rgb[k]) if rgb is not None else tuple(int(v) for v in POINT_BLUE)
            draw.ellipse((int(px) - 2, int(py) - 2, int(px) + 2, int(py) + 2),
                         fill=color)
    elif len(ix):
        flat = iy * SIZE + ix
        counts = np.bincount(flat, minlength=SIZE * SIZE)
        occupied = np.flatnonzero(counts)
        yy, xx = np.divmod(occupied, SIZE)
        alpha = np.clip(0.58 + 0.12 * np.log2(counts[occupied] + 1), 0.0, 0.96)
        if point_rgb is None:
            target_rgb = np.broadcast_to(POINT_BLUE, (len(occupied), 3))
        else:
            rgb = point_rgb[inside]
            target_rgb = np.column_stack([
                np.bincount(flat, weights=rgb[:, channel], minlength=SIZE * SIZE)[occupied]
                / counts[occupied]
                for channel in range(3)
            ])
        canvas = np.asarray(im).copy()
        canvas[yy, xx] = np.rint(
            (1.0 - alpha[:, None]) * canvas[yy, xx] + alpha[:, None] * target_rgb
        ).astype(np.uint8)
        im = Image.fromarray(canvas, "RGB")
        draw = ImageDraw.Draw(im)

    draw.text((14, 9), title, font=FONT_TITLE, fill=(30, 35, 40))
    draw.text((14, 33), subtitle, font=FONT_BODY, fill=(60, 66, 72))
    draw.text((14, 489), footer, font=FONT_SMALL, fill=(65, 70, 76))

    # A rotating xyz triad is an orientation cue; only the particles use the
    # requested single blue in individual-candidate videos.
    bx, by = 57, 448
    for axis, label, color in ((0, "x", (150, 48, 48)),
                               (1, "y", (40, 125, 57)),
                               (2, "z", (40, 55, 85))):
        dx = float(25 * basis[0, axis])
        dy = float(-25 * basis[1, axis])
        draw.line((bx, by, bx + dx, by + dy), fill=color, width=2)
        draw.text((bx + dx + 2, by + dy - 8), label, font=FONT_SMALL, fill=color)
    return im


def write_mp4(path: Path, xyz: np.ndarray, point_rgb: np.ndarray | None,
              title: str, subtitle: str, footer: str,
              *, center: np.ndarray | None = None, half_width: float | None = None) -> None:
    if path.is_file() and path.stat().st_size > 1024:
        return
    if len(xyz) == 0 or not np.isfinite(xyz).all():
        raise ValueError(f"No finite points for {path}")
    if center is None:
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        center = (lo + hi) / 2.0
        half_width = max(float(np.max(hi - lo)) * 0.58, 4.0)
    assert half_width is not None and half_width > 0
    points = np.ascontiguousarray((xyz.astype(np.float32) - center) / half_width)
    pending = path.with_name(path.stem + ".partial.mp4")
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
               "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "ultrafast", "-crf", "25", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(pending)]
    try:
        with tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                assert proc.stdin is not None
                for frame in range(FRAMES):
                    azimuth = START_AZIMUTH_DEG + 360.0 * frame / FRAMES
                    im = frame_image(points, point_rgb, title, subtitle, footer, azimuth)
                    proc.stdin.write(im.tobytes())
                proc.stdin.close()
                code = proc.wait()
                if code != 0:
                    errors.seek(0)
                    raise RuntimeError(f"ffmpeg failed for {path}: {errors.read().decode(errors='replace')}")
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def make_overview(folder: Path, rotation_dir: Path, summary: pd.DataFrame,
                  halo: str, method: str) -> None:
    qualifying = summary.loc[summary["n_particles"] >= MIN_COMPONENT_PARTICLES]
    ids = qualifying["candidate_id"].astype(str).tolist()
    if not ids:
        return
    xyz, category, _, _ = load_final(folder, method, ids)
    ranks = {cid: index for index, cid in enumerate(ids)}
    keep = np.isin(category, ids)
    xyz = xyz[keep]
    color_table = np.rint(np.array([color_for_rank(i) for i in range(len(ids))]) * 255).astype(np.uint8)
    point_rgb = color_table[np.fromiter((ranks[cid] for cid in category[keep]),
                                        dtype=np.int32, count=int(keep.sum()))]
    display = "PCA + velocity" if method == "PCA_PLUS_VELOCITY" else "PyMGC3"
    write_mp4(rotation_dir / "largest_components_rotating.mp4", xyz, point_rgb,
              f"Halo {halo} | {display} | large candidates",
              f"{len(ids)} candidates with N >= {MIN_COMPONENT_PARTICLES:,}; {len(xyz):,} distinct particles",
              "Fixed xyz center (0,0,0); cube half-width 300 kpc",
              center=np.zeros(3, dtype=np.float32), half_width=300.0)


def run_halo(root: Path, halo: str, method: str, max_components: int | None) -> None:
    folder = root / method / f"Halo_{halo}"
    if not (folder / "plots").is_dir():
        raise FileNotFoundError(f"Expected sibling plots folder: {folder / 'plots'}")
    rotation_dir = folder / "rotating_3d"
    rotation_dir.mkdir(exist_ok=True)
    summary = pd.read_csv(folder / "candidate_summary.csv")
    summary = summary.sort_values(["n_particles", "candidate_id"], ascending=[False, True])
    rows = list(summary.itertuples(index=False))
    if max_components is not None:
        rows = rows[:max_components]
    display = "PCA + velocity" if method == "PCA_PLUS_VELOCITY" else "PyMGC3"
    started = time.monotonic()
    index = []
    for number, row in enumerate(rows, 1):
        cid = str(row.candidate_id)
        n = int(row.n_particles)
        source = folder / "candidates" / f"{cid}.csv.gz"
        dest = rotation_dir / f"{cid}.mp4"
        if not (dest.is_file() and dest.stat().st_size > 1024):
            component = pd.read_csv(source, usecols=["x_kpc", "y_kpc", "z_kpc"])
            xyz = component[["x_kpc", "y_kpc", "z_kpc"]].to_numpy(dtype=np.float32)
            if len(xyz) != n:
                raise ValueError(f"{cid}: CSV has {len(xyz)} particles, summary says {n}")
            write_mp4(dest, xyz, None,
                      f"Halo {halo} | {display} | {cid}", f"N = {n:,} particles",
                      "Equal xyz scale; local zoom; dimensions in kpc")
        index.append((cid, n, n >= MIN_COMPONENT_PARTICLES, dest.name))
        if number % 25 == 0 or number == len(rows):
            print(f"{method} Halo {halo}: {number}/{len(rows)} component MP4s ({time.monotonic()-started:.0f}s)",
                  flush=True)
    if max_components is None:
        with (rotation_dir / "INDEX.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("candidate_id", "n_particles", "is_large_n_ge_1000", "video_file"))
            writer.writerows(index)
        make_overview(folder, rotation_dir, summary, halo, method)
    print(f"Finished {method} Halo {halo}: {len(rows)} individual videos"
          + (" + large-candidate overview" if max_components is None else " (test subset)"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--halos", nargs="*", default=list(HALOS))
    parser.add_argument("--methods", nargs="*", choices=METHODS, default=list(METHODS))
    parser.add_argument("--max-components-per-halo", type=int, help="Only for quick tests; no overview or index")
    args = parser.parse_args()
    if args.max_components_per_halo is not None and args.max_components_per_halo <= 0:
        parser.error("--max-components-per-halo must be positive")
    for halo in args.halos:
        if halo not in HALOS:
            parser.error(f"Unknown halo {halo}")
        for method in args.methods:
            run_halo(args.output_root.resolve(), halo, method, args.max_components_per_halo)


if __name__ == "__main__":
    main()
