#!/usr/bin/env python3
"""Render MP4s from a completed run. Never execute selection or chemistry."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import html
import json
import os
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'src/science/plotting'), str(ROOT/'src/diagnostics')]
XYZ = ['x_kpc', 'y_kpc', 'z_kpc']
HALOS = ['02', '05', '07', '08', '09', '10', '12', '14', '15', '17', '20']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def decode(path, frames):
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(path))
    metadata = next(reader)
    count = sum(1 for _ in reader)
    if count != frames or abs(metadata['fps']-12) > .01:
        raise ValueError(f'Unexpected MP4 frames/fps: {path}: {count}, {metadata}')
    return dict(frames=count, fps=metadata['fps'], size=list(metadata['size']))


def render(task):
    import numpy as np
    import pandas as pd
    source, output = Path(task['source']), Path(task['output'])
    receipt = output.with_suffix('.json')
    identity = {k:v for k,v in task.items() if k != 'output'}
    if output.is_file() and receipt.is_file():
        old = json.loads(receipt.read_text())
        if old['input'] == identity and sha(output) == old['sha256']:
            return str(output), 'verified, skipped'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem+'.rendering.mp4')
    if sha(source) != task['source_sha256']:
        raise RuntimeError(f'Input changed: {source}')
    frame = pd.read_csv(source, float_precision='round_trip')
    frame.columns = [str(c).lstrip('# ').strip() for c in frame.columns]
    if task['kind'] == 'component':
        frame = frame.loc[frame.candidate_id == task['candidate_id']]
    xyz = frame[XYZ].to_numpy()
    try:
        if task['kind'] == 'whole':
            from component_diagnostics import whole_movie
            whole_movie(task['halo'], xyz, temporary, task['label'])
            frames = 96
        else:
            from make_rotating_candidate_videos import write_mp4
            # Do not let an interrupted temporary file trigger the original
            # renderer's size-only cache. Only a validated receipt permits reuse.
            temporary.unlink(missing_ok=True)
            write_mp4(temporary, xyz, None, f"Halo {task['halo']} | {task['candidate_id']}",
                      f'N={len(xyz):,}', 'Equal xyz scale; kpc')
            frames = 36
        validation = decode(temporary, frames)
        if sha(source) != task['source_sha256']:
            raise RuntimeError(f'Input changed while rendering: {source}')
        os.replace(temporary, output)
        record = dict(input=identity, sha256=sha(output), particles=len(xyz), **validation)
        pending = receipt.with_suffix('.json.tmp')
        pending.write_text(json.dumps(record, indent=2)+'\n')
        os.replace(pending, receipt)
    finally:
        temporary.unlink(missing_ok=True)
    return str(output), 'rendered and fully decoded'


def tasks_for(run, halos):
    import pandas as pd
    tasks = []
    for halo in halos:
        work = run/f'Halo_{halo}'
        completion = work/'completion.json'
        if not completion.is_file():
            raise ValueError(f'Completed halo required: {completion}')
        record = json.loads(completion.read_text())
        minimum = record['recipe']['minimum']
        catalogue = work/'catalogues/PCA_PLUS_VELOCITY_final_catalogue.csv.gz'
        digest = sha(catalogue)
        if digest != record['outputs'][catalogue.relative_to(work).as_posix()]:
            raise ValueError(f'Catalogue differs from completion receipt: {catalogue}')
        counts = pd.read_csv(catalogue, usecols=['candidate_id']).candidate_id.value_counts()
        if int(counts.sum()) != record['statistics']['selected']:
            raise ValueError(f'Catalogue count differs from completion receipt: {catalogue}')
        # Each component has an identical, smaller saved CSV; avoid loading the
        # entire halo catalogue for every individual movie.
        for cid in sorted(counts.index[counts >= minimum]):
            source = work/'components'/cid/(cid+'.csv.gz')
            source_hash = sha(source)
            if source_hash != record['outputs'][source.relative_to(work).as_posix()]:
                raise ValueError(f'Component differs from completion receipt: {source}')
            tasks.append(dict(kind='component', halo=halo, candidate_id=cid,
                              source=str(source), source_sha256=source_hash,
                              output=str(run/'videos'/f'Halo_{halo}'/'components'/(cid+'.mp4'))))
        phase = ROOT/f'data/halos/Halo_{halo}/phase_space.csv'
        phase_hash = sha(phase)
        if phase_hash != record['recipe']['files']['phase']['sha256']:
            raise ValueError(f'Phase input differs from completed run: {phase}')
        for label, source, source_hash in [('PCA_velocity', catalogue, digest), ('full_shell', phase, phase_hash)]:
            tasks.append(dict(kind='whole', halo=halo, label=label, source=str(source),
                              source_sha256=source_hash,
                              output=str(run/'videos'/f'Halo_{halo}'/f'Halo{halo}_{label}_rotating.mp4')))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--all', action='store_true')
    group.add_argument('--halo', choices=HALOS)
    parser.add_argument('--run-root', type=Path, default=ROOT/'results/run_001')
    parser.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1),
                        help='Concurrent rendering processes (default up to 6; whole-halo encoders use 2 threads each)')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    run = args.run_root.expanduser().resolve()
    if run.parent != (ROOT/'results').resolve() or args.workers < 1:
        parser.error('Use a named completed run under project/results and positive workers')
    tasks = tasks_for(run, HALOS if args.all else [args.halo])
    print(f'VIDEOS ONLY: {len(tasks)} MP4s; {args.workers} rendering processes.', flush=True)
    print('Using completed catalogues and input coordinates. Selection and chemistry will not run.', flush=True)
    print('Output:', run/'videos', flush=True)
    if args.plan:
        return
    from pipeline_io import run_lock
    with run_lock(run/'videos_lock'):
        # Fingerprint rendering code/fonts separately from the completed science
        # recipe. Never rewrite that original completion receipt or its outputs.
        dependencies = [Path(__file__), ROOT/'src/diagnostics/component_diagnostics.py',
                        ROOT/'src/science/plotting/make_rotating_candidate_videos.py',
                        ROOT/'src/science/plotting/whole_halo_original.py',
                        *sorted((ROOT/'src/science/plotting/fonts').glob('*.ttf'))]
        renderer = {str(p.relative_to(ROOT)):sha(p) for p in dependencies}
        for task in tasks:
            task['renderer'] = renderer
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(render, task) for task in tasks]
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                path, status = future.result()
                print(f'[{i}/{len(tasks)}] {status}: {path}', flush=True)
        folder = run/'videos'
        receipts = sorted(folder.glob('Halo_*/**/*.json'))
        rows = []
        for receipt in receipts:
            mp4 = receipt.with_suffix('.mp4')
            if mp4.is_file():
                link = mp4.relative_to(folder).as_posix()
                rows.append(f'<p><a href="{html.escape(link)}">{html.escape(link)}</a></p>')
        (folder/'INDEX.html').write_text('<!doctype html><meta charset="utf-8"><title>VelPCA videos</title>'
            '<h1>VelPCA rotating videos</h1><p>Rendered from completed results. No selection rerun. '
            'Whole-halo movies: 96 frames; components: 36 frames; 12 fps. No particle downsampling.</p>'
            + ''.join(rows), encoding='utf-8')
        print(f'COMPLETE: {len(tasks)} requested videos verified. Open {folder/"INDEX.html"}', flush=True)


if __name__ == '__main__':
    main()
