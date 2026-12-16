#!/usr/bin/env python3
"""Rebuild adopted VelPCA from CSV inputs, without loading saved selection masks."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['MPLBACKEND'] = 'Agg'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
HALOS = ['02', '05', '07', '08', '09', '10', '12', '14', '15', '17', '20']
XYZ = ['x_kpc', 'y_kpc', 'z_kpc']
VEL = ['vx_kms', 'vy_kms', 'vz_kms']
sys.path[:0] = [str(ROOT/'src/science/continuation'), str(ROOT/'src/science/plotting'), str(ROOT/'src/diagnostics')]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temp, path)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    from execution.instrumentation import instrument_module
    return instrument_module(module)


def files(h):
    return {
        'phase': ROOT/f'data/halos/Halo_{h}/phase_space.csv',
        'xyz': ROOT/f'data/halos/Halo_{h}/spatial_xyz.csv',
        'parent': ROOT/f'data/halos/Halo_{h}/parent_chemistry.csv',
        'mapping': ROOT/f'data/halos/Halo_{h}/progenitor_mapping.json',
    }


def read_phase(h):
    import numpy as np
    import pandas as pd
    f = pd.read_csv(files(h)['phase'], float_precision='round_trip')
    f.columns = [str(c).lstrip('# ').strip() for c in f.columns]
    required = XYZ+VEL
    if f.columns.duplicated().any() or not set(required).issubset(f.columns) or not len(f):
        raise ValueError(f'Halo {h}: missing/duplicate columns or empty phase CSV')
    x = f[XYZ+VEL].to_numpy(float)
    radius = np.linalg.norm(x[:, :3], axis=1)
    if not np.isfinite(x).all() or not ((radius > 50) & (radius <= 300)).all():
        raise ValueError(f'Halo {h}: phase input must be finite and already in 50<R<=300 kpc')
    idcols = ['satellite_file_number', 'source_particle_row']
    if any(n in f for n in idcols):
        if not all(n in f for n in idcols):
            raise ValueError('Both source identity columns are required when either is supplied')
        ids = f[idcols].to_numpy()
        if not np.isfinite(ids).all() or (ids < 0).any() or (ids != np.floor(ids)).any() or (ids >= 2**32).any():
            raise ValueError('Source particle identifiers must be integers in [0, 2**32)')
        if f.duplicated(idcols).any():
            raise ValueError('Duplicate source particle identities')
    if 'phase_row_index' in f and not np.array_equal(f.phase_row_index.to_numpy(), np.arange(len(f))):
        raise ValueError('This adopted recipe requires phase_row_index to equal zero-based input row order')
    f['phase_row_index'] = np.arange(len(f), dtype=np.int64)
    # Preserve BOTH original input representations. PCA uses the supplied XYZ
    # CSV; velocity and continuation use the original phase-space precision.
    xyz = pd.read_csv(files(h)['xyz'])[['x', 'y', 'z']].to_numpy(float)
    if xyz.shape != x[:, :3].shape or not np.isfinite(xyz).all() or not np.allclose(xyz, x[:, :3], atol=5e-5, rtol=0):
        raise ValueError('XYZ CSV must preserve the phase CSV row order and original coordinate precision')
    return f


def preflight(h):
    for path in files(h).values():
        if not path.is_file():
            raise FileNotFoundError(path)
    source = ROOT/f'src/science/upstream/Halo_{h}'
    needed = ['run_velocity_v21.py', 'run_pipeline.py', 'pipeline_io.py', 'halo_pca.py',
              'clean_streams_knn.py', 'final_stream_island_veto.py', 'velocity_extension_v2.py',
              'velocity_track_guard.py', 'phase_space_cleanup.py', 'run_existing_cleanup.py',
              'plot_results.py', 'settings.json', 'velocity_v21_settings.json', 'original_steps.json',
              'g5_multiscale_original.py', 'g5_locked_config.json']
    for name in needed:
        location = ROOT/f'config/upstream/Halo_{h}'/name if name.endswith('.json') else source/name
        if not location.is_file():
            raise FileNotFoundError(location)
    for name in ['curvature_completion.py', 'local_support_guard.py', 'supported_path_filter.py', 'component_partition.py']:
        if not (ROOT/'src/science/continuation'/name).is_file():
            raise FileNotFoundError(name)
    f = read_phase(h)
    import pandas as pd
    parent = pd.read_csv(files(h)['parent'], nrows=1)
    if not set(['sat_id', 'part_id', 'r', 'feh', 'alpha_fe']).issubset(parent):
        raise ValueError('Parent CSV lacks source keys, radius or abundance columns')
    mapping = read(files(h)['mapping'])
    if not mapping.get('sources'):
        raise ValueError('Missing source-to-progenitor mapping')
    # Validate the complete metadata join now, before an expensive science run.
    parent_metadata(h, f)
    print(f'Halo {h}: CSV preflight passed, {len(f):,} input rows', flush=True)
    return f


def run_upstream(h, work, phase, workers):
    import numpy as np
    import pandas as pd
    from scipy.sparse.csgraph import connected_components
    import supported_path_filter as paths
    upstream = work/'stages'
    upstream.mkdir(exist_ok=True)
    source = ROOT/f'src/science/upstream/Halo_{h}'
    # Only code and configurations, never previously selected catalogues or receipts.
    names = [p for p in source.glob('*.py')]
    names += [ROOT/f'config/upstream/Halo_{h}'/n for n in ['original_steps.json', 'settings.json', 'velocity_v21_settings.json', 'g5_locked_config.json']]
    # Stage the original filenames required by the unchanged adopted scripts.
    input_names = {files(h)['xyz']:f'halo{h}_xyz_R50to300kpc.csv', files(h)['phase']:f'halo{h}_R50to300_phase_space.csv'}
    names += list(input_names)
    for p in names:
        q = upstream/input_names.get(p, p.name)
        if not q.exists():
            shutil.copy2(p, q)
        elif sha(p) != sha(q):
            raise RuntimeError('Interrupted run input/code changed; choose a new output root: '+str(q))
    command = [sys.executable, '-u', str(upstream/'run_velocity_v21.py'), '--folder', str(upstream),
               '--halo', h, '--stage', 'all', '--workers', str(workers)]
    if os.environ.get('VELPCA_CPU_PROFILE')=='1':
        command.insert(2,str(ROOT/'src/execution/bootstrap.py'))
    with (upstream/'upstream.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=upstream, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace',
                                 env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+os.pathsep+os.environ.get('PYTHONPATH','')))
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if child.wait():
                raise RuntimeError('Original upstream stages failed; inspect '+str(upstream/'upstream.log'))
        except BaseException:
            if child.poll() is None:
                child.terminate()
                child.wait()
            raise
    # Map freshly calculated memberships back to the original CSV row order.
    f = pd.read_csv(upstream/f'halo{h}_V21_FINAL.csv.gz', float_precision='round_trip')
    ids = f.phase_row_index.to_numpy(np.int64)
    if len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= len(phase)).any():
        raise ValueError('Upstream selection returned invalid row identifiers')
    if not np.allclose(f[XYZ+VEL].to_numpy(), phase.iloc[ids][XYZ+VEL].to_numpy(), atol=1e-12, rtol=0):
        raise ValueError('Upstream selected coordinates differ from input rows')
    x, v = f[XYZ].to_numpy(float), f[VEL].to_numpy(float)
    v21 = np.zeros(len(phase), bool)
    v21[ids] = True
    _, inv = np.unique(np.floor(x/.75).astype(np.int64), axis=0, return_inverse=True)
    n = np.bincount(inv)
    cx = np.column_stack([np.bincount(inv, weights=x[:, j])/n for j in range(3)])
    cv = np.column_stack([np.bincount(inv, weights=v[:, j])/n for j in range(3)])
    labels, stats, _ = paths.original_functions(h)(cx, cv, inv, 5., 70.)
    accepted = stats.loc[stats.path_slenderness >= 5, 'graph_group'].to_numpy(int)
    old = np.isin(labels[inv], accepted)
    oc = np.zeros(len(cx), bool)
    oc[np.unique(inv[old])] = True
    if not np.array_equal(old, oc[inv]):
        raise ValueError('Path cell membership is inconsistent')
    m = load(upstream/'g5_multiscale_original.py', 'csv_g5_'+h)
    cfg = read(upstream/'g5_locked_config.json')['settings']
    if cfg != m.SHARED | dict(graph=m.GRAPHS['G5'], geometry=m.GEOMETRY['MID'], one_step_fill=True):
        raise ValueError('Locked recovery configuration differs from the adopted recipe')
    g = m.graph(cx, cv, cfg['graph'])
    _, groups = connected_components(g, directed=False)
    z = m.features(cx, cv, groups, ~oc, n, h, 'G5')
    geo = cfg['geometry']
    passing = ((z[:, :, 0] >= geo['axis']) & (z[:, :, 1] >= geo['f1']) &
               (z[:, :, 2] >= geo['span']) & (z[:, :, 3] <= geo['residual']) &
               (z[:, :, 4] <= 1.5) & (z[:, :, 5] >= 24))
    seed = np.any(passing[:, 1:] & passing[:, :-1] & (z[:, 1:, 5] >= 1.25*z[:, :-1, 5]), axis=1)
    active = m.grow(cx, cv, seed, np.any(passing, axis=1))
    rescued, _, rows = m.screen_regions(g, cx, n, active)
    keep = old | rescued[inv]
    base = np.zeros(len(phase), bool)
    base[ids[keep]] = True
    f.loc[keep].to_csv(upstream/f'halo{h}_G5_MID_FILL_FINAL.csv.gz', index=False, float_format='%.17g')
    stats.to_csv(upstream/'prerequisite_path_group_shapes.csv', index=False)
    pd.DataFrame(rows).to_csv(upstream/'rescue_region_diagnostics.csv', index=False)
    return base, v21


def select(h, work, phase, workers):
    import numpy as np
    import curvature_completion as core
    import local_support_guard as guard
    base, v21 = run_upstream(h, work, phase, workers)
    x, v = phase[XYZ].to_numpy(float), phase[VEL].to_numpy(float)
    c = core.DEFAULTS | read(ROOT/'config/continuation/config_supported_coherent_curve.json')
    gap = core.DEFAULTS | read(ROOT/'config/continuation/config_gap_completion.json')
    anchors = core.strong_anchor_mask(x, v, base, c)
    shared = core.fit_models(x[anchors], v[anchors], gap)
    proposal, r1 = core.continue_selection(x, v, base, base, c, models=shared)
    safe, rg = core.continue_selection(x, v, base, base, gap, models=shared)
    del shared
    proposal, r2 = core.continue_selection(x, v, proposal, base, c)
    selected, stats, local, bridge = guard.final_selection(x, v, base, proposal, safe, c, h)
    if selected.shape != base.shape or not np.all(~base | selected):
        raise ValueError('Final selection did not preserve the freshly calculated protected set')
    np.savez_compressed(work/'diagnostics/selection.npz', selected=selected, g5=base, v21=v21, added=selected & ~base)
    np.savez_compressed(work/'diagnostics/proposal_gap_masks.npz', proposal=proposal, safe=safe, local=local, bridge=bridge)
    stats.to_csv(work/'diagnostics/addition_path_geometry.csv', index=False)
    for r in (r1, r2, rg):
        r.pop('votes', None)
    save(work/'diagnostics/continuation_passes.json', dict(first=r1, second=r2, gap=rg, settings=c, gap_settings=gap))
    return selected, base


def parent_metadata(h, phase):
    import numpy as np
    import pandas as pd
    chem = load(ROOT/'src/diagnostics/chemistry.py', 'csv_chem_'+h)
    parent = pd.read_csv(files(h)['parent'], float_precision='round_trip')
    for name in ['sat_id', 'part_id']:
        values = parent[name].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any() or (values >= 2**32).any() or (values != np.floor(values)).any():
            raise ValueError('Invalid parent source identifiers')
    pk = chem.keys(parent)
    if len(np.unique(pk)) != len(parent) or not np.isfinite(parent[['r', 'feh', 'alpha_fe']].to_numpy()).all():
        raise ValueError('Invalid parent CSV or duplicate source identities')
    if {'satellite_file_number', 'source_particle_row'}.issubset(phase.columns):
        keys = phase[['satellite_file_number', 'source_particle_row']].rename(columns={'satellite_file_number':'sat_id', 'source_particle_row':'part_id'})
        loc = pd.Index(pk).get_indexer(chem.keys(keys))
    else:
        # Nine original phase CSVs contain only six coordinates. Recover their
        # metadata through UNIQUE exact native-float32 positions, not a nearest
        # neighbour guess, selection catalogue or saved row map.
        from pipeline_io import packed_xyz
        parent_keys = packed_xyz(parent[['x', 'y', 'z']].to_numpy())
        phase_keys = packed_xyz(phase[XYZ].to_numpy())
        order = np.argsort(parent_keys, kind='stable')
        sorted_keys = parent_keys[order]
        if len(np.unique(phase_keys)) != len(phase):
            raise ValueError('Ambiguous duplicate phase coordinates; supply source identity columns')
        left = np.searchsorted(sorted_keys, phase_keys, side='left')
        right = np.searchsorted(sorted_keys, phase_keys, side='right')
        if not np.all(right-left == 1):
            raise ValueError('Phase coordinates do not have unique exact float32 parent matches; supply source identities')
        loc = order[left]
    if (loc < 0).any():
        raise ValueError('A phase-space input row is missing from the parent chemistry CSV')
    # Check the join for every shell row, before exporting selected metadata.
    if not np.allclose(parent.iloc[loc][['x', 'y', 'z']].to_numpy(), phase[XYZ].to_numpy(), atol=5e-5, rtol=0):
        raise ValueError('Parent/source-key coordinate join failed')
    for name in ['feh', 'alpha_fe']:
        if name in phase and not np.allclose(parent.iloc[loc][name].to_numpy(), phase[name].to_numpy(), atol=2e-6, rtol=0):
            raise ValueError('Parent/phase chemistry does not match source identities')
    mapping = read(files(h)['mapping'])
    lut = {int(s['satellite_file_number']): int(s['progenitor_id']) for s in mapping['sources']}
    pid = parent.sat_id.map(lut)
    if pid.isna().any():
        raise ValueError('Missing true progenitor mapping')
    return parent, pid.to_numpy(np.int64), loc, chem


def catalogue(h, phase, selected, base):
    import numpy as np
    from component_partition import component_ids
    parent, pid, loc, chem = parent_metadata(h, phase)
    lut = {int(s['satellite_file_number']):int(s['progenitor_id']) for s in read(files(h)['mapping'])['sources']}
    ids = np.flatnonzero(selected)
    frame = phase.loc[selected, XYZ+VEL+['phase_row_index']].reset_index(drop=True)
    metadata = parent.iloc[loc[ids]].reset_index(drop=True)
    for name in ['sat_id', 'sat_file', 'part_id', 'r', 'feh', 'alpha_fe']:
        frame[name] = metadata[name]
    frame['progenitor_id'] = frame.sat_id.map(lut).astype(np.int64)
    frame['is_original_G5'] = base[selected]
    frame['is_continuation_addition'] = ~base[selected]
    frame['candidate_id'] = [f'TEST{h}_C{i:04d}' for i in component_ids(frame[XYZ].to_numpy(), frame[VEL].to_numpy())]
    frame['assignment_basis'] = 'native_V10_cell_graph'
    return frame, parent, pid, loc, chem


def export(h, work, phase, selected, base, movies, minimum):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from whole_halo_original import make_figure, STYLE
    from split_final_candidate_structures import candidate_metrics
    from component_diagnostics import component_diagnostics, whole_movie
    frame, parent, pid, loc, chem = catalogue(h, phase, selected, base)
    support = work/'catalogues'
    support.mkdir(exist_ok=True)
    frame.to_csv(support/'PCA_PLUS_VELOCITY_final_catalogue.csv.gz', index=False, float_format='%.17g')
    candidate_metrics(frame, 'candidate_id', 'assignment_basis').to_csv(support/'PCA_PLUS_VELOCITY_candidate_summary.csv', index=False)
    analysis = work/'chemistry'
    (analysis/'figures').mkdir(parents=True, exist_ok=True)
    chem.ROOT = analysis
    diag = analysis/'tables'
    diag.mkdir(parents=True, exist_ok=True)
    mask = np.zeros(len(parent), bool)
    mask[loc[selected]] = True
    x, y = parent.feh.to_numpy(), parent.alpha_fe.to_numpy()
    fe, ae = np.linspace(x.min(), x.max(), 40), np.linspace(y.min(), y.max(), 40)
    xe, ye = chem.edges(x, .05), chem.edges(y, .025)
    hist = {}
    for label, take in [('parent', np.ones(len(parent), bool)), ('V10', mask), ('excluded', ~mask)]:
        hist[label+'_feh'] = np.histogram(x[take], fe)[0]
        hist[label+'_alpha'] = np.histogram(y[take], ae)[0]
        hist[label+'_joint'] = np.histogram2d(x[take], y[take], bins=[xe, ye])[0].astype(np.int64)
        if any(hist[label+'_'+s].sum() != take.sum() for s in ['feh', 'alpha', 'joint']):
            raise ValueError('Histogram lost input rows')
    for s in ['feh', 'alpha', 'joint']:
        if not np.array_equal(hist['V10_'+s]+hist['excluded_'+s], hist['parent_'+s]):
            raise ValueError('Selected and excluded histograms do not partition the parent')
    chem.plot_one_dim(h, [hist[t+'_feh'] for t in ['parent', 'V10', 'excluded']], fe, 'feh')
    chem.plot_one_dim(h, [hist[t+'_alpha'] for t in ['parent', 'V10', 'excluded']], ae, 'alpha')
    chem.plot_joint(h, hist['V10_joint'], hist['excluded_joint'], xe, ye)
    chem.progenitors(pid, mask).to_csv(diag/'V10_progenitors.csv', index=False)
    np.savez_compressed(diag/'histogram_evidence.npz', feh_edges=fe, alpha_edges=ae, joint_feh_edges=xe, joint_alpha_edges=ye, **hist)
    components = work/'components'
    components.mkdir(exist_ok=True)
    component_diagnostics(h, frame, components, chem, ROOT/'data/halos', minimum, movies)
    for label, take in [('PCA_velocity', selected), ('full_shell', np.ones(len(phase), bool))]:
        xyz = phase.loc[take, XYZ].to_numpy()
        fig, _ = make_figure(xyz, h, label)
        fig.savefig(work/f'Halo{h}_{label}_spatial.png', dpi=STYLE['dpi'])
        plt.close(fig)
        if movies:
            whole_movie(h, xyz, work/f'Halo{h}_{label}_rotating.mp4', label)
    result = dict(halo=h, parent=len(parent), shell=len(phase), selected=int(selected.sum()),
                  protected_G5=int(base.sum()), added=int((selected & ~base).sum()),
                  components=int(frame.candidate_id.nunique()), chemistry_reference='Entire all-radius parent CSV',
                  selection_rebuilt_from_csv=True, saved_masks_loaded=False, saved_final_catalogue_loaded=False,
                  pymgc3_detection_rerun=False, physical_purity_or_completeness_measured=False)
    save(diag/'statistics.json', result)
    return result


def recipe(h, args):
    inputs = dict(files(h))
    for folder in [ROOT/f'src/science/upstream/Halo_{h}', ROOT/'src/science/continuation', ROOT/f'src/science/continuation/original_code/Halo_{h}', ROOT/'src/science/plotting', ROOT/'src/diagnostics', ROOT/f'config/upstream/Halo_{h}', ROOT/'config/continuation']:
        for p in folder.glob('*'):
            if p.is_file() and p.suffix in ['.py', '.json']:
                inputs[p.relative_to(ROOT).as_posix()] = p
    inputs['runner'] = Path(__file__)
    inputs['entry_point'] = ROOT/'run.py'
    inputs['requirements'] = ROOT/'requirements.txt'
    for path in (ROOT/'src/execution').glob('*.py'):
        inputs[path.relative_to(ROOT).as_posix()] = path
    for name in ['execution.json','execution_functions.json']:
        inputs['config/'+name]=ROOT/'config'/name
    return dict(files={k:dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for k, p in inputs.items()},
                movies=args.movies, minimum=args.min_component_particles, detection_only=args.detection_only,
                workers=args.workers, cpu_parallel=os.environ.get('VELPCA_CPU_PROFILE')=='1',
                binary_frames=os.environ.get('VELPCA_BINARY_FRAMES')=='1',decision_recording=os.environ.get('VELPCA_RECORD_DECISIONS','1')=='1',
                trace_debug=os.environ.get('VELPCA_TRACE_DEBUG','0')=='1',trace_schema_version=2)


def write_index(out, rows):
    """Link only generated files, including runs requested without exports."""
    import html
    sections = []
    for row in rows:
        h = row['halo']
        work = out/f'Halo_{h}'
        sections.append(f'<section><h2>Halo {h}</h2><p>Selected tracers: {row["selected"]:,}</p>')
        for label, path in [
            ('Completion record', work/'completion.json'),
            ('Selected catalogue', work/'catalogues/PCA_PLUS_VELOCITY_final_catalogue.csv.gz'),
            ('Candidate summary', work/'catalogues/PCA_PLUS_VELOCITY_candidate_summary.csv'),
            ('Population statistics', work/'chemistry/tables/statistics.json'),
            ('Progenitor contributions', work/'chemistry/tables/V10_progenitors.csv'),
        ]:
            if path.is_file():
                sections.append(f'<p><a href="{path.relative_to(out).as_posix()}">{label}</a></p>')
        for path in [work/f'Halo{h}_PCA_velocity_spatial.png', work/f'Halo{h}_full_shell_spatial.png']+sorted((work/'chemistry/figures').glob('*.png')):
            if path.is_file():
                link = path.relative_to(out).as_posix()
                sections.append(f'<a href="{link}"><img src="{link}" alt="{html.escape(path.stem)}" loading="lazy"></a>')
        for path in sorted((work/'components').glob('*/INDEX.html')):
            sections.append(f'<p><a href="{path.relative_to(out).as_posix()}">{path.parent.name}: catalogue, chemistry and spatial media</a></p>')
        sections.append('</section>')
    page = '<!doctype html><meta charset="utf-8"><title>VelPCA results</title><style>body{font-family:system-ui;max-width:1200px;margin:32px auto;padding:0 20px}img{width:46%;max-width:500px;height:auto;vertical-align:top}section{border-top:1px solid #ddd;margin-top:32px}</style><h1>VelPCA results</h1><p>Rebuilt from CSV inputs. Components are algorithmic groups, not confirmed physical streams.</p>'+''.join(sections)
    (out/'RESULTS_INDEX.html').write_text(page, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--all', action='store_true')
    g.add_argument('--halo', choices=HALOS)
    p.add_argument('--output-root', type=Path, default=ROOT/'results/run_001')
    from execution.scheduler import cpu_count
    p.add_argument('--workers', type=int, default=cpu_count(), help='Total logical CPU budget, shared across halos and batches')
    p.add_argument('--halo-jobs', type=int, default=2, help='Maximum simultaneous halos, subject to RAM admission')
    p.add_argument('--serial', action='store_true', help='Use the original sequential execution route')
    p.add_argument('--movies', action='store_true')
    p.add_argument('--min-component-particles', type=int, default=200)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--detection-only', action='store_true')
    a = p.parse_args()
    if a.workers < 1 or a.min_component_particles < 1 or a.halo_jobs < 1:
        p.error('Workers and media threshold must be positive')
    halos = HALOS if a.all else [a.halo]
    if os.environ.get('VELPCA_BINARY_FRAMES')=='1':
        from execution.frame_cache import install
        install(ROOT/'results')
    if a.plan:
        print('Input CSVs -> spatial PCA -> isolation and island checks -> velocity support -> '
              'local track check -> phase-space cleanup -> path selection and recovery -> '
              'supported continuation -> final VelPCA selection.\n'
              'The default run also exports the catalogue, spatial plots and chemistry. '
              'With --detection-only, it saves selection masks and diagnostics and skips those exports.')
        print('Halos:', ', '.join(halos), '\nOutput:', a.output_root)
        print('Every selection stage is rebuilt from CSV. No saved selection inputs are required.')
        print(f'CPU budget: {min(a.workers,cpu_count())}/{cpu_count()}; up to {a.halo_jobs} halos with RAM admission. Parallel mode: {not a.serial}')
        return
    out = a.output_root.expanduser().resolve()
    results = (ROOT/'results').resolve()
    if out.parent != results or not out.name or out.name.startswith('.'):
        p.error('Output must be a named run directory directly inside this project/results/')
    if not a.serial and not a.check_only:
        from execution.scheduler import run
        return run(a,halos)
    for h in halos:
        phase = preflight(h)
        if a.check_only:
            continue
        work = out/f'Halo_{h}'
        current = recipe(h, a)
        done = work/'completion.json'
        if a.resume and done.is_file():
            old = read(done)
            if old.get('resume_recipe',old['recipe']) == current and all((work/n).is_file() and sha(work/n) == digest for n, digest in old['outputs'].items()):
                print('Verified complete, skipped Halo '+h, flush=True)
                continue
        meta = work/'recipe.json'
        if work.exists() and any(work.iterdir()) and (not a.resume or not meta.exists() or read(meta) != current):
            raise RuntimeError('Occupied output or changed inputs/options; choose a new results/<new_run_name>, or resume the identical recipe')
        work.mkdir(parents=True, exist_ok=True)
        from pipeline_io import run_lock
        with run_lock(work/'locks'):
            save(meta, current)
            (work/'diagnostics').mkdir(exist_ok=True)
            started = time.perf_counter()
            from execution import decision_trace
            from execution.instrumentation import install_continuation
            decision_trace.configure(work/'decision_flags',h)
            install_continuation(sys.modules[__name__])
            if os.environ.get('VELPCA_CPU_PROFILE')=='1':
                from execution.adapters import resources,continuation,publish
                with resources(),continuation():
                    selected, base = select(h, work, phase, a.workers)
                publish('serial')
            else:
                selected, base = select(h, work, phase, a.workers)
            if decision_trace.enabled():
                decision_trace.finalize(work/'decision_flags')
            stats = dict(halo=h, shell=len(phase), selected=int(selected.sum()), protected_G5=int(base.sum()), added=int((selected & ~base).sum()))
            if not a.detection_only:
                stats = export(h, work, phase, selected, base, a.movies, a.min_component_particles)
            if recipe(h, a) != current:
                raise RuntimeError('Code or inputs changed during this run; completion is not certified')
            outputs = {f.relative_to(work).as_posix():sha(f) for f in work.rglob('*') if f.is_file() and 'locks' not in f.relative_to(work).parts and f.name != 'completion.json' and '.chunks' not in f.relative_to(work).parts and '.frames' not in f.relative_to(work).parts}
            save(done, dict(recipe=current, statistics=stats, seconds=time.perf_counter()-started, outputs=outputs,
                            completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            print('COMPLETED '+h+': '+json.dumps(stats), flush=True)
    if not a.check_only:
        import csv
        rows = [read(q)['statistics'] for q in sorted(out.glob('Halo_*/completion.json'))]
        with (out/'ALL_HALOS_SUMMARY.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader()
            writer.writerows(rows)
        write_index(out, rows)


if __name__ == '__main__':
    main()
