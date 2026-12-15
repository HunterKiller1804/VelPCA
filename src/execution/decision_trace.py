"""Side-effect-only decision records, bounded per event, safe NPZ without pickle."""
from pathlib import Path
import contextvars
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile

import numpy as np

CONTEXT=contextvars.ContextVar('velpca_decision_context',default={})
STAGES=('velocity_fit','track_guard','cleanup','recovery','continuation','local_support')


class DecisionRecordingError(RuntimeError):
    """Explicit diagnostic failure; do not certify incomplete decision records."""


@contextlib.contextmanager
def recording_guard(stage,event):
    try:yield
    except DecisionRecordingError:raise
    except Exception as exc:
        message=(f'DECISION RECORDING FAILED: Halo {os.environ.get("VELPCA_TRACE_HALO","unknown")}; '
                 f'stage={stage}; event={event}; PID={os.getpid()}; '
                 f'journal={os.environ.get("VELPCA_TRACE_ROOT","unknown")}; '
                 f'{type(exc).__name__}: {exc}. Run stopped because recording failed; existing results/checkpoints are retained.')
        print(message,file=sys.stderr,flush=True)
        raise DecisionRecordingError(message) from exc

def enabled():
    return os.environ.get('VELPCA_RECORD_DECISIONS','0')=='1' and bool(os.environ.get('VELPCA_TRACE_ROOT'))

def configure(folder,halo):
    if os.environ.get('VELPCA_RECORD_DECISIONS','1')=='0':return
    os.environ['VELPCA_RECORD_DECISIONS']='1'
    os.environ['VELPCA_TRACE_ROOT']=str(Path(folder).resolve())
    os.environ['VELPCA_TRACE_HALO']=str(halo)
    CONTEXT.set({})

def set_context(**values):
    if enabled():CONTEXT.set(dict(CONTEXT.get(),**values))

def clear_context(**values):
    if enabled():CONTEXT.set(dict(values))

def context(key,default=None):
    return CONTEXT.get().get(key,default)

def array(value):
    if value is None:return np.array('not_evaluated')
    result=np.asarray(value)
    if result.dtype.hasobject:raise TypeError('Decision recording refuses object arrays')
    return result

def record_verbose(stage,event,identity=None,meta=None,**values):
    if not enabled():return
    if stage not in STAGES:raise ValueError(stage)
    identities=dict(CONTEXT.get(),**(identity or {}))
    digest=hashlib.sha256((stage+'\0'+event).encode())
    arrays={}
    for name,value in sorted(identities.items()):
        value=array(value);arrays['id_'+name]=value
        digest.update(name.encode());digest.update(value.dtype.str.encode());digest.update(str(value.shape).encode());digest.update(value.tobytes())
    for name,value in values.items():arrays[name]=array(value)
    metadata=dict(schema_version=1,stage=stage,event=event,halo=os.environ.get('VELPCA_TRACE_HALO'),
                  logic=meta or {},identities=list(identities),
                  arrays={k:dict(shape=list(v.shape),dtype=v.dtype.str) for k,v in arrays.items()})
    arrays['__meta__']=np.array(json.dumps(metadata,sort_keys=True))
    folder=Path(os.environ['VELPCA_TRACE_ROOT'])/'.chunks'/stage;folder.mkdir(parents=True,exist_ok=True)
    path=folder/(digest.hexdigest()+'.npz');temporary=path.with_suffix(f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:np.savez(stream,**arrays)
    os.replace(temporary,path)

def finalize_verbose(folder):
    """One compressed NPZ per stage. Stream raw event blobs into uint8 arrays."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    coverage={}
    for stage in STAGES:
        files=sorted((folder/'.chunks'/stage).glob('*.npz'))
        manifest=dict(schema_version=1,stage=stage,layout='uint8 NPZ event payloads',records=[])
        output=folder/(stage+'.debug.npz');temporary=output.with_suffix('.npz.tmp')
        previous=np.load(output,allow_pickle=False) if output.is_file() else None
        prior=json.loads(str(previous['__manifest__']))['records'] if previous is not None else []
        replacing={'record_'+file.stem for file in files}
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
            for item in prior:
                if item['key'] in replacing:continue
                memory=io.BytesIO();np.save(memory,previous[item['key']],allow_pickle=False)
                archive.writestr(item['key']+'.npy',memory.getvalue())
                manifest['records'].append(item)
            for file in files:
                with np.load(file,allow_pickle=False) as chunk:metadata=json.loads(str(chunk['__meta__']))
                key='record_'+file.stem
                with archive.open(key+'.npy','w',force_zip64=True) as target:
                    np.lib.format.write_array_header_1_0(target,dict(descr=np.dtype('u1').str,fortran_order=False,shape=(file.stat().st_size,)))
                    with file.open('rb') as source:shutil.copyfileobj(source,target,1024*1024)
                manifest['records'].append(dict(key=key,event=metadata['event'],logic=metadata['logic'],arrays=metadata['arrays']))
            memory=io.BytesIO();np.save(memory,np.array(json.dumps(manifest)),allow_pickle=False)
            archive.writestr('__manifest__.npy',memory.getvalue())
        if previous is not None:previous.close()
        os.replace(temporary,output)
        counts={}
        for item in manifest['records']:counts[item['event']]=counts.get(item['event'],0)+1
        coverage[stage]=dict(records=len(manifest['records']),events=counts,compressed_bytes=output.stat().st_size)
        # Archives are restartable: old events are merged above if later stages
        # fail. Remove only this stage's successfully packed native raw chunks.
        for file in files:
            assert file.resolve().is_relative_to((folder/'.chunks'/stage).resolve())
            file.unlink()
    (folder/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    return coverage

def iter_legacy_records(path,event=None):
    """Reader: yield (metadata, array dictionary), one event at a time."""
    with np.load(path,allow_pickle=False) as archive:
        manifest=json.loads(str(archive['__manifest__']))
        for item in manifest['records']:
            if event is not None and item['event']!=event:continue
            with np.load(io.BytesIO(archive[item['key']].tobytes()),allow_pickle=False) as chunk:
                yield json.loads(str(chunk['__meta__'])),{key:chunk[key] for key in chunk.files if key!='__meta__'}


def record(stage,event,identity=None,meta=None,**values):
    if not enabled():return
    with recording_guard(stage,event):
        from .compact_trace import payload,put
        identities=dict(CONTEXT.get(),**(identity or {}))
        metadata,data=payload(stage,event,identities,meta or {},values)
        put(os.environ['VELPCA_TRACE_ROOT'],metadata,data)
        if os.environ.get('VELPCA_TRACE_DEBUG','0')=='1':record_verbose(stage,event,identity,meta,**values)


def finalize(folder):
    from .compact_trace import finalize as finish,counts
    coverage={}
    for stage in STAGES:
        with recording_guard(stage,'finalize'):
            meta=finish(folder,stage)
            with np.load(Path(folder)/(stage+'.npz'),allow_pickle=False) as data:rows=len(data['tracer_id'])
            coverage[stage]=dict(schema_version=2,rules=len(meta['rules']),tracer_rows=rows,
                                 events=meta['events'],compressed_bytes=(Path(folder)/(stage+'.npz')).stat().st_size,
                                 rule_counts=counts(Path(folder)/(stage+'.npz')))
    with recording_guard('all','coverage'):
        if os.environ.get('VELPCA_TRACE_DEBUG','0')=='1':finalize_verbose(folder)
        (Path(folder)/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    return coverage


def iter_records(path,event=None):
    """Compatibility view of v2 table rules, or original v1 event payloads."""
    from .compact_trace import read_table,BITS
    with np.load(path,allow_pickle=False) as z:compact='__schema__' in z
    if not compact:
        yield from iter_legacy_records(path,event);return
    meta,ids,flags=read_table(path);seen=set()
    for i,rule in enumerate(meta['rules']):
        if event is not None and rule['event']!=event:continue
        seen.add(rule['event']);v=flags[i];good=(v&1)!=0
        yield dict(schema_version=2,stage=meta['stage'],event=rule['event'],logic=rule),dict(id_phase_row_id=ids[good],outcome=(v[good]&32)!=0,
                   **{name:(v[good]&bit)!=0 for name,bit in BITS.items()})
    for name in meta['events']:
        if name not in seen and (event is None or event==name):yield dict(schema_version=2,stage=meta['stage'],event=name,logic={}),{}

def region_prerequisite(stage,event,identity,sub,jj,ids,counts,**kwargs):
    """Also measure excluded recovery regions, without entering selection code."""
    from scipy.sparse.csgraph import dijkstra
    local=sub[jj][:,jj]
    d=dijkstra(local,directed=False,indices=0);d=dijkstra(local,directed=False,indices=int(np.argmax(d)))
    length=float(np.quantile(d,.95)-np.quantile(d,.05))
    order=np.argsort(d);weight=counts[ids][order];cdf=np.cumsum(weight)-.5*weight
    q=np.interp(np.array([.05,.95])*weight.sum(),cdf,d[order]);mass_length=float(q[1]-q[0])
    record(stage,event,identity=identity,meta=dict(expression='cells>=20 AND tracers>=100 AND cell_length>=15 AND tracer_length>=15',diagnostic_only=True),
           cell_ids=ids,tracers=int(counts[ids].sum()),cell_count=len(ids),cell_length=length,tracer_length=mass_length,
           cells_pass=len(ids)>=20,tracers_pass=int(counts[ids].sum())>=100,
           cell_length_pass=length>=15.,tracer_length_pass=mass_length>=15.)

def anchor_excluded_groups(graph,labels,cell_counts,masses,c):
    from scipy.sparse.csgraph import dijkstra
    eligible=(cell_counts>=20)&(masses>=c.get('minimum_anchor_particles',200))
    for group in np.flatnonzero(~eligible):
        ids=np.flatnonzero(labels==group);local=graph[ids][:,ids]
        d=dijkstra(local,directed=False,indices=0);d=dijkstra(local,directed=False,indices=int(np.argmax(d)))
        length=float(np.quantile(d,.95)-np.quantile(d,.05))
        record('continuation','anchor_group_length_excluded',identity=dict(group=group),
               meta=dict(diagnostic_only=True,expression='cells>=20 AND tracers>=minimum_anchor_particles AND length>=15'),
               cell_ids=ids,cell_count=len(ids),tracer_count=masses[group],length=length,
               cells_pass=len(ids)>=20,tracers_pass=masses[group]>=c.get('minimum_anchor_particles',200),length_pass=length>=15.)
