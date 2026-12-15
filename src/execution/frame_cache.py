"""NPZ-backed native intermediates with exact original CSV parsing semantics.

Only generated stage CSVs are intercepted. Raw frames retain their original
dtypes and CSV options. Each distinct reader mode is parsed through the same
pandas CSV parser once on a native temporary stream, then cached as NPZ.
Publication writes ordinary CSV/gzip files using the original writer options.
"""
from pathlib import Path
import contextlib
import hashlib
import json
import os
import tempfile

import numpy as np
import pandas as pd

MAGIC=b'VELPCA_NATIVE_FRAME_V1\n'
_READ=pd.read_csv
_WRITE=pd.DataFrame.to_csv
_ROOTS=set()
_ATOMIC={}
INTEGER_CATALOGUE_COLUMNS=('velocity_support','velocity_seed','velocity_valid_scales','velocity_chosen_k','cleanup_compatible_neighbour_count')


def catalogue_types(path,frame):
    if '_G5_MID_FILL_FINAL.csv' not in Path(path).name:return frame
    columns=[name for name in INTEGER_CATALOGUE_COLUMNS if name in frame]
    for name in columns:
        values=frame[name].to_numpy()
        if not np.isfinite(values).all() or not np.equal(values,np.floor(values)).all():
            raise ValueError('Non-integral catalogue values in '+name)
    return frame.astype({name:np.int64 for name in columns})

def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()

def save_frame(path,frame):
    arrays={};columns=[]
    def encode(series,key):
        values=series.to_numpy();dtype=str(series.dtype)
        if values.dtype.hasobject or isinstance(series.dtype,pd.StringDtype):
            missing=np.asarray(pd.isna(values),bool)
            nonmissing=values[~missing]
            if all(isinstance(value,str) for value in nonmissing):
                arrays[key]=np.array(['' if absent else str(value) for value,absent in zip(values,missing)],dtype=str)
                arrays[key+'_missing']=missing
                return dict(kind='strings',dtype=dtype)
            def value_json(value):
                if value is pd.NA:return None
                return value.item() if isinstance(value,np.generic) else value
            arrays[key]=np.array([json.dumps(value_json(value)) for value in values],dtype=str)
            return dict(kind='json_values',dtype=dtype)
        arrays[key]=values
        return dict(kind='numeric',dtype=dtype)
    for i in range(len(frame.columns)):columns.append(encode(frame.iloc[:,i],f'column_{i}'))
    index=encode(pd.Series(frame.index.to_numpy()),'index')
    schema=dict(columns=list(frame.columns),types=columns,index=index,index_name=frame.index.name)
    arrays['__schema__']=np.array(json.dumps(schema))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:np.savez(stream,**arrays)
    os.replace(temporary,path)

def load_frame(path):
    with np.load(path,allow_pickle=False) as archive:
        schema=json.loads(str(archive['__schema__']))
        def decode(key,metadata):
            values=archive[key]
            if metadata['kind']=='strings':
                values=values.astype(object);values[archive[key+'_missing']]=None
            elif metadata['kind']=='json_values':values=np.array([json.loads(value) for value in values],dtype=object)
            return pd.Series(values,dtype=metadata['dtype'])
        result=pd.DataFrame({i:decode(f'column_{i}',kind) for i,kind in enumerate(schema['types'])})
        result.columns=schema['columns']
        result.index=pd.Index(decode('index',schema['index']).to_numpy(),name=schema['index_name'])
        return result

def proxy(path):
    try:
        with Path(path).open('rb') as stream:
            if stream.read(len(MAGIC))!=MAGIC:return None
            return json.loads(stream.read())
    except (OSError,TypeError,ValueError):return None

def eligible(path):
    if not isinstance(path,(str,os.PathLike)):return False
    path=Path(path).resolve()
    if not (path.name.endswith('.csv') or path.name.endswith('.csv.gz')):return False
    if path.name.endswith(('_xyz_R50to300kpc.csv','_R50to300_phase_space.csv')):return False
    return 'stages' in path.parts and any(path.is_relative_to(root) for root in _ROOTS)

def write_proxy(path,frame,kwargs):
    path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    frame=catalogue_types(path,frame)
    raw=path.parent/'.frames'/(path.name+'.raw.npz')
    save_frame(raw,frame)
    metadata=dict(raw=str(raw.relative_to(path.parent)),raw_sha256=sha(raw),writer=kwargs,rows=len(frame),version=1)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_bytes(MAGIC+json.dumps(metadata,sort_keys=True).encode())
    os.replace(temporary,path)

def cached_to_csv(frame,path_or_buf=None,*args,**kwargs):
    if not eligible(path_or_buf) or args:return _WRITE(frame,path_or_buf,*args,**kwargs)
    try:json.dumps(kwargs)
    except TypeError:return _WRITE(frame,path_or_buf,*args,**kwargs)
    write_proxy(path_or_buf,frame,kwargs)
    return None

def cached_read_csv(filepath_or_buffer,*args,**kwargs):
    metadata=proxy(filepath_or_buffer) if isinstance(filepath_or_buffer,(str,os.PathLike)) else None
    if metadata is None:return _READ(filepath_or_buffer,*args,**kwargs)
    path=Path(filepath_or_buffer).resolve();raw=path.parent/metadata['raw']
    if sha(raw)!=metadata['raw_sha256']:raise ValueError('Native frame checksum mismatch: '+str(raw))
    mode=hashlib.sha256((repr(args)+json.dumps(kwargs,sort_keys=True,default=repr)).encode()).hexdigest()
    parsed=path.parent/'.frames'/(path.name+'.'+metadata['raw_sha256'][:16]+'.'+mode+'.parsed.npz')
    if parsed.is_file():return load_frame(parsed)
    frame=load_frame(raw)
    writer=dict(metadata['writer']);writer.pop('compression',None);writer.pop('mode',None);writer.pop('encoding',None)
    # A native temporary CSV preserves pandas' exact per-reader float parsing
    # and dtype inference without retaining or repeatedly reading gzip CSVs.
    with tempfile.TemporaryFile(mode='w+',encoding='utf-8',newline='') as stream:
        _WRITE(frame,stream,**writer);stream.seek(0)
        options=dict(kwargs,compression=None)
        result=_READ(stream,*args,**options)
    if isinstance(result,pd.DataFrame):save_frame(parsed,result)
    return result

def install(root):
    _ROOTS.add(Path(root).resolve())
    pd.DataFrame.to_csv=cached_to_csv;pd.read_csv=cached_read_csv
    try:
        import pipeline_io
    except ImportError:return
    if pipeline_io not in _ATOMIC:
        original=pipeline_io.atomic_csv;_ATOMIC[pipeline_io]=original
        def atomic(path,frame):
            if eligible(path):
                options=dict(index=False,compression={'method':'gzip','mtime':0} if str(path).endswith('.gz') else None)
                write_proxy(path,frame,options)
            else:original(path,frame)
        pipeline_io.atomic_csv=atomic

def uninstall():
    pd.DataFrame.to_csv=_WRITE;pd.read_csv=_READ;_ROOTS.clear()
    for module,function in _ATOMIC.items():module.atomic_csv=function
    _ATOMIC.clear()

@contextlib.contextmanager
def active(root):
    install(root)
    try:yield
    finally:uninstall()

def publish_frame(source,destination):
    metadata=proxy(source)
    if metadata is None:raise ValueError('Not a native frame proxy')
    source=Path(source);destination=Path(destination)
    raw=source.parent/metadata['raw']
    if sha(raw)!=metadata['raw_sha256']:raise ValueError('Corrupt native frame at publication')
    frame=catalogue_types(source,load_frame(raw));destination.parent.mkdir(parents=True,exist_ok=True)
    options=dict(metadata['writer'])
    if options.get('compression','infer')=='infer' and destination.name.endswith('.gz'):
        options['compression']={'method':'gzip','mtime':0}
    temporary=destination.with_name(destination.name+'.tmp')
    _WRITE(frame,temporary,**options)
    os.replace(temporary,destination)
