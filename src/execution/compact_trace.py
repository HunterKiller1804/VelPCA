"""Compact recorded-decision audit: one canonical-tracer table per stage.

Bits describe observed decisions, not models refitted after a rule is removed.
No fit coefficients, residuals, coordinates or neighbour lists are persisted.
"""
from pathlib import Path
import atexit
import ast
import hashlib
import io
import json
import os
import sqlite3
import threading
import time
import uuid

import numpy as np

BITS=dict(evaluated=1,passed_any=2,failed_any=4,sole_blocker=8,sole_supporter=16,
          accepted_any=32,rejected_any=64)
COUNTING_VERSION=3
_CONNECTIONS={}
_SHARD_PATHS={}
_MERGED={}
_CONNECTION_LOCK=threading.RLock()
MAPS={'node_to_phase_row_id','phase_row_id','cell_id','centers','cell_ids','cleaned_phase_row_id',
      'particle_to_cell','graph_group','group_labels','query_mask','group_cells_pass','group_tracers_pass',
      'row_map','region','core_input_index','fitting_phase_row_id','anchor_phase_row_id','group',
      'cells_pass','tracers_pass','cell_length_pass','tracer_length_pass','length_pass','seed_population_pass',
      'anchor_distance_pass','selected','original','anchor','seed','weak','compatible'}


def integer(value):
    a=np.asarray(value)
    if not np.isfinite(a).all() or (a!=np.floor(a)).any() or (a<-(2**31)).any() or (a>=2**31).any():
        raise ValueError('Audit identity cannot be represented exactly as int32')
    return a.astype(np.int32)


def payload(stage,event,identities,logic,values):
    data={}
    for k,v in identities.items():
        a=np.asarray(v)
        if a.dtype.kind in 'US':data['id_'+k]=a
        elif a.dtype.kind=='b':data['id_'+k]=a
        else:data['id_'+k]=integer(a)
    for k,v in values.items():
        if k.startswith('condition_') or k=='outcome' or np.asarray(v).dtype.kind=='b':data[k]=np.asarray(v,dtype=bool)
        elif k in MAPS:data[k]=integer(v)
    # The old recorder mistook .all(1)'s axis argument for its Boolean operand.
    # Repair that record from its saved compatible flags, without touching science.
    if event=='fill_acceptance' and 'compatible' in values:
        data['condition_1']=np.asarray(values['compatible'],bool).all(1)
        logic=dict(logic,conditions=[dict(key='condition_0',expression='d[:, -1] <= 3.0'),
                                     dict(key='condition_1',expression='compatible.all(1)')])
    if event=='candidate_model_votes_gap' and 'longitudinal' in values:
        data['gap_bin']=integer(np.clip(np.floor((np.asarray(values['longitudinal'])+36.)/1.),0,74))
    if event=='model_cell_population' and 'cell_xyz' in values:data['model_count']=np.array(len(values['cell_xyz']),np.int32)
    if event=='candidate_eligibility':
        data['condition_0']=~np.asarray(values['selected'],bool);data['condition_1']=np.asarray(values['anchor_distance_pass'],bool)
        logic=dict(expression='a & b',conditions=[dict(key='condition_0',expression='a'),dict(key='condition_1',expression='b')])
    if event in ['region_prerequisite','anchor_group_prerequisites','region_lengths_excluded','anchor_group_length_excluded','feature_eligibility']:
        keys=[k for k in ['cells_pass','tracers_pass','cell_length_pass','tracer_length_pass','length_pass','group_cells_pass','group_tracers_pass'] if k in data]
        for i,k in enumerate(keys):data['condition_'+str(i)]=data[k].astype(bool)
        if keys:logic=dict(expression=' & '.join(keys),conditions=[dict(key='condition_'+str(i),expression=k) for i,k in enumerate(keys)])
    if event=='fill_seed_population':
        data['condition_0']=np.asarray(values['seed_population_pass'],bool)
        logic=dict(expression='seed_population_pass',conditions=[dict(key='condition_0',expression='seed_population_pass')])
    if event=='support_population':
        data['condition_0']=np.array(int(values['available_centres'])>=int(values['required_neighbours'])+1)
        logic=dict(expression='enough_centres',conditions=[dict(key='condition_0',expression='enough_centres')])
    meta=dict(stage=stage,event=event,logic=logic,identities=list(identities),schema_version=2)
    return meta,data


def close_journals(folder=None):
    """Commit/close this process's handles; never share SQLite handles on fork."""
    resolved=str(Path(folder).resolve()) if folder is not None else None
    with _CONNECTION_LOCK:
        for key,(connection,lock) in list(_CONNECTIONS.items()):
            if resolved is not None and key[1]!=resolved:continue
            with lock:connection.close()
            del _CONNECTIONS[key]


def _after_fork():
    global _CONNECTION_LOCK
    _CONNECTIONS.clear();_SHARD_PATHS.clear();_MERGED.clear()
    _CONNECTION_LOCK=threading.RLock()


if hasattr(os,'register_at_fork'):
    os.register_at_fork(before=close_journals,after_in_child=_after_fork)
atexit.register(close_journals)


def journal(folder):
    """One reusable connection and private shard per process, including retries."""
    key=(os.getpid(),str(Path(folder).resolve()))
    with _CONNECTION_LOCK:
        if key in _CONNECTIONS:return _CONNECTIONS[key][0]
        path=_SHARD_PATHS.get(key)
        if path is None:
            path=Path(key[1])/'.chunks'/f'compact-{key[0]}-{uuid.uuid4().hex}.sqlite3'
            _SHARD_PATHS[key]=path
        path.parent.mkdir(parents=True,exist_ok=True)
        created=not path.exists()
        connection=sqlite3.connect(path,timeout=120,check_same_thread=False)
        try:
            if created:
                connection.execute('PRAGMA journal_mode=WAL')
                connection.execute('CREATE TABLE records (key TEXT PRIMARY KEY, stage TEXT, meta TEXT, data BLOB, updated_ns INTEGER NOT NULL)')
                connection.commit()
        except BaseException:
            connection.close()
            # An unsuccessful creation must not be mistaken for an initialized shard.
            _SHARD_PATHS.pop(key,None)
            raise
        _CONNECTIONS[key]=(connection,threading.RLock())
        return connection


def journal_paths(folder):
    directory=Path(folder)/'.chunks'
    legacy=directory/'compact.sqlite3'
    return ([legacy] if legacy.is_file() else [])+sorted(directory.glob('compact-*.sqlite3'))


def has_journal(folder):return bool(journal_paths(folder))


def put(folder,meta,data,key=None):
    if key is None:
        digest=hashlib.sha256((meta['stage']+'\0'+meta['event']).encode())
        for k in sorted(k for k in data if k.startswith('id_')):
            a=data[k];digest.update(k.encode());digest.update(a.dtype.str.encode());digest.update(str(a.shape).encode());digest.update(a.tobytes())
        key=digest.hexdigest()
    buffer=io.BytesIO();np.savez_compressed(buffer,**data)
    connection=journal(folder)
    cache_key=(os.getpid(),str(Path(folder).resolve()))
    with _CONNECTIONS[cache_key][1],connection:
        connection.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?)',
                           (key,meta['stage'],json.dumps(meta),buffer.getvalue(),time.time_ns()))
    _MERGED.pop(cache_key,None)


def merge_shards(folder):
    """Parent-only merge after workers finish; legacy shared journals stay read-only."""
    folder=Path(folder).resolve();close_journals(folder)
    directory=folder/'.chunks';directory.mkdir(parents=True,exist_ok=True)
    sources=journal_paths(folder)
    fingerprint=tuple((str(path),path.stat().st_size,path.stat().st_mtime_ns,
                       tuple((suffix,(Path(str(path)+suffix).stat().st_size,Path(str(path)+suffix).stat().st_mtime_ns))
                             for suffix in ['-wal'] if Path(str(path)+suffix).exists())) for path in sources)
    cache_key=(os.getpid(),str(folder));target=directory/'compact.merged.sqlite3'
    if _MERGED.get(cache_key)==fingerprint and target.is_file():return target
    temporary=directory/f'.compact.merge-{os.getpid()}.tmp'
    if temporary.exists():temporary.unlink()
    output=sqlite3.connect(temporary)
    try:
        output.execute('CREATE TABLE records (key TEXT PRIMARY KEY, stage TEXT, meta TEXT, data BLOB, updated_ns INTEGER NOT NULL)')
        with output:
            for path in sources:
                source=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
                try:
                    if source.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise ValueError('Invalid audit journal: '+str(path))
                    names={row[1] for row in source.execute('PRAGMA table_info(records)')}
                    timestamp='updated_ns' if 'updated_ns' in names else '0'
                    cursor=source.execute('SELECT key,stage,meta,data,'+timestamp+' FROM records ORDER BY key')
                    while True:
                        batch=cursor.fetchmany(128)
                        if not batch:break
                        output.executemany('INSERT INTO records VALUES (?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET '
                                           'stage=excluded.stage,meta=excluded.meta,data=excluded.data,updated_ns=excluded.updated_ns '
                                           'WHERE excluded.updated_ns>=records.updated_ns',batch)
                finally:source.close()
    finally:output.close()
    os.replace(temporary,target);_MERGED[cache_key]=fingerprint
    return target


def records(folder,stage):
    path=merge_shards(folder)
    connection=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=120)
    try:
        for meta,blob in connection.execute('SELECT meta,data FROM records WHERE stage=? ORDER BY key',(stage,)):
            with np.load(io.BytesIO(blob),allow_pickle=False) as z:yield json.loads(meta),dict(z)
    finally:connection.close()


def tree(logic):
    leaves={ast.dump(ast.parse(item['expression'],mode='eval').body,include_attributes=False):int(item['key'].split('_')[-1]) for item in logic.get('conditions',[])}
    def visit(node):
        key=ast.dump(node,include_attributes=False)
        if key in leaves:return ('leaf',leaves[key])
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.BitAnd,ast.BitOr)):
            return ('and' if isinstance(node.op,ast.BitAnd) else 'or',visit(node.left),visit(node.right))
        if isinstance(node,ast.BoolOp):return ('and' if isinstance(node.op,ast.And) else 'or',*[visit(v) for v in node.values])
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.Invert,ast.Not)):return ('not',visit(node.operand))
        if isinstance(node,ast.Call):
            name=getattr(node.func,'attr','')
            if name in ['any','all']:
                if isinstance(node.func.value,ast.Name) and node.func.value.id=='np':
                    value=node.args[0];axis=next((ast.literal_eval(k.value) for k in node.keywords if k.arg=='axis'),None)
                else:
                    value=node.func.value;axis=ast.literal_eval(node.args[0]) if node.args else None
                return (name,visit(value),axis)
        raise ValueError('Unsupported audit logic, refusing a lossy count: '+ast.unparse(node))
    return visit(ast.parse(logic['expression'],mode='eval').body)


def evaluate(node,conditions,override=None):
    op=node[0]
    if op=='leaf':return conditions[node[1]] if override is None or override[0]!=node[1] else np.full_like(conditions[node[1]],override[1],dtype=bool)
    if op=='not':return ~evaluate(node[1],conditions,override)
    if op in ['any','all']:return getattr(np,op)(evaluate(node[1],conditions,override),axis=node[2])
    values=[evaluate(item,conditions,override) for item in node[1:]]
    result=values[0]
    for value in values[1:]:result=(result&value) if op=='and' else (result|value)
    return result


def leaf_polarities(node,index,inverted=False):
    if node[0]=='leaf':return {inverted} if node[1]==index else set()
    if node[0]=='not':return leaf_polarities(node[1],index,not inverted)
    if node[0] in ['any','all']:return leaf_polarities(node[1],index,inverted)
    result=set()
    for child in node[1:]:result.update(leaf_polarities(child,index,inverted))
    return result


def scalar(data,key,default=''):
    value=data.get('id_'+key,default)
    return str(np.asarray(value).item()) if np.asarray(value).ndim==0 else default


def composites(items,stage):
    """Join recorded gates before counting the OR/scale/vote alternatives."""
    result=[];batches={}
    for m,d in items:
        key='id_query_row_id' if stage=='velocity_fit' else 'id_phase_row_id'
        if key not in d:continue
        token=(scalar(d,'phase'),hashlib.sha256(d[key].tobytes()).hexdigest())
        batches.setdefault(token,[]).append((m,d))
    def event(name,identity,names,values,expression):
        logic=dict(expression=expression,conditions=[dict(key='condition_'+str(i),expression=s) for i,s in enumerate(names)])
        m,d=payload(stage,name,identity,logic,{'condition_'+str(i):v for i,v in enumerate(values)})
        result.append((m,d));return m,d
    if stage=='velocity_fit':
        for batch in batches.values():
            scales={};reference={}
            for m,d in batch:
                if m['event'] in ['seed_confirmations','support_any_scale']:reference[m['event']]=d['outcome']
                scale=scalar(d,'requested_scale')
                scales.setdefault(scale,{})[m['event'],scalar(d,'fold')]=(m,d)
            support=[];seed=[];ident=None
            for scale in sorted(scales):
                if scale in ['','-1']:continue
                values=scales[scale]
                needed=[('fold_validation','A_to_B'),('fold_validation','B_to_A'),('scale_model','both'),('strong_scale','both'),('distinct_scale','both')]
                if not all(k in values for k in needed):continue
                a,b,model,strong,distinct=[values[k][1] for k in needed]
                cond=[a['condition_'+str(i)] for i in range(3)]+[b['condition_'+str(i)] for i in range(3)]+[model['condition_'+str(i)] for i in range(2,8)]+[distinct['condition_0']]
                support.append(cond);seed.append(cond+[strong['condition_1'],strong['condition_2']])
                ident=dict(phase=scalar(a,'phase'),query_row_id=a['id_query_row_id'],fold='composite')
            if not support:continue
            names=['fold_A_followers_ge6','fold_A_fraction_ge030','fold_A_relative_sigma','fold_B_followers_ge6','fold_B_fraction_ge030','fold_B_relative_sigma',
                   'training_A_effective_ge9','training_B_effective_ge9','scale_sigma_le25','query_A_error_le3sigma','query_B_error_le3sigma','model_agreement','support_growth_ge125']
            for name,source,labels,target in [('velocity_support_decision',support,names,'support_any_scale'),
                                             ('velocity_seed_decision',seed,names+['seed_sigma_le18','seed_fraction_ge045'],'seed_confirmations')]:
                arrays=[np.stack([row[i] for row in source],axis=1) for i in range(len(labels))]
                m,d=event(name,ident,labels,arrays,' & '.join(labels))
                base=np.logical_and.reduce(arrays).sum(axis=1)>=(2 if name=='velocity_seed_decision' else 1)
                if target in reference and not np.array_equal(base,reference[target]):
                    raise ValueError('Recorded velocity scale aggregation does not reproduce '+target)
    if stage=='local_support':
        for batch in batches.values():
            lookup={m['event']:(m,d) for m,d in batch}
            if not all(k in lookup for k in ['consistent','acceptance','two_sided']):continue
            _,c=lookup['consistent'];_,a=lookup['acceptance'];_,b=lookup['two_sided']
            ident=dict(phase=scalar(c,'phase'),phase_row_id=c['id_phase_row_id'])
            names=['compatible_cells_ge16','spatial_offset_pass','velocity_offset_pass','left_three_cells','right_three_cells','nearest_anchor_le3']
            values=[c['condition_'+str(i)] for i in range(3)]+[a['condition_'+str(i)] for i in range(1,4)]
            expression='compatible_cells_ge16 & spatial_offset_pass & velocity_offset_pass & ((left_three_cells & right_three_cells) | nearest_anchor_le3)'
            m,d=event('cross_section_acceptance',ident,names,values,expression)
            if not np.array_equal(evaluate(tree(m['logic']),values),a['outcome']):raise ValueError('Cross-section acceptance audit differs from recorded result')
            names=names[:-1]+['nearest_anchor_ge075'];values=values[:-1]+[b['condition_3']]
            m,d=event('cross_section_bridge',ident,names,values,' & '.join(names))
            if not np.array_equal(evaluate(tree(m['logic']),values),b['outcome']):raise ValueError('Cross-section bridge audit differs from recorded result')
    return result


class Table:
    def __init__(self,folder,stage,items):
        self.folder=Path(folder);self.stage=stage;self.items=items;self.columns={};self.descriptions={}
        self.events=sorted({m['event'] for m,d in items});self.maps={};self.model_maps={}
        self.phase=None
        paths=list((self.folder.parent/'stages').glob('halo*_R50to300_phase_space.csv'))
        if paths:
            from .frame_cache import _READ
            self.phase=_READ(paths[0],float_precision='round_trip')
            self.size=len(self.phase)
        else:self.size=0
        for m,d in items:
            e=m['event'];p=scalar(d,'phase');c=scalar(d,'model_collection')
            if e=='graph_node_map':self.maps['nodes']=d['node_to_phase_row_id']
            if e=='proposal_cell_map':self.maps['track']=(d['phase_row_id'],d['cell_id'])
            if e=='cell_and_row_map':self.maps['recovery']=(d['cleaned_phase_row_id'],d['particle_to_cell'])
            if e=='final_removal':self.maps['regions']=(d['id_phase_row_id'],d['region'])
            if e=='anchor_group_prerequisites':self.maps['anchors',p]=(d['phase_row_id'],d['particle_to_cell'])
            if e in ['anchor_group_length','anchor_group_length_excluded']:
                self.maps['anchor_group',p,int(d['id_group'])]=d['cell_ids']
            if e=='model_input_rows':self.maps['fitting',c]=d['fitting_phase_row_id']
            if e in ['anchored_component','standalone_component']:self.maps['component',int(d['id_component'])]=d['phase_row_id']
            if e=='candidate_model_votes_gap':self.maps['gap',p,hashlib.sha256(d['id_phase_row_id'].tobytes()).hexdigest()]=d
            if e=='candidate_model_votes':self.maps['votes',p,hashlib.sha256(d['id_phase_row_id'].tobytes()).hexdigest()]=d
            for key in ['id_phase_row_id','id_query_row_id','phase_row_id','cleaned_phase_row_id','id_row_id']:
                if key in d and d[key].size:self.size=max(self.size,int(d[key].max())+1)
        if stage=='track_guard' and 'track' in self.maps:
            ids,cells=self.maps['track'];lookup=np.full(self.size,-1,np.int32);lookup[ids]=cells
            patch=np.zeros(int(cells.max())+1,bool);width=np.zeros(self.size,bool)
            for m,d in items:
                if m['event']=='scale_conditions':np.logical_or.at(patch,d['id_query_cell_id'],d['outcome'])
                if m['event']=='per_tracer_width':width[d['id_phase_row_id']]=d['condition_0']
            self.maps['track_lookup']=lookup;self.maps['track_patch']=patch;self.maps['track_width']=width

    def model_map(self,collection):
        if collection not in self.model_maps:
            ids=self.maps.get(('fitting',collection))
            if ids is None or self.phase is None:return None
            x=self.phase.iloc[ids][['x_kpc','y_kpc','z_kpc','vx_kms','vy_kms','vz_kms']].to_numpy()
            keys=np.c_[np.floor(x[:,:3]/1.25),np.floor(x[:,3:]/20.)].astype(np.int32)
            _,inverse=np.unique(keys,axis=0,return_inverse=True)
            self.model_maps[collection]=(ids,inverse)
        return self.model_maps[collection]

    def mapping(self,m,d,n):
        e=m['event'];p=scalar(d,'phase');c=scalar(d,'model_collection')
        for key in ['id_phase_row_id','id_query_row_id','id_row_id']:
            if key in d:return d[key].ravel(),np.arange(d[key].size)
        if e=='candidate_eligibility':return d['phase_row_id'],np.arange(len(d['phase_row_id']))
        if 'id_query_node' in d:return self.maps['nodes'][d['id_query_node']],np.arange(n)
        if 'id_query_cell_id' in d:
            ids,cells=self.maps['track'];query=d['id_query_cell_id'];order=np.argsort(query);at=np.searchsorted(query[order],cells)
            good=(at<len(query));good[good]&=query[order[at[good]]]==cells[good]
            return ids[good],order[at[good]]
        if 'id_core_input_index' in d:return d['row_map'][d['id_core_input_index']],np.arange(n)
        if 'id_input_index' in d:return d['row_map'][d['id_input_index']],np.arange(n)
        if 'id_region' in d and self.stage=='cleanup':
            ids,groups=self.maps['regions'];query=np.atleast_1d(d['id_region']);positions={int(v):i for i,v in enumerate(query)}
            good=np.isin(groups,query);return ids[good],np.array([positions[int(v)] for v in groups[good]])
        if self.stage=='recovery' and 'recovery' in self.maps:
            ids,cells=self.maps['recovery']
            if 'cell_ids' in d:return ids[np.isin(cells,d['cell_ids'])],np.zeros(np.isin(cells,d['cell_ids']).sum(),int)
            if 'id_cell_id' in d:
                query=d['id_cell_id'];positions=np.full(int(max(cells.max(),query.max()))+1,-1,int);positions[query]=np.arange(len(query));good=positions[cells]>=0
                return ids[good],positions[cells[good]]
            if e=='feature_eligibility':
                good=d['query_mask'][cells];return ids[good],d['group_labels'][cells[good]]
            if e=='fill_seed_population':return ids,np.zeros(len(ids),int)
        if e.startswith('anchor_group'):
            ids,cells=self.maps.get(('anchors',p),(np.array([],np.int32),np.array([],np.int32)))
            if 'id_group' in d:
                group_cells=self.maps.get(('anchor_group',p,int(d['id_group'])),d.get('cell_ids',[]));good=np.isin(cells,group_cells)
                return ids[good],np.zeros(good.sum(),int)
            groups=d['group'];assignment=np.full(int(cells.max())+1,-1,int) if len(cells) else np.array([],int)
            for i,g in enumerate(groups):assignment[self.maps.get(('anchor_group',p,int(g)),np.array([],int))]=i
            good=assignment[cells]>=0;return ids[good],assignment[cells[good]]
        if 'id_model_id' in d and d['id_model_id'].ndim==1:
            mapping=self.model_map(c)
            if mapping is not None:
                ids,cells=mapping;query=d['id_model_id'];lookup=np.full(int(max(cells.max(),query.max()))+1,-1,int);lookup[query]=np.arange(len(query));good=lookup[cells]>=0
                return ids[good],lookup[cells[good]]
            return d['id_model_id'],np.arange(n)
        if 'id_component' in d:
            ids=self.maps['component',int(d['id_component'])];return ids,np.zeros(len(ids),int)
        if 'id_cleanup_row_ids' in d:return d['id_cleanup_row_ids'],np.zeros(len(d['id_cleanup_row_ids']),int)
        if 'phase_row_id' in d:return d['phase_row_id'],np.arange(n) if n==len(d['phase_row_id']) else np.zeros(len(d['phase_row_id']),int)
        return np.arange(self.size,dtype=np.int32),np.zeros(self.size,int)

    def build(self):
        for m,d in self.items:
            conditions=[d[k] for k in sorted((k for k in d if k.startswith('condition_')),key=lambda k:int(k.split('_')[-1]))]
            if not conditions:
                if 'outcome' not in d:continue
                conditions=[d['outcome']];logic=dict(expression='observed',conditions=[dict(key='condition_0',expression='observed')])
            else:logic=m['logic']
            t=tree(logic);base=evaluate(t,conditions)
            extra=None
            if self.stage=='track_guard' and m['event']=='per_tracer_width':
                extra=self.maps['track_patch'][self.maps['track_lookup'][d['id_phase_row_id']]]
            if m['event']=='candidate_model_votes' and scalar(d,'phase')=='gap_pass':
                gap=self.maps.get(('gap',scalar(d,'phase'),hashlib.sha256(d['id_phase_row_id'].tobytes()).hexdigest()))
                if gap is None:raise ValueError('Missing recorded gap alternative for candidate votes')
                extra=gap['condition_0']
            elif m['event']=='candidate_model_votes_gap':
                votes=self.maps.get(('votes',scalar(d,'phase'),hashlib.sha256(d['id_phase_row_id'].tobytes()).hexdigest()))
                if votes is None:raise ValueError('Missing recorded base votes for gap alternatives')
                keys=sorted(k for k in votes if k.startswith('condition_'))
                extra=np.logical_and.reduce([votes[k] for k in keys])
            def reduce(value):
                value=np.asarray(value,bool)
                if extra is not None:value=value&extra
                if value.ndim>1:
                    return value.sum(axis=1)>=2 if m['event'].startswith('candidate_model_votes') or m['event']=='velocity_seed_decision' else value.any(axis=tuple(range(1,value.ndim)))
                return value.reshape(-1)
            baseline=reduce(base)
            if self.stage=='track_guard' and m['event']=='per_tracer_width' and not np.array_equal(baseline,d['outcome']):
                raise ValueError('Recorded patch/particle-width audit does not reproduce the track decision')
            if logic.get('sense')=='reject_if_true':baseline=~baseline
            ids,indices=self.mapping(m,d,len(baseline))
            if m['event']=='scale_conditions' and self.stage=='recovery' and 'evaluated' in d:
                good=np.asarray(d['evaluated'],bool).any(axis=1)[indices]
                ids,indices=ids[good],indices[good]
            ids=integer(ids);indices=np.asarray(indices,int)
            if not len(ids):continue
            self.size=max(self.size,int(ids.max())+1)
            for i,condition in enumerate(conditions):
                label=logic['conditions'][i]['expression']
                negative=leaf_polarities(t,i,logic.get('sense')=='reject_if_true')=={True}
                if negative:label='NOT ('+label+')'
                key=(m['event'],scalar(d,'phase'),scalar(d,'fold'),label)
                if key not in self.columns:self.columns[key]=np.zeros(self.size,np.uint8)
                column=self.columns[key]
                if len(column)<self.size:column=np.pad(column,(0,self.size-len(column)));self.columns[key]=column
                def atomic_reduce(value):
                    value=np.asarray(value,bool)
                    return value.any(axis=tuple(range(1,value.ndim))) if value.ndim>1 else value.reshape(-1)
                effective=~condition if negative else condition
                if self.stage=='recovery' and m['event']=='scale_conditions' and 'evaluated' in d:
                    passed=atomic_reduce(effective&d['evaluated']);failed=atomic_reduce((~effective)&d['evaluated'])
                else:passed=atomic_reduce(effective);failed=atomic_reduce(~effective)
                if len(passed)==1 and len(baseline)>1:passed=np.repeat(passed,len(baseline));failed=np.repeat(failed,len(baseline))
                a=reduce(evaluate(t,conditions,(i,True)));b=reduce(evaluate(t,conditions,(i,False)))
                if logic.get('sense')=='reject_if_true':a=~a;b=~b
                # Intermediate bits aggregate alternative scales/models before
                # deriving sole blockers/supporters, rather than summing votes.
                observed=baseline[indices];allowed_a=a[indices];allowed_b=b[indices]
                if self.stage=='track_guard' and m['event']=='scale_conditions':
                    gate=self.maps['track_width'][ids];observed=observed&gate;allowed_a=allowed_a&gate;allowed_b=allowed_b&gate
                values=(np.uint8(1)|passed[indices]*np.uint8(2)|failed[indices]*np.uint8(4)|observed*np.uint8(8)|allowed_a*np.uint8(16)|allowed_b*np.uint8(32)|(~observed)*np.uint8(64))
                np.bitwise_or.at(column,ids,values)
                self.descriptions[key]=dict(event=key[0],phase=key[1],fold=key[2],condition=label,expression=logic.get('expression'),
                                            reduction='at least 2 recorded model votes/scales' if m['event'].startswith('candidate_model_votes') or m['event']=='velocity_seed_decision' else 'any recorded alternative')
        columns=[];rules=[]
        for index,key in enumerate(sorted(self.columns)):
            v=np.pad(self.columns[key],(0,self.size-len(self.columns[key])))
            base=(v&8)!=0;at=(v&16)!=0;af=(v&32)!=0
            blocker=~base&(at|af);supporter=base&(~at|~af)
            flags=(v&7)|blocker.astype(np.uint8)*8|supporter.astype(np.uint8)*16|base.astype(np.uint8)*32|((v&64)!=0).astype(np.uint8)*64
            columns.append(flags);rules.append(dict(code=index,**self.descriptions[key]))
        flags=np.array(columns,dtype=np.uint8).reshape(len(columns),self.size)
        metadata=dict(schema_version=2,counting_version=COUNTING_VERSION,stage=self.stage,layout='one canonical tracer table',events=self.events,rules=rules,bits=BITS,
                      counting_scope='Sole blockers/supporters in observed decisions; alternatives aggregated within each event/phase/fold. No refitting, graph recomputation or whole-pipeline counterfactual claim.',
                      raw_model_arrays=False)
        return metadata,dict(tracer_id=np.arange(self.size,dtype=np.int32),reason_code=flags)


def finalize(folder,stage):
    folder=Path(folder);items=list(records(folder,stage));items+=composites(items,stage);output=folder/(stage+'.npz')
    if not items and output.is_file():
        with np.load(output,allow_pickle=False) as z:
            if '__schema__' in z:return json.loads(str(z['__schema__']))
    meta,data=Table(folder,stage,items).build()
    temporary=output.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,__schema__=np.array(json.dumps(meta)),**data)
    with np.load(temporary,allow_pickle=False) as z:
        assert z['reason_code'].dtype==np.uint8 and z['tracer_id'].dtype==np.int32
        assert z['reason_code'].shape==(len(meta['rules']),len(z['tracer_id']))
    os.replace(temporary,output)
    return meta


def read_table(path):
    with np.load(path,allow_pickle=False) as z:return json.loads(str(z['__schema__'])),z['tracer_id'],z['reason_code']


def counts(path):
    meta,ids,flags=read_table(path)
    return [dict(**rule,**{name:int(((flags[i]&bit)!=0).sum()) for name,bit in BITS.items()}) for i,rule in enumerate(meta['rules'])]
