"""Execute independent original numerical batches in parallel, preserving order."""
import ast
import contextlib
import copy
import functools
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import textwrap
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

ROOT=Path(__file__).resolve().parents[2]
_PCA_STATE=None
_BATCH_CONTEXT=None


def available_bytes():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    except OSError:pass
    return None


def publish(phase):
    path=os.environ.get('VELPCA_PHASE_FILE')
    if path:
        p=Path(path);temp=p.with_name(p.name+f'.{os.getpid()}.tmp')
        temp.write_text(json.dumps(dict(phase=phase,pid=os.getpid())))
        os.replace(temp,p)


def worker_limit():
    total=int(os.environ.get('VELPCA_CPU_BUDGET','1'))
    state=os.environ.get('VELPCA_CPU_STATE')
    active=[];phases=[]
    if state:
        try:
            active=json.loads(Path(state).read_text())['active']
            for h in active:
                try:phases.append(json.loads(Path(state).with_name('phase_'+h+'.json').read_text())['phase'])
                except (OSError,ValueError,KeyError):phases.append('compute')
        except (OSError,ValueError,KeyError):pass
    current=os.environ.get('VELPCA_HALO')
    if current in active and phases[active.index(current)]!='compute' and any(p=='compute' for p in phases):
        return 1
    active_compute=sum(p=='compute' for p in phases)
    compute=max(1,active_compute)
    serial=len(phases)-active_compute
    count=max(1,(total-serial)//compute) if active_compute else max(1,total//max(1,len(active)))
    free=available_bytes()
    if free is not None:
        # Shared live RAM budget, not an independent full-budget allocation per halo.
        ram=max(1,int(max(0,free-1536*1024**2)//(256*1024**2))//compute)
        count=min(count,ram)
    return max(1,min(total,count))


def ast_hash(function):
    return hashlib.sha256(ast.dump(ast.parse(textwrap.dedent(inspect.getsource(function))),include_attributes=False).encode()).hexdigest()


def approve(function):
    approved=json.loads((ROOT/'config/execution_functions.json').read_text())
    from .instrumentation import source_function
    function=source_function(function)
    key=function.__name__
    if ast_hash(function) not in approved.get(key,[]):
        raise RuntimeError('Numerical function changed; CPU adaptation refused: '+key)


class OuterContinue(ast.NodeTransformer):
    """A continue of the lifted outer loop becomes a helper return."""
    def visit_Continue(self,node):return ast.copy_location(ast.Return(value=None),node)
    def visit_For(self,node):return node
    def visit_While(self,node):return node


def _process_batch(start):
    function,collector,running,condition,limit=_BATCH_CONTEXT
    os.environ['VELPCA_BATCH_CHILD']='1'
    with condition:
        while running.value>=max(1,limit()):condition.wait(timeout=.2)
        running.value+=1
    try:
        result=function(start)
        return (start,collector(start)) if collector else result
    finally:
        with condition:running.value-=1;condition.notify_all()


def ordered_batches(function,starts,limit,collector=None):
    """Keep original order while reclaiming CPUs when another halo finishes."""
    global _BATCH_CONTEXT
    maximum=max(1,int(os.environ.get('VELPCA_CPU_BUDGET',str(limit()))))
    if 'fork' in multiprocessing.get_all_start_methods():
        context=multiprocessing.get_context('fork')
        _BATCH_CONTEXT=(function,collector,context.Value('i',0),context.Condition(),limit)
        try:
            with ProcessPoolExecutor(max_workers=maximum,mp_context=context) as pool:
                yield from pool.map(_process_batch,starts)
        finally:_BATCH_CONTEXT=None
    else:
        # Portable fallback. WSL/Linux use processes to bypass the Python GIL.
        def call(start):
            result=function(start)
            return (start,collector(start)) if collector else result
        with ThreadPoolExecutor(max_workers=max(1,limit()),thread_name_prefix='VelPCABatch') as pool:
            yield from pool.map(call,starts)


def parallel_loop(original,limit=worker_limit,aggregate=False):
    approve(original)
    from .instrumentation import function_tree
    tree=function_tree(original);fn=tree.body[0]
    loops=[(i,n) for i,n in enumerate(fn.body) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='start']
    if len(loops)!=1:raise RuntimeError('Expected one independent original batch loop: '+original.__name__)
    i,loop=loops[0]
    if not isinstance(loop.iter,ast.Call) or not isinstance(loop.iter.func,ast.Name) or loop.iter.func.id!='range':
        raise RuntimeError('Unexpected batch iterator')
    helper=ast.parse('def _cpu_batch(start):\n pass').body[0]
    helper.body=[OuterContinue().visit(copy.deepcopy(n)) for n in loop.body]
    if aggregate:
        # Model arrays are local to each helper; concatenate batches in ORIGINAL order.
        init=ast.parse('models={key:[] for key in _cpu_model_names}').body
        helper.body=init+helper.body+ast.parse('return {key:values[0] for key,values in models.items()}').body
        prefix=ast.parse('_cpu_model_names=tuple(models)').body
        dispatch=ast.parse('''
for _cpu_data in _cpu_map(_cpu_batch,_cpu_starts):
    for key,value in _cpu_data.items(): models[key].append(value)
''').body
    else:
        prefix=[]
        selections={
            'compute_features':('slice(start,min(start+batch_size,n))',['result'],False),
            'evaluate_patches':('slice(start,min(start+batch_size,len(centers)))',['result'],False),
            'orbit_conditioned_features':('slice(start,min(start+batch_size,count))',['result'],True),
            'continue_selection':('candidate[start:start+bs]',['accepted','vote_all'],False),
            'supported_mask':('ids[start:start+bs]',['good','bridge'],False),
        }
        index,outputs,dictionary=selections[original.__name__]
        if dictionary:
            collect='return {key:value['+index+'].copy() for key,value in result.items()}'
            merge='for key,value in _cpu_data.items():\n    result[key]['+index.replace('start','_cpu_start')+']=value'
        else:
            collect='return {'+','.join(repr(name)+':'+name+'['+index+'].copy()' for name in outputs)+'}'
            merge='\n'.join(name+'['+index.replace('start','_cpu_start')+'] = _cpu_data['+repr(name)+']' for name in outputs)
        collector=ast.parse('def _cpu_collect(start):\n '+collect).body[0]
        prefix.append(collector)
        dispatch=ast.parse('for _cpu_start,_cpu_data in _cpu_map(_cpu_batch,_cpu_starts,_cpu_collect):\n'+''.join('    '+line+'\n' for line in merge.splitlines())).body
    assignment=ast.Assign(targets=[ast.Name(id='_cpu_starts',ctx=ast.Store())],value=copy.deepcopy(loop.iter))
    fn.body[i:i+1]=prefix+[helper,assignment]+dispatch
    fn.decorator_list=[]
    def ordered_map(function,starts,collector=None):
        publish('compute');count=limit()
        print(f'[CPU] {original.__name__}: current share {count}; adaptive independent processes; nested BLAS/query threads=1',flush=True)
        try:
            yield from ordered_batches(function,starts,limit,collector)
        finally:publish('serial')
    scope=dict(original.__globals__);scope['_cpu_map']=ordered_map
    exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(original),'exec'),scope)
    return functools.wraps(original)(scope[original.__name__])


def _pca_chunk(bounds):
    function,x,idx,dist,weighting,scale=_PCA_STATE
    lo,hi=bounds
    return function(x=x,idx_all=idx[lo:hi],dist_all=dist[lo:hi],weighting=weighting,weighting_scale=scale)


def parallel_pca(original,limit=worker_limit):
    approve(original)
    @functools.wraps(original)
    def wrapped(x,idx_all,dist_all,weighting,weighting_scale):
        global _PCA_STATE
        publish('compute');count=limit()
        if 'fork' not in multiprocessing.get_all_start_methods():
            try:return original(x=x,idx_all=idx_all,dist_all=dist_all,weighting=weighting,weighting_scale=weighting_scale)
            finally:publish('serial')
        # Fork shares read-only coordinate/neighbour arrays. Each bounded chunk
        # uses the approved batched eigensolver and original covariance formula.
        _PCA_STATE=(original,x,idx_all,dist_all,weighting,weighting_scale)
        chunk=original.__globals__['EIG_CHUNK']
        ranges=[(lo,min(lo+chunk,len(idx_all))) for lo in range(0,len(idx_all),chunk)]
        print(f'[CPU] spatial PCA: {min(count,len(ranges))} processes sharing read-only inputs',flush=True)
        try:
            with ProcessPoolExecutor(max_workers=min(count,len(ranges)),mp_context=multiprocessing.get_context('fork')) as pool:
                batches=list(pool.map(_pca_chunk,ranges))
            import numpy as np
            return tuple(np.concatenate([batch[j] for batch in batches],axis=0) for j in range(3))
        finally:_PCA_STATE=None;publish('serial')
    return wrapped


@contextlib.contextmanager
def resources(limit=worker_limit):
    import scipy.spatial as spatial
    from threadpoolctl import threadpool_limits
    native=spatial.cKDTree
    def count():return 1 if os.environ.get('VELPCA_BATCH_CHILD')=='1' or threading.current_thread().name.startswith('VelPCABatch') else limit()
    class ResourceTree(native):
        def query(self,*args,workers=None,**kwargs):return super().query(*args,workers=count(),**kwargs)
        def query_ball_point(self,*args,workers=None,**kwargs):return super().query_ball_point(*args,workers=count(),**kwargs)
    spatial.cKDTree=ResourceTree
    # Recording may have imported continuation before this context was entered.
    # Patch those existing bindings too, so forked batches never start nested
    # six-thread neighbour queries in addition to the outer worker processes.
    def project_modules():
        for module in tuple(sys.modules.values()):
            location=getattr(module,'__file__',None)
            if location and Path(location).resolve().is_relative_to(ROOT):yield module
    for module in project_modules():
        if getattr(module,'cKDTree',None) is native:module.cKDTree=ResourceTree
    try:
        with threadpool_limits(limits=1):yield
    finally:
        spatial.cKDTree=native
        for module in project_modules():
            if getattr(module,'cKDTree',None) is ResourceTree:module.cKDTree=native


@contextlib.contextmanager
def continuation():
    import curvature_completion as core
    import local_support_guard as guard
    previous=(core.fit_models,core.continue_selection,guard.supported_mask)
    core.fit_models=parallel_loop(previous[0],limit=lambda:min(6,worker_limit()),aggregate=True)
    core.continue_selection=parallel_loop(previous[1],limit=lambda:min(6,worker_limit()))
    guard.supported_mask=parallel_loop(previous[2],limit=lambda:min(6,worker_limit()))
    try:yield
    finally:core.fit_models,core.continue_selection,guard.supported_mask=previous
