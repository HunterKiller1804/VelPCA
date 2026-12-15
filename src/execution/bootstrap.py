"""Run staged original scripts with CPU adapters; original files stay untouched."""
from pathlib import Path
import functools
import importlib
import importlib.util
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
sys.dont_write_bytecode=True


def main():
    from execution.adapters import resources,parallel_loop,parallel_pca,publish,worker_limit
    target=Path(sys.argv[1]).resolve();sys.argv=[str(target),*sys.argv[2:]]
    sys.path.insert(0,str(target.parent))
    if os.environ.get('VELPCA_BINARY_FRAMES')=='1':
        from execution.frame_cache import install
        install(target.parent)
    native_run=subprocess.run
    def nested(command,*args,**kwargs):
        if isinstance(command,list) and len(command)>1 and Path(str(command[1])).name in ['halo_pca.py','clean_streams_knn.py','final_stream_island_veto.py']:
            command=[command[0],str(Path(__file__).resolve()),*command[1:]]
        return native_run(command,*args,**kwargs)
    subprocess.run=nested
    try:
        with resources():
            if target.name=='run_velocity_v21.py':
                for name,function in [('velocity_extension_v2','compute_features'),('velocity_track_guard','evaluate_patches'),('phase_space_cleanup','orbit_conditioned_features')]:
                    module=importlib.import_module(name)
                    from execution.instrumentation import instrument_module
                    instrument_module(module)
                    setattr(module,function,parallel_loop(getattr(module,function)))
            spec=importlib.util.spec_from_file_location('cpu_staged_'+target.stem,target)
            module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
            if target.name=='halo_pca.py':
                module.do_local_pca=parallel_pca(module.do_local_pca)
            if target.name in ['halo_pca.py','clean_streams_knn.py']:
                native_neighbours=module.NearestNeighbors
                def balanced_neighbours(*args,**kwargs):
                    kwargs['n_jobs']=worker_limit()
                    return native_neighbours(*args,**kwargs)
                module.NearestNeighbors=balanced_neighbours
            from execution.instrumentation import instrument_module
            instrument_module(module)
            if target.name=='run_velocity_v21.py':
                for helper in ['run_existing_cleanup','phase_space_cleanup']:
                    instrument_module(importlib.import_module(helper))
            publish('compute')
            result=module.main()
            if isinstance(result,int) and result:raise SystemExit(result)
    finally:subprocess.run=native_run;publish('serial')


if __name__=='__main__':main()
