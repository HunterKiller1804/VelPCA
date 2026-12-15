"""Serial/parallel equality using original numerical routines and real CSV rows."""
from pathlib import Path
import importlib.util
import json
import sys
import unittest
import tempfile
import multiprocessing
import time
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import pipeline
from execution import adapters


def module(name):
    p=ROOT/'src/science/upstream/Halo_09'/name
    spec=importlib.util.spec_from_file_location('cpu_test_'+p.stem,p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m


@unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/halos/Halo_09/phase_space.csv').is_file(), 'input data not downloaded (see data/README.md)')
class CPUEqualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=pd.read_csv(ROOT/'data/halos/Halo_09/phase_space.csv',nrows=4096)
        cls.x=f[pipeline.XYZ].to_numpy();cls.v=f[pipeline.VEL].to_numpy()

    def test_velocity_features_and_checkpoint_batches_exact(self):
        m=module('velocity_extension_v2.py')
        config=json.loads((ROOT/'config/upstream/Halo_09/settings.json').read_text())['velocity']
        ids=np.arange(len(self.x))
        class Cache:
            def __init__(self,path):self.path=Path(path)
            def load(self,name):
                p=self.path/(name+'.npz')
                if not p.exists():return None
                with np.load(p) as data:return dict(data)
            def save(self,name,**values):np.savez_compressed(self.path/(name+'.npz'),**values)
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        cache=Cache(temp.name)
        native=m.compute_features(self.x,self.v,ids,config,batch_size=256,workers=1,log=lambda x:None)
        parallel=adapters.parallel_loop(m.compute_features,limit=lambda:4)
        actual=parallel(self.x,self.v,ids,config,batch_size=256,workers=1,checkpoint=cache,log=lambda x:None)
        np.testing.assert_array_equal(native,actual)
        resumed=parallel(self.x,self.v,ids,config,batch_size=256,workers=1,checkpoint=cache,log=lambda x:None)
        np.testing.assert_array_equal(native,resumed)
        self.assertEqual(len(list(cache.path.glob('*.npz'))),16)

    def test_track_patches_exact(self):
        m=module('velocity_track_guard.py')
        config=json.loads((ROOT/'config/upstream/Halo_09/velocity_v21_settings.json').read_text())
        config['workers']=1
        cells=m.compress_cells(self.x,self.v,config)
        centers=np.arange(min(512,len(cells['x'])))
        a=m.evaluate_patches(cells,centers,config,log=lambda x:None)
        b=adapters.parallel_loop(m.evaluate_patches,limit=lambda:4)(cells,centers,config,log=lambda x:None)
        np.testing.assert_array_equal(a,b)

    def test_cleanup_features_exact(self):
        m=module('phase_space_cleanup.py')
        kw=dict(neighbours=128,pole_angle_deg=18,velocity_angle_deg=45,max_velocity_difference=80,batch_size=256,workers=1)
        a=m.orbit_conditioned_features(self.x[:1024],self.v[:1024],**kw)
        b=adapters.parallel_loop(m.orbit_conditioned_features,limit=lambda:4)(self.x[:1024],self.v[:1024],**kw)
        for k in a:np.testing.assert_array_equal(a[k],b[k])

    def test_original_pca_exact_across_processes(self):
        m=module('halo_pca.py')
        from scipy.spatial import cKDTree
        x=self.x[:2048];dist,idx=cKDTree(x).query(x,k=25)
        kw=dict(x=x,idx_all=idx[:,1:],dist_all=dist[:,1:],weighting='gaussian',weighting_scale=.22)
        with patch.object(m,'EIG_CHUNK',256):
            a=m.do_local_pca(**kw)
            b=adapters.parallel_pca(m.do_local_pca,limit=lambda:4)(**kw)
        for first,second in zip(a,b):np.testing.assert_array_equal(first,second)

    def test_model_fit_order_and_arrays_exact(self):
        import curvature_completion as core
        c=core.DEFAULTS|json.loads((ROOT/'config/continuation/config_gap_completion.json').read_text())
        c['workers']=1
        a=core.fit_models(self.x,self.v,c,log=lambda x:None)
        b=adapters.parallel_loop(core.fit_models,limit=lambda:4,aggregate=True)(self.x,self.v,c,log=lambda x:None)
        for k in a:np.testing.assert_array_equal(a[k],b[k])

    def test_changed_function_is_rejected(self):
        def compute_features():return 0
        with self.assertRaisesRegex(RuntimeError,'changed'):
            adapters.parallel_loop(compute_features)

    def test_idle_cpu_capacity_is_reclaimed_between_batches(self):
        if 'fork' not in multiprocessing.get_all_start_methods():self.skipTest('WSL/Linux adaptive process test')
        ctx=multiprocessing.get_context('fork')
        target=ctx.Value('i',1);active=ctx.Value('i',0);peak=ctx.Value('i',0);lock=ctx.Lock()
        def work(n):
            with lock:
                active.value+=1;peak.value=max(peak.value,active.value)
            try:
                if n==0:target.value=4
                time.sleep(.05)
                return n*n
            finally:
                with lock:active.value-=1
        with patch.dict('os.environ',{'VELPCA_CPU_BUDGET':'4'}):
            actual=list(adapters.ordered_batches(work,range(20),lambda:target.value))
        self.assertEqual(actual,[n*n for n in range(20)])
        self.assertGreater(peak.value,1)
        self.assertLessEqual(peak.value,4)


if __name__=='__main__':unittest.main()
