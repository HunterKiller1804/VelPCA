"""Recording on/off equality on isolated stages and safe compressed flag output."""
from pathlib import Path
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/science/continuation'),str(ROOT/'src/science/upstream/Halo_02')]
from execution import decision_trace as trace
from execution.instrumentation import instrument_module

def load(relative,name):
    path=ROOT/relative;spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

def equal(test,a,b):
    if isinstance(a,dict):
        test.assertEqual(set(a),set(b))
        for key in a:equal(test,a[key],b[key])
    elif isinstance(a,(tuple,list)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):equal(test,x,y)
    elif isinstance(a,pd.DataFrame):pd.testing.assert_frame_equal(a,b,check_exact=True)
    else:np.testing.assert_array_equal(a,b)

class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'VELPCA_RECORD_DECISIONS':'0','VELPCA_TRACE_ROOT':''});self.env.start();self.addCleanup(self.env.stop)

    def record(self):
        os.environ['VELPCA_RECORD_DECISIONS']='1';trace.configure(self.folder,'02')

    def test_velocity_records_and_parallel_lift_do_not_change_features_or_additions(self):
        module=load('src/science/upstream/Halo_02/velocity_extension_v2.py','record_velocity')
        t=np.linspace(-20,20,256);x=np.c_[120+t,.002*t*t,.03*np.sin(t)];v=np.c_[100+0*t,.4*t,2+0*t]
        config=json.loads((ROOT/'config/upstream/Halo_02/settings.json').read_text())['velocity']
        expected=module.compute_features(x,v,np.arange(len(x)),config,batch_size=64,workers=1,log=lambda _:None)
        original=np.arange(len(x))<20
        selection=module.select_additions(x,v,original,expected,config,workers=1)
        instrument_module(module);self.record()
        actual=module.compute_features(x,v,np.arange(len(x)),config,batch_size=64,workers=1,log=lambda _:None)
        equal(self,expected,actual)
        equal(self,selection,module.select_additions(x,v,original,actual,config,workers=1))
        from execution.adapters import parallel_loop
        with patch.dict(os.environ,{'VELPCA_CPU_BUDGET':'2'}):
            result=parallel_loop(module.compute_features,limit=lambda:2)(x,v,np.arange(len(x)),config,batch_size=64,workers=1,log=lambda _:None)
        equal(self,expected,result)
        trace.finalize(self.folder)
        events={meta['event'] for meta,data in trace.iter_records(self.folder/'velocity_fit.npz')}
        self.assertTrue({'fold_validation','scale_model','strong_scale','choose_scale','seed_confirmations','graph_link','graph_node_map'}<=events,events)

    def test_track_scales_and_per_tracer_decisions_unchanged(self):
        module=load('src/science/upstream/Halo_02/velocity_track_guard.py','record_track')
        t=np.linspace(-40,40,256);x=np.c_[120+t,.03*np.sin(t),.03*np.cos(t)];v=np.tile([100.,0,0],(len(x),1))
        original=np.arange(len(x))<100;ids=np.flatnonzero(~original);config=dict(module.DEFAULTS)
        expected=module.screen_additions(x,v,ids,original,config,log=lambda _:None)
        instrument_module(module);self.record()
        equal(self,expected,module.screen_additions(x,v,ids,original,config,log=lambda _:None))
        from execution.adapters import parallel_loop
        module.evaluate_patches=parallel_loop(module.evaluate_patches,limit=lambda:2)
        equal(self,expected,module.screen_additions(x,v,ids,original,config,log=lambda _:None))
        trace.finalize(self.folder)
        events={m['event'] for m,d in trace.iter_records(self.folder/'track_guard.npz')}
        self.assertTrue({'scale_conditions','choose_scale','per_tracer_width','proposal_cell_map'}<=events,events)

    def test_cleanup_core_expansion_and_region_flags_leave_partition_exact(self):
        legacy=load('src/science/upstream/Halo_02/phase_space_cleanup.py','phase_space_cleanup')
        module=load('src/science/upstream/Halo_02/run_existing_cleanup.py','record_cleanup')
        rng=np.random.default_rng(8);x=rng.normal(size=(128,3))+[100,0,0]
        frame=pd.DataFrame(x,columns=['x_kpc','y_kpc','z_kpc'])
        for name,value in zip(['vx_kms','vy_kms','vz_kms'],[100.,0.,0.]):frame[name]=value
        frame['phase_row_index']=1000+np.arange(len(frame));frame['is_original_pca']=True
        features={name:np.full(len(frame),value,np.float32) for name,value in
                  [('compatible_neighbour_count',24),('local_radius_q90_kpc',3),('velocity_tangent_alignment',.1),
                   ('velocity_direction_coherence',.1),('local_axis_ratio_1_to_2',1),('local_linearity_f1',.4),('orbital_pole_coherence',.8)]}
        config=json.loads((ROOT/'config/upstream/Halo_02/settings.json').read_text())['cleanup']
        with patch.object(legacy,'orbit_conditioned_features',return_value=features):expected=module.partition(frame,config)
        instrument_module(legacy);instrument_module(module);self.record()
        with patch.object(legacy,'orbit_conditioned_features',return_value=features):actual=module.partition(frame,config)
        equal(self,expected,actual);trace.finalize(self.folder)
        events={m['event'] for m,d in trace.iter_records(self.folder/'cleanup.npz')}
        self.assertTrue({'core_conditions','other_core_centres','expansion_conditions','removal_region'}<=events,events)

    def test_recovery_outputs_and_prerequisites_are_unchanged(self):
        module=load('src/science/upstream/Halo_02/g5_multiscale_original.py','record_recovery')
        t=np.linspace(0,90,128);x=np.c_[100+t,np.zeros((len(t),2))];v=np.tile([100.,0,0],(len(x),1))
        groups=np.zeros(len(x),int);counts=np.full(len(x),6)
        expected=module.features(x,v,groups,np.ones(len(x),bool),counts,'02','G5')
        graph=module.graph(x,v,module.GRAPHS['G5'])
        seeds=np.zeros(len(x),bool);seeds[::8]=True;weak=np.ones(len(x),bool)
        fill=module.grow(x,v,seeds,weak);regions=module.screen_regions(graph,x,counts,fill)
        instrument_module(module);self.record()
        equal(self,expected,module.features(x,v,groups,np.ones(len(x),bool),counts,'02','G5'))
        equal(self,fill,module.grow(x,v,seeds,weak));equal(self,regions,module.screen_regions(graph,x,counts,fill))
        trace.finalize(self.folder)
        events={m['event'] for m,d in trace.iter_records(self.folder/'recovery.npz')}
        self.assertTrue({'feature_eligibility','fill_seed_population','region_prerequisite'}<=events,events)

    def test_model_gap_votes_and_local_cross_sections_record_without_selection_change(self):
        core=load('src/science/continuation/curvature_completion.py','curvature_completion')
        local=load('src/science/continuation/local_support_guard.py','record_local')
        t=np.linspace(-40,40,768);x=np.c_[120+t,.002*t*t,.03*np.sin(t)];v=np.c_[100+0*t,.4*t,2+0*t]
        base=np.arange(len(x))<512
        config=core.DEFAULTS|json.loads((ROOT/'config/continuation/config_supported_coherent_curve.json').read_text())
        gap=core.DEFAULTS|json.loads((ROOT/'config/continuation/config_gap_completion.json').read_text())
        expected_models=core.fit_models(x[base],v[base],config,log=lambda _:None)
        expected_gap=core.fit_models(x[base],v[base],gap,log=lambda _:None)
        expected=core.continue_selection(x,v,base,base,config,models=expected_models,log=lambda _:None)
        gap_expected=core.continue_selection(x,v,base,base,gap,models=expected_gap,log=lambda _:None)
        section=local.supported_mask(x,v,base,np.ones(len(x),bool),config)
        instrument_module(core);instrument_module(local);self.record()
        trace.clear_context(phase='models')
        equal(self,expected_models,core.fit_models(x[base],v[base],config,log=lambda _:None))
        trace.clear_context(phase='gap_models')
        equal(self,expected_gap,core.fit_models(x[base],v[base],gap,log=lambda _:None))
        trace.clear_context(phase='votes')
        equal(self,expected,core.continue_selection(x,v,base,base,config,models=expected_models,log=lambda _:None))
        trace.clear_context(phase='gap_votes')
        equal(self,gap_expected,core.continue_selection(x,v,base,base,gap,models=expected_gap,log=lambda _:None))
        trace.clear_context(phase='cross_section')
        equal(self,section,local.supported_mask(x,v,base,np.ones(len(x),bool),config))
        from execution.adapters import parallel_loop
        core.fit_models=parallel_loop(core.fit_models,limit=lambda:2,aggregate=True)
        core.continue_selection=parallel_loop(core.continue_selection,limit=lambda:2)
        local.supported_mask=parallel_loop(local.supported_mask,limit=lambda:2)
        trace.clear_context(phase='parallel_models')
        equal(self,expected_models,core.fit_models(x[base],v[base],config,log=lambda _:None))
        trace.clear_context(phase='parallel_votes')
        equal(self,expected,core.continue_selection(x,v,base,base,config,models=expected_models,log=lambda _:None))
        trace.clear_context(phase='parallel_cross_section')
        equal(self,section,local.supported_mask(x,v,base,np.ones(len(x),bool),config))
        trace.finalize(self.folder)
        events={m['event'] for m,d in trace.iter_records(self.folder/'continuation.npz')}
        self.assertTrue({'model_validation','gap_bins','candidate_model_votes','vote_count'}<=events,events)
        local_events={m['event'] for m,d in trace.iter_records(self.folder/'local_support.npz')}
        self.assertTrue({'consistent','left','right','acceptance','two_sided'}<=local_events,local_events)

    def test_pipeline_recovery_scale_seed_hooks_on_synthetic_cleaned_catalogue(self):
        module=load('src/pipeline.py','record_pipeline')
        t=np.linspace(0,60,256)
        phase=pd.DataFrame(np.c_[100+t,.03*np.sin(t),.03*np.cos(t),np.full(len(t),100.),np.zeros((len(t),2))],
                           columns=module.XYZ+module.VEL)
        phase['phase_row_index']=np.arange(len(phase))
        data=self.folder/'inputs';data.mkdir()
        phase.to_csv(data/'phase.csv',index=False,float_format='%.17g')
        pd.DataFrame(phase[module.XYZ].to_numpy(),columns=['x','y','z']).to_csv(data/'xyz.csv',index=False)
        class Finished:
            stdout=[]
            def wait(self):return 0
            def poll(self):return 0
        def child(*args,**kwargs):
            phase.to_csv(Path(kwargs['cwd'])/'halo02_V21_FINAL.csv.gz',index=False,float_format='%.17g')
            return Finished()
        def run(name):
            work=self.folder/name;work.mkdir()
            with patch.object(module,'files',return_value=dict(phase=data/'phase.csv',xyz=data/'xyz.csv')),patch.object(module.subprocess,'Popen',side_effect=child):
                return module.run_upstream('02',work,phase,1)
        expected=run('before');instrument_module(module);self.record()
        equal(self,expected,run('after'))
        trace.finalize(self.folder)
        events={m['event'] for m,d in trace.iter_records(self.folder/'recovery.npz')}
        self.assertTrue({'cell_and_row_map','scale_conditions','adjacent_scale_seed'}<=events,events)

    def test_archive_merge_preserves_prior_stages_and_replaces_same_logical_event(self):
        self.record();trace.record('cleanup','example',identity=dict(row_id=np.arange(3)),outcome=np.array([True,False,True]))
        trace.finalize(self.folder)
        self.assertFalse(list((self.folder/'.chunks/cleanup').glob('*.npz')))
        trace.record('cleanup','example',identity=dict(row_id=np.arange(3)),outcome=np.array([False,False,True]))
        trace.record('continuation','second',identity=dict(model_id=4),outcome=True)
        trace.finalize(self.folder)
        rows=list(trace.iter_records(self.folder/'cleanup.npz'));self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][1]['outcome'].tolist(),[False,False,True])

if __name__=='__main__':unittest.main()
