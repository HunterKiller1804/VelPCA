"""Resumable export and compact observed-decision counts, without detection."""
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from execution import compact_trace as compact,frame_cache
from execution.publish import publish_run


class InfrastructureRepairTests(unittest.TestCase):
    def test_completed_science_reuse_accepts_only_infrastructure_updates(self):
        from execution.resume import prepare_completed,verified_completed
        with tempfile.TemporaryDirectory() as tmp:
            native=Path(tmp)/'native';desired=Path(tmp)/'desired'
            source='def select():\n return 42\ndef main():\n old={"recipe": 1}\n return old["recipe"]\n'
            for root in [native,desired]:
                (root/'src/execution').mkdir(parents=True)
                (root/'src/pipeline.py').write_text(source)
                (root/'phase.csv').write_text('x\n60\n')
            (desired/'src/execution/new_helper.py').write_text('VALUE=1\n')
            (desired/'src/pipeline.py').write_text(source.replace('return old["recipe"]','return old.get("resume_recipe",old["recipe"])'))
            work=native/'results/run_001/Halo_02';work.mkdir(parents=True)
            (work/'final.csv').write_text('row\n2\n')
            recipe=dict(files={name:dict(path=path,sha256=frame_cache.sha(native/path)) for name,path in [('runner','src/pipeline.py'),('phase','phase.csv')]})
            done=dict(recipe=recipe,outputs={'final.csv':frame_cache.sha(work/'final.csv')})
            (work/'completion.json').write_text(json.dumps(done))
            self.assertEqual(prepare_completed(native,desired),['Halo_02'])
            updated=json.loads((work/'completion.json').read_text())
            self.assertEqual(updated['recipe'],recipe)
            self.assertTrue(verified_completed(work,updated['resume_recipe']))
            (work/'completion.json').write_text(json.dumps(done))
            (desired/'src/pipeline.py').write_text(source.replace('42','43'))
            with self.assertRaisesRegex(ValueError,'Scientific pipeline functions changed'):prepare_completed(native,desired)

    def make(self,folder,event,conditions,expression,phase='test',ident=None):
        leaves=[dict(key='condition_'+str(i),expression=chr(97+i)) for i in range(len(conditions))]
        values={'condition_'+str(i):np.asarray(v,bool) for i,v in enumerate(conditions)}
        values['outcome']=compact.evaluate(compact.tree(dict(expression=expression,conditions=leaves)),list(values.values()))
        identity=dict(phase=phase,phase_row_id=np.arange(len(conditions[0])));identity.update(ident or {})
        meta,data=compact.payload('continuation',event,identity,dict(expression=expression,conditions=leaves),values)
        compact.put(folder,meta,data)

    def test_or_and_multiple_scales_do_not_double_count_sole_blockers(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp,'guard',[[False,False],[True,True]],'a & b',ident=dict(requested_scale=8))
            self.make(tmp,'guard',[[True,False],[True,True]],'a & b',ident=dict(requested_scale=16))
            compact.finalize(tmp,'continuation');meta,ids,flags=compact.read_table(Path(tmp)/'continuation.npz')
            rule=next(i for i,r in enumerate(meta['rules']) if r['condition']=='a')
            self.assertEqual(((flags[rule]&compact.BITS['sole_blocker'])!=0).tolist(),[False,True])
            self.assertEqual(ids.dtype,np.int32);self.assertEqual(flags.dtype,np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp,'or_guard',[[True],[True],[True],[True]],'(a & b) | (c & d)')
            compact.finalize(tmp,'continuation');_,_,flags=compact.read_table(Path(tmp)/'continuation.npz')
            self.assertFalse(((flags&compact.BITS['sole_supporter'])!=0).any())
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp,'negative_guard',[[True,False]],'~a')
            compact.finalize(tmp,'continuation');_,_,flags=compact.read_table(Path(tmp)/'continuation.npz')
            self.assertEqual(((flags[0]&compact.BITS['passed_any'])!=0).tolist(),[False,True])
            self.assertEqual(((flags[0]&compact.BITS['sole_blocker'])!=0).tolist(),[True,False])

    def test_vote_counts_include_other_recorded_models_and_gap_alternative(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=[[True,False,False],[True,True,False]];b=[[True,True,False],[True,True,False]]
            self.make(tmp,'candidate_model_votes',[a,b],'a & b',phase='votes')
            compact.finalize(tmp,'continuation');meta,ids,flags=compact.read_table(Path(tmp)/'continuation.npz')
            i=next(i for i,r in enumerate(meta['rules']) if r['condition']=='a')
            self.assertEqual(((flags[i]&compact.BITS['sole_blocker'])!=0).tolist(),[True,False])
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp,'candidate_model_votes',[[[True,True,False]],[[True,True,False]]],'a & b',phase='gap_pass')
            self.make(tmp,'candidate_model_votes_gap',[[[True,False,False]]],'a',phase='gap_pass')
            compact.finalize(tmp,'continuation');meta,ids,flags=compact.read_table(Path(tmp)/'continuation.npz')
            i=next(i for i,r in enumerate(meta['rules']) if r['event']=='candidate_model_votes_gap')
            self.assertTrue(flags[i,0]&compact.BITS['sole_blocker'])

    def test_export_order_atomic_failure_resume_and_corrupt_target_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';target=Path(tmp)/'target'
            for name in ['catalogues/a.csv','stages/b.csv','chemistry/c.csv','diagnostics/d.csv','decision_flags/large.npz']:
                path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'field\n123\n')
            (source/'completion.json').write_text(json.dumps(dict(outputs={},recipe={})))
            from execution import publish
            original=publish.copy_verified;order=[]
            def interrupted(a,b):
                order.append(a.relative_to(source).as_posix())
                if a.name=='large.npz':
                    b.with_name('.publishing_'+b.name).write_bytes(b'incomplete transfer')
                    raise OSError('synthetic interrupted transfer')
                return original(a,b)
            with patch.object(publish,'copy_verified',side_effect=interrupted),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(OSError,'synthetic'):publish_run(source,target)
            self.assertEqual(order[0],'catalogues/a.csv')
            self.assertTrue((target/'completion.json').is_file())
            self.assertFalse(json.loads((target/'completion.json').read_text())['publication']['complete'])
            before=(target/'catalogues/a.csv').stat().st_mtime_ns
            with contextlib.redirect_stdout(io.StringIO()):result=publish_run(source,target)
            self.assertGreaterEqual(result['skipped'],4)
            self.assertEqual(before,(target/'catalogues/a.csv').stat().st_mtime_ns)
            (target/'catalogues/a.csv').write_bytes(b'corrupt')
            with contextlib.redirect_stdout(io.StringIO()):publish_run(source,target)
            self.assertEqual((target/'catalogues/a.csv').read_bytes(),(source/'catalogues/a.csv').read_bytes())
            receipt=json.loads((target/'completion.json').read_text())
            self.assertTrue(receipt['publication']['complete'])
            for rel,digest in receipt['outputs'].items():self.assertEqual(frame_cache.sha(target/rel),digest)
            self.assertFalse(list(target.rglob('.publishing_*')))

    def test_g5_export_restores_integer_types_without_changing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'stages').mkdir()
            path=root/'stages/halo02_G5_MID_FILL_FINAL.csv.gz'
            frame=pd.DataFrame({name:np.array([0.,1.,12.]) for name in frame_cache.INTEGER_CATALOGUE_COLUMNS})
            frame['x_kpc']=[60.123456789,70.1,80.2]
            with frame_cache.active(root):frame.to_csv(path,index=False,float_format='%.17g')
            target=root/'standard.csv.gz';frame_cache.publish_frame(path,target)
            parsed=pd.read_csv(target)
            for name in frame_cache.INTEGER_CATALOGUE_COLUMNS:self.assertEqual(parsed[name].dtype,np.int64)
            np.testing.assert_array_equal(parsed[frame_cache.INTEGER_CATALOGUE_COLUMNS[0]],frame[frame_cache.INTEGER_CATALOGUE_COLUMNS[0]])

if __name__=='__main__':unittest.main()
