"""Live 12-process recording on every Halo 07 row; no detection is executed."""
from pathlib import Path
import contextlib
import hashlib
import io
import json
import math
import multiprocessing
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from execution import compact_trace as compact,decision_trace as trace

_FOLDER=None


def stress_init(folder,barrier):
    global _FOLDER
    _FOLDER=folder
    trace.configure(folder,'07')
    barrier.wait(timeout=60)


def stress_links(ids):
    columns=np.arange(49,dtype=np.int64)
    values=ids[:,None].astype(np.int64)*2654435761+columns*97
    return [((values>>shift)&1).astype(bool) for shift in [0,3,7,11,17,23]]


def stress_batch(task):
    start,x=task;ids=np.arange(start,start+len(x),dtype=np.int32)
    finite=np.isfinite(x);positive=x>=0
    for name,condition in [('stress_fold_A',positive),('stress_fold_B',~positive),('stress_scale',ids%3!=0)]:
        trace.record('velocity_fit',name,identity=dict(phase='stress',phase_row_id=ids),
                     meta=dict(expression='a & b',conditions=[dict(key='condition_0',expression='a'),dict(key='condition_1',expression='b')]),
                     condition_0=finite,condition_1=condition,outcome=finite&condition)
    flags=stress_links(ids)
    trace.record('velocity_fit','stress_links',identity=dict(phase='stress',phase_row_id=ids),
                 meta=dict(expression=' & '.join('abcdef'),conditions=[dict(key='condition_'+str(i),expression=s) for i,s in enumerate('abcdef')]),
                 **{'condition_'+str(i):v for i,v in enumerate(flags)},outcome=np.logical_and.reduce(flags))
    connection=compact.journal(_FOLDER)
    path=connection.execute('PRAGMA database_list').fetchone()[2]
    return os.getpid(),path,id(connection)


class JournalShardTests(unittest.TestCase):
    def test_connection_is_reused_and_wal_is_set_only_on_creation(self):
        statements=[];connect=sqlite3.connect
        class Counted(sqlite3.Connection):
            def execute(self,sql,*args,**kwargs):
                if 'journal_mode=WAL' in sql:statements.append(sql)
                return super().execute(sql,*args,**kwargs)
        def counted(*args,**kwargs):return connect(*args,**dict(kwargs,factory=Counted))
        with tempfile.TemporaryDirectory() as folder,patch.object(compact.sqlite3,'connect',side_effect=counted) as opened:
            a=compact.journal(folder);self.assertIs(a,compact.journal(folder))
            for i in range(20):
                meta,data=compact.payload('cleanup','reuse',dict(row_id=np.array([i])),{},dict(outcome=np.array([True])))
                compact.put(folder,meta,data)
            self.assertEqual(opened.call_count,1);self.assertEqual(len(statements),1)
            compact.close_journals(folder);compact.journal(folder)
            self.assertEqual(opened.call_count,2);self.assertEqual(len(statements),1)
            compact.close_journals(folder)

    def test_legacy_and_new_shards_merge_with_newest_logical_record_winning(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)/'.chunks';directory.mkdir()
            path=directory/'compact.sqlite3'
            meta,data=compact.payload('cleanup','example',dict(row_id=np.array([2])),{},dict(outcome=np.array([True])))
            buffer=io.BytesIO();np.savez_compressed(buffer,**data)
            with sqlite3.connect(path) as legacy:
                legacy.execute('CREATE TABLE records (key TEXT PRIMARY KEY, stage TEXT, meta TEXT, data BLOB)')
                legacy.executemany('INSERT INTO records VALUES (?,?,?,?)',[(key,'cleanup',json.dumps(meta),buffer.getvalue()) for key in ['same','legacy_only']])
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            _,replacement=compact.payload('cleanup','example',dict(row_id=np.array([2])),{},dict(outcome=np.array([False])))
            compact.put(folder,meta,replacement,key='same')
            rows=list(compact.records(folder,'cleanup'))
            self.assertEqual(len(rows),2)
            self.assertEqual(sorted(bool(d['outcome'][0]) for m,d in rows),[False,True])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)
            compact.close_journals(folder)

    def test_recording_and_finalization_failures_name_recording_as_the_cause(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'VELPCA_RECORD_DECISIONS':'1'}):
            trace.configure(folder,'07');errors=io.StringIO()
            with patch.object(compact,'put',side_effect=sqlite3.OperationalError('injected recording failure')),contextlib.redirect_stderr(errors):
                with self.assertRaisesRegex(trace.DecisionRecordingError,'DECISION RECORDING FAILED.*Halo 07.*velocity_fit.*fold_validation'):
                    trace.record('velocity_fit','fold_validation',outcome=True)
            self.assertIn('Run stopped because recording failed',errors.getvalue())
            with patch.object(compact,'finalize',side_effect=OSError('injected merge failure')),contextlib.redirect_stderr(errors):
                with self.assertRaisesRegex(trace.DecisionRecordingError,'stage=velocity_fit; event=finalize'):trace.finalize(folder)
            self.assertTrue(trace.enabled())

    def test_interrupted_recipe_migrates_execution_only_and_retains_checkpoints(self):
        from execution.resume import prepare_completed,prepare_incomplete,verified_completed
        with tempfile.TemporaryDirectory() as tmp:
            native=Path(tmp)/'native';desired=Path(tmp)/'desired'
            for project in [native,desired]:
                (project/'src/execution').mkdir(parents=True)
                (project/'src/pipeline.py').write_text('def select():\n return 42\n')
                (project/'phase.csv').write_text('x\n60\n')
                (project/'src/execution/writer.py').write_text('VERSION=1\n')
            (desired/'src/execution/writer.py').write_text('VERSION=2\n')
            sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            recipe=dict(files={k:dict(path=p,sha256=sha(native/p)) for k,p in [('runner','src/pipeline.py'),('phase','phase.csv'),('src/execution/writer.py','src/execution/writer.py')]})
            completed={}
            for h in ['02','05','07']:
                work=native/f'results/run_001/Halo_{h}';work.mkdir(parents=True)
                (work/'recipe.json').write_text(json.dumps(recipe))
                (work/'science_checkpoint.npz').write_bytes(b'unchanged-science-checkpoint')
                if h!='07':
                    receipt=dict(recipe=recipe,outputs={'science_checkpoint.npz':sha(work/'science_checkpoint.npz')})
                    (work/'completion.json').write_text(json.dumps(receipt));completed[h]=(work/'completion.json').read_bytes()
            self.assertEqual(prepare_completed(native,desired,dry_run=True),['Halo_02','Halo_05'])
            self.assertEqual(prepare_incomplete(native,desired,dry_run=True),['Halo_07'])
            for h,before in completed.items():self.assertEqual((native/f'results/run_001/Halo_{h}/completion.json').read_bytes(),before)
            self.assertEqual(prepare_incomplete(native,desired),['Halo_07'])
            work=native/'results/run_001/Halo_07'
            updated=json.loads((work/'recipe.json').read_text())
            self.assertEqual(updated['files']['phase'],recipe['files']['phase'])
            self.assertNotEqual(updated['files']['src/execution/writer.py'],recipe['files']['src/execution/writer.py'])
            self.assertEqual(json.loads((work/'recipe_before_recording_fix.json').read_text()),recipe)
            self.assertEqual((work/'science_checkpoint.npz').read_bytes(),b'unchanged-science-checkpoint')
            prepare_completed(native,desired)
            for h in ['02','05']:
                work=native/f'results/run_001/Halo_{h}';receipt=json.loads((work/'completion.json').read_text())
                self.assertTrue(verified_completed(work,receipt['resume_recipe']))
            (desired/'phase.csv').write_text('x\n70\n')
            with self.assertRaisesRegex(ValueError,'Scientific input/config/source changed'):prepare_incomplete(native,desired)

    @unittest.skip('needs a developer-only working copy of the Halo 07 input')
    def test_12_workers_record_all_real_halo07_rows_and_finalize_exact_flags(self):
        if 'fork' not in multiprocessing.get_all_start_methods():self.skipTest('This live WSL recording test requires fork')
        native=Path.home()/'.cache/velpca'/ROOT.name/'working_project/data/halos/Halo_07/phase_space.csv'
        source=native if native.is_file() else ROOT/'data/halos/Halo_07/phase_space.csv'
        frame=pd.read_csv(source,usecols=lambda c:c.lstrip('# ').strip()=='x_kpc')
        x=frame.to_numpy().ravel();n=len(x)
        expected=json.loads((ROOT/'config/execution.json').read_text())['shell_rows']['07']
        self.assertEqual(n,expected);self.assertGreater(n,700000)
        context=multiprocessing.get_context('fork');batch=1200;started=time.monotonic()
        with tempfile.TemporaryDirectory(prefix='velpca_shard_stress_') as folder,patch.dict(os.environ,{'VELPCA_RECORD_DECISIONS':'1'}):
            # A live parent connection before forking must not be inherited.
            trace.configure(folder,'07');trace.record('velocity_fit','parent_record',identity=dict(row_id=np.array([0])),outcome=np.array([True]))
            parent_path=compact.journal(folder).execute('PRAGMA database_list').fetchone()[2]
            with ProcessPoolExecutor(max_workers=12,mp_context=context,initializer=stress_init,initargs=(folder,context.Barrier(12))) as pool:
                reports=list(pool.map(stress_batch,((start,x[start:start+batch]) for start in range(0,n,batch))))
            owners={}
            for pid,path,connection in reports:owners.setdefault(pid,set()).add((path,connection))
            self.assertEqual(len(owners),12)
            for pid,owned in owners.items():
                self.assertEqual(len(owned),1)
                path,_=next(iter(owned));self.assertIn('compact-'+str(pid)+'-',path);self.assertNotEqual(path,parent_path)
            shard_count=len(compact.journal_paths(folder));self.assertEqual(shard_count,13)
            stored=0
            for meta,data in compact.records(folder,'velocity_fit'):
                stored+=1
                if meta['event']=='stress_links':
                    for i,expected in enumerate(stress_links(data['id_phase_row_id'])):
                        np.testing.assert_array_equal(data['condition_'+str(i)],expected)
            self.assertEqual(stored,4*math.ceil(n/batch)+1)
            compact.finalize(folder,'velocity_fit')
            schema,ids,flags=compact.read_table(Path(folder)/'velocity_fit.npz')
            self.assertEqual(len(ids),n)
            rule=next(i for i,r in enumerate(schema['rules']) if r['event']=='stress_fold_A' and r['condition']=='b')
            np.testing.assert_array_equal((flags[rule]&compact.BITS['passed_any'])!=0,x>=0)
            self.assertTrue(((flags[rule]&compact.BITS['evaluated'])!=0).all())
            compact.close_journals(folder)
        report=dict(halo='07',real_input_rows=n,batch_rows=batch,parallel_workers=len(owners),private_shards=shard_count,
                    merged_records=stored,seconds=time.monotonic()-started,exact_flags_verified=True,detection_executed=False)
        (ROOT/'verification/part_cd_20261104/journal_12_worker_stress.json').write_text(json.dumps(report,indent=2)+'\n')
        print('\nRecording stress result: '+json.dumps(report),flush=True)

if __name__=='__main__':unittest.main()
