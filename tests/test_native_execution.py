"""Synthetic publication, telemetry and launcher checks, without halo selection."""
from pathlib import Path
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from execution import frame_cache
from execution.publish import compact_and_publish_halo
from execution.resource_monitor import start_monitor,finish_monitor


class NativeExecutionTests(unittest.TestCase):
    def test_resource_limit_also_covers_preimported_continuation_tree(self):
        sys.path.insert(0,str(ROOT/'src/science/continuation'))
        import curvature_completion as core
        import scipy.spatial as spatial
        from execution.adapters import resources
        original=core.cKDTree
        with resources(limit=lambda:2):
            self.assertIs(core.cKDTree,spatial.cKDTree)
            self.assertIsNot(core.cKDTree,original)
        self.assertIs(core.cKDTree,original)

    def test_compact_published_halo_is_portable_and_resume_hashes_hold(self):
        base=Path.home()/'.cache/velpca';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='publication_test_',dir=base) as tmp:
            root=Path(tmp);source=root/'native/Halo_02';target=root/'published/Halo_02'
            (source/'stages').mkdir(parents=True)
            frame=pd.DataFrame(dict(phase_row_index=[0,2],x=[60.12345678901234,70.2]))
            with frame_cache.active(source):frame.to_csv(source/'stages/data.csv.gz',index=False,float_format='%.17g')
            (source/'completion.json').write_text(json.dumps(dict(outputs={},recipe=dict(example=True))))
            compact_and_publish_halo(source,target)
            self.assertFalse((source/'stages/.frames').exists())
            for folder in [source,target]:
                self.assertIsNone(frame_cache.proxy(folder/'stages/data.csv.gz'))
                self.assertEqual(len(pd.read_csv(folder/'stages/data.csv.gz')),2)
                receipt=json.loads((folder/'completion.json').read_text())
                for rel,digest in receipt['outputs'].items():self.assertEqual(frame_cache.sha(folder/rel),digest)
            self.assertFalse(source.with_name('.retired_Halo_02').exists())
            self.assertFalse(source.with_name('.portable_Halo_02').exists())

    def test_sampler_measures_a_synthetic_process_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'profile.json'
            process=subprocess.Popen([sys.executable,'-c','import time; memory=bytearray(32*1024**2); time.sleep(1.2)'])
            monitor=start_monitor(process.pid,path);process.wait()
            result=finish_monitor(monitor,path)
            self.assertGreaterEqual(result['samples'],1)
            self.assertGreater(result['peak_ram_bytes'],25*1024**2)
            self.assertIn('sampled process-tree',result['peak_ram_method'])

if __name__=='__main__':unittest.main()
