"""Exact parser-mode preservation and portable standard-file publication."""
from pathlib import Path
import io
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from execution import frame_cache
from execution.publish import publish_run

class NativeFrameTests(unittest.TestCase):
    def test_csv_default_round_trip_modes_and_dtypes_are_exact(self):
        frame=pd.DataFrame(dict(x=np.array([.1,np.pi,123.12345678912345,np.nan]),
                                small=np.array([1/3,.78,1e-10,np.nan],np.float32),
                                row=np.array([1,2,3,4],np.int64),flag=[True,False,True,False],
                                label=pd.Series(['stream_1D','cluster_3D',None,''],dtype='str')))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'stages';folder.mkdir()
            real=folder/'reference.csv';frame_cache._WRITE(frame,real,index=False)
            expected_default=frame_cache._READ(real)
            expected_round=frame_cache._READ(real,float_precision='round_trip')
            with frame_cache.active(root):
                proxy=folder/'native.csv';frame.to_csv(proxy,index=False)
                self.assertIsNotNone(frame_cache.proxy(proxy))
                assert_frame_equal(pd.read_csv(proxy),expected_default,check_exact=True)
                assert_frame_equal(pd.read_csv(proxy,float_precision='round_trip'),expected_round,check_exact=True)
                assert_frame_equal(pd.read_csv(proxy),expected_default,check_exact=True)
                assert_frame_equal(pd.read_csv(proxy,usecols=['x','row']),expected_default[['x','row']],check_exact=True)
                published=root/'published.csv';frame_cache.publish_frame(proxy,published)
                self.assertEqual(published.read_bytes(),real.read_bytes())

    def test_publication_replaces_proxies_and_certifies_standard_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'native';target=root/'published'
            (source/'stages').mkdir(parents=True)
            frame=pd.DataFrame(dict(phase_row_index=[0,2],x=[60.1,70.2]))
            with frame_cache.active(source):frame.to_csv(source/'stages/data.csv.gz',index=False)
            old=frame_cache.sha(source/'stages/data.csv.gz')
            (source/'report.json').write_text(json.dumps(dict(input_sha256=old)))
            (source/'completion.json').write_text(json.dumps(dict(outputs={'stages/data.csv.gz':old},recipe={})))
            publish_run(source,target)
            self.assertIsNone(frame_cache.proxy(target/'stages/data.csv.gz'))
            assert_frame_equal(pd.read_csv(target/'stages/data.csv.gz'),frame)
            receipt=json.loads((target/'completion.json').read_text())
            for relative,digest in receipt['outputs'].items():self.assertEqual(frame_cache.sha(target/relative),digest)
            self.assertEqual(json.loads((target/'report.json').read_text())['input_sha256'],frame_cache.sha(target/'stages/data.csv.gz'))

if __name__=='__main__':unittest.main()
