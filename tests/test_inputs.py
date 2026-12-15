"""Input-integrity tests for the CSV-only route; no production science run."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pipeline as runner


class CsvIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.paths = {n:self.root/(n+'.csv' if n != 'mapping' else 'mapping.json') for n in ['phase','xyz','parent','mapping']}
        self.parent = pd.DataFrame(dict(sat_id=[0,1,2], part_id=[7,8,9], sat_file=['sat0000.ebf','sat0001.ebf','sat0002.ebf'],
                                        x=[110.,120.,130.], y=[1.,2.,3.], z=[3.,4.,5.], r=[110.05,120.09,130.13],
                                        feh=[-2.,-1.5,-1.], alpha_fe=[.3,.2,.1]))
        self.phase = pd.DataFrame(dict(x_kpc=[130.,110.],y_kpc=[3.,1.],z_kpc=[5.,3.],
                                       vx_kms=[10.,20.],vy_kms=[30.,40.],vz_kms=[50.,60.]))
        self.paths['mapping'].write_text(json.dumps({'sources':[{'satellite_file_number':i,'progenitor_id':100+i} for i in range(3)]}))
        self.write()
        self.patch = patch.object(runner,'files',return_value=self.paths)
        self.patch.start()

    def write(self):
        self.parent.to_csv(self.paths['parent'],index=False)
        self.phase.to_csv(self.paths['phase'],index=False)
        self.phase[runner.XYZ].set_axis(['x','y','z'],axis=1).to_csv(self.paths['xyz'],index=False)

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_six_column_csv_joins_reordered_parent_without_saved_arrays(self):
        with patch.object(np,'load',side_effect=AssertionError('Saved arrays must not be loaded')):
            phase=runner.read_phase('09')
            parent,pid,loc,_=runner.parent_metadata('09',phase)
        np.testing.assert_array_equal(loc,[2,0])
        np.testing.assert_array_equal(pid[loc],[102,100])
        np.testing.assert_array_equal(parent.iloc[loc].part_id,[9,7])

    def test_ambiguous_coordinates_require_source_keys(self):
        self.parent.loc[1,['x','y','z']]=[110.,1.,3.]
        self.write()
        with self.assertRaisesRegex(ValueError,'unique exact float32'):
            runner.parent_metadata('09',runner.read_phase('09'))

    def test_source_keys_resolve_coordinate_collision(self):
        self.parent.loc[1,['x','y','z']]=[110.,1.,3.]
        self.phase['satellite_file_number']=[2,0]
        self.phase['source_particle_row']=[9,7]
        self.write()
        _,_,loc,_=runner.parent_metadata('09',runner.read_phase('09'))
        np.testing.assert_array_equal(loc,[2,0])

    def test_wrong_source_key_is_rejected_even_if_it_exists(self):
        self.phase['satellite_file_number']=[0,2]
        self.phase['source_particle_row']=[7,9]
        self.write()
        with self.assertRaisesRegex(ValueError,'coordinate join failed'):
            runner.parent_metadata('09',runner.read_phase('09'))

    def test_xyz_reordering_is_rejected(self):
        self.phase[runner.XYZ].iloc[::-1].set_axis(['x','y','z'],axis=1).to_csv(self.paths['xyz'],index=False)
        with self.assertRaisesRegex(ValueError,'row order'):
            runner.read_phase('09')

    def test_nonfinite_velocity_is_rejected(self):
        self.phase.loc[0,'vx_kms']=np.nan
        self.write()
        with self.assertRaisesRegex(ValueError,'finite'):
            runner.read_phase('09')


if __name__=='__main__':
    unittest.main()
