"""Checks the new file layout without running expensive selection stages."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pipeline


class LayoutTests(unittest.TestCase):
    def test_detection_only_index_does_not_link_nonexistent_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            pipeline.write_index(out,[{'halo':'09','selected':12}])
            page=(out/'RESULTS_INDEX.html').read_text()
            self.assertIn('Selected tracers: 12',page)
            self.assertNotIn('href=',page)

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/halos/Halo_02/phase_space.csv').is_file(), 'input data not downloaded (see data/README.md)')
    def test_csv_inputs_are_local_to_new_project(self):
        for h in pipeline.HALOS:
            paths=pipeline.files(h)
            self.assertEqual(set(paths),{'phase','xyz','parent','mapping'})
            for p in paths.values():
                self.assertTrue(p.is_file(),p)
                self.assertTrue(p.is_relative_to(pipeline.ROOT/'data/halos'))
        self.assertFalse(list((pipeline.ROOT/'data').rglob('*.npz')))
        self.assertFalse(list((pipeline.ROOT/'data').rglob('*.npy')))

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/halos/Halo_09/phase_space.csv').is_file(), 'input data not downloaded (see data/README.md)')
    def test_original_stage_receives_original_filenames_and_separate_configs(self):
        # Stop immediately after staging, before any science command executes.
        class Stopped:
            stdout=['Stage-layout test; numerical work intentionally not started.\n']
            def wait(self): return 1
            def poll(self): return 1
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp)
            with patch.object(pipeline.subprocess,'Popen',return_value=Stopped()) as launch:
                with self.assertRaisesRegex(RuntimeError,'Original upstream stages failed'):
                    pipeline.run_upstream('09',work,None,2)
            staged=work/'stages'
            for name in ['halo09_xyz_R50to300kpc.csv','halo09_R50to300_phase_space.csv',
                         'original_steps.json','settings.json','velocity_v21_settings.json',
                         'g5_locked_config.json','run_velocity_v21.py','g5_multiscale_original.py']:
                self.assertTrue((staged/name).is_file(),name)
            self.assertFalse(list(staged.glob('*FINAL*')))
            command=launch.call_args.args[0]
            self.assertEqual(Path(command[2]),staged/'run_velocity_v21.py')
            self.assertNotIn('PCA_PLUS_VELOCITY_11_HALOS_20261026',' '.join(command))


if __name__=='__main__':
    unittest.main()
