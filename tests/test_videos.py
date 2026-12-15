"""Real MP4 rendering, full decoding and receipt-based resume."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_videos as videos


class VideoTests(unittest.TestCase):
    def test_component_and_whole_movie_decode_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'sample.csv'
            source.write_text('x_kpc,y_kpc,z_kpc,candidate_id\n'
                              '60,0,0,TEST09_C0001\n61,1,1,TEST09_C0001\n62,2,2,TEST09_C0001\n')
            for kind in ['component', 'whole']:
                output = root/(kind+'.mp4')
                task = dict(kind=kind, halo='09', candidate_id='TEST09_C0001', label='PCA_velocity',
                            source=str(source), source_sha256=videos.sha(source), output=str(output))
                self.assertEqual(videos.render(task)[1], 'rendered and fully decoded')
                self.assertEqual(videos.decode(output, 36 if kind == 'component' else 96)['fps'], 12)
                modified = output.stat().st_mtime_ns
                self.assertEqual(videos.render(task)[1], 'verified, skipped')
                self.assertEqual(output.stat().st_mtime_ns, modified)
            source.write_text(source.read_text()+'63,3,3,TEST09_C0001\n')
            task['output'] = str(root/'changed.mp4')
            with self.assertRaisesRegex(RuntimeError, 'Input changed'):
                videos.render(task)


if __name__ == '__main__':
    unittest.main()
