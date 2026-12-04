from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from motiogen.evalkit.alignment.artifacts import write_new
from motiogen.evalkit.alignment.dashboard import EvidenceReader
from motiogen.evalkit.alignment.live_jobs import pipeline_job


class LiveJobTests(unittest.TestCase):
    def test_output_counts_do_not_prove_completion_or_hide_interruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); reader = EvidenceReader(root)
            spec = {'title': 'pipeline', 'phases': [
                {'title': 'decode', 'receipt': 'receipt.json', 'receipt_rows': 'rows',
                 'output_directory': 'decoded', 'output_glob': '*.npz', 'total': 1, 'unit': 'files'}]}
            (root/'decoded').mkdir(); (root/'decoded/a.npz').write_bytes(b'partial')
            row = pipeline_job(reader, spec, running=True)
            self.assertEqual(row['completed'], 1); self.assertEqual(row['state'], 'running')
            self.assertEqual(pipeline_job(reader, spec, running=False)['state'], 'interrupted')
            write_new(root/'receipt.json', {'rows': [1]})
            row = pipeline_job(reader, spec, running=False)
            self.assertEqual(row['state'], 'completed'); self.assertFalse(row['A_qualified'])

    def test_wrong_denominator_and_external_progress_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); reader = EvidenceReader(root)
            phase = {'title': 'decode', 'receipt': 'receipt.json', 'receipt_rows': 'rows',
                     'output_directory': 'decoded', 'output_glob': '*.npz', 'total': 2, 'unit': 'files'}
            spec = {'title': 'pipeline', 'phases': [phase]}
            write_new(root/'receipt.json', {'rows': [1]})
            with self.assertRaises(ValueError): pipeline_job(reader, spec, running=True)
            phase['receipt'] = '/etc/passwd'
            with self.assertRaises(ValueError): pipeline_job(reader, spec, running=True)


if __name__ == '__main__': unittest.main()
