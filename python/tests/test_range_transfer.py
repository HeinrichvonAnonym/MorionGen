import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from motiogen import range_transfer as transfer


class Response:
    def __init__(self, content, start, end, *, malformed=False):
        self.body = content[start:end + 1]
        self.status_code = 200 if malformed else 206
        self.headers = {'Content-Range': f'bytes {start}-{end}/{len(content)}', 'Content-Length': str(len(self.body))}

    def __enter__(self): return self
    def __exit__(self, *_): pass
    def iter_content(self, _):
        yield self.body[:2]
        yield self.body[2:]


def response_factory(content, malformed=False):
    calls = []
    def get(_, url, headers):
        a, b = map(int, headers['Range'].split('=')[1].split('-'))
        calls.append((a, b))
        return Response(content, a, b, malformed=malformed)
    return calls, get


class RangeTransferTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, value in [('policy', lambda: {'disk_reserve_gib': 0}),
                            ('validate_asset_host', lambda _: None)]:
            context = patch.object(transfer, name, value)
            context.start()
            self.addCleanup(context.stop)
        context = patch.object(transfer.time, 'sleep', lambda _: None)
        context.start()
        self.addCleanup(context.stop)

    def test_parallel_assembly_and_content_bound_resume(self):
        content = bytes(range(137))
        calls, get = response_factory(content)
        target = self.folder / 'source.zip'
        args = dict(chunk_bytes=17, workers=3, progress_path=self.folder / 'progress.json')
        with patch.object(transfer, '_get', get):
            transfer.proxy_ranges('https://zenodo.org/file', target, len(content), **args)
            self.assertEqual(target.read_bytes(), content)
            self.assertEqual(len(calls), 9)
            target.unlink()
            calls.clear()
            transfer.proxy_ranges('https://zenodo.org/file', target, len(content), **args)
            self.assertTrue(not calls and target.read_bytes() == content)
            target.unlink()
            next(target.with_name('source.zip.ranges').glob('*.bin')).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'identity changed'):
                transfer.proxy_ranges('https://zenodo.org/file', target, len(content), **args)

    def test_full_response_cannot_be_appended_as_range(self):
        _, get = response_factory(b'original', malformed=True)
        target = self.folder / 'source.zip'
        with patch.object(transfer, '_get', get):
            with self.assertRaisesRegex(RuntimeError, 'Content-Range'):
                transfer.proxy_ranges('https://zenodo.org/file', target, 8, chunk_bytes=8,
                                      workers=1, progress_path=self.folder / 'progress.json')
        self.assertFalse(target.exists())
        errors = list(target.with_name('source.zip.ranges').glob('*_error.json'))
        self.assertEqual(len(errors), 3)

    def test_transient_bad_range_keeps_evidence_and_retries(self):
        content = b'original source'
        calls = []
        def get(_, url, headers):
            calls.append(headers['Range'])
            response = Response(content, 0, len(content)-1, malformed=len(calls)==1)
            response.headers['Retry-After'] = '60'
            return response
        waits = []
        target = self.folder/'source.zip'
        with patch.object(transfer, '_get', get), patch.object(transfer.time, 'sleep', waits.append):
            transfer.proxy_ranges('https://zenodo.org/file', target, len(content), chunk_bytes=30,
                                  workers=1, progress_path=self.folder/'progress.json')
        self.assertEqual(target.read_bytes(), content)
        self.assertEqual(waits, [60])
        self.assertEqual(len(calls), 2)
