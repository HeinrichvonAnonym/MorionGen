"""Seek only through complete, content-verified range chunks; never zero-fill."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path


class MissingSourceRange(OSError):
    pass


class CompletedRanges(io.RawIOBase):
    def __init__(self, folder, *, expected_size, expected_url):
        super().__init__()
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder/'manifest.json').read_text())
        if self.manifest['expected_size'] != expected_size or self.manifest['url'] != expected_url:
            raise ValueError('Range chunks belong to a different original archive')
        self.size, self.chunk = expected_size, self.manifest['chunk_bytes']
        self.position = 0
        self.verified = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        value = offset if whence == 0 else self.position+offset if whence == 1 else self.size+offset if whence == 2 else -1
        if value < 0:
            raise ValueError('Invalid source seek')
        self.position = value
        return value

    def _paths(self, start):
        start = start//self.chunk*self.chunk
        end = min(start+self.chunk, self.size)-1
        path = self.folder/f'{start:012d}-{end:012d}.bin'
        return start, end, path, path.with_suffix('.json')

    def available(self, start, count):
        if start < 0 or count < 0 or start+count > self.size:
            return False
        if count == 0:
            return True
        for a in range(start//self.chunk*self.chunk, start+count, self.chunk):
            _, _, path, receipt = self._paths(a)
            if not path.is_file() or not receipt.is_file():
                return False
        return True

    def _verified_path(self, start):
        a, b, path, receipt = self._paths(start)
        if not path.is_file() or not receipt.is_file():
            raise MissingSourceRange(f'Original bytes {a}..{b} are not complete')
        st, rt = path.stat(), receipt.stat()
        version = (st.st_size, st.st_mtime_ns, rt.st_size, rt.st_mtime_ns)
        if self.verified.get(a, (None,))[0] != version:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            record = json.loads(receipt.read_text())
            if st.st_size != b-a+1 or record != {'start': a, 'end': b, 'size': b-a+1, 'sha256': digest}:
                raise ValueError('Completed original byte-range identity changed')
            self.verified[a] = (version, dict(record, path=str(path)))
        return a, b, path

    def read(self, size=-1):
        if self.position >= self.size:
            return b''
        count = self.size-self.position if size is None or size < 0 else min(size, self.size-self.position)
        if not self.available(self.position, count):
            raise MissingSourceRange('Requested original bytes are not complete; no zero-filled archive')
        result = []
        while count:
            a, b, path = self._verified_path(self.position)
            n = min(count, b-self.position+1)
            with path.open('rb') as stream:
                stream.seek(self.position-a)
                part = stream.read(n)
            if len(part) != n:
                raise ValueError('Verified source chunk changed during read')
            result.append(part)
            self.position += n
            count -= n
        return b''.join(result)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def used_sources(self):
        return [v[1] for _, v in sorted(self.verified.items())]
