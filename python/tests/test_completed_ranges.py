import hashlib
import io
import json
import sys
from pathlib import Path
import zipfile
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.completed_ranges import CompletedRanges, MissingSourceRange


def chunks(folder, data, chunk=83):
    (folder/'manifest.json').write_text(json.dumps({'url':'https://zenodo.org/source',
        'expected_size':len(data),'chunk_bytes':chunk}))
    paths=[]
    for a in range(0,len(data),chunk):
        part=data[a:a+chunk];b=a+len(part)-1
        p=folder/f'{a:012d}-{b:012d}.bin';p.write_bytes(part);paths.append(p)
        p.with_suffix('.json').write_text(json.dumps({'start':a,'end':b,'size':len(part),
            'sha256':hashlib.sha256(part).hexdigest()}))
    return paths


def test_real_zip_reads_across_verified_chunks(tmp_path):
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('actor/motion.mvnx',b'original source'*20)
    data=f.getvalue();chunks(tmp_path,data)
    with CompletedRanges(tmp_path,expected_size=len(data),expected_url='https://zenodo.org/source') as view:
        with zipfile.ZipFile(view) as z:
            assert z.read('actor/motion.mvnx')==b'original source'*20


def test_missing_and_corrupt_chunks_are_not_silently_filled(tmp_path):
    data=bytes(range(200));paths=chunks(tmp_path,data)
    view=CompletedRanges(tmp_path,expected_size=len(data),expected_url='https://zenodo.org/source')
    paths[1].unlink()
    with pytest.raises(MissingSourceRange):view.read(200)
    assert view.tell()==0
    paths[0].write_bytes(b'x'*83)
    with pytest.raises(ValueError,match='identity changed'):view.read(20)
