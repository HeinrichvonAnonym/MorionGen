import pytest
from motiogen.evalkit.alignment.qtm_evidence import literal_strings, inspect_container


def test_literal_evidence_preserves_offsets_and_does_not_activate_named_settings():
    first = b'\x00\xffCalibration carried out: 2018-06-19 13:19:18\x00'
    text = 'SMPTE enabled; 20180619_131918.qca'
    raw = first + text.encode('utf-16-le') + b'\x00\x00'
    rows = literal_strings(raw)
    # Adjacent ASCII + UTF16 can form an overlapping printable run. Do not
    # pretend a run proves the private format's field boundaries.
    assert rows[0]['text'] == first[2:-1].decode()
    assert rows[1]['text'] == '8'+text
    for row in rows:
        encoded = row['text'].encode(row['encoding']); start = row['byte_offset']
        assert raw[start:start+len(encoded)] == encoded
        assert row['field_boundary_verified'] is False
        assert set(row) == {'byte_offset', 'encoding', 'text', 'field_boundary_verified'}


def test_noncontainer_cannot_masquerade_as_original_calibration_evidence():
    with pytest.raises(ValueError, match='CFB'):
        inspect_container(b'SMPTE enabled; calibration passed')
