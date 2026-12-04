"""Preserve original QTM container evidence without inventing field semantics.

The CFB directory is a documented container. QTM's private binary fields are
not decoded by guessing types from plausible values. Printable strings retain
their stream, byte offset and encoding; a setting's name is not its value.
"""
from __future__ import annotations

import hashlib
import io
import re


def literal_strings(raw):
    rows = []
    for match in re.finditer(rb'[\x20-\x7e]{7,}', raw):
        rows.append({'byte_offset': match.start(), 'encoding': 'ascii',
                     'text': match.group().decode('ascii'), 'field_boundary_verified': False})
    for match in re.finditer(rb'(?:[\x20-\x7e]\x00){7,}', raw):
        rows.append({'byte_offset': match.start(), 'encoding': 'utf-16-le',
                     'text': match.group().decode('utf-16-le'), 'field_boundary_verified': False})
    return sorted(rows, key=lambda r: (r['byte_offset'], r['encoding']))


def inspect_container(raw):
    import olefile
    if raw[:8] != bytes.fromhex('d0cf11e0a1b11ae1'):
        raise ValueError('Original QTM is not the registered CFB representation')
    streams = []
    with olefile.OleFileIO(io.BytesIO(raw), raise_defects=olefile.DEFECT_INCORRECT) as container:
        paths = container.listdir()
        names = ['/'.join(p) for p in paths]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate QTM stream identity')
        required = {'QTM File Version', 'Measurement/Info', 'Measurement/Capture',
                    'Measurement/Frames', 'Measurement/Calibration/Data Members',
                    'Measurement/Cameras/Data Members'}
        if not required.issubset(names):
            raise ValueError('Missing registered QTM metadata streams: ' + str(sorted(required-set(names))))
        for parts, name in zip(paths, names):
            data = container.openstream(parts).read()
            metadata = (name in required or name == 'Measurement NBC/Metadata'
                        or name.startswith('Measurement/Cameras/Camera - '))
            streams.append({'name': name, 'bytes': len(data),
                            'sha256': hashlib.sha256(data).hexdigest(),
                            'literal_strings': literal_strings(data) if metadata else [],
                            'private_fields_interpreted': False})
        issues = [(kind.__name__, str(message)) for kind, message in container.parsing_issues]
    references = []
    for stream in streams:
        for token in stream['literal_strings']:
            for match in re.finditer(r'(?<!\d)\d{8}_\d{6}\.qca\b', token['text'], re.I):
                references.append({'filename': match.group(), 'stream': stream['name'],
                                   'literal_evidence': token})
    return {'streams': streams, 'container_issues': issues,
            'calibration_file_references': references,
            'synchronization': 'unqualified_private_fields_not_interpreted',
            'measurement_uncertainty': 'unqualified_no_decoded_calibration_certificate',
            'metadata_names_are_not_active_settings': True,
            'A_qualified': False, 'K_allowed': False}
