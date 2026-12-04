"""Resolve dataset record identity without treating a display label as an ID."""
from pathlib import PurePosixPath, PureWindowsPath
import re


def source_identity(definition, member, actor_id, expected_name, allowed_labels):
    match = re.fullmatch(r'andy/(\d+)', actor_id)
    if match is None:
        raise ValueError('Explicit Andy source actor ID required')
    number = match[1]
    path = PurePosixPath(member)
    if (path.parts != ('Participant_'+number, expected_name)
            or not expected_name.startswith('Participant_'+number+'_')
            or not expected_name.endswith('.xsens.mvnx')):
        raise ValueError('Original native member disagrees with frozen actor/record identity')
    subject = definition['subject']
    original = PureWindowsPath(subject.get('originalFilename', ''))
    if (original.parent.name != 'Participant_'+number
            or original.name != expected_name.removesuffix('.xsens.mvnx')+'.mvn'):
        raise ValueError('Original acquisition filename disagrees with native member identity')
    label = subject.get('label')
    if label not in allowed_labels:
        raise ValueError('Original subject display label was not registered for this source actor')
    if isinstance(label, str) and label.isdecimal() and label != number:
        raise ValueError('Conflicting numeric subject identity cannot be accepted as a display alias')
    return {'actor_id': actor_id, 'native_member': member,
            'original_filename': subject['originalFilename'], 'original_subject_label': label,
            'subject_label_is_numeric_actor_id': label == number,
            'rule': 'Frozen dataset roster, participant archive/member and original acquisition filename agree; preserve registered display label',
            'anatomical_identity_qualified': False}
