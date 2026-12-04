import pytest

from motiogen.evalkit.alignment.mvnx_identity import source_identity


NAME = 'Participant_909_Setup_A_Seq_1_Trial_1.xsens.mvnx'
MEMBER = 'Participant_909/'+NAME


def definition(label='Adrien', actor='909', trial='1'):
    return {'subject': {'label': label, 'originalFilename':
            rf'C:\capture\Participant_{actor}\Participant_{actor}_Setup_A_Seq_1_Trial_{trial}.mvn'}}


def test_registered_display_label_keeps_original_record_identity():
    result = source_identity(definition(), MEMBER, 'andy/909', NAME, ['909', 'Adrien'])
    assert result['actor_id'] == 'andy/909'
    assert result['original_subject_label'] == 'Adrien'
    assert not result['subject_label_is_numeric_actor_id']
    assert not result['anatomical_identity_qualified']


@pytest.mark.parametrize('data,member,labels', [
    (definition(label='unregistered'), MEMBER, ['909', 'Adrien']),
    (definition(label='2193'), MEMBER, ['909', '2193']),
    (definition(actor='2193'), MEMBER, ['909', 'Adrien']),
    (definition(trial='2'), MEMBER, ['909', 'Adrien']),
    (definition(), 'Participant_2193/'+NAME, ['909', 'Adrien']),
])
def test_alias_does_not_hide_wrong_source_actor_or_record(data, member, labels):
    with pytest.raises(ValueError):
        source_identity(data, member, 'andy/909', NAME, labels)


def test_numeric_source_label_still_supported():
    result = source_identity(definition(label='909'), MEMBER, 'andy/909', NAME, ['909'])
    assert result['subject_label_is_numeric_actor_id']
