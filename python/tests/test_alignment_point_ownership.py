from motiogen.evalkit.alignment.point_ownership import deduce, validate_assignment


def rule(body, a, b):
    return {'body': body, 'points': [a, b], 'contradicted_frames': 1, 'first_contradicted_frames': [0]}


def test_only_logically_forced_owners_are_assigned_with_chain_witnesses():
    owners = {'anchor': ['T'], 'a': ['T', 'N'], 'b': ['T', 'N'], 'free': ['T', 'N']}
    inferred = deduce(owners, [rule('T', 'anchor', 'a'), rule('N', 'a', 'b')])
    assert inferred['assignment'] == {'anchor': 'T', 'a': 'N', 'b': 'T'}
    assert inferred['domains']['free'] == ['N', 'T']
    assert inferred['status'] == 'unresolved_declared_owner_domains'
    assert len(inferred['deductions']) == 2


def test_inconsistent_source_geometry_does_not_get_best_candidate():
    inferred = deduce({'anchor': ['T'], 'a': ['T']}, [rule('T', 'anchor', 'a')])
    assert inferred['status'] == 'declared_owner_model_inconsistent'
    assert 'assignment' not in inferred


def test_validation_refutes_without_refitting_or_qualification():
    fixed = {'a': 'T', 'b': 'T'}
    record = {'pairs': [rule('T', 'a', 'b')]}
    check = validate_assignment(fixed, [(record, {'path': 'old.json', 'sha256': 'old'})])
    assert check['status'] == 'refuted'
    assert check['contradicted_pair_hypotheses'] == 1
    assert fixed == {'a': 'T', 'b': 'T'}
    assert not check['sufficient_for_rigid_pose_or_anatomy']
