"""Development partition checks inspect registration metadata only, never motion."""
from ._io import read

PILOT_ACTORS = ('bvh/AirplaneRiveting/S01', 'andy/2274')


def official_partition(split, source_id, actor_id):
    if source_id == 'andy_optical' and actor_id.startswith('andy/'):
        subject = actor_id.split('/')[1]
        if subject in split['andy']['development_subjects']:
            return 'development'
        if subject in split['andy']['final_holdout_subjects']:
            return 'heldout_test'
    if source_id == 'collaborate_bvh' and actor_id.startswith('bvh/'):
        subset = actor_id.split('/')[1]
        if subset in split['collaborate']['development_subsets']:
            return 'development'
        if subset in split['collaborate']['final_holdout_subsets']:
            return 'heldout_test'
    raise ValueError('Actor has no official partition')


def validate_partitions(contract):
    policy = contract['partition_policy']; split = read(policy['official_split'])
    if (policy['phase'] != 'development' or policy['heldout_access'] != 'sealed'
            or policy['final_unseal_protocol'] is not None
            or policy['pilot_actors'] != list(PILOT_ACTORS)):
        raise ValueError('Development seal cannot be disabled by a caller flag')
    rows = contract['allowlist']
    for row in rows:
        if row['partition'] != official_partition(split, row['source_id'], row['actor_id']):
            raise ValueError('Official actor partition changed')
    counts = {p: sum(r['partition'] == p for r in rows) for p in ('development', 'heldout_test')}
    if counts != {'development': 16, 'heldout_test': 9}:
        raise ValueError('Frozen 16/9 admitted-actor denominator changed')
    registry = read(contract['target_registry'])
    expected = {(r['source_id'], r['actor_id'], r['partition']) for r in rows}
    actual = {(r['source_id'], r['actor_id'], r['partition']) for r in registry['actors']}
    if actual != expected or len(registry['actors']) != 25:
        raise ValueError('Target registry must enumerate all 25 partitioned actors')
    for row in registry['actors']:
        if row['partition'] == 'heldout_test' and row.get('receipt') is not None:
            raise ValueError('Held-out target must remain sealed during development')
    return counts


def partition_of(contract, source_id, actor_id):
    row = next((r for r in contract['allowlist'] if (r['source_id'], r['actor_id']) == (source_id, actor_id)), None)
    return row['partition'] if row else None
