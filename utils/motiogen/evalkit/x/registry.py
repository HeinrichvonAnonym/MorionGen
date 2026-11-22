"""The complete pre-scoring development grid and structural simplicity order."""
from .common import protocol


def grid():
    method=protocol()['method'];rows=[]
    for complexity,family in enumerate(method['candidates']):
        for weight in ([0.] if family=='legacy' else method['prior_weight_grid']):
            rows.append(dict(id=family if family=='legacy' else family+'@'+format(weight,'g'),
                             family=family,weight=float(weight),complexity=complexity))
    return rows


def validate(candidates):
    registered={r['id']:r for r in grid()}
    if len(candidates)!=len(registered) or {c['id'] for c in candidates}!=set(registered):
        raise ValueError('Selection must retain the complete registered 13-configuration grid, including failed runs')
    for c in candidates:
        expected=registered[c['id']]
        if c.get('family')!=expected['family'] or c.get('weight')!=expected['weight']:
            raise ValueError('Candidate identity/weight differs from the pre-scoring registry')
    return registered
