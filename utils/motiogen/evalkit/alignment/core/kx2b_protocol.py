"""Identity/IO adapters only; every adapted numerical code object stays frozen."""
from types import FunctionType
ACTORS=('han/s003','han/s005','han/s007')
def scoped(function, replacements):
    allowed={
        'freeze_readout':{'ACTORS'},
        '__init__':{'HanAccess','require_actor'},
        'build_rig':{'require_actor'},
        'execute':{'require_development','load_capability'},
        'evaluate':{'DEV_ACTORS'},
    }
    if set(replacements)!=allowed.get(function.__name__):raise PermissionError('unregistered_adapter')
    if 'ACTORS' in replacements and tuple(replacements['ACTORS'])!=ACTORS:raise PermissionError('Track_B_only')
    if 'DEV_ACTORS' in replacements and tuple(replacements['DEV_ACTORS'])!=ACTORS:raise PermissionError('Track_B_only')
    result=FunctionType(function.__code__,dict(function.__globals__,**replacements),function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=function.__kwdefaults__
    assert result.__code__ is function.__code__
    return result
