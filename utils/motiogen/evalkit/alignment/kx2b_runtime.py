"""Relocate frozen IO bindings without changing scientific function bytecode."""
from types import FunctionType
from . import kx2b_access as access
from .s9_load_access import FLAGS

FORCE=access.OUT/'force'
DYNAMICS=access.OUT/'dynamics'

def actor_sid(actor):
    access.require_actor(actor)
    return actor.split('/')[1]

def bind_io(function,out,**roots):
    allowed={
        ('s8_core1_models','derive_actor'),
        ('s8_core1_audit','template'),('s8_core1_audit','audit_record'),
        ('s8_core2a_native','run'),
        ('s8_core2a_summary','defect_table'),
    }
    if (function.__module__.rsplit('.',1)[-1],function.__name__) not in allowed:raise PermissionError('unregistered_frozen_IO_adapter')
    if not out.is_relative_to(access.OUT) or set(roots)-{'PRIOR','X3'}:raise PermissionError('output_adapter_scope')
    replacements=dict(OUT=out,ROOT=access.ROOT,ACTORS=access.ACTORS,ANTHRO=access.ANTHRO,FLAGS=FLAGS,
        read=access.read,write=access.write,asset=access.asset,verify=access.verify,require_actor=actor_sid,**roots)
    f=FunctionType(function.__code__,dict(function.__globals__,**replacements),function.__name__,function.__defaults__,function.__closure__)
    f.__kwdefaults__=function.__kwdefaults__
    assert f.__code__ is function.__code__
    return f
