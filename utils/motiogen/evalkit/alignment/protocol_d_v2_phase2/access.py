"""Separate twelve-actor scope; the original Dev guard is never modified."""
import os
import re
from types import FunctionType
from . import ROOT,OUT,ACTORS


def require_actor(actor,*,phase=None):
    if actor not in ACTORS:raise PermissionError('phase2_exact_twelve_actor_authorization_before_path')
    return actor.replace('/','__')


def path_actor(path):
    s=os.fsdecode(path)
    m=re.search(r'(?:^|[/_])(s00[1-7])(?:[/_.]|$)',s,re.I)
    if m:return 'han/'+m[1].lower()
    m=re.search(r'(?:andy[/_]+|Participant_)(\d+)(?:\D|$)',s,re.I)
    if m:return 'andy/'+m[1]
    m=re.search(r'Television_AssemblyPackaging[/_\-]+(Packaging|Television_Assembly)[/_\-]+(S\d{2})(?:[/_.\-]|$)',s)
    if m:return 'bvh/Television_AssemblyPackaging/'+m[1]+'/'+m[2]
    return None


def forbidden(path):
    s=os.fsdecode(path)
    if s=='/home/heinrich/MorionGen' or s.startswith('/home/heinrich/MorionGen/'):return True
    if s=='/home/heinrich/MorionGen-k2-handoff' or s.startswith('/home/heinrich/MorionGen-k2-handoff/'):return True
    if re.search(r'(?i)(grouvel|laas|(?:^|/)(?:test_)?m[23]_|20261202_m2_m3_upper_validation)',s):return True
    if re.search(r'(?i)(?:benchmark.*(?:heldout|test|tasks|rows|baseline)|8baseline.*(?:heldout|task_rows|tasks))',s):return True
    actor=path_actor(s)
    return actor is not None and actor not in ACTORS


def clone(function,**replacements):
    """Same code object; explicitly bound authorization/IO globals only."""
    allowed={
        ('protocol_d_v2.access','install_guard'):{'forbidden'},
        ('protocol_d_v2.access','validate_calibration'):{'require_actor'},
        ('protocol_d_v2.calibration','calibrate'):{'validate_calibration'},
        ('kx2b_sources','BlindAccess.__init__'):{'require_actor','grant_refs'},
        ('kx2a_sources','BlindAccess.__init__'):{'require_actor','grant_refs','grant_bvh_archive'},
        ('han_projection_source','HanProjectionSource.__init__'):{'HanAccess','require_actor'},
        ('projection_sources_v3','DevelopmentSource.__init__'):{'DevelopmentAccess'},
        ('protocol_d_v2_phase1.models','anatomy_actor'):{'context'},
        ('protocol_d_v2_phase1.kinematics','capability'):{'context','write_new'},
        ('protocol_d_v2_phase1.kinematics','native_actor'):{'context','source_for','capability'},
        ('protocol_d_v2_phase1.stress','stress_actor'):{'context','source_for','capability'},
        ('protocol_d_v2_phase1.proxy','proxy_actor'):{'context'},
        ('protocol_d_v2_phase1.closure','ensure_qualified_closure'):{'context'},
        ('protocol_d_v2_phase1.experiments','experiment_context'):{'context'},
        ('x_tipping_v2_run','matched_predict'):{'ANTHRO'},
        ('s8_core1_audit','audit_record'):{'verify','asset'},
        ('protocol_d_v2_phase1.xtip_statistics','analyze'):{'write_new','discriminate'},
        ('protocol_d_v2_phase1.report','access_audit'):{'forbidden','dev_actors'},
    }
    keys=next((v for (m,n),v in allowed.items() if (function.__module__==m or function.__module__.endswith('.'+m)) and function.__qualname__==n),set())
    if not replacements or not set(replacements)<=keys:raise PermissionError('unregistered_non_numerical_scope_adapter')
    if not set(replacements)<=set(function.__globals__):raise ValueError('unknown_scope_global')
    f=FunctionType(function.__code__,dict(function.__globals__,**replacements),function.__name__,function.__defaults__,function.__closure__)
    f.__kwdefaults__=function.__kwdefaults__
    assert f.__code__ is function.__code__
    return f


def install_guard(log):
    from ..protocol_d_v2.access import install_guard as original
    events=clone(original,forbidden=forbidden)(log)
    import sys,zipfile,json
    archive=OUT.parent.parent/'datasets/collaborate_mingei_mocap_v1/files/Television_AssemblyPackaging.zip'
    def no_common_inventory(event,args):
        if event not in ('os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
        s=os.path.abspath(os.fsdecode(args[0]))
        if '/datasets/' in s and path_actor(s) not in ACTORS:raise PermissionError('phase2_shared_dataset_inventory_forbidden')
    sys.addaudithook(no_common_inventory)
    original_open=zipfile.ZipFile.open
    def members(z,name,mode='r',*args,**kwargs):
        if os.path.abspath(z.filename)==str(archive):
            member=name.filename if isinstance(name,zipfile.ZipInfo) else name
            require_actor(path_actor(member))
            if not member.endswith('.bvh'):raise PermissionError('only_authorized_BVH_members')
            with open(str(log)+'.members','a') as h:h.write(json.dumps(dict(member=member,actor=path_actor(member),mode=mode))+'\n')
        return original_open(z,name,mode,*args,**kwargs)
    zipfile.ZipFile.open=members
    return events
