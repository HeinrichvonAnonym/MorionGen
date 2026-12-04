"""Kernel-enforced output boundary inherited by native code and subprocesses."""
import ctypes
import os
import platform


def install_write_sandbox(output):
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','aarch64'):
        raise RuntimeError('Linux_Landlock_required_for_native_output_isolation')
    libc=ctypes.CDLL(None,use_errno=True)
    abi=libc.syscall(444,0,0,1)
    if abi<3:raise RuntimeError('Landlock_ABI_3_required_including_truncate')
    # EXECUTE/READ_FILE/READ_DIR remain unrestricted here; source authorization
    # is separately enforced by the actor capabilities and read guard.
    write=(1<<1)|sum(1<<i for i in range(4,15))
    class Ruleset(ctypes.Structure):_fields_=[('handled_access_fs',ctypes.c_uint64)]
    class Beneath(ctypes.Structure):
        _pack_=1
        _fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int32)]
    attr=Ruleset(write);fd=libc.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0)
    if fd<0:raise OSError(ctypes.get_errno(),'landlock_create_ruleset')
    try:
        for path,access in [(str(output),write),('/dev/null',1<<1)]:
            parent=os.open(path,os.O_PATH|os.O_CLOEXEC)
            try:
                rule=Beneath(access,parent)
                if libc.syscall(445,fd,1,ctypes.byref(rule),0)<0:raise OSError(ctypes.get_errno(),'landlock_add_rule')
            finally:os.close(parent)
        if libc.prctl(38,1,0,0,0)<0:raise OSError(ctypes.get_errno(),'PR_SET_NO_NEW_PRIVS')
        if libc.syscall(446,fd,0)<0:raise OSError(ctypes.get_errno(),'landlock_restrict_self')
    finally:os.close(fd)
    return dict(kernel='Landlock',abi=int(abi),write_root=str(output),inherited_by_children=True)
