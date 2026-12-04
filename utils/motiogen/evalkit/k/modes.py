"""Explicit K mode dispatch. Existing callers and legacy implementation are unchanged."""
DEFAULT_MODE='legacy_k4'
MODES=(DEFAULT_MODE,'k2_0_fixed_actor')


def fit(*args,mode=DEFAULT_MODE,**kwargs):
    if mode==DEFAULT_MODE:
        from .fitting import fit as legacy_fit
        return legacy_fit(*args,**kwargs)
    if mode!='k2_0_fixed_actor':raise ValueError('Unknown explicit K mode: '+str(mode))
    if args:raise TypeError('Fixed actor mode requires named D-only arguments')
    from ..alignment.k2_entry import fit_fixed_actor
    return fit_fixed_actor(**kwargs)
