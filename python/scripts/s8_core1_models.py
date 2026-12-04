"""Create and verify the four independently mass-normalized M_X artifacts."""
from motiogen.evalkit.alignment.s8_core1_access import OUT, FLAGS, read, write, install_guard
from motiogen.evalkit.alignment.s8_core1_models import derive_actor


def main():
    denied=install_guard(); reg=read(OUT/'registration.json'); results=[]
    for actor in reg['actors']:
        r=derive_actor(actor,reg); results.append(r)
        v=read(r); print(actor['actor_id'],v['derived_mass_kg'],v['native_FK_max_m'],flush=True)
    write(OUT/'model_registry.json',dict(schema='s8-core1-MX-registry-v1',actors=results,sealed_denials=denied,**FLAGS))


if __name__=='__main__': main()
