"""Full-path traced replay: certify saved source arrays against final decoder."""
import warnings
import numpy as np
from motiogen.evalkit.alignment.s8_core1_access import OUT, ACTORS, FLAGS, read, verify, asset, write, install_guard
from motiogen.evalkit.alignment.s8_core1_c3d import decode
from motiogen.evalkit.alignment.s8_core1_source import association


def main():
    denied=install_guard(); receipts=[]
    for actor in ACTORS:
        dest=OUT/actor.replace('/','__')/'source_audit'; tpl=read(dest/'optical_template.json')
        for ref in read(dest/'index.json')['records']:
            r=read(ref); verify(r['source']); verify(r['arrays']); d=decode(r['source']['path'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                e=association(d,tpl,r['action'])
            with np.load(r['arrays']['path'],allow_pickle=False) as z:
                for k,v in (d|e).items():np.testing.assert_array_equal(v,z[k],err_msg=r['motion_id']+':'+k)
            receipts.append(dict(motion_id=r['motion_id'],source=r['source'],arrays=r['arrays'],identical_fields=len(d)+len(e)))
        print('Final-code source replay identical:',actor,flush=True)
    write(OUT/'source_replay.json',dict(records=receipts,source_records=len(receipts),unexpected_denials=denied,
        purpose='Final source decode and every source-only association field replayed under full-length syscall path tracing',**FLAGS))


if __name__=='__main__':main()
