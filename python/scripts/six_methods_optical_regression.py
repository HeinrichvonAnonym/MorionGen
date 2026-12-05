from pathlib import Path
import json, os, subprocess, sys
root=Path.cwd()
stage=Path(sys.argv[1]).resolve(strict=True)
old=Path('/home/heinrich/MorionGen-k5-actor-prior')
pres=Path('develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1')
paths={p:p for p in map(Path,['/usr','/etc','/home/heinrich/.local/share/opensim-api','/home/heinrich/.local/share/uv/python','/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/geometry'])}
for p in ('utils','python/tests','config','python/scripts','packages/kineload'):
 paths[root/p]=root/p
for source in ('han','opencap'):
 for name in ('tree_design.json','records_index.json'):
  paths[root/pres/source/name]=old/pres/source/name
 for r in json.loads((old/pres/source/'records_index.json').read_text()):
  if r['role']!='calibration': continue
  assert not any(n.lower() in (r['actor']+'/'+r['motion']).lower() for n in ('subject4/STSweakLegs1','subject11/squatsAsym1','andy/5319/S2T2'))
  ev=Path(r['evidence']['path']);paths[ev]=ev
  d=json.loads(ev.read_text())
  for rr in [d['source_metadata']['decoded'],d['masks']]:
   path=Path(rr['path']);paths[path]=path
extra=[
    Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/third_party_models/masi/MASI_HMaleMuscle_HMaleMassDistr.osim'),
    old/'develop_logs/test_runs/20261127_optical_articulated_reset/composed_prior_v3/prior.osim',
    old/'develop_logs/test_runs/20261128_han_optical_certificates/run_v3/registration.json',
    old/'utils/motiogen/evalkit/han_pelvis_diagnostics.py',
    old/'config/evalkit_osim_alignment_v1/han_optical_protocol_v2.json',
    old/'config/evalkit_osim_alignment_v1/han_optical_disposition_v1.json',
    old/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json',
    Path('/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/models/RajagopalModel/RajagopalLaiUhlrich2023.osim'),
    root/'.git', Path('/home/heinrich/MorionGen/.git'),
]
paths.update({p:p for p in extra})
cmd=['bwrap','--unshare-net','--unshare-pid','--die-with-parent','--tmpfs','/','--tmpfs','/tmp','--dev','/dev','--proc','/proc']
for p in ('/lib','/lib64','/bin','/sbin'):cmd+=['--symlink',os.readlink(p),p]
for dest,src in paths.items():
 if not src.is_file() and not src.is_dir(): raise FileNotFoundError(src)
 cmd+=['--ro-bind',str(src),str(dest)]
cmd+=['--bind',str(stage),str(stage),'--chdir',str(stage),'/home/heinrich/.local/share/opensim-api/bin/python','-B','-m','pytest','-q','-p','no:cacheprovider',*map(str, sorted((root/'python/tests').glob('test_*optical*.py')))]
with (stage/'tests.log').open('w') as h:
 subprocess.run(['strace','-f','-yy','-e','trace=%file','-o',str(stage/'regression.trace'),*cmd],stdout=h,stderr=subprocess.STDOUT,env=dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=f'{root}/utils:{root}/python/scripts',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),check=True)
