"""Extract publisher documentation only, preserving archive/member hashes."""
import io,zipfile,hashlib,subprocess
from motiogen.evalkit.alignment.s9_load_access import ROOT,DISK,OUT,read,write,asset

def main():
 refs=[]
 for name in read(ROOT/'config/evalkit_osim_alignment_v1/grand_challenge_sources_v1.json')['archives']:
  c=name[0]
  if c=='2':continue
  path=DISK/'datasets/grand_challenge_kneeloads_v1/files'/name
  outer=zipfile.ZipFile(path)
  def extract(z,chain):
   for member in z.namelist():
    if not member.lower().endswith(('.pdf','.txt')) or '__MACOSX' in member:continue
    if 'CT' in member or 'Strength' in member:continue
    raw=z.read(member);digest=hashlib.sha256(raw).hexdigest();dest=OUT/'docs'/c/digest[:12]/member.split('/')[-1];dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():dest.write_bytes(raw)
    refs.append(dict(competition=c,archive=str(path),chain=chain,member=member,asset=asset(dest)))
    if dest.suffix.lower()=='.pdf':subprocess.run(['pdftotext','-layout',str(dest),str(dest.with_suffix('.txt'))],check=True)
  extract(outer,[])
  for member in outer.namelist():
   if member.startswith('Synchronized Motion') and member.endswith('.zip'):
    extract(zipfile.ZipFile(io.BytesIO(outer.read(member))),[member])
 write(OUT/'docs/index.json',refs)
 print('docs',len(refs))
if __name__=='__main__':main()
