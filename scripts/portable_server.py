"""Portable offline bootstrap, dataset preparation and training entry."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run(*args,env=None):subprocess.run([str(x) for x in args],cwd=ROOT,env=env,check=True)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('command',choices=['bootstrap','prepare','check','stage1','stage2'])
 p.add_argument('--dataset',type=Path,help='Bench2Dex directory containing teleopdata and download_manifest.json')
 p.add_argument('--microbatch',type=int,default=128,help='User-selected H200 microbatch; effective batch is 128')
 a=p.parse_args();python=ROOT/'.venv/bin/python';cfg=ROOT/'configs/training/server.local.yaml'
 if a.command=='bootstrap':
  if not a.dataset:p.error('--dataset is required')
  dataset=a.dataset.resolve()
  if not (dataset/'teleopdata/dataset').is_dir():p.error('Invalid Bench2Dex root')
  # Recreate interpreter launchers and activation scripts at the new location.
  run(ROOT/'runtime/python311/bin/python3.11','-I','-m','venv','--copies','--without-pip',ROOT/'.venv')
  site=ROOT/'.venv/lib/python3.11/site-packages'
  (site/'vggt_tactile_project.pth').write_text(''.join(str(ROOT/x)+'\n' for x in ['src','third_party/openpi/src','third_party/openpi/packages/openpi-client/src','third_party/lingbot-touch','third_party/vggt']))
  # Existing smoke cache sources must follow the unpacked project.
  for manifest in (ROOT/'data/bench2dex_pathway26').glob('prepared*/manifest.json'):
   doc=json.loads(manifest.read_text())
   for row in doc['episodes']:
    if '/data/' in row['source']:row['source']=str(ROOT/'data'/row['source'].split('/data/',1)[1])
   manifest.write_text(json.dumps(doc,indent=2)+'\n')
  run(python,'-I',__file__,'check','--dataset',dataset,'--microbatch',a.microbatch)
  return
 import yaml
 if a.dataset:
  dataset=a.dataset.resolve();config=yaml.safe_load((ROOT/'configs/training/bench2dex.yaml').read_text())
  config['full']['effective_batch']=128
  if a.microbatch<1 or config['full']['effective_batch']%a.microbatch:p.error('microbatch must divide effective_batch')
  config['full']['microbatch']=a.microbatch
  config['data']['full_manifest']='data/bench2dex_all/prepared/manifest.json'
  cfg.write_text(yaml.safe_dump(config,sort_keys=False))
  (ROOT/'runtime/server_paths.json').write_text(json.dumps({'dataset':str(dataset)},indent=2))
 else:
  dataset=Path(json.loads((ROOT/'runtime/server_paths.json').read_text())['dataset'])
 env=os.environ.copy();env.update(JAX_PLATFORMS='cpu',OPENPI_DATA_HOME=str(ROOT/'weights/tokenizer_cache'))
 env.pop('PYTHONPATH',None)
 if a.command=='check':
  run(python,'-I','scripts/environment/check_venv.py',env=env)
  run(python,'-I','-m','pip','check',env=env)
  run(python,'-I','-c',"import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory); assert torch.cuda.is_bf16_supported(), 'BF16 unsupported'",env=env)
  print('Server environment ready. Run prepare before full training.',flush=True)
 elif a.command=='prepare':
  catalogs=json.loads((dataset/'download_manifest.json').read_text())
  catalog=next(x for x in catalogs if x['name']=='teleopdata')
  path=ROOT/'runtime/server_catalog.json';path.write_text(json.dumps(catalog))
  output=ROOT/'data/bench2dex_all/prepared';output.mkdir(parents=True,exist_ok=True)
  import shutil
  shutil.copytree(ROOT/'data/bench2dex_samples12/layouts',output/'layouts',dirs_exist_ok=True)
  run(python,'-I','scripts/data/prepare_bench2dex_all.py','--catalog',path,'--raw-root',dataset/'teleopdata','--output',output,'--assets',ROOT/'data/bench2dex_samples12/assets',env=env)
 elif a.command in ('stage1','stage2'):
  run(python,'-I','scripts/train.py','--config',cfg,'--mode','full','--stage',a.command[-1],env=env)

if __name__=='__main__':main()
