"""Portable offline bootstrap, dataset preparation and training entry."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run(*args,env=None):subprocess.run([str(x) for x in args],cwd=ROOT,env=env,check=True)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('command',choices=['bootstrap','prepare','check','stage1','stage2'])
 p.add_argument('--dataset',type=Path,help='Bench2Dex directory containing teleopdata and download_manifest.json')
 p.add_argument('--microbatch',type=int,default=None,help='Optional microbatch override; otherwise preserve YAML')
 a=p.parse_args();python=ROOT/'.venv/bin/python';cfg=ROOT/'configs/training/server.local.yaml'
 # Bundled interpreter has no site-packages before venv relocation. Load only
 # the packaged modules; do not execute old .pth files or depend on system Python.
 try:
  import yaml
 except ModuleNotFoundError:
  sys.path.insert(0,str(ROOT/'.venv/lib/python3.11/site-packages'))
  import yaml
 import runpy
 load_config=runpy.run_path(str(ROOT/'src/vggt_tactile_vla/training_config.py'))['load_training_config']
 if not cfg.is_file():p.error('Missing configs/training/server.local.yaml')
 config=yaml.safe_load(cfg.read_text())
 config['data'].setdefault('raw_root','../Bench2Dex')
 if a.dataset:config['data']['raw_root']=str(a.dataset.resolve())
 if a.microbatch is not None:
  if a.microbatch<1 or config['full']['effective_batch']%a.microbatch:p.error('microbatch must divide effective_batch')
  config['full']['microbatch']=a.microbatch
 dataset=Path(config['data']['raw_root']).expanduser()
 dataset=(dataset if dataset.is_absolute() else ROOT/dataset).resolve()
 if a.command in ('bootstrap','prepare','check'):
  if not (dataset/'teleopdata/dataset').is_dir() or not (dataset/'download_manifest.json').is_file():
   p.error('Invalid data.raw_root: '+str(dataset)+' (requires teleopdata/dataset and download_manifest.json)')
 if a.dataset or a.microbatch is not None:
  cfg.write_text(yaml.safe_dump(config,sort_keys=False))
 settings=load_config(cfg)
 if a.command=='bootstrap':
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
  run(python,'-I',__file__,'check')
  return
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
  path=ROOT/'runtime/server_catalog.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(catalog))
  output=Path(settings['data']['full_manifest']).parent;output.mkdir(parents=True,exist_ok=True)
  import shutil
  shutil.copytree(ROOT/'data/bench2dex_samples12/layouts',output/'layouts',dirs_exist_ok=True)
  run(python,'-I','scripts/data/prepare_bench2dex_all.py','--catalog',path,'--raw-root',dataset/'teleopdata','--output',output,'--assets',ROOT/'data/bench2dex_samples12/assets',env=env)
 elif a.command in ('stage1','stage2'):
  run(python,'-I','scripts/train.py','--config',cfg,'--mode','full','--stage',a.command[-1],env=env)

if __name__=='__main__':main()
