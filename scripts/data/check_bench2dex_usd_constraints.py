"""仅解析 USD layer，不启动仿真或 GPU。"""
import json,re
from pathlib import Path
from pxr import Sdf
ROOT=Path(__file__).resolve().parents[2]
assets=Path('/ET3DLAB/revo_tactlie/bench2dex/dex2bench_dataset')
registry=json.loads((ROOT/'configs/bench2dex/embodiments.json').read_text());report={}
for key,r in registry['robots'].items():
    config=Path('/ET3DLAB/revo_tactlie/bench2dex/Bench2Dex/robots')/(key+'.py')
    rel=re.search(r'ROBOT_USD_PATH = Path\("../dex2bench_dataset/(.*?)"\)',config.read_text())[1]
    paths=[assets/rel,assets/Path(rel).parent/'configuration'/(Path(rel).stem+'_physics.usd')]
    records=[]
    for p in paths:
        if not p.exists():continue
        layer=Sdf.Layer.FindOrOpen(str(p));text=layer.ExportToString()
        out=ROOT/'logs/interface_validation_2026-12-13'/(key+'_'+p.stem+'.usda');out.write_text(text)
        records.append({'path':str(p),'bytes':p.stat().st_size,'joint_specs':text.count('PhysicsRevoluteJoint'),'mimic_mentions':len(re.findall('mimic',text,re.I)),'export':str(out)})
    report[key]=records
(ROOT/'logs/interface_validation_2026-12-13/usd_layers.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
