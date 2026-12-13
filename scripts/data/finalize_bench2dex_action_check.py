import json,re,pathlib
root=pathlib.Path('/home/wz/vggt_tactile_vla');p=root/'configs/bench2dex/embodiments.json';r=json.loads(p.read_text());report={}
for key,v in r['robots'].items():
 files=list((root/'logs/interface_validation_2026-12-13').glob(key+'_*physics.usda'));assert len(files)==1,(key,files)
 text=files[0].read_text();blocks={m[1]:m[2] for m in re.finditer(r'def PhysicsRevoluteJoint "([^"]+)"(.*?)(?=\n        def |\Z)',text,re.S)}
 evidence=[]
 for name in v['active_joint_names']:
  b=blocks[name];lo=float(re.search(r'physics:lowerLimit = ([^\n]+)',b)[1]);hi=float(re.search(r'physics:upperLimit = ([^\n]+)',b)[1]);assert hi>lo,(key,name)
  assert 'PhysicsDriveAPI:angular' in b,(key,name)
  assert 'physics:jointEnabled = false' not in b
  evidence.append(dict(name=name,lower_degrees=lo,upper_degrees=hi,drive=True))
 v['runtime_validation_status']='USD_authored_joint_drive_and_limits_verified_no_simulation'
 report[key]=evidence
p.write_text(json.dumps(r,indent=2)+'\n');(root/'logs/interface_validation_2026-12-13/action_report.json').write_text(json.dumps(report,indent=2));print('All 12 authored USD drive/limit sets verified')
