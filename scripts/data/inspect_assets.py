from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cpu',kit_args='--portable-root /home/wz/vggt_tactile_vla/logs/data_generation/kit_inspect').app
from pxr import Usd,UsdGeom,UsdPhysics
from pathlib import Path
import json
out={}
for f in Path('/home/wz/vggt_tactile_vla/assets/univtac/assets/objects').glob('*.usd'):
 s=Usd.Stage.Open(str(f));b=UsdGeom.BBoxCache(0,['default','render']).ComputeWorldBound(s.GetDefaultPrim()).ComputeAlignedRange()
 ps=[]
 for p in s.Traverse():
  if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.CollisionAPI) or p.IsA(UsdPhysics.Joint):
   ps.append({'path':str(p.GetPath()),'schemas':list(p.GetAppliedSchemas()),'attrs':{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physx'))}})
 out[f.name]={'root':str(s.GetDefaultPrim().GetPath()),'units':UsdGeom.GetStageMetersPerUnit(s),'up':str(UsdGeom.GetStageUpAxis(s)),'min':list(b.GetMin()),'max':list(b.GetMax()),'physics':ps,'dependencies':s.GetRootLayer().GetExternalReferences()}
Path('/home/wz/vggt_tactile_vla/logs/data_generation/assets_inspection.json').write_text(json.dumps(out,indent=2))
print('ASSET_INSPECTION_DONE',flush=True)
app.close()
