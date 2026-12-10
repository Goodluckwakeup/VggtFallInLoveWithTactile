"""只读读取原始 USD 接触几何；不启动/修改仿真环境。"""
import os,sys
from pathlib import Path
lib=Path('/home/shiyc/miniconda3/envs/unitree_sim_env/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311')
if not os.environ.get('KEY_GEOMETRY_INSPECT_READY'):
 env=os.environ.copy();env['KEY_GEOMETRY_INSPECT_READY']='1';env['PYTHONPATH']=str(lib);env['LD_LIBRARY_PATH']=str(lib/'bin')+':'+str(lib/'bin/deps')+':'+str(Path(sys.executable).parent.parent/'lib')+':'+env.get('LD_LIBRARY_PATH','');os.execve(sys.executable,[sys.executable,__file__,*sys.argv[1:]],env)
from pxr import Usd,UsdGeom
import numpy as np,json
base=Path(__file__).resolve().parents[2];asset=sys.argv[1] if len(sys.argv)>1 else 'Key';s=Usd.Stage.Open(str(base/'assets/univtac/assets/objects'/f'{asset}.usd'));m=next(p for p in s.Traverse() if p.IsA(UsdGeom.Mesh));mesh=UsdGeom.Mesh(m);v=np.array(mesh.GetPointsAttr().Get());T=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(m));v=np.c_[v,np.ones(len(v))]@T;v=v[:,:3];print('bounds',v.min(0),v.max(0))
report={}
for z in [-.04,-.02,-.01,-.005,0,.005,.009]:
 sel=v[np.abs(v[:,2]-z)<.0025];print(z,len(sel),sel.min(0) if len(sel) else [],sel.max(0) if len(sel) else [])
 report[str(z)]={'count':len(sel),'min':sel.min(0).tolist() if len(sel) else [],'max':sel.max(0).tolist() if len(sel) else []}
(base/f'logs/data_generation/{asset.lower()}_cross_sections.json').write_text(json.dumps(report,indent=2));np.savez(base/f'logs/data_generation/{asset.lower()}_mesh.npz',vertices=v,counts=np.array(mesh.GetFaceVertexCountsAttr().Get()),indices=np.array(mesh.GetFaceVertexIndicesAttr().Get()))
