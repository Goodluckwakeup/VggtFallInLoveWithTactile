"""执行官方 run_policy.py，仅插入额外传感器与模型观测桥接。"""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[1]
BENCH=Path('/ET3DLAB/revo_tactlie/bench2dex/Bench2Dex')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(BENCH))
source=(BENCH/'run_policy.py').read_text()
def replace(old,new):
    global source
    if source.count(old)!=1:raise RuntimeError('official integration anchor changed: '+old[:60])
    source=source.replace(old,new)
replace('    camera_rig = CameraRig(\n', '''    from vggt_tactile_vla.evaluation.bench2dex_bridge import Bench2DexBridge
    tactile_bridge = Bench2DexBridge(runtime,robot_art,args.output_dir,episode_idx)
    camera_rig = CameraRig(
''')
replace('    camera_rig.initialize_after_reset()','    camera_rig.initialize_after_reset()\n    tactile_bridge.initialize()')
replace('                    if obs is not None:\n                        _last_obs = obs','                    if obs is not None:\n                        obs = tactile_bridge.augment(obs,frames)\n                        _last_obs = obs')
replace('    return episode_result','    tactile_bridge.close()\n    return episode_result')
os.chdir(BENCH)
exec(compile(source,str(BENCH/'run_policy.py'),'exec'),{'__name__':'__main__','__file__':str(BENCH/'run_policy.py')})
