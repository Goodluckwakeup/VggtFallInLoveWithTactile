"""在同一场景中重新执行原始关节指令；只有回合起点恢复状态。
中文用法：python scripts/data/preview_univtac.py --task put_bottle_in_shelf \
  --replay /数据盘/回合目录/episode.h5
WebRTC 点击 Play 播放。追加 --replay-once --livestream 0 做有限物理回归。
不是逐帧瞬移机器人/物体的动画；误差实际计算并另存，源文件只读。
"""
import json
import time

import h5py
import numpy as np
import torch


def replay(scene,target,step,snapshot,app,path,out,once=False):
    with h5py.File(path,'r') as f:
        if not f.attrs['complete']:raise ValueError('Refusing incomplete episode')
        names=json.loads(f.attrs['joint_names'])
        if names!=scene.robot.joint_names:raise ValueError('Joint ordering mismatch')
        ids=[names.index(n) for n in json.loads(f.attrs['active_joint_names'])]
        q=f['physics/joint_position_rad'][:];qd=f['physics/joint_velocity_rad_s'][:]
        commands=f['physics/action_joint_target_rad'][:]
        poses=f['privileged/object_pose_world_wxyz'][:];vels=f['privileged/object_velocity_world'][:]
        dt=float(f.attrs['physics_dt_s']);stride=round(float(f.attrs['control_dt_s'])/dt)
        if abs(dt-scene.dt)>1e-10:raise ValueError('Physics timestep mismatch')
    state={'play':once,'reset':False,'i':0,'joint_error':0.,'object_error':0.,'done':False}
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=scene.sim.device)
    def reset():
        scene.reset();target.reset()
        scene.robot.write_joint_state_to_sim(tensor(q[:1]),tensor(qd[:1]))
        scene.target=tensor(q[:1]).clone()
        target.write_root_pose_to_sim(tensor(poses[:1]));target.write_root_velocity_to_sim(tensor(vels[:1]))
        scene.robot.update(dt);target.update(dt)
        state.update(i=0,joint_error=0.,object_error=0.,done=False,reset=False)
    reset()
    if not once:
        import omni.ui as ui
        window=ui.Window('Recorded actions / fresh physics',width=480,height=200)
        with window.frame:
            with ui.VStack():
                ui.Label('Recorded joint commands; fresh physics; source read-only')
                ui.Button('Play / Pause',clicked_fn=lambda:state.update(play=not state['play']))
                ui.Button('Restart',clicked_fn=lambda:state.update(reset=True))
                label=ui.Label('Ready')
    snapshot('replay_initial')
    print('UNIVTAC_REPLAY_READY',path,flush=True)
    while app.is_running():
        began=time.monotonic()
        if state['reset']:reset()
        if state['play'] and not state['done']:
            for _ in range(stride):
                k=state['i']
                if k>=len(commands):break
                measured=scene.robot.data.joint_pos[0].cpu().numpy();obj=target.data.root_pose_w[0].cpu().numpy()
                state['joint_error']=max(state['joint_error'],float(np.max(abs(measured-q[k]))))
                state['object_error']=max(state['object_error'],float(np.linalg.norm(obj[:3]-poses[k,:3])))
                scene.target[0,ids]=tensor(commands[k]);step();state['i']+=1
            if state['i']==len(commands):
                state['done']=True;state['play']=False
                result={'source':str(path),'method':'fresh physics, recorded joint targets; only initial state restored',
                        'steps':state['i'],'max_joint_error_rad':state['joint_error'],'max_object_position_error_m':state['object_error'],
                        'passed':state['joint_error']<.03 and state['object_error']<.005}
                (out/'replay_report.json').write_text(json.dumps(result,indent=2))
                snapshot('replay_final');print('UNIVTAC_REPLAY_FINISHED',json.dumps(result),flush=True)
                if once:return result
        scene.sync_wrist_camera();scene.sim.render()
        if not once:
            label.text=f"{state['i']*dt:.2f}s / {len(commands)*dt:.2f}s | object error {state['object_error']*1000:.2f} mm"
            time.sleep(max(0,dt*stride-(time.monotonic()-began)))
