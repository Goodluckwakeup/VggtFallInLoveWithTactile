"""钥匙机构的独立物理对照，不是机器人专家，也不产生训练动作。
用法：preview_univtac.py --task pull_out_key --mechanism-test --config 配置.json
只在每次独立试验 reset 时放置钥匙；随后由力/力矩驱动物理，记录实际运动。
用于核实未对准能否直接拔出、对准能否拔出，以及几何止挡是否存在。
"""
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def check(scene,target,reset,step,snapshot,out):
    records=[];tests={};device=scene.sim.device;dt=scene.dt
    zero=torch.zeros((1,1,3),device=device)
    def prepare(yaw):
        target.set_external_force_and_torque(zero,zero,is_global=True);reset()
        p=scene.task_geometry['fixture_position']+np.array([-.0025,0,.0785])
        target.write_root_pose_to_sim(torch.tensor([[*p,np.cos(yaw/2),0,0,np.sin(yaw/2)]],dtype=torch.float32,device=device))
        target.write_root_velocity_to_sim(torch.zeros((1,6),device=device))
        for _ in range(120):step()
        return float(target.data.root_pos_w[0,2])
    for name,yaw in [('unaligned_pull',-np.pi/3),('aligned_pull',0.)]:
        start=prepare(yaw);heights=[]
        for k in range(240):
            force=zero.clone();force[0,0,2]=1.
            target.set_external_force_and_torque(force,zero,is_global=True);step()
            state=target.data.root_state_w[0].cpu().numpy();heights.append(float(state[2]))
            records.append({'test':name,'t':k*dt,'applied_force_world_N':[0,0,1],'applied_torque_world_Nm':[0,0,0],'state':state.tolist()})
            if state[2]-start>.07:break
        target.set_external_force_and_torque(zero,zero,is_global=True)
        tests[name]={'max_height_change_m':max(heights)-start,'steps':len(heights)};snapshot(name)
    prepare(-np.pi/3);angles=[]
    for k in range(720):
        velocity=target.data.root_vel_w[0].cpu().numpy();torque=zero.clone()
        torque[0,0,2]=(.01 if velocity[5]<.6 else 0.)
        target.set_external_force_and_torque(zero,torque,is_global=True);step()
        state=target.data.root_state_w[0].cpu().numpy();yaw=Rotation.from_quat(state[[4,5,6,3]]).as_euler('xyz')[2];angles.append(float(yaw))
        records.append({'test':'rotate_to_geometry_stop','t':k*dt,'applied_force_world_N':[0,0,0],'applied_torque_world_Nm':torque[0,0].cpu().tolist(),'state':state.tolist()})
    target.set_external_force_and_torque(zero,zero,is_global=True);snapshot('geometry_stop')
    tests['rotate_to_geometry_stop']={'final_yaw_rad':angles[-1],'last_half_second_yaw_range_rad':float(np.ptp(angles[-120:])), 'forward_motion_rad':angles[-1]-angles[0]}
    tests['passed']=bool(tests['unaligned_pull']['max_height_change_m']<.005 and tests['aligned_pull']['max_height_change_m']>.035 and abs(angles[-1])<.2 and np.ptp(angles[-120:])<.02)
    tests['scope']='Independent externally driven rigid contact diagnostic; NOT a grasp trajectory, not tactile calibration, not training data'
    (out/'mechanism_trace.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))
    (out/'mechanism_report.json').write_text(json.dumps(tests,indent=2));print('KEY_MECHANISM_CHECK',json.dumps(tests),flush=True)
    return tests
