"""触觉抓握诊断：实际关节控制和力记录；不焊接、不移动目标造成功。
记录每个物理步；只有后续任务验收通过才允许作为行为克隆示范。
"""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from grasp_planner import GraspPlanner,ROOT

def probe(scene,target,adapter,task,step,snapshot,out,full_task=False,record_side=None):
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools, PhysxSchema
    # 诊断所有目标碰撞体，区分传感表面与相机/支架/外壳的意外接触。
    pairs=set();fixture_pairs=set();fixture_phases={};phase='initialization'
    def on_contact(headers,contacts):
        for h in headers:
            a=str(PhysicsSchemaTools.intToSdfPath(h.collider0));b=str(PhysicsSchemaTools.intToSdfPath(h.collider1))
            if '/World/Target' in a or '/World/Target' in b:pairs.add((a,b))
            if '/World/Fixture' in a or '/World/Fixture' in b:
                fixture_pairs.add((a,b));fixture_phases.setdefault(phase,set()).add((a,b))
    subscription=get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    for _ in range(120):step()
    planner=GraspPlanner(scene.sensor_config,scene.cfg['base_position'])
    # 验证离线 FK 与当前 PhysX link 位姿一致后，才用它规划。
    from isaaclab.utils.math import matrix_from_quat
    actual_q=scene.robot.data.joint_pos[0,scene.arm_ids+scene.hand_ids].cpu().numpy()
    expected,_=planner.frames(actual_q);measured=[]
    for fk,ref in zip(planner.fks,planner.refs):
        body=scene.robot.data.body_link_pose_w[:,scene.robot.body_names.index(fk.region['source_link'])]
        r=matrix_from_quat(body[:,3:])[0].cpu().numpy()
        measured.append(body[0,:3].cpu().numpy()+r@ref)
    error=float(np.max(np.linalg.norm(expected-np.array(measured),axis=-1)))
    (out/'fk_check.json').write_text(json.dumps({'max_error_m':error},indent=2))
    if error>.001:raise RuntimeError('URDF/PhysX tactile surface FK mismatch')
    report=planner.solve(task,target.data.root_pose_w[0].cpu().numpy(),scene.cfg['arm_home_rad'],attempts=24 if task=='put_bottle_in_shelf' else 12,key_side=scene.task_geometry['task_config'].get('key_grasp_side',1),fixture_yaw=scene.task_geometry['fixture_yaw'])
    report['object_pose_for_plan']=target.data.root_pose_w[0].cpu().tolist()
    (out/'grasp_plan.json').write_text(json.dumps(report,indent=2))
    if report['max_position_error_m']>.004 or min(report['normal_dot'])<scene.task_geometry['task_config'].get('minimum_planner_normal_dot',.7):
        raise RuntimeError('No sufficiently accurate tactile grasp candidate; inspect grasp_plan.json')
    q=np.array(report['q']);ids=scene.arm_ids+scene.hand_ids
    # 预抓握阶段抬高腕部，再下降，避免横扫桌面。
    fk=planner.fks[0];T=fk.fk(q[:6],'connector_r2_link')
    def arm_for(Tgoal,initial):
        def residual(a):
            current=fk.fk(a,'connector_r2_link')
            return np.r_[(current[:3,3]-Tgoal[:3,3])*10,Rotation.from_matrix(current[:3,:3]@Tgoal[:3,:3].T).as_rotvec()]
        # PhysX float32 目标在限位处可能比 float64 边界多出舍入误差。
        initial=np.clip(initial,planner.lower[:6],planner.upper[:6])
        fit=least_squares(residual,initial,bounds=(planner.lower[:6],planner.upper[:6]),max_nfev=160)
        position_error=float(np.linalg.norm(fit.fun[:3])/10);rotation_error=float(np.linalg.norm(fit.fun[3:]))
        # 分别约束米和弧度；瓶子允许1mm/3度的运动学近似，实际放置仍独立验收。
        if (task=='pull_out_key' and (position_error>.0005 or rotation_error>.01)) or (task!='pull_out_key' and (position_error>.001 or rotation_error>np.deg2rad(3.))):
            raise RuntimeError(f'Arm IK infeasible: position={position_error:.6g} m, angle={rotation_error:.6g} rad')
        return fit.x
    clearance=None
    if task=='put_bottle_in_shelf':
        from path_clearance import ShelfClearance
        clearance=ShelfClearance(planner,scene.task_geometry)
        sampling=scene.task_geometry['task_config'].get('sampling',{})
        shift=np.r_[(np.asarray(sampling.get('fixture_offset_mm',[0,0]))-np.asarray(sampling.get('object_offset_mm',[0,0])))*.001,0.]
        rejected=[];chosen=None
        for candidate in sorted(report['candidates'],key=lambda c:c['cost']):
            if candidate['q'][4]>=0 or candidate['max_position_error_m']>.004 or min(candidate['normal_dot'])<.7:continue
            trial=np.array(candidate['q']);tool=fk.fk(trial[:6],'connector_r2_link')
            opened=trial.copy();opened[7:]=np.maximum(planner.lower[7:],opened[7:]-.35)
            closed=trial.copy();closed[7:]=np.minimum(planner.upper[7:],closed[7:]+.02)
            above=tool.copy();above[2,3]+=.12;previous=opened.copy()
            try:
                previous[:6]=arm_for(above,trial[:6]);targets=[opened,trial,closed]
                for delta in ([0,0,.08],[.05,0,.23],np.array([.2,0,.23])+shift,np.array([.2,0,.21])+shift):
                    goal=tool.copy();goal[:3,3]+=delta;command=closed.copy();command[:6]=arm_for(goal,targets[-1][:6]);targets.append(command)
                released=targets[-1].copy();released[7:]=np.maximum(planner.lower[7:],released[7:]-.45);targets.append(released)
                for destination in targets:
                    for amount in np.linspace(0,1,13):
                        hit=clearance.collision(previous+(destination-previous)*amount)
                        if hit:raise RuntimeError('shelf clearance: '+hit)
                    previous=destination.copy()
                away=goal[:3,3]+planner.base-(target.data.root_pos_w[0].cpu().numpy()+np.array([.2,0,.21])+shift)
                away[2]=0.;away=away/max(np.linalg.norm(away),1e-6)*.15
                for amount in np.linspace(0,1,21):
                    destination=goal.copy();destination[:3,3]+=away*amount
                    previous[:6]=arm_for(destination,previous[:6]);hit=clearance.collision(previous)
                    if hit:raise RuntimeError('retreat shelf clearance: '+hit)
                opened_clear=previous.copy();opened_clear[6:]=np.clip(np.zeros(6),planner.lower[6:],planner.upper[6:])
                for amount in np.linspace(0,1,13):
                    hit=clearance.collision(previous+(opened_clear-previous)*amount)
                    if hit:raise RuntimeError('open shelf clearance: '+hit)
                chosen=candidate;break
            except RuntimeError as error:rejected.append(str(error))
        (out/'path_preflight.json').write_text(json.dumps({'method':'original shelf exact box decomposition / robot convex hull SAT, sampled full nominal path','rejected_candidates':rejected,'passed':chosen is not None},indent=2))
        if chosen is None:raise RuntimeError('No collision-screened bottle grasp/path candidate')
        report.update(chosen);q=np.array(chosen['q']);T=fk.fk(q[:6],'connector_r2_link')
        (out/'grasp_plan.json').write_text(json.dumps(report,indent=2))
    pre=T.copy();pre[2,3]+=.12 if task=='put_bottle_in_shelf' else .04
    pre_q=q.copy();pre_q[:6]=arm_for(pre,q[:6])
    grip_slice=slice(7,12) if task=='put_bottle_in_shelf' else slice(7,9)
    open_q=q.copy();open_q[grip_slice]=np.maximum(planner.lower[grip_slice],open_q[grip_slice]-(.35 if task=='put_bottle_in_shelf' else .05))
    pre_q[6:]=open_q[6:]
    recorder=None;completed=False
    if record_side is not None:
        from episode_recorder import EpisodeRecorder
        recorder=EpisodeRecorder(out,scene,record_side,planner,task)
    rows=[];phase='settle';task_result={'success':False};start_z=float(target.data.root_pos_w[0,2])
    def tick():
        # 先记录观测与将下发的命令，再推进物理；诊断不进入成功示范目录。
        center,rot=scene.sensor_frames();force=adapter.read(scene.sensors,center,rot,scene.dt)
        if recorder:recorder.record(len(rows),phase,force,center,rot,target)
        rows.append({'phase':phase,'t':len(rows)*scene.dt,'q':scene.robot.data.joint_pos[0].cpu().tolist(),
          'command':scene.target[0].cpu().tolist(),'active_command_rad':scene.target[0,ids].cpu().tolist(),'object_pose':target.data.root_pose_w[0].cpu().tolist(),'object_velocity':target.data.root_vel_w[0].cpu().tolist(),
          'force_local_sensor_N':force['force_local'][0].cpu().tolist(),'proxy_N_N_deg':force['proxy'][0].cpu().tolist(),
          'contact_count':force['contact_count'][0].cpu().tolist(),
          'raw_contact_count_by_filter':[d['normal_contact_count_by_filter'] for d in force['diagnostics']],'direction_valid':force['direction_valid'][0].cpu().tolist()})
        if float(torch.linalg.vector_norm(force['force_local'],dim=-1).max())>15:
            raise RuntimeError('Tactile load exceeds 15 N diagnostic ceiling')
        if any(any('/Robot/' in path for path in pair) for pair in fixture_pairs):
            raise RuntimeError('Robot contacted fixture; trajectory rejected')
        if any(any('/Robot/' in path and '/official_touch_surface' not in path for path in pair) for pair in pairs):
            raise RuntimeError('Target contacted non-sensor robot geometry; trajectory rejected')
        step()
    def move(destination,seconds):
        print('EXPERT_PHASE',phase,seconds,flush=True)
        start=scene.target[0,ids].cpu().numpy().copy();steps=round(seconds/scene.dt)
        stride=scene.cfg['control_decimation']
        if steps%stride:raise ValueError('Segment duration must align with the control period')
        if clearance is not None:
            for amount in np.linspace(0,1,13):
                hit=clearance.collision(start+(destination-start)*amount)
                if hit:raise RuntimeError('Motion shelf precheck rejected '+phase+': '+hit)
        for i in range(0,steps,stride):
            a=(i+stride)/steps;a=a*a*(3-2*a)
            command=start+(destination-start)*a
            if task=='put_bottle_in_shelf' and phase in ('lift','raise_clearance','place_approach','place_lower'):
                load=np.linalg.norm(np.asarray(rows[-1]['force_local_sensor_N']),axis=-1)
                hand=scene.target[0,ids].cpu().numpy()[7:12]
                command[7:12]=np.minimum(np.minimum(planner.upper[7:12],q[7:12]+.12),hand+np.where(load<1.,.001,0.))
                hit=clearance.collision(command)
                if hit:raise RuntimeError('Grip-feedback path precheck: '+hit)
                close[7:12]=command[7:12]
            scene.target[0,ids]=torch.tensor(command,device=scene.sim.device,dtype=torch.float32)
            for _ in range(stride):tick()
        if task=='put_bottle_in_shelf' and phase in ('lift','raise_clearance','place_approach','place_lower'):
            destination[7:12]=close[7:12]
    def retreat_cartesian(destination,seconds):
        # 关节空间插值会使手指在撤出过程中向架底下弯；用连续 IK 保持腕部直线/姿态。
        current=scene.target[0,ids].cpu().numpy().copy()
        start=fk.fk(current[:6],'connector_r2_link')
        rotation_delta=Rotation.from_matrix(destination[:3,:3]@start[:3,:3].T).as_rotvec()
        stride=scene.cfg['control_decimation'];steps=round(seconds/scene.dt)
        if steps%stride:raise ValueError('Retreat duration must align with control period')
        print('EXPERT_CARTESIAN',phase,seconds,flush=True)
        for i in range(0,steps,stride):
            a=(i+stride)/steps;a=a*a*(3-2*a)
            pose=start.copy();pose[:3,3]=start[:3,3]+a*(destination[:3,3]-start[:3,3])
            pose[:3,:3]=Rotation.from_rotvec(a*rotation_delta).as_matrix()@start[:3,:3]
            current[:6]=arm_for(pose,current[:6])
            if clearance is not None:
                hit=clearance.collision(current)
                if hit:raise RuntimeError('Cartesian shelf precheck rejected '+phase+': '+hit)
            scene.target[0,ids]=torch.tensor(current,device=scene.sim.device,dtype=torch.float32)
            for _ in range(stride):tick()
    try:
        phase='pregrasp'
        if task=='put_bottle_in_shelf':
            # 回合初态设在已求解的上方预抓握位，不将无规划的跨桌扫掠当作示范。
            initial=scene.robot.data.joint_pos.clone()
            initial[0,ids]=torch.tensor(pre_q,dtype=torch.float32,device=scene.sim.device)
            for name,spec in scene.specs.items():
                if spec['mimic']:
                    m=spec['mimic'];j=scene.robot.joint_names.index(name);k=scene.robot.joint_names.index(m['joint'])
                    initial[0,j]=float(m['multiplier'])*initial[0,k]+float(m.get('offset',0))
            scene.robot.write_joint_state_to_sim(initial,torch.zeros_like(initial));scene.target=initial.clone();scene.robot.update(scene.dt)
            for _ in range(240):tick()
        else:move(pre_q,3.)
        snapshot('pregrasp')
        phase='approach';move(open_q,2.);snapshot('approach')
        phase='close';move(q,1.)
        # 轻微过闭合形成法向载荷，不注入人工力；过大载荷停止。
        close=q.copy();close[grip_slice]=np.minimum(planner.upper[grip_slice],close[grip_slice]+(.02 if task=='put_bottle_in_shelf' else .05))
        phase='hold';move(close,1.);snapshot('hold')
        if task=='put_bottle_in_shelf':
            # 只对缺少有效区域承载的手指小步闭合；观测来自已完成物理步。
            # 不改传感器覆盖、不增加虚构力、不允许非传感外壳协助夹持。
            load=np.linalg.norm(np.asarray(rows[-1]['force_local_sensor_N']),axis=-1)
            if np.any(load<.1):
                phase='grasp_adjust';stable=0;stride=scene.cfg['control_decimation']
                for _ in range(45):
                    load=np.linalg.norm(np.asarray(rows[-1]['force_local_sensor_N']),axis=-1)
                    valid=(load>.1)&(np.asarray(rows[-1]['contact_count'])>0)
                    stable=stable+1 if valid.all() else 0
                    if stable>=9:break
                    close[7:12]=np.minimum(np.minimum(planner.upper[7:12],q[7:12]+.10),close[7:12]+np.where(valid,0.,.002))
                    hit=clearance.collision(close)
                    if hit:raise RuntimeError('Grasp adjustment shelf precheck: '+hit)
                    scene.target[0,ids]=torch.tensor(close,device=scene.sim.device,dtype=torch.float32)
                    for _ in range(stride):tick()
        if task=='pull_out_key':
            center,rotation=scene.sensor_frames();detail=[]
            for i,sensor in enumerate(scene.sensors[:2]):
                nf,pts,normals,sep,cnt,start=sensor.contact_physx_view.get_contact_data(scene.dt)
                count=int(cnt[0,0]);offset=int(start[0,0]);pp=pts[offset:offset+count].clone()
                body=scene.robot.data.body_link_pose_w[0,scene.robot.body_names.index(planner.regions[i]['source_link'])].cpu().numpy()
                rr=Rotation.from_quat(body[[4,5,6,3]]).as_matrix()
                detail.append({'raw_points_world':pp.cpu().tolist(),'raw_points_sensor':((pp-center[0,i])@rotation[0,i]).cpu().tolist(),
                    'raw_normal_force_N':nf[offset:offset+count].cpu().tolist(),'body_pose':body.tolist(),
                    'actual_reference_world':(body[:3]+rr@planner.refs[i]).tolist()})
            (out/'key_contact_geometry.json').write_text(json.dumps(detail,indent=2))
        if task=='put_bottle_in_shelf':
            lift=T.copy();lift[2,3]+=.08;lift_q=close.copy();lift_q[:6]=arm_for(lift,q[:6]);phase='lift';move(lift_q,2.);snapshot('lift')
            # 抬升末段必须确实由五个传感区域共同承载，才继续放置。
            last=rows[-round(.5/scene.dt):]
            all_loaded=[all(np.linalg.norm(f)>.05 and c>0 for f,c in zip(r['force_local_sensor_N'],r['contact_count'])) for r in last]
            if sum(all_loaded)<len(last)*.8:raise RuntimeError('Five-finger sustained grasp gate failed; do not continue placing')
            if full_task:
                sampling=scene.task_geometry['task_config'].get('sampling',{})
                relative_shift=np.r_[(np.asarray(sampling.get('fixture_offset_mm',[0,0]))-np.asarray(sampling.get('object_offset_mm',[0,0])))*.001,0.]
                for name,delta,seconds in [('raise_clearance',[.05,0,.23],3.),('place_approach',[.2,0,.23],4.),('place_lower',[.2,0,.21],2.)]:
                    goal=T.copy();goal[:3,3]+=np.asarray(delta)+(relative_shift if name!='raise_clearance' else 0.);desired=close.copy();desired[:6]=arm_for(goal,scene.robot.data.joint_pos[0,scene.arm_ids].cpu().numpy())
                    phase=name;move(desired,seconds);snapshot(name)
                released=desired.copy()
                # 架内先松开指腹，拇指对掌角保持；完全打开会让拇指扫到架底。
                released[7:12]=np.maximum(planner.lower[7:12],released[7:12]-.45)
                phase='release';move(released,2.)
                # 沿瓶身到腕部的方向退出，完整打开拇指对掌关节，避免仍包住瓶身。
                retreat=goal.copy()
                bottle=target.data.root_pos_w[0].cpu().numpy()
                away=(goal[:3,3]+np.asarray(scene.cfg['base_position'])-bottle)
                away[2]=0.;away=away/max(np.linalg.norm(away),1e-6)*.15
                retreat[:3,3]+=away
                phase='retreat';retreat_cartesian(retreat,4.)
                released[:6]=scene.target[0,scene.arm_ids].cpu().numpy()
                released[6:]=np.clip(np.zeros(6),planner.lower[6:],planner.upper[6:])
                phase='open_clear';move(released,1.)
                phase='settle'
                for _ in range(480):tick()
                snapshot('final')
                pose=target.data.root_pose_w[0].cpu().numpy();rot=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
                velocity=target.data.root_vel_w[0].cpu().numpy()
                from task_acceptance import bottle_acceptance
                task_result=bottle_acceptance(rows,scene.task_geometry,scene.dt)
        else:
            phase='grasp_settle';move(close,1.)
            last=rows[-round(.5/scene.dt):]
            held=[all(np.linalg.norm(f)>.05 and c>0 for f,c in zip(r['force_local_sensor_N'][:2],r['contact_count'][:2])) for r in last]
            if sum(held)<.8*len(held):raise RuntimeError('Key two-finger tactile grasp gate failed')
            if full_task:
                initial_pose=target.data.root_pose_w[0].cpu().numpy().copy()
                key_yaw=Rotation.from_quat(initial_pose[[4,5,6,3]]).as_euler('xyz')[2]
                stride=scene.cfg['control_decimation'];control_dt=scene.dt*stride
                current=close[:6].copy();hand=close[6:].copy();base=np.asarray(scene.cfg['base_position'])
                fixture_yaw=scene.task_geometry['fixture_yaw']
                fixture_rotation=Rotation.from_euler('z',fixture_yaw).as_matrix()
                center_goal=scene.task_geometry['fixture_position']+fixture_rotation@np.array([-.0025,0,.0785])
                servo_report={}
                def key_servo(position,rotation,seconds,stop=False):
                    nonlocal current,hand
                    print('EXPERT_SERVO',phase,flush=True);stable=0
                    for j in range(round(seconds/control_dt)):
                        pose=target.data.root_pose_w[0].cpu().numpy();actual=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
                        ep=position-pose[:3];er=Rotation.from_matrix(rotation@actual.T).as_rotvec()
                        stationary=not stop;yaw_span=None
                        if stop and len(rows)>=60 and all(r['phase']==phase for r in rows[-60:]):
                            history=np.asarray([r['object_pose'] for r in rows[-60:]])
                            angles=Rotation.from_quat(history[:,[4,5,6,3]]).as_euler('xyz')[:,2]
                            yaw_span=float(np.ptp(np.unwrap(angles)))
                            stationary=yaw_span<.015
                        # 硬止挡接触会约束中心位置：允许2mm接触位移，但仍要求角度到位、
                        # 持续静止及真实钥匙/槽接触；回退和拔出仍用0.7mm位置误差。
                        stop_contact=any(any('/World/Target' in p for p in pair) for pair in fixture_phases.get(phase,()))
                        position_limit=.002 if stop else .0007
                        stable=stable+1 if stationary and (not stop or stop_contact) and np.linalg.norm(ep)<position_limit and np.linalg.norm(er)<(.03 if stop else .02) else 0
                        if stable>=8:
                            servo_report[phase]={'position_error_m':float(np.linalg.norm(ep)),'rotation_error_rad':float(np.linalg.norm(er)),'steps':j*stride,'stop_yaw_span_last_025s_rad':yaw_span}
                            return
                        # 真值只供脚本专家反馈；下发的仍是真实关节目标，不写物体状态。
                        dp=ep*.15;dp*=min(1.,.00025/max(np.linalg.norm(dp),1e-12))
                        dr=er*.15;dr*=min(1.,.012/max(np.linalg.norm(dr),1e-12))
                        correction=Rotation.from_rotvec(dr).as_matrix()
                        # 使用实测关节作为增量起点，避免在硬止挡上累计不可实现的位置指令。
                        measured_arm=scene.robot.data.joint_pos[0,scene.arm_ids].cpu().numpy()
                        tool=fk.fk(measured_arm,'connector_r2_link');pivot=pose[:3]-base
                        goal=tool.copy();goal[:3,3]=pivot+correction@(tool[:3,3]-pivot)+dp;goal[:3,:3]=correction@tool[:3,:3]
                        current=arm_for(goal,measured_arm)
                        load=np.linalg.norm(np.array(rows[-1]['force_local_sensor_N'])[:2],axis=-1)
                        hand[1:3]+=np.clip(.001*(3.-load),-.005,.003)
                        hand[1:3]=np.clip(hand[1:3],q[7:9]-.05,q[7:9]+.12)
                        command=np.r_[current,hand];scene.target[0,ids]=torch.tensor(command,device=scene.sim.device,dtype=torch.float32)
                        for _ in range(stride):tick()
                        if j%30==0:print('KEY_SERVO_PROGRESS',phase,j,'position_mm',np.linalg.norm(ep)*1000,'rotation_deg',np.degrees(np.linalg.norm(er)),flush=True)
                    raise RuntimeError('Key object feedback did not converge: '+phase)
                phase='seat_alignment';key_servo(center_goal,Rotation.from_euler('z',key_yaw).as_matrix(),4.)
                phase='rotate_to_stop';key_servo(center_goal,Rotation.from_euler('z',fixture_yaw+.11).as_matrix(),10.,stop=True);snapshot('rotated')
                phase='backoff';key_servo(center_goal,Rotation.from_euler('z',fixture_yaw+.02).as_matrix(),4.);snapshot('backoff')
                phase='pull';key_servo(center_goal+fixture_rotation@np.array([0,0,.045]),Rotation.from_euler('z',fixture_yaw+.02).as_matrix(),10.);snapshot('pulled')
                pull=scene.target[0,ids].cpu().numpy().copy()
                phase='extracted_hold';move(pull,2.);snapshot('final')
                last=rows[-round(1./scene.dt):];pp=np.array([r['object_pose'] for r in last]);rr=Rotation.from_quat(pp[:,[4,5,6,3]]).as_matrix()
                loaded=[all(np.linalg.norm(f)>.05 and c>0 for f,c in zip(r['force_local_sensor_N'][:2],r['contact_count'][:2])) for r in last]
                # 原始钥匙最低点 -52.85 mm；槽顶在初始钥匙原点下方23.5 mm。
                vertices=scene.task_geometry['target_vertices'];world=np.einsum('nij,vj->nvi',rr,vertices)+pp[:,None,:3]
                bottom=world[:,:,2].min(1);slot_top=float(scene.task_geometry['fixture_position'][2]+scene.task_geometry['fixture_vertices'][:,2].max())
                task_result={'success':bool(np.min(bottom-slot_top)>.003 and min(rr[:,2,2])>.965 and np.mean(loaded)>.95),
                    'minimum_shaft_clearance_m':float(np.min(bottom-slot_top)), 'two_finger_loaded_hold_fraction':float(np.mean(loaded)),
                    'final_key_pose':pp[-1].tolist(),'initial_key_yaw_rad':float(key_yaw),'object_feedback_phases':servo_report,
                    'scope':'physical extraction/hold candidate; stop mechanism and penetration audit separate'}
        completed=True
    finally:
        (out/'diagnostic_trajectory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        force=np.array([r['force_local_sensor_N'] for r in rows]);counts=np.array([r['contact_count'] for r in rows])
        summary={'accepted_for_training':False,'task_success':False,'reason':'diagnostic, not approved training data','task_evaluation':task_result,
          'physics_samples':len(rows),'dt':scene.dt,'finger_order':adapter.cfg['finger_order'],
          'peak_force_N':np.linalg.norm(force,axis=-1).max(0).tolist() if len(rows) else [],
          'contact_steps':(counts>0).sum(0).tolist() if len(rows) else [],'object_root_height_change_m':float(target.data.root_pos_w[0,2])-start_z}
        summary['observed_target_collision_pairs']=sorted(pairs)
        summary['observed_fixture_collision_pairs']=sorted(fixture_pairs)
        summary['fixture_collision_pairs_by_phase']={k:sorted(v) for k,v in fixture_phases.items()}
        # 有力接触需同时有区域内接触点，单纯 count>0 或刚好贴合不能当作受力。
        loaded=(np.linalg.norm(force,axis=-1)>.05)&(counts>0) if len(rows) else np.zeros((0,5),bool)
        summary['loaded_steps_gt_005N']=loaded.sum(0).tolist()
        summary['all_five_loaded_duration_s']=float(loaded.all(1).sum()*scene.dt)
        summary['required_grasp_profile']='five_finger_bottle_body_v1' if task=='put_bottle_in_shelf' else 'key_pinch_v1'
        run=longest=0
        for valid,row in zip(loaded.all(1),rows):
            run=run+1 if valid and row['phase'] in ('hold','lift','raise_clearance','place_approach') else 0
            longest=max(longest,run)
        summary['all_five_loaded_longest_grasp_run_s']=float(longest*scene.dt)
        summary['five_finger_grasp_verified']=bool(task=='put_bottle_in_shelf' and longest*scene.dt>=.5)
        summary['measured_joint_names']=scene.robot.joint_names
        summary['active_command_names']=[scene.robot.joint_names[j] for j in ids]
        summary['config_hash']=adapter.config_hash
        summary['recording_scope']='240 Hz physics + 30 Hz held joint commands and synchronized global/wrist/side RGB' if recorder else '240 Hz diagnostic physics, 30 Hz held commands; phase RGB only'
        if recorder:recorder.close(summary,completed)
        summary['expert_information']='Privileged target pose and official collision geometry used for scripted grasp planning'
        (out/'probe_summary.json').write_text(json.dumps(summary,indent=2))
        print('TACTILE_GRASP_PROBE',json.dumps(summary),flush=True)
