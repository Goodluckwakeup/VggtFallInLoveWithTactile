"""原始多模态 HDF5：240 Hz 物理流、30 Hz 控制/三相机流。
观测采集完毕后才执行已记录的关节目标；不在此处混入成功 BC 标签。
坐标/单位、有效性和特权真值分组保存。原始 RGB 不缩放、不提前归一化。
"""
import hashlib,json
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def transform(pose):
    T=np.eye(4);T[:3,3]=pose[:3];T[:3,:3]=Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix();return T

def pose7(T):
    q=Rotation.from_matrix(T[:3,:3]).as_quat();return np.r_[T[:3,3],q[3],q[:3]]

class EpisodeRecorder:
    def __init__(self,out,scene,side,planner,task):
        self.out=Path(out);self.scene=scene;self.cameras={'global':scene.camera,'wrist':scene.wrist_camera,'side':side}
        # Overview/side CameraCfg 默认不刷新位姿；采集外参必须显式开启。
        for cam in self.cameras.values():
            if cam is None:raise RuntimeError('All three cameras are required')
            cam.cfg.update_latest_camera_pose=True
        self.planner=planner;self.task=task;self.dt=scene.dt;self.stride=scene.cfg['control_decimation']
        self.f=h5py.File(self.out/'episode.h5','w');self.frames=0;self.data={};self.previous=None
        self.ids=scene.arm_ids+scene.hand_ids
        q=scene.robot.data.joint_pos[0,self.ids].cpu().numpy();fk=planner.fks[0]
        self.connector_to_palm=np.linalg.inv(fk.fk(q[:6],'connector_r2_link'))@fk.fk(q[:6],'left_base_link')
        self.f.attrs['schema']='univtac_revo2_raw_v1';self.f.attrs['complete']=False;self.f.attrs['accepted_for_training']=False
        self.f.attrs['run_config']=(self.out/'run_config.json').read_text()
        self.f.attrs['task']=task;self.f.attrs['instruction']='Pick up the bottle and place it inside the shelf.' if task=='put_bottle_in_shelf' else 'Rotate the key until it reaches the stop, then pull it out.'
        self.f.attrs['physics_dt_s']=self.dt;self.f.attrs['control_dt_s']=self.dt*self.stride
        self.f.attrs['action_definition']='12 absolute active joint position targets (rad), held for 8 physics steps; observed state is measured'
        self.f.attrs['observation_order']='capture physics state and RGB, then execute current action; no future frames'
        self.f.attrs['finger_order']=json.dumps(['thumb','index','middle','ring','little'])
        self.f.attrs['source_finger_order']=json.dumps(scene.sensor_config['finger_order'])
        self.f.attrs['joint_names']=json.dumps(scene.robot.joint_names)
        self.f.attrs['active_joint_names']=json.dumps([scene.robot.joint_names[i] for i in self.ids])
        self.f.attrs['end_effector_frame']='left_base_link (palm), relative to robot root/base; quaternion wxyz'
        self.f.attrs['tip_reference']='official front surface reference point attached to each touch link; axes are touch link axes'
        self.f.attrs['tip_reference_local_m']=json.dumps([v.tolist() for v in planner.refs])
        self.f.attrs['sensor_config']=json.dumps(scene.sensor_config)
        self.f.attrs['scene_config']=json.dumps(scene.cfg)
        self.f.attrs['tactile_units']='N,N,rad; angle is simulation-local, not SDK calibrated'
        self.f.attrs['force_source']='PhysX contact point forces plus friction anchors, filtered by official front geometry; proxy, not capacitance'
        source=Path(__file__).parent
        self.f.attrs['code_sha256']=json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')})
    def append(self,name,value):
        self.data.setdefault(name,[]).append(value)
    def record(self,index,phase,force,centers,sensor_rot,target):
        scene=self.scene;robot=scene.robot;t=index*self.dt
        base=transform(robot.data.root_pose_w[0].cpu().numpy());inv=np.linalg.inv(base)
        tip=[];rots=[]
        for r,ref in zip(scene.sensor_config['regions'],self.planner.refs):
            body=transform(robot.data.body_link_pose_w[0,robot.body_names.index(r['source_link'])].cpu().numpy())
            T=inv@body;tip.append(T[:3,:3]@ref+T[:3,3]);rots.append(T[:3,:3])
        tip=np.array(tip);rots=np.array(rots)
        if self.previous is None:linear=np.zeros((5,3));angular=np.zeros((5,3));velocity_valid=False
        else:
            oldp,oldr=self.previous;linear=(tip-oldp)/self.dt
            angular=np.stack([Rotation.from_matrix(a@b.T).as_rotvec()/self.dt for a,b in zip(rots,oldr)]);velocity_valid=True
        self.previous=(tip.copy(),rots.copy())
        fs=force['force_local'][0].cpu().numpy();rs=sensor_rot[0].cpu().numpy()
        fbase=np.einsum('ij,fjk,fk->fi',inv[:3,:3],rs,fs)
        ftip=np.einsum('fji,fj->fi',rots,fbase)
        tactile=force['proxy'][0].cpu().numpy().copy();tactile[:,2]=np.deg2rad(tactile[:,2])
        palm=inv@transform(robot.data.body_link_pose_w[0,robot.body_names.index('connector_r2_link')].cpu().numpy())@self.connector_to_palm
        values={'physics/time_s':t,'physics/step':index,'physics/phase':phase,
          'physics/joint_position_rad':robot.data.joint_pos[0].cpu().numpy().copy(),
          'physics/joint_velocity_rad_s':robot.data.joint_vel[0].cpu().numpy().copy(),
          'physics/action_joint_target_rad':scene.target[0,self.ids].cpu().numpy().copy(),
          'physics/end_effector_pose_base_wxyz':pose7(palm),
          'physics/tip_position_base_m':tip,'physics/R_base_from_tip':rots,
          'physics/tip_linear_velocity_base_m_s':linear,'physics/tip_angular_velocity_base_rad_s':angular,
          'physics/velocity_valid':velocity_valid,'physics/tactile_N_N_rad':tactile,
          'physics/force_local_tip_N':ftip,'physics/force_local_sensor_N':fs,
          'physics/tactile_valid':np.ones(5,dtype=bool),'physics/pose_valid':np.ones(5,dtype=bool),
          'physics/direction_valid':force['direction_valid'][0].cpu().numpy().copy(),
          'physics/contact_count':force['contact_count'][0].cpu().numpy().copy(),
          'privileged/object_pose_world_wxyz':target.data.root_pose_w[0].cpu().numpy().copy(),
          'privileged/object_velocity_world':target.data.root_vel_w[0].cpu().numpy().copy()}
        for k,v in values.items():self.append(k,v)
        if index%self.stride:return
        scene.sync_wrist_camera()
        for _ in range(4 if self.frames==0 else 2):scene.sim.render()
        for name,cam in self.cameras.items():
            if cam is None:raise RuntimeError('Missing '+name+' camera')
            cam.update(self.dt*self.stride,force_recompute=True)
            d=cam.data;rgb=d.output['rgb'][0,...,:3].cpu().numpy().astype(np.uint8)
            if rgb.std()<3:raise RuntimeError('Blank '+name+' frame')
            key=f'images/{name}/rgb'
            if key not in self.f:self.f.create_dataset(key,shape=(0,*rgb.shape),maxshape=(None,*rgb.shape),chunks=(1,*rgb.shape),dtype='u1',compression='lzf')
            ds=self.f[key];ds.resize(self.frames+1,axis=0);ds[self.frames]=rgb
            wc=transform(np.r_[d.pos_w[0].cpu().numpy(),d.quat_w_ros[0].cpu().numpy()])
            self.append(f'calibration/{name}/K_raw',d.intrinsic_matrices[0].cpu().numpy().copy())
            self.append(f'calibration/{name}/T_camera_from_base',np.linalg.inv(wc)@base)
            self.append(f'images/{name}/capture_time_s',t);self.append(f'images/{name}/available_time_s',t)
        self.append('control/time_s',t);self.append('control/physics_index',index)
        self.append('control/action_joint_target_rad',values['physics/action_joint_target_rad'])
        self.append('control/state_active_joint_position_rad',values['physics/joint_position_rad'][self.ids])
        self.frames+=1
    def close(self,summary,complete):
        for name,values in self.data.items():
            if name.endswith('/phase'):self.f.create_dataset(name,data=np.asarray(values,dtype=object),dtype=h5py.string_dtype('utf-8'))
            else:self.f.create_dataset(name,data=np.asarray(values),compression='lzf')
        self.f.attrs['complete']=bool(complete);self.f.attrs['summary']=json.dumps(summary)
        self.f.attrs['camera_convention']='ROS optical +x right +y down +z forward; raw pinhole RGB, no distortion/resize/crop'
        self.f.attrs['success_annotation']='diagnostic expert checks; training acceptance needs independent audit'
        self.f.flush();self.f.close()
