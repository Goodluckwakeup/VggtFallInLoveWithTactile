"""基于官方传感表面求候选抓握；IK 成功不是接触/任务成功。
只优化关节目标，不移动仿真工件。返回值必须经过物理回归验证。
"""
import json
import os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pathlib import Path
import sys
ROOT=Path(os.environ.get('UNIVTAC_PROJECT_ROOT',str(Path(__file__).resolve().parents[2])))
LEGACY=Path('/home/wz/franka_tactile_task')
sys.path.insert(0,str(LEGACY/'src'))
from powerstrip_exploration import FingerKinematics
HAND=['left_thumb_metacarpal_joint','left_thumb_proximal_joint','left_index_proximal_joint','left_middle_proximal_joint','left_ring_proximal_joint','left_pinky_proximal_joint']

class GraspPlanner:
    def __init__(self,sensors,base):
        self.base=np.asarray(base)
        self.fks=[FingerKinematics(r,[0]*6) for r in sensors['regions']]
        self.regions=sensors['regions']
        self.names=self.fks[0].arm+HAND
        self.lower=np.array([float(self.fks[0].joints[n].find('limit').get('lower')) for n in self.names])
        self.upper=np.array([float(self.fks[0].joints[n].find('limit').get('upper')) for n in self.names])
        self.refs=[fk.front.mean(0) for fk in self.fks]
        self.normals_local=[fk.basis[:,2].copy() for fk in self.fks]
        import trimesh
        from itertools import product
        self.hand_collision_shapes=None
        self.clearance_shapes={
            'd405_link':np.array(list(product([-.021,.021],[-.021,.021],[-.023,0]))),
            'connector_r2_link':np.asarray(trimesh.load(LEGACY/'assets/connector_r2/connector_m.stl').convex_hull.vertices)}
    def frames(self,q):
        centers=[];normals=[]
        for fk,ref,normal in zip(self.fks,self.refs,self.normals_local):
            fk.hand=dict(zip(HAND,q[6:]))
            T=fk.fk(q[:6],fk.region['source_link'])
            centers.append(T[:3,3]+T[:3,:3]@ref+self.base)
            normals.append(T[:3,:3]@normal)
        return np.array(centers),np.array(normals)
    def clearance(self,q):
        fk=self.fks[0];fk.hand=dict(zip(HAND,q[6:]));lowest=[]
        for link,vertices in self.clearance_shapes.items():
            T=fk.fk(q[:6],link)
            lowest.append(float(np.min(vertices@T[2,:3]+T[2,3]+self.base[2])))
        return np.array(lowest)
    def load_hand_collisions(self):
        import trimesh,xml.etree.ElementTree as ET
        xml=ET.parse(LEGACY/'assets/piper_x_revo2_left.urdf').getroot();shapes=[]
        for link in xml.findall('link'):
            name=link.get('name')
            if not name.startswith('left_'):continue
            for col in link.findall('collision'):
                mesh=col.find('geometry/mesh')
                if mesh is None:continue
                v=np.array(trimesh.load(LEGACY/'assets'/mesh.get('filename')).convex_hull.vertices)
                v*=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                origin=col.find('origin')
                if origin is not None:
                    v=v@Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix().T+np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                shapes.append((name,v))
        self.hand_collision_shapes=shapes
    def key_fixture_clearance(self,q,key_position):
        if self.hand_collision_shapes is None:self.load_hand_collisions()
        fk=self.fks[0];fk.hand=dict(zip(HAND,q[6:]));gaps=[]
        for link,v in self.hand_collision_shapes:
            T=fk.fk(q[:6],link);world=v@T[:3,:3].T+T[:3,3]+self.base
            # 原始钥匙座包围圆柱(半径50mm、高55mm)，夹持头高于座顶约23.5mm。
            radial=np.linalg.norm(world[:,:2]-key_position[:2],axis=-1)-.054
            above=world[:,2]-(key_position[2]-.0195)
            gaps.append(np.min(np.maximum(radial,above)))
        return np.asarray(gaps)
    def solve(self,task,pose,home,seed=17,attempts=12,key_side=1,fixture_yaw=0.):
        R=Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix();p=np.array(pose[:3])
        if task=='pull_out_key':
            # 细小钥匙使用实际前表面顶点，而非整片曲面顶点均值（均值可能落在胶皮内部）。
            for i in (0,1):
                fk=self.fks[i];center=np.asarray(fk.region['sensor_center_local_m'])
                uvn=(fk.front-center)@fk.basis
                tip_u=.009 if i==0 else .008
                band=.0015 if i==0 else .0006
                central=(np.abs(uvn[:,0]-tip_u)<band)&(np.abs(uvn[:,1])<.0025)
                choices=np.flatnonzero(central)
                if not len(choices):raise RuntimeError('No physical front vertices near fingertip grasp point')
                best=choices[np.argmin(uvn[choices,2])]
                self.refs[i]=fk.front[best].copy()
                # 曲面指尖处的法线与整片均值可相差30度；规划使用实际顶点法线。
                # 触觉输出仍使用固定的已记录传感器坐标系，两者不能混淆。
                import trimesh
                mesh=trimesh.load(LEGACY/fk.region['source_mesh'])
                vertex=int(np.argmin(np.linalg.norm(mesh.vertices-self.refs[i],axis=1)))
                self.normals_local[i]=-mesh.vertex_normals[vertex].copy()
            points=np.array([[0,-.005,0],[0,.005,0]])*key_side;normals=np.array([[0,-1,0],[0,1,0]])*key_side;fingers=[0,1]
        else:
            angles=np.deg2rad([-90,35,65,95,125]);normals=np.c_[np.cos(angles),np.sin(angles),np.zeros(5)]
            points=.025*normals;points[:,2]=[.065,.085,.065,.045,.025];fingers=list(range(5))
        points=points@R.T+p;normals=normals@R.T
        nominal=np.r_[home,[1.1,.65,.65,1.3,1.3,1.3] if task=='pull_out_key' else [1.1,.65,.65,.65,.65,.65]]
        candidates=[];rng=np.random.default_rng(seed)
        def residual(q):
            c,n=self.frames(q)
            wrist=self.fks[0].fk(q[:6],'connector_r2_link')[:3,3]+self.base
            if task=='put_bottle_in_shelf':
                local=(c[fingers]-p)@R
                radial=local.copy();radial[:,2]=0
                radius=np.linalg.norm(radial,axis=1)
                radial/=np.maximum(radius[:,None],1e-8)
                ns=radial@R.T
                return np.r_[(radius-.025)*100,(local[:,2]-[.065,.085,.065,.045,.025])*15,np.maximum(0,.022-local[:,2])*100,np.maximum(0,local[:,2]-.095)*100,
                    ((n[fingers]-ns)*1.5).ravel(),max(0,np.dot(radial[0],radial[1])+.3)*2,
                    max(0,p[2]+.06-wrist[2])*30,(q-nominal)*.006,np.maximum(0,self.base[2]+.008-self.clearance(q))*150]
            local=(c[fingers]-p)@R
            # 钥匙夹持面内允许滑动选点，但不越出原始小头部范围；禁止扩大资产。
            return np.r_[(local[:,1]-np.array([-.005,.005])*key_side)*150,
                np.maximum(0,np.abs(local[:,0])-.006)*150,
                np.maximum(0,np.abs(local[:,2]-.002)-.004)*150,
                (local[:,[0,2]]-[0,0]).ravel()*60,((n[fingers]-normals)*1.5).ravel(),
                max(0,p[2]+.06-wrist[2])*30,(q-nominal)*.006,np.maximum(0,self.base[2]+.008-self.clearance(q))*150,np.maximum(0,-self.key_fixture_clearance(q,p))*200]
        for i in range(attempts):
            initial=nominal if i==0 else nominal+rng.normal(0,.6,12)
            initial=np.clip(initial,self.lower+1e-5,self.upper-1e-5)
            future_error=None
            if task=='pull_out_key':
                # 联合求解夹持姿态与转到拔出方向后的臂姿，避免起点可达而途中撞关节限位。
                yaw=Rotation.from_matrix(R).as_euler('xyz')[2]
                rz=Rotation.from_euler('z',fixture_yaw-yaw+.32).as_matrix();pivot=p-self.base
                def joint_residual(x):
                    start=self.fks[0].fk(x[:6],'connector_r2_link')
                    goal=start.copy();goal[:3,:3]=rz@start[:3,:3];goal[:3,3]=pivot+rz@(start[:3,3]-pivot)
                    end=self.fks[0].fk(x[12:18],'connector_r2_link')
                    extra=np.r_[(end[:3,3]-goal[:3,3])*500,Rotation.from_matrix(end[:3,:3]@goal[:3,:3].T).as_rotvec()*20]
                    pull_rz=Rotation.from_euler('z',fixture_yaw-yaw+.25).as_matrix()
                    pull_goal=start.copy();pull_goal[:3,:3]=pull_rz@start[:3,:3]
                    pull_goal[:3,3]=pivot+pull_rz@(start[:3,3]-pivot)+[0,0,.05]
                    pull_end=self.fks[0].fk(x[18:24],'connector_r2_link')
                    pull_extra=np.r_[(pull_end[:3,3]-pull_goal[:3,3])*500,Rotation.from_matrix(pull_end[:3,:3]@pull_goal[:3,:3].T).as_rotvec()*20]
                    return np.r_[residual(x[:12]),extra,pull_extra]
                xx=np.r_[initial,initial[:6],initial[:6]];lo=np.r_[self.lower,self.lower[:6],self.lower[:6]];hi=np.r_[self.upper,self.upper[:6],self.upper[:6]]
                fit=least_squares(joint_residual,xx,bounds=(lo,hi),max_nfev=220)
                future_error=float(np.linalg.norm(fit.fun[-12:]));fit.x=fit.x[:12]
            else:
                fit=least_squares(residual,initial,bounds=(self.lower,self.upper),max_nfev=140)
            c,n=self.frames(fit.x)
            if task=='put_bottle_in_shelf':
                local=(c[fingers]-p)@R;radial=local.copy();radial[:,2]=0
                radial/=np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-8)
                normals=radial@R.T;points=radial*.025;points[:,2]=np.clip(local[:,2],.022,.095);points=points@R.T+p
            if task=='pull_out_key':
                local=(c[fingers]-p)@R
                surface=local.copy();surface[:,0]=np.clip(surface[:,0],-.006,.006)
                surface[:,1]=np.array([-.005,.005])*key_side;surface[:,2]=np.clip(surface[:,2],-.002,.006)
                points=surface@R.T+p
            err=np.linalg.norm(c[fingers]-points,axis=-1)
            candidates.append({'q':fit.x.tolist(),'future_pose_residual':future_error,'payload_min_z_world_m':self.clearance(fit.x).tolist(),'target_points_world_m':points.tolist(),'target_normals_world':normals.tolist(),'max_position_error_m':float(max(err)),'normal_dot':np.sum(n[fingers]*normals,axis=-1).tolist(),'cost':float(np.linalg.norm(fit.fun))})
        # 当前桌面/架子布局：从机器人侧接近，避免正 joint5 分支的腕部横跨架子前壁。
        # 这是场景专用分支约束，仍须在 PhysX 完整轨迹中检查碰撞。
        eligible=[x for x in candidates if x['q'][4]<0 and x['max_position_error_m']<.004 and min(x['normal_dot'])>.7] if task=='put_bottle_in_shelf' else candidates
        if not eligible:raise RuntimeError('No tactile grasp on the configured robot-side arm branch')
        best=min(eligible,key=lambda x:x['cost'])
        return {**best,'fingers':fingers,'surface_reference_local_m':[x.tolist() for x in self.refs],'planning_contact_normal_local':[x.tolist() for x in self.normals_local],'candidates':candidates,'status':'kinematic_candidate_only','grasp_profile':'five_finger_bottle_body_v1' if task=='put_bottle_in_shelf' else 'key_pinch_v1'}

if __name__=='__main__':
    import argparse
    pa=argparse.ArgumentParser();pa.add_argument('--task',required=True);pa.add_argument('--attempts',type=int,default=12);a=pa.parse_args()
    cfg=json.loads((ROOT/'configs/sim/univtac_review.json').read_text());sensors=json.loads((LEGACY/cfg['sensor_config']).read_text());robot=json.loads((LEGACY/cfg['robot_config']).read_text())
    task=cfg['tasks'][a.task];xyz=np.array(task['object_xyz'])+cfg['task_translation_world_m']
    if a.task=='put_bottle_in_shelf':xyz[2]=robot['table_top_z']+.00005
    yaw=-np.pi/3 if a.task=='pull_out_key' else 0
    planner=GraspPlanner(sensors,robot['base_position']);result=planner.solve(a.task,[*xyz,np.cos(yaw/2),0,0,np.sin(yaw/2)],cfg['review_arm_home_rad'],attempts=a.attempts)
    out=ROOT/'logs/data_generation'/f'{a.task}_grasp_plan.json';out.write_text(json.dumps(result,indent=2));print(out,result['max_position_error_m'],result['normal_dot'],flush=True)
