"""Bench2Dex 全集接口：机器人命名、主动动作、指尖槽位与相机统一。

接口只做有来源的转换；未知机器人、缺失观测或未提供标定时明确失败。
"""
from dataclasses import dataclass
from pathlib import Path
import io,json,re
import numpy as np
from PIL import Image
from .bench2dex_geometry import URDFKinematics,OPTICAL_FROM_RAW,base_from_camera_raw
from .bench2dex_dataset import resize_pad,effective_definitions
from ..geometry.wrist_rectification import WristRectifier


def text(value):
    return value.decode() if isinstance(value,bytes) else str(value)


def names(dataset):return [text(v) for v in dataset[:]]


def canonical_name(name):return re.sub(r'[^a-zA-Z0-9_]', '_',name)


def select_names(source, target):
    # Isaac 会把 URDF 中的点等字符替换为下划线；冲突时禁止静默选错。
    mapped={canonical_name(n):i for i,n in enumerate(source)}
    if len(mapped)!=len(source):raise ValueError('joint-name sanitization collision')
    try:return [mapped[canonical_name(n)] for n in target]
    except KeyError as error:raise ValueError(f'missing joint {error.args[0]}') from error


@dataclass
class QuantileNormalizer:
    q01: np.ndarray
    q99: np.ndarray

    def __post_init__(self):
        self.q01=np.asarray(self.q01,np.float32);self.q99=np.asarray(self.q99,np.float32)
        if self.q01.shape!=self.q99.shape or self.q01.ndim!=1 or not np.isfinite([self.q01,self.q99]).all() or (self.q99<self.q01).any():
            raise ValueError('invalid per-robot normalization')

    def normalize(self,x):return (2*(x-self.q01)/(self.q99-self.q01+1e-6)-1).astype(np.float32)
    def unnormalize(self,x):return ((x+1)/2*(self.q99-self.q01+1e-6)+self.q01).astype(np.float32)


class RobotInterface:
    def __init__(self,key,definition,asset_root):
        self.key=key;self.spec=definition;self.asset_root=Path(asset_root)
        self.action_dim=len(definition['active_joint_names'])
        if self.action_dim!=definition['action_dim']:raise ValueError('registry action size mismatch')
        self.finger_valid=np.array([[s is not None for s in h] for h in definition['sites']],bool)
        self._fk=None

    @property
    def fk(self):
        if self._fk is None:self._fk=URDFKinematics(self.asset_root/self.spec['urdf'])
        return self._fk

    def validate_episode(self,f):
        if text(f['meta/robot_key'][()])!=self.key:raise ValueError('episode/robot mismatch')
        for path in ['frame_valid','time/sim_step','action/action_valid','meta/homing_start_sim_step','meta/camera_definitions']:
            if path not in f:raise ValueError('missing required field '+path)
        if 'meta/action_type' in f:
            kind=text(f['meta/action_type'][()])
            if kind not in ('absolute','joint_position','joint_position_target','absolute_joint_position'):
                raise ValueError('unrecognized action semantics '+kind)
        select_names(names(f['robot/joint_names']),self.spec['active_joint_names'])
        select_names(names(f['action/action_names']),self.spec['active_joint_names'])
        for view in self.spec['cameras']:
            if 'cameras/'+view not in f:raise ValueError('missing camera '+view)
        for hand in self.spec['sites']:
            for site in hand:
                if site and 'robot/tactile/distance_along_normal_m/'+site['name'] not in f:raise ValueError('missing tactile '+site['name'])
        hz=1/(float(f['meta/physics_dt'][()])*int(f['meta/step_stride'][()]))
        if not np.isclose(hz,20):raise ValueError(f'{hz} Hz requires explicit resampling')

    def active(self,values,joint_names):
        return np.asarray(values)[...,select_names(joint_names,self.spec['active_joint_names'])]

    def urdf_states(self,joint_names,qpos):
        required=[j[0] for j in self.fk.joints if j[1]!='fixed']
        return required,np.asarray(qpos)[...,select_names(joint_names,required)]

    def expand_action(self,active,runtime_names,current_full):
        """以关节名称还原动作；未控制关节保持观测值，mimic 从 URDF 重建。"""
        import xml.etree.ElementTree as ET
        result=np.broadcast_to(current_full,(*active.shape[:-1],len(runtime_names))).copy()
        result[...,select_names(runtime_names,self.spec['active_joint_names'])]=active
        index={canonical_name(n):i for i,n in enumerate(runtime_names)}
        rules=[]
        for joint in ET.parse(self.asset_root/self.spec['urdf']).getroot().findall('joint'):
            mimic=joint.find('mimic')
            if mimic is not None:rules.append((joint.get('name'),mimic.get('joint'),float(mimic.get('multiplier','1')),float(mimic.get('offset','0'))))
        # 支持 mimic 链，不能依赖 XML 中关节的排列顺序。
        pending=rules[:];children={x[0] for x in rules};done=set()
        while pending:
            next_rules=[]
            for child,parent,mult,offset in pending:
                if parent in children and parent not in done:next_rules.append((child,parent,mult,offset));continue
                result[...,index[canonical_name(child)]]=result[...,index[canonical_name(parent)]]*mult+offset;done.add(child)
            if len(next_rules)==len(pending):raise ValueError('cyclic mimic chain')
            pending=next_rules
        return result

    def valid_frames(self,f):
        state=f['robot/qpos'][:];action=f['action/commanded'][:];steps=f['time/sim_step'][:]
        valid=f['frame_valid'][:].astype(bool)&f['action/action_valid'][:].astype(bool)
        valid &= np.isfinite(state).all(-1)&np.isfinite(action).all(-1)
        homing=int(f['meta/homing_start_sim_step'][()])
        if homing>=0:valid &= steps<homing
        return valid

    def camera_geometry(self,f,qpos,joint_names,layout):
        defs=effective_definitions(f);required,q=self.urdf_states(joint_names,qpos)
        transforms=self.fk(required,q)
        roots=[f['cameras/'+cam+'/extrinsic_world_from_cam'][0]@np.linalg.inv(base_from_camera_raw(transforms,defs[cam])) for cam in self.spec['cameras'][1:]]
        if np.max(abs(roots[0]-roots[1]))>1e-3:raise ValueError('left/right wrist base calibration disagrees')
        return roots[0]

    def tip_positions(self,joint_names,qpos,layout):
        required,q=self.urdf_states(joint_names,qpos);tf=self.fk(required,q)
        lookup={canonical_name(k):v for k,v in tf.items()};tips=np.zeros((2,5,3),np.float32)
        for h,hand in enumerate(self.spec['sites']):
            for i,site in enumerate(hand):
                if site:
                    transform=lookup[canonical_name(site['body'])]
                    tips[h,i]=transform[:3,:3]@layout['surface_centers_m'][h,i]+transform[:3,3]
        return tips

    def tactile(self,f,frame_indices,layout):
        """保留五指槽位，四指手的小指由 coverage=False 表示，不能伪造接触。"""
        signal=np.zeros((2,len(frame_indices),5,32,3),np.float32)
        maximum=float(f['robot/tactile/meta/max_distance_m'][()])
        if not np.isfinite(maximum) or maximum<=0:raise ValueError('invalid tactile range')
        unique,inverse=np.unique(frame_indices,return_inverse=True)
        for h,hand in enumerate(self.spec['sites']):
            for i,site in enumerate(hand):
                if not site:continue
                dataset=f['robot/tactile/distance_along_normal_m/'+site['name']]
                if tuple(dataset.shape[1:])!=tuple(layout['map_shape'][h,i]):raise ValueError('tactile layout/resolution mismatch')
                # 按帧读取，避免一次展开整个高分辨率触觉轨迹。
                values=np.stack([dataset[int(t)].reshape(-1)[layout['indices'][h,i]] for t in unique])[inverse]
                if not np.isfinite(values).all() or (values<0).any():raise ValueError('invalid tactile values')
                signal[h,:,i,:,2]=np.clip(values/maximum,0,1)
        return signal


def load_interfaces(registry,asset_root):
    data=json.loads(Path(registry).read_text())
    return {key:RobotInterface(key,spec,asset_root) for key,spec in data['robots'].items()}


class CameraInterface:
    def __init__(self):self.rectifiers={}

    def read(self,f,views,t):
        images=[];vlm=[];masks=[];ks=[]
        for view in views:
            cam=f['cameras/'+view];im=np.asarray(Image.open(io.BytesIO(cam['rgb'][t].tobytes())).convert('RGB'))
            k=cam['intrinsic'][:];valid=np.ones(im.shape[:2],bool)
            if 'distortion_model' in cam:
                model=text(cam['distortion_model'][()])
                if model not in ('','none','pinhole'):
                    height,width=im.shape[:2]
                    if view not in self.rectifiers:
                        out=np.array([[height/2,0,width/2],[0,height/2,height/2],[0,0,1]],float)
                        self.rectifiers[view]=WristRectifier(cam['fisheye_camera_matrix'][:],cam['distortion_coefficients'][:],out,(width,height),distortion_model=model)
                    rect=self.rectifiers[view](im,cam['fisheye_valid_mask'][:].astype(bool));im=rect['rgb'];valid=rect['valid_pixels'];k=rect['intrinsics']
            a,mask,intrinsic=resize_pad(im,valid,k,518)
            v,_,_=resize_pad(im,valid,k,224)
            images.append(a.transpose(2,0,1).astype(np.float32)/255);vlm.append(v.transpose(2,0,1).astype(np.float32)/127.5-1)
            masks.append(mask.reshape(37,14,37,14).all((1,3)).reshape(-1));ks.append(intrinsic)
        return dict(vggt_images=np.stack(images),vlm_images=np.stack(vlm),feature_valid=np.stack(masks),intrinsics=np.array(ks,np.float32))
