"""Bench2Dex 真实回放适配；固定划分、因果历史与同帧动作标签。"""
import io,json
from pathlib import Path
import cv2,h5py,numpy as np,torch
from torch.utils.data import Dataset
from PIL import Image
from .bench2dex_geometry import URDFKinematics,base_from_camera_raw,OPTICAL_FROM_RAW
from ..geometry.wrist_rectification import WristRectifier

DATA=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/bench2dex_first_run')
RAW=Path('/ET3DLAB/revo_tactlie/bench2dex/teleopdata/dataset/34_fridge_wine_interhand_pour/replay-generalization')
META=Path('/ET3DLAB/revo_tactlie/bench2dex/metadata')
URDF=Path('/ET3DLAB/revo_tactlie/bench2dex/dex2bench_dataset/Robots_p/ur5+RH5DG2/urdf/Multi_UR5_RH5DG2_with_flange.urdf')
LAYOUT=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/rh5dg2_lingbot_calibration_v1/layout.npz')
VIEWS=('cam_stereo_left','cam_wrist_left','cam_wrist_right')
FINGERS=('thumb','index','middle','ring','pinky')


def effective_definitions(f):
    defs={d['camera_id']:d for d in json.loads(f['meta/camera_definitions'][()])}
    samples=json.loads(f['meta/scene_generalization_sample'][()]).get('spatial',{}).get('camera',{}).get('cameras',{})
    for name in VIEWS[1:]:
        s=samples.get(name,{})
        defs[name]['offset_xyz']=np.array(defs[name]['offset_xyz'])+s.get('offset_xyz_offset_m',[0,0,0])
        defs[name]['offset_rpy']=np.array(defs[name]['offset_rpy'])+np.deg2rad(s.get('rpy_offset_deg',[0,0,0]))
    return defs


def prepare_episode(filename):
    # CPU 预处理只提取已有示范，不生成新示范或未来触觉。
    dest=DATA/'episodes'/(Path(filename).stem+'.npz')
    if dest.is_file():return filename
    layout=np.load(LAYOUT);indices=layout['indices'];centers=layout['surface_centers_m']
    fk=URDFKinematics(URDF)
    active=json.loads((META/'action_mapping_audit.json').read_text())['active_joint_names']
    with h5py.File(RAW/filename,'r') as f:
        names=[v.decode() for v in f['robot/joint_names'][:]]
        action_names=[v.decode() for v in f['action/action_names'][:]]
        qpos=f['robot/qpos'][:];actions=f['action/commanded'][:]
        state=qpos[:,[names.index(n) for n in active]]
        action=actions[:,[action_names.index(n) for n in active]]
        n=len(qpos);valid=f['frame_valid'][:]&f['action/action_valid'][:]&np.isfinite(action).all(1)&np.isfinite(state).all(1)
        homing=int(f['meta/homing_start_sim_step'][()])
        if homing>=0:valid &= f['time/sim_step'][:]<homing
        starts=np.flatnonzero(np.convolve(valid.astype(int),np.ones(50,dtype=int),mode='valid')==50)
        definitions=effective_definitions(f)
        transforms=fk(names,qpos[0])
        roots=[f[f'cameras/{cam}/extrinsic_world_from_cam'][0]@np.linalg.inv(base_from_camera_raw(transforms,definitions[cam])) for cam in VIEWS[1:]]
        # 起始静态姿态必须由双腕独立恢复同一基座；漏掉相机随机化偏移会触发此检查。
        if np.max(np.abs(roots[0]-roots[1]))>1e-3:raise ValueError(f'{filename}: inconsistent base calibration')
        world_from_base=roots[0]
        tips=np.zeros((n,2,5,3),np.float32);camera=np.zeros((n,3,4,4),np.float32)
        for t in range(n):
            transforms=fk(names,qpos[t])
            for h,hand in enumerate(('left','right')):
                for finger_i,finger in enumerate(FINGERS):
                    tf=transforms[f'{hand}_{finger}_force_sensor']
                    tips[t,h,finger_i]=tf[:3,:3]@centers[h,finger_i]+tf[:3,3]
            for v,cam in enumerate(VIEWS):
                camera[t,v]=OPTICAL_FROM_RAW@np.linalg.inv(f[f'cameras/{cam}/extrinsic_world_from_cam'][t])@world_from_base
        tactile=np.empty((n,2,5,32),np.float32)
        for h,hand in enumerate(('left','right')):
            for finger_i,finger in enumerate(FINGERS):
                name=f'{hand}_{"little" if finger=="pinky" else finger}_pad'
                d=f[f'robot/tactile/distance_along_normal_m/{name}']
                maximum=float(f['robot/tactile/meta/max_distance_m'][()])
                for start in range(0,n,32):
                    values=d[start:start+32].reshape(-1,240*240)[:,indices[h,finger_i]]
                    if not np.isfinite(values).all() or np.min(values)<0:raise ValueError('invalid tactile depth')
                    # 深度派生标量/固定 15 mm 范围，XY=0；不能称作牛顿力。
                    tactile[start:start+len(values),h,finger_i]=np.clip(values/maximum,0,1)
        instruction=f['meta/instruction'][()].decode()
        np.savez_compressed(dest,state=state,action=action,valid=valid,starts=starts,tips=tips,camera=camera,tactile=tactile,instruction=instruction)
    return filename


def resize_pad(image,mask,k,size):
    height,width=image.shape[:2];scale=size/max(height,width)
    w,h=round(width*scale),round(height*scale);left,top=(size-w)//2,(size-h)//2
    rgb=np.zeros((size,size,3),np.uint8);valid=np.zeros((size,size),bool)
    rgb[top:top+h,left:left+w]=cv2.resize(image,(w,h),interpolation=cv2.INTER_LINEAR)
    valid[top:top+h,left:left+w]=cv2.resize(mask.astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)>.999
    transform=np.array([[w/width,0,left+(w/width-1)/2],[0,h/height,top+(h/height-1)/2],[0,0,1]],np.float32)
    return rgb,valid,transform@k


class Bench2DexDataset(Dataset):
    def __init__(self,split):
        self.manifest=json.loads((DATA/'manifest.json').read_text())
        stats=np.load(DATA/'norm_stats.npz');self.stats={k:stats[k] for k in stats.files}
        self.episodes={};self.windows=[];self.handles={};self.rectifiers={}
        for file in self.manifest['splits'][split]:
            with np.load(DATA/'episodes'/(Path(file).stem+'.npz')) as data:self.episodes[file]={k:data[k] for k in data.files}
            self.windows.extend((file,int(t)) for t in self.episodes[file]['starts'])
        self.coordinates=np.load(LAYOUT)['coordinates']

    def __len__(self):return len(self.windows)

    def __getitem__(self,index):
        file,t=self.windows[index];e=self.episodes[file]
        if file not in self.handles:
            # 每个 DataLoader worker 独立 HDF5 句柄，限制打开数。
            if len(self.handles)>=8:
                old=next(iter(self.handles));self.handles.pop(old).close()
            self.handles[file]=h5py.File(RAW/file,'r')
        f=self.handles[file]
        images=[];vlm=[];masks=[];intrinsics=[]
        for view in VIEWS:
            camera=f[f'cameras/{view}'];encoded=camera['rgb'][t]
            image=np.array(Image.open(io.BytesIO(encoded.tobytes())).convert('RGB'))
            k=camera['intrinsic'][:];valid=np.ones(image.shape[:2],bool)
            if view in VIEWS[1:]:
                key=(file,view)
                if key not in self.rectifiers:
                    output_k=np.array([[240.,0,320],[0,240.,240],[0,0,1]])
                    self.rectifiers[key]=WristRectifier(camera['fisheye_camera_matrix'][:],camera['distortion_coefficients'][:],output_k,(640,480),distortion_model=camera['distortion_model'][()].decode())
                result=self.rectifiers[key](image,camera['fisheye_valid_mask'][:].astype(bool))
                image,valid,k=result['rgb'],result['valid_pixels'],result['intrinsics']
            im,vm,kk=resize_pad(image,valid,k,518)
            images.append(im.transpose(2,0,1).astype(np.float32)/255)
            masks.append(vm.reshape(37,14,37,14).all((1,3)).reshape(-1))
            intrinsics.append(kk)
            vi,_,_=resize_pad(image,valid,k,224);vlm.append(vi.transpose(2,0,1).astype(np.float32)/127.5-1)
        history=np.maximum(np.arange(t-15,t+1),0)
        signal=np.zeros((2,16,5,32,3),np.float32);signal[...,2]=e['tactile'][history].transpose(1,0,2,3)
        def normalize(x,key):return (2*(x-self.stats[key+'_q01'])/(self.stats[key+'_q99']-self.stats[key+'_q01']+1e-6)-1).astype(np.float32)
        return dict(vggt_images=np.stack(images),vlm_images=np.stack(vlm),feature_valid=np.stack(masks),tactile_signal=signal,
            fingertip_positions=e['tips'][t],fingertip_valid=np.ones((2,5),bool),intrinsics=np.stack(intrinsics).astype(np.float32),camera_from_base=e['camera'][t],
            state=normalize(e['state'][t],'state'),actions=normalize(e['action'][t:t+50],'action'),instruction=str(e['instruction']),episode=file,frame=t)
