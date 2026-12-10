"""只扩展官方评估器的观测接口和视频录制，保留任务、物理与成功判据。"""
from pathlib import Path
import numpy as np
from collector.tacmap_rig import TacMapRig,build_tacmap_raycast_targets
from collector.camera_geometry import quat_wxyz_to_rot
from ..data.bench2dex_geometry import OPTICAL_FROM_RAW

class Bench2DexBridge:
    def __init__(self,runtime,robot,output,episode):
        self.robot=robot;self.episode=episode;self.frame=0
        self.layout=np.load('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/rh5dg2_lingbot_calibration_v1/layout.npz')
        paths,types=build_tacmap_raycast_targets(runtime['object_prim_paths'],runtime['object_body_types'])
        self.rig=TacMapRig(robot_key='multi_ur5_rh5dg2_with_flange',object_prim_paths=paths,object_body_types=types,robot_prim_path=str(runtime.get('robot_pose',{}).get('prim_path','/World/Objects/GlobalRobot')))
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True);self.writer=None
    def initialize(self):self.rig.initialize_after_reset(self.robot)
    def augment(self,obs,frames):
        import cv2
        names=('cam_stereo_left','cam_wrist_left','cam_wrist_right')
        payload=self.rig.capture(dt=.05)
        tactile=np.zeros((2,5,32),np.float32)
        for h,side in enumerate(('left','right')):
            for i,finger in enumerate(('thumb','index','middle','ring','pinky')):
                site=f'{side}_{"little" if finger=="pinky" else finger}_pad'
                depth=payload['distance_along_normal_m'][site].reshape(-1)
                tactile[h,i]=np.clip(depth[self.layout['indices'][h,i]]/.015,0,1)
        data=self.robot.data
        root=np.eye(4);root[:3,:3]=quat_wxyz_to_rot(data.root_quat_w[0].detach().cpu().numpy());root[:3,3]=data.root_pos_w[0].detach().cpu().numpy()
        inverse=np.linalg.inv(root)
        tips=np.zeros((2,5,3),np.float32)
        for h,side in enumerate(('left','right')):
            for i,finger in enumerate(('thumb','index','middle','ring','pinky')):
                body=self.robot.body_names.index(f'{side}_{finger}_force_sensor')
                rotation=quat_wxyz_to_rot(data.body_quat_w[0,body].detach().cpu().numpy())
                world=rotation@self.layout['surface_centers_m'][h,i]+data.body_pos_w[0,body].detach().cpu().numpy()
                tips[h,i]=inverse[:3,:3]@world+inverse[:3,3]
        cameras={}
        for name in names:
            f=frames[name]
            cameras[name]=dict(rgb=f.rgb,intrinsic=f.intrinsic,camera_from_base=(OPTICAL_FROM_RAW@np.linalg.inv(f.extrinsic_world_from_cam)@root).astype(np.float32),fisheye_camera_matrix=f.fisheye_camera_matrix,distortion_coefficients=f.distortion_coefficients,fisheye_valid_mask=f.fisheye_valid_mask)
        obs['vggt_tactile']=dict(frame=self.frame,qpos=data.joint_pos[0].detach().cpu().numpy(),joint_names=list(self.robot.joint_names),tactile=tactile,tips=tips,cameras=cameras)
        # 三路真实 RGB，视频时间轴为仿真 20 Hz；包含失败过程，不伪装成成功。
        canvas=np.concatenate([cv2.resize(frames[n].rgb,(320,240)) for n in names],axis=1)
        cv2.putText(canvas,f'Bench2Dex task34 | episode {self.episode} | sim {self.frame/20:.2f}s',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
        if self.writer is None:
            self.writer=cv2.VideoWriter(str(self.output/f'episode_{self.episode:03d}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(960,240))
            if not self.writer.isOpened():raise RuntimeError('video writer unavailable')
        self.writer.write(cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR));self.frame+=1
        return obs
    def close(self):
        self.rig.close()
        if self.writer:self.writer.release()
