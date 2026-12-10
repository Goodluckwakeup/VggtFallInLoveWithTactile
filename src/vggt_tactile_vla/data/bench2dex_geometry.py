"""离线 URDF 正运动学；以双腕记录外参交叉核对机器人基座坐标。"""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

# 官方 camera_geometry.py 中 raw Isaac camera → OpenCV 光学轴。
OPTICAL_FROM_RAW = np.array([[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]],dtype=np.float64)


def pose(xyz, rpy):
    t=np.eye(4);t[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();t[:3,3]=xyz
    return t


class URDFKinematics:
    def __init__(self,path):
        root=ET.parse(path).getroot()
        self.joints=[]
        for j in root.findall('joint'):
            origin=j.find('origin')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            axis=j.find('axis')
            self.joints.append((j.get('name'),j.get('type'),j.find('parent').get('link'),j.find('child').get('link'),pose(xyz,rpy),np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.array([1.,0,0])))
        children={j[3] for j in self.joints}
        self.roots={j[2] for j in self.joints}-children

    def __call__(self,names,qpos):
        q=dict(zip(names,qpos));transforms={n:np.eye(4) for n in self.roots};pending=self.joints[:]
        while pending:
            remaining=[]
            for name,kind,parent,child,origin,axis in pending:
                if parent not in transforms:remaining.append((name,kind,parent,child,origin,axis));continue
                motion=np.eye(4)
                if kind in ('revolute','continuous'):
                    motion[:3,:3]=Rotation.from_rotvec(axis*q[name]).as_matrix()
                elif kind=='prismatic':motion[:3,3]=axis*q[name]
                elif kind!='fixed':raise ValueError(kind)
                transforms[child]=transforms[parent]@origin@motion
            if len(remaining)==len(pending):raise ValueError('disconnected URDF')
            pending=remaining
        return transforms


def base_from_camera_raw(transforms,definition):
    # offset_rpy 在官方挂载逻辑中是 ROS 光学相机方向。
    return transforms[definition['parent_link']]@pose(definition['offset_xyz'],definition['offset_rpy'])@OPTICAL_FROM_RAW
