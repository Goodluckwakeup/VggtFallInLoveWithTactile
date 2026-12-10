"""棚架路径预检：原始正交网格分解为精确长方体，机器人碰撞网格用保守OBB。
检查是离散关节状态的保守几何筛选，不替代 PhysX 全轨迹接触验收。
包含手、臂、连接器和腕部相机；不修改碰撞体或过滤物理碰撞。
"""
from itertools import product
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from grasp_planner import LEGACY,HAND


class ShelfClearance:
    def __init__(self,planner,geometry):
        self.planner=planner;self.fk=planner.fks[0]
        mesh=trimesh.Trimesh(geometry['fixture_vertices'],geometry['fixture_faces'],process=True)
        if not mesh.is_watertight or not np.all(np.max(abs(mesh.face_normals),axis=1)>.99999):
            raise ValueError('Shelf clearance requires watertight orthogonal original mesh')
        axes=[np.unique(np.round(mesh.vertices[:,i],7)) for i in range(3)]
        cells=[]
        for ijk in product(*[range(len(a)-1) for a in axes]):
            lo=np.array([axes[i][j] for i,j in enumerate(ijk)])
            hi=np.array([axes[i][j+1] for i,j in enumerate(ijk)])
            cells.append((lo,hi))
        inside=mesh.contains(np.array([(a+b)/2 for a,b in cells]))
        self.boxes=[((lo+hi)/2,(hi-lo)/2) for (lo,hi),keep in zip(cells,inside) if keep]
        volume=sum(np.prod(2*h) for c,h in self.boxes)
        if not np.isclose(volume,abs(mesh.volume),rtol=1e-5):raise ValueError('Shelf box decomposition volume mismatch')
        self.origin=geometry['fixture_position'];self.rotation=Rotation.from_euler('z',geometry['fixture_yaw']).as_matrix()
        self.shapes=[]
        xml=ET.parse(LEGACY/'assets/piper_x_revo2_left.urdf').getroot()
        for link in xml.findall('link'):
            for collision in link.findall('collision'):
                ref=collision.find('geometry/mesh')
                if ref is None:continue
                v=np.asarray(trimesh.load(LEGACY/'assets'/ref.get('filename')).vertices).copy()
                v*=np.fromstring(ref.get('scale','1 1 1'),sep=' ')
                origin=collision.find('origin')
                if origin is not None:
                    v=v@Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix().T+np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                lo=v.min(0);hi=v.max(0)
                hull=trimesh.Trimesh(vertices=v,faces=[]).convex_hull
                edges=hull.vertices[hull.edges_unique[:,1]]-hull.vertices[hull.edges_unique[:,0]]
                self.shapes.append((link.get('name'),(lo+hi)/2,(hi-lo)/2,hull.vertices,hull.face_normals,edges))
        # 某些USD相机外壳只存在于场景层，仍纳入已配置的载荷包络。
        for name,v in planner.clearance_shapes.items():
            hull=trimesh.Trimesh(vertices=v,faces=[]).convex_hull
            edges=hull.vertices[hull.edges_unique[:,1]]-hull.vertices[hull.edges_unique[:,0]]
            self.shapes.append((name,(v.min(0)+v.max(0))/2,(v.max(0)-v.min(0))/2,hull.vertices,hull.face_normals,edges))

    @staticmethod
    def overlap(center,half,R,box_center,box_half):
        # OBB/AABB 分离轴：两个盒子的面法线与所有边叉乘。
        axes=np.concatenate((np.eye(3),R.T,np.cross(R.T[:,None,:],np.eye(3)[None,:,:]).reshape(-1,3)))
        delta=center-box_center
        radii=np.abs(axes@R)@half+np.abs(axes)@box_half
        return bool(np.all(np.abs(axes@delta)<=radii+1e-7))

    def collision(self,q):
        self.fk.hand=dict(zip(HAND,q[6:]))
        for name,center,half,vertices,normals,edges in self.shapes:
            T=self.fk.fk(q[:6],name)
            world=T[:3,:3]@center+T[:3,3]+self.planner.base
            local=self.rotation.T@(world-self.origin);R=self.rotation.T@T[:3,:3]
            for box_center,box_half in self.boxes:
                if self.overlap(local,half,R,box_center,box_half):
                    points=vertices@R.T+self.rotation.T@(T[:3,3]+self.planner.base-self.origin)
                    axes=np.concatenate((np.eye(3),normals@R.T,np.cross((edges@R.T)[:,None,:],np.eye(3)[None,:,:]).reshape(-1,3)))
                    axes=axes[np.linalg.norm(axes,axis=1)>1e-9]
                    projection=points@axes.T;bc=axes@box_center;radius=np.abs(axes)@box_half
                    separated=(projection.max(0)<bc-radius-1e-7)|(projection.min(0)>bc+radius+1e-7)
                    if not separated.any():return name
        return None
