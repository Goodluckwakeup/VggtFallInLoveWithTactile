"""从完整表面、法向及官方参考构建固定几何适配；不把平面触觉片拟合成球面。"""
import json, hashlib
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data')
ASSETS=Path('/ET3DLAB/revo_tactlie/bench2dex/dex2bench_dataset/Robots_p/ur5+RH5DG2/tactile_sensor')
FPS=Path('/ET3DLAB/revo_tactlie/bench2dex/metadata/tactile_fps32_candidate_layouts.json')


def main():
    reference=torch.load(ROOT/'lingbot_sharpa_reference_right.pt',weights_only=True)['pos_xyz'].numpy()
    templates={row['template']:row for row in json.loads(FPS.read_text())['templates']}
    records=[];coordinates=[];indices=[];tip_centers=[]
    for side in ('left','right'):
        hand=[];hand_indices=[];centers=[]
        for finger_i,finger in enumerate(('thumb','index','middle','ring','pinky')):
            kind=('L' if side=='left' else 'R')+('TH' if finger=='thumb' else '4F')
            path=ASSETS/f'tactileSensor_map_{kind}_point.npy'
            p=np.load(path).reshape(-1,3).astype(np.float64)
            n=np.load(ASSETS/f'tactileSensor_map_{kind}_normal.npy').reshape(-1,3).astype(np.float64)
            assert np.isfinite(p).all() and np.isfinite(n).all()
            # 左手镜像与 proper rotation 分开保存，符合官方 normalize_positions 的 det=+1 要求。
            reflection=np.diag([-1.,1,1]) if side=='left' else np.eye(3)
            reflected=p@reflection.T; normals=n@reflection.T
            z=-normals.mean(0);z/=np.linalg.norm(z)
            _,vectors=np.linalg.eigh(np.cov(reflected.T));y=vectors[:,-1]
            # distal 方向取完整表面长轴从传感器局部原点朝表面中心的一侧。
            if np.dot(y,reflected.mean(0))<0:y=-y
            y-=z*np.dot(y,z);y/=np.linalg.norm(y)
            x=np.cross(y,z);x/=np.linalg.norm(x);y=np.cross(z,x)
            rotation=np.stack([x,y,z])
            aligned=reflected@rotation.T
            origin=aligned.mean(0)
            ref=reference[finger_i].astype(np.float64)
            # 使用整个传感器长轴跨度对应参考长轴跨度的固定各向同性尺度；绝不逐点径向变形。
            radius=float(np.ptp(aligned[:,1])/np.ptp(ref[:,1]))
            offset=ref.mean(0)
            canonical=(aligned-origin)/radius+offset
            selected=np.array(templates[path.name]['indices'])
            recovered=((canonical-offset)*radius+origin)@rotation@reflection
            error=float(np.max(np.abs(recovered-p)))
            assert error<1e-9 and np.linalg.det(rotation)>0.999999 and radius>0
            assert np.max(np.abs(canonical))<2
            hand.append(canonical[selected]);hand_indices.append(selected);centers.append(p.mean(0)*.001)
            records.append(dict(hand=side,finger=finger,template=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reflection=reflection.tolist(),rotation=rotation.tolist(),coordinate_origin=origin.tolist(),radius=radius,offset_xyz=offset.tolist(),roundtrip_max_error_mm=error,canonical_min=canonical.min(0).tolist(),canonical_max=canonical.max(0).tolist(),normal_to_negative_z_cosine=float(np.dot(normals.mean(0)/np.linalg.norm(normals.mean(0)),-z))))
        coordinates.append(hand);indices.append(hand_indices);tip_centers.append(centers)
    output=ROOT/'rh5dg2_lingbot_calibration_v1';output.mkdir(exist_ok=True)
    np.savez(output/'layout.npz',coordinates=np.array(coordinates,dtype=np.float32),indices=np.array(indices),surface_centers_m=np.array(tip_centers,dtype=np.float32))
    (output/'calibration.json').write_text(json.dumps(dict(status='engineering_geometry_adapter_not_official_sensor_calibration',reference_revision='dec8025b212e7099b235cc2ef13a4921a7e59545',reference_file='sample_data/sharpa/001_right.pt',method='full_surface_normal_and_long_axis_alignment_isotropic_reference_extent',limitations=['Not a force calibration or proof of cross-sensor transfer','Preserves actual flat/curved sensor shape; no artificial spherical projection','Distal direction inferred from surface centroid relative to sensor origin; inspect visual overlay before use'],records=records),indent=2)+'\n')
    print(output)

if __name__=='__main__':main()
