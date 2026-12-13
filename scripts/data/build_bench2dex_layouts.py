"""为十二种机器人生成有 provenance 的触觉几何适配；不宣称官方标定。"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch


def fps(points,count=32):
    ids=[];distance=np.full(len(points),np.inf);i=int(np.argmax(np.linalg.norm(points-points.mean(0),axis=1)))
    for _ in range(count):
        ids.append(i);distance=np.minimum(distance,((points-points[i])**2).sum(-1));distance[ids]=-1;i=int(np.argmax(distance))
    return np.array(ids,dtype=np.int64)


def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,default=Path('configs/bench2dex/embodiments.json'));p.add_argument('--assets',type=Path,default=Path('/ET3DLAB/revo_tactlie/bench2dex/dex2bench_dataset'));p.add_argument('--output',type=Path,default=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/bench2dex_all/layouts'));p.add_argument('--reference',type=Path,default=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/lingbot_sharpa_reference_right.pt'));a=p.parse_args()
    ref=torch.load(a.reference,weights_only=True)['pos_xyz'].numpy();a.output.mkdir(parents=True,exist_ok=True)
    for key,r in json.loads(a.registry.read_text())['robots'].items():
        xyz=np.zeros((2,5,32,3),np.float32);indices=np.zeros((2,5,32),np.int64);coverage=np.zeros((2,5,32),bool);centers=np.zeros((2,5,3),np.float32);shapes=np.zeros((2,5,2),np.int64);records=[]
        # 已验证 RH5DG2 的映射保持原样，避免改变已有实验输入。
        old=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/rh5dg2_lingbot_calibration_v1/layout.npz')
        if key=='multi_ur5_rh5dg2_with_flange' and old.exists():
            z=np.load(old);xyz[:]=z['coordinates'];indices[:]=z['indices'];centers[:]=z['surface_centers_m'];coverage[:]=True;shapes[:]=240
            records.append(dict(reused_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),reused_from=str(old)))
        else:
            for h,hand in enumerate(r['sites']):
                for i,site in enumerate(hand):
                    if site is None:continue
                    path=a.assets/r['tactile_asset_dir']/site['points'];normal=a.assets/r['tactile_asset_dir']/site['normals']
                    raw=np.load(path);p0=raw.reshape(-1,3).astype(float);n0=np.load(normal).reshape(-1,3).astype(float)
                    valid=np.isfinite(p0).all(-1)&np.isfinite(n0).all(-1)&(np.linalg.norm(n0,axis=-1)>1e-8)
                    valid_ids=np.flatnonzero(valid);points=p0[valid];normals=n0[valid]
                    if len(points)<32:raise ValueError((key,site['name'],'not enough valid points'))
                    reflect=np.diag([-1.,1.,1.]) if h==0 else np.eye(3)
                    pp=points@reflect.T;nn=normals@reflect.T
                    if r['flip_normals']:nn=-nn
                    z=-nn.mean(0)
                    if np.linalg.norm(z)<1e-8:raise ValueError('ambiguous normal; explicit calibration required')
                    z/=np.linalg.norm(z);_,axes=np.linalg.eigh(np.cov(pp.T));y=axes[:,-1]
                    if y@pp.mean(0)<0:y=-y
                    y-=z*(y@z)
                    if np.linalg.norm(y)<1e-8:raise ValueError('ambiguous longitudinal axis')
                    y/=np.linalg.norm(y);x=np.cross(y,z);x/=np.linalg.norm(x);y=np.cross(z,x);rotation=np.stack([x,y,z]);aligned=pp@rotation.T
                    origin=aligned.mean(0);scale=np.ptp(aligned[:,1])/np.ptp(ref[i,:,1]);offset=ref[i].mean(0)
                    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid geometric scale')
                    canonical=(aligned-origin)/scale+offset;selected=fps(points)
                    if not np.isfinite(canonical).all() or abs(canonical).max()>2:raise ValueError((key,site['name'],'canonical range requires review'))
                    recovered=((canonical-offset)*scale+origin)@rotation@reflect
                    if abs(recovered-points).max()>1e-8:raise ValueError('geometry roundtrip failed')
                    xyz[h,i]=canonical[selected];indices[h,i]=valid_ids[selected];coverage[h,i]=True;centers[h,i]=points.mean(0)*r['correction_scale'];shapes[h,i]=raw.shape[:2]
                    records.append(dict(site=site['name'],point_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),normal_sha256=hashlib.sha256(normal.read_bytes()).hexdigest(),rotation=rotation.tolist(),reflection=reflect.tolist(),origin=origin.tolist(),scale=float(scale),offset=offset.tolist(),roundtrip_error=float(abs(recovered-points).max())))
        np.savez(a.output/(key+'.npz'),coordinates=xyz,indices=indices,coverage=coverage,surface_centers_m=centers,map_shape=shapes)
        (a.output/(key+'.json')).write_text(json.dumps(dict(status='engineering_geometry_adapter_not_official_calibration',requires_transfer_validation=True,reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),records=records),indent=2))
        print(key,int(coverage.any(-1).sum()),flush=True)
if __name__=='__main__':main()
