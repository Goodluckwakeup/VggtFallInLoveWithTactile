"""固定手眼标定诊断：少量帧拟合、其余帧和独立轨迹验证，不自动改标定表。"""
import argparse,copy,hashlib,json,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from vggt_tactile_vla.data.bench2dex_interfaces import load_interfaces,names,text
from vggt_tactile_vla.data.bench2dex_dataset import effective_definitions
from vggt_tactile_vla.data.bench2dex_geometry import base_from_camera_raw,OPTICAL_FROM_RAW
from vggt_tactile_vla.data.replay_geometry import resolve_replay_geometry


def pack(m):return np.r_[m[:3,3],Rotation.from_matrix(m[:3,:3]).as_rotvec()]
def unpack(v):
    m=np.eye(4);m[:3,3]=v[:3];m[:3,:3]=Rotation.from_rotvec(v[3:]).as_matrix();return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--validate-episode',type=Path,action='append',default=[])
    p.add_argument('--qpos-offset',type=int,choices=[-1,0],default=0)
    p.add_argument('--fit-frames',type=int,default=40);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();document=json.loads((ROOT/'configs/bench2dex/replay_camera_profiles.json').read_text())
    with h5py.File(a.episode) as f:
        key=text(f['meta/robot_key'][()]);robot=load_interfaces(ROOT/'configs/bench2dex/embodiments.json',a.assets)[key]
        q=f['robot/qpos'][:];n=len(q);joint_names=names(f['robot/joint_names']);views=robot.spec['cameras'][1:]
        valid=f['frame_valid'][:].astype(bool)&np.isfinite(q).all(-1)
        valid_indices=np.flatnonzero(valid)
        train=valid_indices[np.unique(np.linspace(0,len(valid_indices)-1,a.fit_frames,dtype=int))]
        heldout=np.setdiff1d(valid_indices,train)
        if len(heldout)<20:raise ValueError('Insufficient independent validation frames')
        defs=effective_definitions(f);recorded={v['camera_id']:v for v in json.loads(f['meta/camera_definitions'][()])}
        increments={v:{field:np.asarray(defs[v][field])-recorded[v][field] for field in ('offset_xyz','offset_rpy')} for v in views}
        for view in views:
            profile=document['profiles'][key][view];defs[view]['parent_link']=profile['parent_link']
            for field in ('offset_xyz','offset_rpy'):defs[view][field]=np.asarray(profile[field])+increments[view][field]
        fk=[]
        for row in q:
            js,values=robot.urdf_states(joint_names,row);transforms=robot.fk(js,values)
            fk.append([transforms[defs[v]['parent_link']] for v in views])
        fk=np.array(fk);poses=np.stack([f['cameras/'+v+'/extrinsic_world_from_cam'][:] for v in views],axis=1)
        mounts=[base_from_camera_raw({defs[v]['parent_link']:np.eye(4)},defs[v]) for v in views]
        base=poses[0,0]@np.linalg.inv(fk[0,0]@mounts[0]);initial=np.r_[pack(base),pack(mounts[0]),pack(mounts[1])]
        indices=np.maximum(np.arange(n)+a.qpos_offset,0)
        def residual(x,frames):
            prediction=unpack(x[:6])@fk[indices[frames]]@np.array([unpack(x[6:12]),unpack(x[12:18])])[None]
            delta=np.linalg.inv(prediction)@poses[frames]
            return np.r_[delta[...,:3,3].reshape(-1),Rotation.from_matrix(delta[...,:3,:3].reshape(-1,3,3)).as_rotvec().reshape(-1)]
        fit=least_squares(lambda x:residual(x,train),initial,max_nfev=150,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        values=residual(fit.x,heldout);k=len(heldout)*2
        translation=np.linalg.norm(values[:k*3].reshape(-1,3),axis=-1);rotation=np.linalg.norm(values[k*3:].reshape(-1,3),axis=-1)
        profile={}
        for i,view in enumerate(views):
            raw=unpack(fit.x[6+i*6:12+i*6]);xyz=raw[:3,3]-increments[view]['offset_xyz']
            rpy=Rotation.from_matrix((raw@np.linalg.inv(OPTICAL_FROM_RAW))[:3,:3]).as_euler('xyz')-increments[view]['offset_rpy']
            profile[view]=dict(parent_link=defs[view]['parent_link'],offset_xyz=np.round(xyz,3).tolist(),offset_rpy=np.round(rpy,4).tolist())
        report=dict(robot=key,source_episode_sha256=hashlib.sha256(a.episode.read_bytes()).hexdigest(),fit_frame_indices=train.tolist(),heldout_frames=len(heldout),qpos_offset=a.qpos_offset,heldout_translation_max_m=float(translation.max()),heldout_rotation_max_rad=float(rotation.max()),rounded_profile=profile,calibration_kind='data_recovered_fixed_hand_eye_not_official',automatic_application=False,independent_validation=[])
    if translation.max()>1e-3 or rotation.max()>1e-3:raise RuntimeError('Fixed hand-eye calibration failed held-out validation: '+json.dumps(report))
    document['profile_variants'][key]=[dict(id='candidate_recovered',profile=profile)]
    with tempfile.TemporaryDirectory() as directory:
        config=Path(directory)/'candidate.json';config.write_text(json.dumps(document))
        for episode in [a.episode,*a.validate_episode]:
            with h5py.File(episode) as f:
                _,_,cert=resolve_replay_geometry(f,robot,names(f['robot/joint_names']),profiles_path=config)
                if cert['mount_source']!='recovered_replay_profile:candidate_recovered':raise RuntimeError('Validation selected a different profile')
                report['independent_validation'].append(dict(episode=episode.name,sha256=hashlib.sha256(episode.read_bytes()).hexdigest(),**cert))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(a.output)


if __name__=='__main__':main()
