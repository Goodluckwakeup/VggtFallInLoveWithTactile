#!/usr/bin/env python3
"""独立检查真实录制的 HDF5，生成力曲线、三相机投影预览和 JSON 报告。
用法：python scripts/data/audit_episode.py /数据盘/回合目录/episode.h5
不更改原始文件，不把通过格式检查等同于任务或真实触觉标定通过。
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw


def audit(path):
    path=Path(path);out=path.parent/'audit';out.mkdir(exist_ok=True)
    checks={};report={'episode':str(path),'checks':checks,'accepted_for_training':False}
    with h5py.File(path,'r') as f:
        checks['complete']=bool(f.attrs['complete'])
        dt=float(f.attrs['physics_dt_s']);ct=float(f.attrs['control_dt_s'])
        t=f['physics/time_s'][:];tc=f['control/time_s'][:];idx=f['control/physics_index'][:]
        n=len(t);m=len(tc);stride=round(ct/dt)
        checks['time_grid']=bool(np.allclose(np.diff(t),dt) and np.allclose(np.diff(tc),ct) and np.array_equal(idx,np.arange(0,n,stride)) and np.array_equal(tc,t[idx]))
        nonfinite=[];shapes={}
        def inspect(name,obj):
            if not isinstance(obj,h5py.Dataset):return
            shapes[name]=list(obj.shape)
            if not name.endswith('/rgb') and obj.dtype.kind in 'fc' and not np.isfinite(obj[:]).all():nonfinite.append(name)
        f.visititems(inspect)
        checks['finite']=not nonfinite;report['nonfinite']=nonfinite;report['shapes']=shapes
        action=f['physics/action_joint_target_rad'][:]
        held=np.max(np.abs(np.diff(action.reshape(m,stride,-1),axis=1)))
        checks['actions_held_for_control_period']=bool(held<1e-7)
        checks['control_action_matches_command']=bool(np.array_equal(action[idx],f['control/action_joint_target_rad'][:]))
        names=json.loads(f.attrs['joint_names']);active=json.loads(f.attrs['active_joint_names'])
        ids=[names.index(x) for x in active]
        checks['state_is_measured']=bool(np.array_equal(f['physics/joint_position_rad'][:][idx][:,ids],f['control/state_active_joint_position_rad'][:]))
        q=f['physics/end_effector_pose_base_wxyz'][:,3:]
        checks['ee_unit_quaternion']=bool(np.max(np.abs(np.linalg.norm(q,axis=-1)-1))<1e-5)
        forces=f['physics/force_local_sensor_N'][:];tipforce=f['physics/force_local_tip_N'][:]
        proxy=f['physics/tactile_N_N_rad'][:];valid=f['physics/direction_valid'][:]
        ft=np.linalg.norm(forces[:,:,:2],axis=-1)
        angle=np.arctan2(forces[:,:,1],forces[:,:,0])
        circular=np.arctan2(np.sin(proxy[:,:,2]-angle),np.cos(proxy[:,:,2]-angle))
        checks['force_projection']=bool(np.max(np.abs(proxy[:,:,0]-forces[:,:,2]))<1e-5 and np.max(np.abs(proxy[:,:,1]-ft))<1e-5)
        checks['direction_consistency']=bool(np.max(np.abs(circular[valid]),initial=0)<1e-5 and np.all((proxy[:,:,2]>=0)&(proxy[:,:,2]<2*np.pi)))
        checks['force_frame_norm_preserved']=bool(np.max(np.abs(np.linalg.norm(tipforce,axis=-1)-np.linalg.norm(forces,axis=-1)))<1e-4)
        report['max_force_N']=np.linalg.norm(forces,axis=-1).max(0).tolist()
        counts=f['physics/contact_count'][:];report['contact_fraction']=(counts>0).mean(0).tolist()
        report['force_without_normal_point_fraction']=((np.linalg.norm(forces,axis=-1)>.05)&(counts==0)).mean(0).tolist()
        report['physics_samples']=n;report['camera_frames']=m;report['duration_s']=n*dt
        camera_report={}
        # 代表帧同时叠加实际指尖参考点投影。颜色顺序为拇、食、中、无名、小指。
        selected=np.linspace(0,m-1,6,dtype=int);mosaic=Image.new('RGB',(480*3,360*len(selected)))
        colors=['red','lime','cyan','magenta','yellow']
        for col,name in enumerate(['global','wrist','side']):
            rgb=f[f'images/{name}/rgb'];K=f[f'calibration/{name}/K_raw'][:];T=f[f'calibration/{name}/T_camera_from_base'][:]
            cap=f[f'images/{name}/capture_time_s'][:];avail=f[f'images/{name}/available_time_s'][:]
            R=T[:,:3,:3]
            checks[f'{name}_calibration']=bool(np.max(np.abs(R@R.transpose(0,2,1)-np.eye(3)))<1e-5 and np.allclose(np.linalg.det(R),1) and (K[:,[0,1],[0,1]]>0).all())
            checks[f'{name}_causal_timestamps']=bool(len(rgb)==m and np.array_equal(cap,tc) and np.all(cap<=avail) and np.all(avail<=tc))
            std=[];frame_change=[];previous=None
            for j in range(m):
                im=rgb[j];std.append(float(im.std()))
                if previous is not None:frame_change.append(float(np.mean(np.abs(im[::8,::8].astype(float)-previous))))
                previous=im[::8,::8].astype(float)
            checks[f'{name}_nonblank']=bool(min(std)>3)
            camera_report[name]={'resolution':list(rgb.shape[1:]),'minimum_frame_std':min(std),'mean_consecutive_pixel_change':float(np.mean(frame_change)),'max_timestamp_interval_error_s':float(np.max(abs(np.diff(cap)-ct)))}
            for row,j in enumerate(selected):
                im=Image.fromarray(rgb[j]);draw=ImageDraw.Draw(im)
                xyz=f['physics/tip_position_base_m'][idx[j]];c=xyz@T[j,:3,:3].T+T[j,:3,3];uv=c@K[j].T
                for k,point in enumerate(uv):
                    if c[k,2]<=0:continue
                    u,v=point[:2]/point[2]
                    if 0<=u<im.width and 0<=v<im.height:draw.ellipse((u-5,v-5,u+5,v+5),fill=colors[k])
                draw.text((10,10),f'{name} t={tc[j]:.2f}s',fill='red')
                mosaic.paste(im.resize((480,360)),(480*col,360*row))
        mosaic.save(out/'three_camera_projection.jpg',quality=90);report['cameras']=camera_report
        summary=json.loads(f.attrs['summary']);report['expert_summary']=summary
        report['extra_robot_fixture_contacts']=[pair for pair in summary.get('observed_fixture_collision_pairs',[]) if any('/Robot/' in p for p in pair)]
        report['non_sensor_target_contacts']=[pair for pair in summary['observed_target_collision_pairs'] if any('/Robot/' in p and '/official_touch_surface' not in p for p in pair)]
        report['format_passed']=all(checks.values())
        report['review_pending']=['Independent task geometry/support and penetration gates','User review before production','Sensor effective coverage and local angle remain uncalibrated']
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
        for i,name in enumerate(['thumb','index','middle','ring','little']):
            axes[0].plot(t,proxy[:,i,0],label=name,lw=.7);axes[1].plot(t,proxy[:,i,1],lw=.7)
            axes[2].plot(t,np.where(valid[:,i],np.rad2deg(proxy[:,i,2]),np.nan),lw=.5)
        for ax,label in zip(axes,['Normal force (N)','Tangential force (N)','Local angle (deg), valid only']):ax.set_ylabel(label);ax.grid(alpha=.2)
        axes[0].legend(ncol=5);axes[2].set_xlabel('Simulation time (s)');fig.tight_layout();fig.savefig(out/'tactile_curves.png',dpi=130);plt.close(fig)
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({'report':str(out/'report.json'),'format_passed':report['format_passed'],'failed_checks':[k for k,v in checks.items() if not v],'accepted_for_training':False},ensure_ascii=False))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path);a=p.parse_args()
    result=audit(a.episode)
    raise SystemExit(0 if result['format_passed'] else 1)
