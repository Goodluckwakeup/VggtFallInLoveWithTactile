"""按固定 HF 版本审计全部任务/机器人目录，下载每个目录一个真实样本。"""
import argparse, concurrent.futures, json, subprocess
from urllib.parse import quote
from collections import defaultdict
from pathlib import Path
from huggingface_hub import hf_hub_download
import h5py
import numpy as np


def scalar(f, key):
    if key not in f:return None
    v=f[key][()]
    if isinstance(v,bytes):return v.decode()
    if isinstance(v,np.ndarray):return [x.decode() if isinstance(x,bytes) else x for x in v.tolist()]
    return v.item() if isinstance(v,np.generic) else v


def inspect(path):
    with h5py.File(path,'r') as f:
        names=lambda key:[x.decode() if isinstance(x,bytes) else str(x) for x in f[key][:]]
        result=dict(robot_key=scalar(f,'meta/robot_key'),frames=len(f['robot/qpos']),
                    qpos_shape=list(f['robot/qpos'].shape),action_shape=list(f['action/commanded'].shape),
                    joint_names=names('robot/joint_names'),action_names=names('action/action_names'),
                    instruction=scalar(f,'meta/instruction'),homing_start=scalar(f,'meta/homing_start_sim_step'),
                    fps=scalar(f,'meta/fps'),step_stride=scalar(f,'meta/step_stride'),physics_dt=scalar(f,'meta/physics_dt'),
                    tactile_meta={},cameras={},tactile={})
        if 'robot/tactile/meta' in f:
            for k in f['robot/tactile/meta']:result['tactile_meta'][k]=scalar(f,'robot/tactile/meta/'+k)
        for name,g in f['cameras'].items():
            result['cameras'][name]={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in g.items()}
            for k in ['camera_model','distortion_model','raw_image_semantics']:
                if k in g:result['cameras'][name][k]=scalar(f,f'cameras/{name}/{k}')
        if 'robot/tactile/distance_along_normal_m' in f:
            for name,d in f['robot/tactile/distance_along_normal_m'].items():
                result['tactile'][name]=dict(shape=list(d.shape),dtype=str(d.dtype),chunks=d.chunks)
        result['camera_definitions']=json.loads(scalar(f,'meta/camera_definitions'))
        result['frame_valid_present']='frame_valid' in f
        result['time_monotonic']=bool(np.all(np.diff(f['time/sim_step'][:])>0))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/ET3DLAB/revo_tactlie/bench2dex/metadata/full_dataset'));p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    catalog=json.loads((a.root/'catalog.json').read_text());groups=defaultdict(list);excluded=[]
    for row in catalog['files']:
        # 精确匹配回放目录，绝不把 replay-generalization-old 当新增训练示范。
        if 'replay-generalization' in Path(row['path']).parts:groups[str(Path(row['path']).parent)].append(row)
        else:excluded.append(row)
    selected=[min(rows,key=lambda x:x['size']) for rows in groups.values()]
    (a.root/'selection.json').write_text(json.dumps(dict(revision=catalog['revision'],groups={k:dict(files=len(v),bytes=sum(x['size'] for x in v)) for k,v in groups.items()},samples=selected,excluded_files=len(excluded)),indent=2))
    out={}
    def audit(row):
        path=a.root/'samples'/row['path'];path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists() or path.stat().st_size!=row['size']:
            partial=path.with_suffix('.part')
            url=f"https://huggingface.co/datasets/{catalog['repository']}/resolve/{catalog['revision']}/{quote(row['path'])}?download=true"
            for attempt in range(12):
                result=subprocess.run(['curl','--http1.1','-L','--fail','--silent','--show-error','--connect-timeout','20','--max-time','180','-C','-','-o',str(partial),url],capture_output=True)
                if partial.exists() and partial.stat().st_size==row['size']:
                    partial.replace(path);break
            else:raise RuntimeError('sample download incomplete: '+result.stderr.decode()[-300:])
        path=str(path)
        return row['path'],dict(local_path=path,**inspect(path))
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(audit,row):row for row in selected}
        for future in concurrent.futures.as_completed(jobs):
            row=jobs[future]
            try:key,value=future.result();out[key]=value;print('OK',key,value['robot_key'],value['action_shape'],len(value['tactile']),flush=True)
            except Exception as e:out[row['path']]={'error':str(e)};print('ERROR',row['path'],str(e),flush=True)
            (a.root/'samples_audit.json').write_text(json.dumps(out,indent=2))
    if any('error' in v for v in out.values()):raise RuntimeError('some samples failed; see samples_audit.json')

if __name__=='__main__':main()
