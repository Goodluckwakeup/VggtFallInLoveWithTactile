"""全集预处理：逐机器人接口、分组划分、仅训练集统计；缺文件不静默缩小全集。"""
import argparse,hashlib,json,sys,shutil
from pathlib import Path
import numpy as np
import h5py
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),'/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/python_deps']
from vggt_tactile_vla.data.bench2dex_interfaces import load_interfaces,names,text
from vggt_tactile_vla.data.bench2dex_geometry import OPTICAL_FROM_RAW
from vggt_tactile_vla.data.replay_geometry import GeometryAlignmentError, resolve_replay_geometry
from vggt_tactile_vla.data.tactile_catalog import POLICY, screen, summary, check_storage


def prepare(path,robot,layout,directory,signature):
    profile_path=ROOT/'configs/bench2dex/replay_camera_profiles.json'
    signature={**signature,'geometry_adapter_version':2,
               'geometry_profiles_sha256':hashlib.sha256(profile_path.read_bytes()).hexdigest()}
    meta=directory/'meta.json'
    if meta.exists():
        saved=json.loads(meta.read_text())
        if saved['signature']==signature:return saved
        raise ValueError('stale cache; use a new output root or explicitly remove this cache: '+str(directory))
    directory.mkdir(parents=True,exist_ok=True)
    with h5py.File(path,'r') as f:
        robot.validate_episode(f);joint_names=names(f['robot/joint_names']);action_names=names(f['action/action_names'])
        q=f['robot/qpos'][:];a=f['action/commanded'][:];valid=robot.valid_frames(f);steps=f['time/sim_step'][:]
        # 轨迹变体按完整原始关节/动作/时间序列分组，避免 RGB 随机化造成泄漏。
        digest=hashlib.sha256()
        for data in (q[:,np.argsort(joint_names)],a[:,np.argsort(action_names)],steps):digest.update(np.ascontiguousarray(data).tobytes())
        starts=[];stride=int(f['meta/step_stride'][()])
        for t in range(max(0,len(q)-49)):
            start=max(0,t-15);stop=t+50
            if valid[start:stop].all() and (np.diff(steps[start:stop])==stride).all():starts.append(t)
        if not starts:raise ValueError('no valid causal 16-frame / 50-action windows: '+str(path))
        base,geometry_q,geometry_report=resolve_replay_geometry(f,robot,joint_names)
        # 只对齐投影所用的指尖几何；原始状态、动作及触觉标签保持原记录。
        tips=np.stack([robot.tip_positions(joint_names,row,layout) if np.isfinite(row).all() else np.zeros((2,5,3),np.float32) for row in geometry_q])
        (directory/'geometry.json').write_text(json.dumps(geometry_report,indent=2))
        cameras=np.stack([OPTICAL_FROM_RAW@np.linalg.inv(f['cameras/'+cam+'/extrinsic_world_from_cam'][:])@base for cam in robot.spec['cameras']],axis=1).astype(np.float32)
        # 只保存模型实际使用的 32 点/指触觉，避免把 240×240 全图解压常驻内存。
        touch=np.lib.format.open_memmap(directory/'tactile.npy',mode='w+',dtype=np.float32,shape=(len(q),2,5,32))
        for t in range(0,len(q),16):touch[t:t+16]=robot.tactile(f,np.arange(t,min(t+16,len(q))),layout)[...,2].transpose(1,0,2,3)
        touch.flush();del touch
        arrays=dict(state=robot.active(q,joint_names),action=robot.active(a,action_names),valid=valid,starts=np.array(starts,dtype=np.int64),tips=tips,camera=cameras)
        for key,value in arrays.items():np.save(directory/(key+'.npy'),value)
        record=dict(signature=signature,group=digest.hexdigest(),instruction=text(f['meta/instruction'][()]),windows=len(starts),frames=len(q),geometry=geometry_report)
        meta.write_text(json.dumps(record,indent=2));return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--catalog',type=Path,required=True);p.add_argument('--raw-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--registry',type=Path,default=ROOT/'configs/bench2dex/embodiments.json');p.add_argument('--assets',type=Path,default=Path('/ET3DLAB/revo_tactlie/bench2dex/dex2bench_dataset'));p.add_argument('--selected-catalog',type=Path);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    source_catalog = json.loads(a.catalog.read_text())
    if isinstance(source_catalog, list):
        source_catalog = next(x for x in source_catalog if x['name'] == 'teleopdata')
    a.output.mkdir(parents=True, exist_ok=True)
    if not a.check_only:
        # A failed rebuild must not leave a stale training index available.
        (a.output / 'manifest.json').unlink(missing_ok=True)
    catalog, skipped = screen(source_catalog, a.raw_root, json.loads(a.registry.read_text())['robots'])
    files = catalog['files']
    selected = a.selected_catalog or a.output / 'training_catalog.json'

    def report(accepted):
        counts = summary(accepted)
        info = dict(policy=POLICY, candidates=len(files)+initial_skips, accepted=len(accepted),
                    per_task=counts, skipped=skipped)
        (a.output / 'readiness.json').write_text(json.dumps(info, indent=2))
        selected.parent.mkdir(parents=True, exist_ok=True)
        selected.write_text(json.dumps(dict(catalog, files=accepted), indent=2))
        print(f'{len(accepted)} accepted, {len(skipped)} skipped, {len(counts)} tasks', flush=True)
        if len(counts) != 26 or len({x['robot'] for x in accepted}) != 12:
            raise ValueError('Incomplete task/robot coverage; see readiness.json')

    initial_skips = len(skipped)
    report(files)
    if a.check_only:
        return
    prepared = []
    interfaces=load_interfaces(a.registry,a.assets);records=[]
    reg_hash=hashlib.sha256(a.registry.read_bytes()).hexdigest()
    for entry in files:
        source=a.raw_root/entry['path'];parts=Path(entry['path']).parts;task=parts[1]
        key=entry['robot']
        robot=interfaces[key];layout_path=a.output/'layouts'/(key+'.npz');layout=dict(np.load(layout_path))
        identity=hashlib.sha256(entry['path'].encode()).hexdigest();relative=Path('episodes')/POLICY/task/key/identity/str(entry['mtime_ns'])
        signature=dict(source_revision=catalog['revision'],source_bytes=entry["size"],source_mtime_ns=entry["mtime_ns"],registry_sha256=reg_hash,layout_sha256=hashlib.sha256(layout_path.read_bytes()).hexdigest(),adapter_version=1)
        try:
            record=prepare(source,robot,layout,a.output/relative,signature)
        except GeometryAlignmentError:
            raise
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            check_storage(a.raw_root, error)
            if isinstance(error, OSError) and error.filename and Path(error.filename) != source:
                raise
            if str(error).startswith('stale cache'):
                raise
            skipped.append(dict(path=entry['path'], error=str(error)))
            print('Skipping', entry['path'], error, flush=True)
            continue
        prepared.append(entry)
        records.append(dict(id=identity,task=task,robot=key,source=str(source.resolve()),cache=str(relative),**record));print(task,key,entry['path'],record['windows'],flush=True)
    report(prepared)
    # 每个任务/机器人分层后按同源轨迹组划分；只在组层面打乱。
    strata=sorted({(r['task'],r['robot']) for r in records})
    for task,robot in strata:
        subset=[r for r in records if (r['task'],r['robot'])==(task,robot)];groups=sorted({r['group'] for r in subset});rng=np.random.default_rng(42);rng.shuffle(groups)
        if len(groups)<3:raise ValueError('not enough groups for train/val/test: '+task)
        n=max(1,round(.1*len(groups)));split={g:('train' if i<len(groups)-2*n else 'val' if i<len(groups)-n else 'test') for i,g in enumerate(groups)}
        for r in subset:r['split']=split[r['group']]
    stats={}
    for key in sorted({r['robot'] for r in records}):
        stats[key]={}
        for field in ('state','action'):
            values=[]
            for row in records:
                if row['robot']!=key or row['split']!='train':continue
                d=a.output/row['cache'];valid=np.load(d/'valid.npy');values.append(np.load(d/(field+'.npy'),mmap_mode='r')[valid])
            lo,hi=np.quantile(np.concatenate(values),[.01,.99],axis=0).astype(np.float32)
            stats[key][field]=dict(q01=lo.tolist(),q99=hi.tolist())
    (a.output/'norm_stats.json').write_text(json.dumps(stats,indent=2))
    manifest=dict(status='ready',policy=POLICY,source_revision=catalog['revision'],registry_sha256=reg_hash,normalization='train_only_per_robot_q01_q99',task_count=len({r['task'] for r in records}),robot_count=len(stats),episodes=records)
    temp=a.output/'manifest.json.tmp';temp.write_text(json.dumps(manifest,indent=2));temp.replace(a.output/'manifest.json')
if __name__=='__main__':main()
