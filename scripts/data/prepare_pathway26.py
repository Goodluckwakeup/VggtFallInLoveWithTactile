"""26条单轨迹冒烟缓存：复用正式适配器，不构造虚假的验证集。"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
import numpy as np
from prepare_bench2dex_all import prepare
from vggt_tactile_vla.data.bench2dex_interfaces import load_interfaces
from vggt_tactile_vla.data.replay_geometry import GeometryAlignmentError


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-rejected',action='store_true',help='Explicit partial smoke cache; rejected tasks remain recorded')
    args=parser.parse_args()
    raw=ROOT/'data/bench2dex_pathway26';out=raw/'prepared_geometry_v3';out.mkdir(exist_ok=True)
    registry=ROOT/'configs/bench2dex/embodiments.json';reg_hash=hashlib.sha256(registry.read_bytes()).hexdigest()
    robots=load_interfaces(registry,raw/'assets');selection=json.loads((ROOT/'configs/bench2dex/samples26_modelscope.json').read_text())
    records=[];rejected=[]
    for row in selection['files']:
        key=row['robot'];source=raw/row['local_path'];task=row['path'].split('/')[1];cache=Path('episodes')/task/key
        layout=dict(np.load(raw/'layouts'/(key+'.npz')))
        signature=dict(source_sha256=row['sha256'],registry_sha256=reg_hash,layout_sha256=hashlib.sha256((raw/'layouts'/(key+'.npz')).read_bytes()).hexdigest(),adapter_version=1)
        try:
            record=prepare(source,robots[key],layout,out/cache,signature)
        except GeometryAlignmentError as exc:
            rejected.append(dict(task=task,source=str(source),**exc.report))
            (out/'rejected_geometry.json').write_text(json.dumps(rejected,indent=2))
            if not args.allow_rejected:raise
            print('REJECTED',task,flush=True)
            continue
        records.append(dict(id=task,task=task,robot=key,source=str(source),cache=str(cache),split='train',**record))
        print(task,key,record['windows'],flush=True)
    stats={}
    for key in robots:
        stats[key]={}
        for field in ('state','action'):
            arrays=[]
            for row in records:
                if row['robot']==key:
                    d=out/row['cache'];arrays.append(np.load(d/(field+'.npy'))[np.load(d/'valid.npy')])
            lo,hi=np.quantile(np.concatenate(arrays),[.01,.99],axis=0).astype(np.float32)
            stats[key][field]=dict(q01=lo.tolist(),q99=hi.tolist())
    (out/'norm_stats.json').write_text(json.dumps(stats,indent=2))
    if not (out/'layouts').exists():(out/'layouts').symlink_to(raw/'layouts',target_is_directory=True)
    manifest=dict(status='ready',purpose='pathway_smoke_only_no_validation_split',requested_task_count=26,task_count=len({r['task'] for r in records}),robot_count=len(stats),rejected_tasks=rejected,registry_sha256=reg_hash,episodes=records,normalization='smoke_training_samples_only_per_robot_q01_q99')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(f'Smoke cache ready: {len(records)} accepted, {len(rejected)} rejected',flush=True)


if __name__=='__main__':main()
