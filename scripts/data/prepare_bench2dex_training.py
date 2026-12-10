"""固定同源轨迹划分并缓存低维真实观测；只在训练组估计归一化。"""
import json,sys,concurrent.futures,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,'/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/python_deps')
import numpy as np
from vggt_tactile_vla.data.bench2dex_dataset import DATA,META,prepare_episode


def main():
    DATA.mkdir(exist_ok=True);(DATA/'episodes').mkdir(exist_ok=True)
    audit=json.loads((META/'replay_audit.json').read_text());groups=sorted(audit['trajectory_groups'])
    rng=np.random.default_rng(42);rng.shuffle(groups)
    grouped={'train':groups[:40],'val':groups[40:45],'test':groups[45:]}
    splits={k:sorted(file for g in gs for file in audit['trajectory_groups'][g]) for k,gs in grouped.items()}
    files=[f for rows in splits.values() for f in rows]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for i,name in enumerate(pool.map(prepare_episode,files)):print(i+1,len(files),name,flush=True)
    stats={};counts={}
    for key in ('state','action'):
        values=[]
        for name in splits['train']:
            with np.load(DATA/'episodes'/(Path(name).stem+'.npz')) as e:values.append(e[key][e['valid']])
        values=np.concatenate(values)
        stats[key+'_q01'],stats[key+'_q99']=np.quantile(values,[.01,.99],axis=0).astype(np.float32)
    np.savez(DATA/'norm_stats.npz',**stats)
    for split,rows in splits.items():
        counts[split]=sum(len(np.load(DATA/'episodes'/(Path(name).stem+'.npz'))['starts']) for name in rows)
    manifest=dict(seed=42,group_counts={k:len(v) for k,v in grouped.items()},trajectory_groups=grouped,splits=splits,window_counts=counts,action_label_offset=0,tail_policy='discard_incomplete_or_invalid_50_frame_windows',normalization='train_only_1st_99th_percentiles',source_revision='513a4600d09216596e7cfd885f6b05a27d204107')
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(counts,flush=True)

if __name__=='__main__':main()
