"""仅下载接口所需 URDF 和触觉表面，不下载全套渲染资产。"""
import json,concurrent.futures,time
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
ROOT=Path(__file__).resolve().parents[2]
REGISTRY=ROOT/'configs/bench2dex/embodiments.json'
TARGET=Path('/ET3DLAB/revo_tactlie/bench2dex/dex2bench_dataset')
REVISION='bf65215f844d1fca30750e4cc70d7266650abf0a'
def main():
    registry=json.loads(REGISTRY.read_text());manifest=[]
    for key,r in registry['robots'].items():
        prefix='/'.join(r['tactile_asset_dir'].split('/')[:2])
        for attempt in range(5):
            try:
                rows=[x for x in HfApi().list_repo_tree('Bench2Dex/Assets',repo_type='dataset',revision=REVISION,path_in_repo=prefix,recursive=True) if hasattr(x,'size')]
                break
            except Exception:
                if attempt==4:raise
                time.sleep(2**attempt)
        available={x.path for x in rows};want={r['urdf']}
        if r['urdf'] not in available:
            candidates=[x.path for x in rows if x.path.endswith('.urdf')]
            if len(candidates)!=1:raise ValueError((key,r['urdf'],candidates))
            r['urdf']=candidates[0];want=set(candidates)
        for hand in r['sites']:
            for site in hand:
                if site:
                    want.update(r['tactile_asset_dir']+'/'+site[k] for k in ['points','normals'])
        if want-available:raise ValueError((key,want-available))
        manifest.extend(dict(path=x.path,size=x.size) for x in rows if x.path in want)
        print(key,len(want),flush=True)
    REGISTRY.write_text(json.dumps(registry,indent=2))
    def get(row):
        dst=TARGET/row['path']
        if not dst.exists() or dst.stat().st_size!=row['size']:
            hf_hub_download('Bench2Dex/Assets',row['path'],repo_type='dataset',revision=REVISION,local_dir=TARGET)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(get,manifest))
    (ROOT/'logs/full_dataset_audit/interface_assets.json').write_text(json.dumps(dict(revision=REVISION,files=manifest),indent=2))
    print('assets complete',len(manifest),sum(x['size'] for x in manifest),flush=True)
if __name__=='__main__':main()
