"""下载固定版本的官方倒酒场景依赖，不改变任务资产。"""
import json,concurrent.futures
from pathlib import Path
from huggingface_hub import hf_hub_download
ROOT=Path('/ET3DLAB/revo_tactlie/bench2dex')
def get(row):
    path=ROOT/'dex2bench_dataset'/row['path']
    if path.exists() and path.stat().st_size==row['size']:return row['path']
    hf_hub_download('Bench2Dex/Assets',row['path'],repo_type='dataset',revision='bf65215f844d1fca30750e4cc70d7266650abf0a',local_dir=ROOT/'dex2bench_dataset')
    return row['path']
if __name__=='__main__':
    rows=json.loads((ROOT/'metadata/closed_loop_asset_manifest.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,name in enumerate(pool.map(get,rows)):print(i+1,len(rows),name,flush=True)
