"""仅下载和审查十二本体各一条 replay；强制魔搭直连，不执行训练。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlencode

import h5py


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]/'data/bench2dex_samples12')
    p.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[2]/'configs/bench2dex/samples12_modelscope.json')
    a = p.parse_args(); root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(a.manifest.read_text())
    rows = manifest['files']
    expected_files = manifest.get('expected_files', 12)
    if len(rows) != expected_files or len({r['robot'] for r in rows}) != 12:
        raise ValueError('Expected sample count and twelve distinct embodiments required')
    def target(row):
        path = (root/row.get('local_path', str(Path(row['robot'])/Path(row['path']).name))).resolve()
        if not path.is_relative_to(root): raise ValueError('Sample path escapes root')
        return path
    need = sum(r['size'] for r in rows if not target(r).exists())
    if shutil.disk_usage(root).free < need + 1024**3:
        raise RuntimeError('Insufficient space including 1 GiB reserve')

    def download(row):
        dest = target(row)
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = 'https://modelscope.cn/api/v1/datasets/Bench2Dex/teleopdata/repo?' + urlencode(
            dict(Source='SDK', Revision=manifest['revision'], FilePath=row['path']))
        if not dest.exists():
            part = dest.with_suffix('.hdf5.part')
            for attempt in range(8):
                cmd = ['curl','--noproxy','*','--fail','--location','--silent','--show-error',
                    '--connect-timeout','20','--max-time','600','--continue-at','-',
                    '--output',str(part),url]
                if subprocess.run(cmd).returncode == 0:
                    break
                time.sleep(2)
            if part.stat().st_size != row['size'] or digest(part) != row['sha256']:
                raise RuntimeError('Size or SHA256 mismatch: '+row['robot'])
            part.replace(dest)
        if dest.stat().st_size != row['size'] or digest(dest) != row['sha256']:
            raise RuntimeError('Existing file checksum mismatch: '+str(dest))
        with h5py.File(dest, 'r') as f:
            robot = f['meta/robot_key'][()]
            robot = robot.decode() if isinstance(robot, bytes) else str(robot)
            if robot != row['robot']:
                raise ValueError(f'Embodiment mismatch: expected {row["robot"]}, actual {robot}')
            required = ['robot/qpos','action/commanded','frame_valid','robot/tactile/distance_along_normal_m',
                        'robot/tactile/meta/max_distance_m']
            for key in required:
                if key not in f: raise ValueError('Missing '+key)
            cameras = {k:len(v['rgb']) for k,v in f['cameras'].items() if 'rgb' in v}
            if not {'cam_stereo_left','cam_wrist_left','cam_wrist_right'} <= set(cameras):
                raise ValueError('Missing model RGB views')
            touch = {k:list(v.shape) for k,v in f['robot/tactile/distance_along_normal_m'].items()}
            result = dict(robot=robot,source_path=row['path'],local_path=str(dest.relative_to(root)),
                bytes=row['size'],sha256=row['sha256'],frames=len(f['robot/qpos']),
                cameras=cameras,tactile_shapes=touch,max_distance_m=float(f['robot/tactile/meta/max_distance_m'][()]),
                status='downloaded_sha256_and_hdf5_metadata_verified',training_executed=False)
        print(robot, result['frames'], 'verified', flush=True)
        return result

    report = dict(source='ModelScope', proxy=False, training_executed=False, files=[])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(download, rows):
            report['files'].append(result)
            (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Completed {len(rows)}/{expected_files}; no training executed.',flush=True)


if __name__ == '__main__':
    main()
