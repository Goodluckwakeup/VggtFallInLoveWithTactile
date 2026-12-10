"""同一测试场景运行三个种子，并自动校验和转码全部评估视频。"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/wz/vggt_tactile_vla')
OUT = ROOT / 'logs/closed_loop/step15000_repeat3'

def status(state, **extra):
    (OUT / 'status.json').write_text(json.dumps(dict(status=state, **extra), indent=2))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'per_episode.jsonl').exists():
        raise RuntimeError('输出目录已有评估记录，拒绝覆盖')
    status('waiting_for_policy')
    # 读取服务就绪标志，不用额外 TCP 探测占用官方单连接 RPC。
    deadline = time.monotonic() + 180
    while '"status": "ready"' not in (OUT / 'policy_server.log').read_text():
        if time.monotonic() > deadline:
            raise TimeoutError('策略服务未就绪')
        time.sleep(2)
    status('evaluating', checkpoint_step=15000, seeds=[103400101, 103400102, 103400103],
           anchor='episode_000012.hdf5', requested_episodes=3)
    with (OUT / 'evaluation.log').open('w') as log:
        subprocess.run(['bash', 'scripts/evaluate_official_task34.sh', '--num-episodes', '3',
                        '--seed', '100000101', '--output-dir', str(OUT)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(line) for line in (OUT / 'per_episode.jsonl').read_text().splitlines()]
    if len(rows) != 3:
        raise RuntimeError(f'只得到 {len(rows)} 次评估记录')
    status('converting_videos', episodes=3)
    with (OUT / 'video_conversion.log').open('w') as log:
        for i in range(1, 4):
            subprocess.run([sys.executable, 'scripts/inspect_evaluation_video.py',
                            str(OUT / f'episode_{i:03d}.mp4')], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    status('completed', episodes=3, successes=sum(bool(r['success']) for r in rows),
           videos=[str(OUT / f'episode_{i:03d}_h264.mp4') for i in range(1,4)])

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        status('failed', error=str(error))
        raise
