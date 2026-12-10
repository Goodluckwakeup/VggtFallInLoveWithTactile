"""等待指定更新完成验证和原子保存后停止现有进程，再执行离线测试。"""
import json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs/stop_at_15000'
METRICS=ROOT/'logs/stage2_first_2026-12-04/metrics.jsonl'
CKPT=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/checkpoints/stage2_first_2026-12-04')
PYTHON='/ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python'
TARGET=15000

def write(state,**values):
    LOG.mkdir(exist_ok=True)
    path=LOG/'status.json';temporary=LOG/'status.tmp'
    temporary.write_text(json.dumps(dict(state=state,target_step=TARGET,watcher_pid=os.getpid(),**values),indent=2)+'\n');temporary.replace(path)

def matches(pid,script):
    try:return any(Path(a.decode()).name==script for a in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if a)
    except FileNotFoundError:return False

def main():
    info=json.loads((ROOT/'logs/two_stage_2026-12-04/status.json').read_text())
    pid=info['child_pid']
    if info['stage']!=2 or not matches(pid,'train_bimanual_stage1.py'):raise RuntimeError('active Stage 2 identity mismatch')
    write('waiting',training_pid=pid)
    with METRICS.open() as stream:
        while True:
            line=stream.readline()
            if not line:
                if not matches(pid,'train_bimanual_stage1.py'):raise RuntimeError('training exited before target validation')
                time.sleep(.2);continue
            try:row=json.loads(line)
            except json.JSONDecodeError:raise RuntimeError('unexpected partial metrics line')
            if row.get('event')=='train' and row['step']>TARGET:raise RuntimeError('missed exact stopping point')
            # latest.pt 在每 250 步先原子保存，随后才记录 validation；15k 两个条件均满足。
            if row.get('event')=='validation' and row['step']==TARGET:break
    os.kill(pid,signal.SIGSTOP)
    write('verifying_saved_checkpoint',training_pid=pid)
    import torch
    saved=torch.load(CKPT/'latest.pt',map_location='cpu',mmap=True,weights_only=False)
    if saved['step']!=TARGET:raise RuntimeError('paused: latest checkpoint does not match requested step')
    del saved
    fixed=CKPT/'step_15000.pt'
    if not fixed.exists():os.link(CKPT/'latest.pt',fixed)
    # 结束旧的 30k 串行监督器，避免将用户指定的停止错误记成故障。
    for filename,key,script in [('status.json','supervisor_pid','run_first_two_stages.py'),('launch_status.json','supervisor_pid','background_first_experiment.py')]:
        source=ROOT/'logs/two_stage_2026-12-04'/filename
        supervisor=json.loads(source.read_text()).get(key)
        if supervisor and matches(supervisor,script):os.kill(supervisor,signal.SIGTERM)
    os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
    for _ in range(100):
        if not matches(pid,'train_bimanual_stage1.py'):break
        time.sleep(.2)
    if matches(pid,'train_bimanual_stage1.py'):raise RuntimeError('training process did not exit after termination')
    for filename in ['status.json','launch_status.json']:
        (ROOT/'logs/two_stage_2026-12-04'/filename).write_text(json.dumps(dict(state='stopped_at_user_requested_step',stage=2,completed_updates=TARGET,checkpoint=str(fixed)),indent=2)+'\n')
    write('evaluating',checkpoint=str(fixed))
    cmd=['bash',str(ROOT/'scripts/with_project_cuda.sh'),PYTHON,str(ROOT/'scripts/evaluate_trained_checkpoints.py'),'--checkpoints',str(CKPT/'best.pt'),str(fixed),'--output',str(LOG/'evaluation.json')]
    with (LOG/'evaluation.log').open('w') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    write('completed',checkpoint=str(fixed),evaluation=str(LOG/'evaluation.json'))

if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('failed',error=str(error));raise
