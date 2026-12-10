"""后台守护首次实验：先检查已经启动的 Stage 1 实测，再验证 Stage 2，最后运行正式预算。"""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs/two_stage_2026-12-04'
PYTHON='/ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python'
def write(state,**details):
    (LOG/'launch_status.json').write_text(json.dumps(dict(state=state,supervisor_pid=os.getpid(),**details),indent=2)+'\n')
def main():
    write('waiting_stage1_preflight')
    preflight=ROOT/'logs/real_data_stage1_preflight_v2'
    deadline=time.time()+1800
    while time.time()<deadline:
        failure=preflight/'failure.txt'
        if failure.exists():raise RuntimeError(failure.read_text())
        metrics=preflight/'metrics.jsonl'
        if metrics.exists():
            lines=metrics.read_text().splitlines()
            if lines and json.loads(lines[-1]).get('event')=='completed':break
        time.sleep(5)
    else:raise TimeoutError('Stage 1 preflight did not finish in 30 minutes')
    write('running_stage2_preflight')
    source='/ET3DLAB/revo_tactlie/vggt_tactile_vla/checkpoints/real_data_stage1_preflight_v2/latest.pt'
    cmd=['bash',str(ROOT/'scripts/with_project_cuda.sh'),PYTHON,str(ROOT/'scripts/train_bimanual_stage1.py'),'--stage','2','--updates','1','--microbatch','8','--validation-windows','2','--workers','4','--initialize-from',source,'--run-name','real_data_stage2_preflight']
    with (LOG/'stage2_preflight.log').open('w') as stream:subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    write('running_formal_training')
    subprocess.run([PYTHON,str(ROOT/'scripts/run_first_two_stages.py')],cwd=ROOT,check=True)
    write('completed')
if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('failed',error=str(error));raise
