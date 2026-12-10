"""按用户指定顺序训练：第一阶段成功完成后才启动第二阶段。"""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs/two_stage_2026-12-04'
CKPT=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/checkpoints')
PYTHON='/ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python'

def status(**values):
    (LOG/'status.json').write_text(json.dumps(dict(supervisor_pid=os.getpid(),**values),indent=2)+'\n')

def main():
    LOG.mkdir(exist_ok=True)
    for stage,updates in ((1,2000),(2,30000)):
        name=f'stage{stage}_first_2026-12-04'
        cmd=['bash',str(ROOT/'scripts/with_project_cuda.sh'),PYTHON,str(ROOT/'scripts/train_bimanual_stage1.py'),'--stage',str(stage),'--updates',str(updates),'--microbatch','8','--workers','4','--run-name',name]
        if stage==2:
            previous=CKPT/'stage1_first_2026-12-04'
            selected=previous/'best.pt'
            if not selected.is_file():selected=previous/'latest.pt'
            cmd+=['--initialize-from',str(selected)]
        with (LOG/f'stage{stage}.log').open('a') as stream:
            child=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            status(state='running',stage=stage,updates=updates,child_pid=child.pid,command=cmd)
            result=child.wait()
        if result:
            status(state='failed',stage=stage,returncode=result)
            raise SystemExit(result)
        metrics=ROOT/'logs'/name/'metrics.jsonl'
        last=json.loads(metrics.read_text().splitlines()[-1])
        if last.get('event')!='completed' or last.get('step')!=updates:
            status(state='failed',stage=stage,reason='missing completion marker');raise SystemExit(1)
    status(state='completed',stage=2,updates=30000)

if __name__=='__main__':main()
