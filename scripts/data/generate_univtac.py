#!/usr/bin/env python3
"""两任务位移验收/原始回合生成器；只调用已实现的物理专家，不复制轨迹。

使用当前 Isaac Python：
  python scripts/data/generate_univtac.py --stage validate --task both \
      --assembly-mm 3 --root /ET3DLAB/univtac_displacement_review
验证中心和四角，共每任务5次；失败保留，不将一次成功声称为整个连续范围保证。
经人工审核范围后，生成原始多模态候选数据的示例（不会自动启动）：
  python scripts/data/generate_univtac.py --stage collect --task both \
      --count 100 --assembly-mm 3 --seed-start 10000 --root /ET3DLAB/univtac_candidates
count 是每任务通过物理/格式检查的数量；此例的范围和数量不是已批准生产方案。
失败不计入成功配额。每次尝试有独立 seed、位移、日志、拒收原因；相同命令可续跑。
训练/验证分组、用户审核及 π₀ 导出独立处理，不将候选数据自动标为训练准入。
每任务10条审核轨迹及三视角操作视频：
  python scripts/data/generate_univtac.py --stage collect --task both \
      --count 10 --assembly-mm 3 --seed-start 10000 --review-videos \
      --root /ET3DLAB/univtac_review10_each
打开输出根目录 review_index.html，或直接查看各合格回合的 review.mp4。
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TASKS={'put_bottle_in_shelf':'univtac_review.json','pull_out_key':'univtac_key_review.json'}


def quality(directory,recorded):
    summary_file=directory/'probe_summary.json'
    if not summary_file.exists():
        reasons=['missing physical completion report']
        if (directory/'error.txt').exists():
            lines=(directory/'error.txt').read_text().strip().splitlines()
            if lines:reasons.append(lines[-1][:500])
        return False,reasons
    summary=json.loads(summary_file.read_text());reasons=[]
    if not summary.get('task_evaluation',{}).get('success'):reasons.append('physical task predicate failed')
    if summary.get('required_grasp_profile')=='five_finger_bottle_body_v1' and not summary.get('five_finger_grasp_verified'):reasons.append('five-finger grasp failed')
    if max(summary.get('peak_force_N',[float('inf')]))>15:reasons.append('force ceiling exceeded')
    for pair in summary.get('observed_target_collision_pairs',[]):
        if any('/Robot/' in p and '/official_touch_surface' not in p for p in pair):reasons.append('object contacted non-sensor robot geometry')
    for pair in summary.get('observed_fixture_collision_pairs',[]):
        if any('/Robot/' in p for p in pair):reasons.append('robot contacted fixture')
    if (directory/'error.txt').exists():reasons.append('runtime exception')
    if recorded and not reasons:
        from audit_episode import audit
        try:
            result=audit(directory/'episode.h5')
            if not result['format_passed']:reasons.append('multimodal format audit failed')
        except Exception as error:reasons.append('format audit exception: '+repr(error))
    return not reasons,sorted(set(reasons))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage',choices=['validate','probe','review','collect'],default='validate',help='review: 最多10条合格审核候选，逐条检查，不代表随机范围已通过批量生产验收')
    p.add_argument('--sampling-profile',choices=['legacy','agreed-v1','key-position-only'],default='legacy',help='key-position-only: XY controlled by --assembly-mm, slot yaw 0deg, key relative yaw -67.5deg; agreed-v1: bottle Y ±30mm/shelf X ±50mm; key XY ±5mm, slot yaw ±15deg, relative yaw [-90,-45]deg')
    p.add_argument('--gate-root',type=Path,help='Required for agreed-v1 collection: completed 30-seed probe with >=90%% quality pass')
    p.add_argument('--task',choices=['both',*TASKS],default='both')
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--assembly-mm','--range-mm',type=float,default=3.,help='World XY half-range in mm; use --object-only to move only the bottle')
    p.add_argument('--object-only',action='store_true',help='Bottle only: fixture stays fixed, randomize object XY')
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--seed-start',type=int,default=17)
    p.add_argument('--max-attempts',type=int,default=None)
    p.add_argument('--timeout-s',type=float,default=900)
    p.add_argument('--record-validation',action='store_true')
    p.add_argument('--review-videos',action='store_true',help='Export synchronized three-view MP4 for each quality-passed episode')
    p.add_argument('--min-free-gb',type=float,default=50.,help='Pause before another recorded attempt if free disk space is below this decimal GB reserve')
    a=p.parse_args()
    if a.object_only and a.task!='put_bottle_in_shelf':p.error('--object-only requires --task put_bottle_in_shelf')
    if a.count<1 or not np.isfinite(a.assembly_mm) or a.assembly_mm<0:p.error('count must be positive and range finite/nonnegative')
    if not np.isfinite(a.min_free_gb) or a.min_free_gb<0:p.error('min-free-gb must be finite/nonnegative')
    if not np.isfinite(a.timeout_s) or a.timeout_s<=0:p.error('timeout-s must be finite/positive')
    if a.max_attempts is not None and a.max_attempts<a.count:p.error('max-attempts must cover the requested count')
    if a.stage=='review' and (a.count>10 or (a.max_attempts is not None and a.max_attempts>30)):
        p.error('review is limited to 10 quality-passed candidates and 30 attempts; use gated collect for production')
    if a.stage=='validate' and a.count!=5:p.error('validation uses exactly the center and four corners (--count 5)')
    if a.review_videos and a.stage=='validate' and not a.record_validation:p.error('--review-videos requires --record-validation or --stage collect')
    tasks=list(TASKS) if a.task=='both' else [a.task]
    if a.sampling_profile=='key-position-only' and (a.task!='pull_out_key' or a.object_only):
        p.error('key-position-only requires --task pull_out_key and no --object-only')
    if a.sampling_profile=='key-position-only' and a.stage=='collect':
        p.error('key-position-only is currently for validation/review only; production range is not verified')
    if a.sampling_profile=='agreed-v1' and a.object_only:p.error('agreed-v1 controls independent object/fixture offsets; omit --object-only')
    if a.stage=='collect' and a.sampling_profile=='agreed-v1':
        if a.gate_root is None:p.error('agreed-v1 collection requires --gate-root')
        gate=json.loads((a.gate_root/'generation_status.json').read_text())
        plan=json.loads((a.gate_root/'generation_plan.json').read_text())
        if gate['stage']!='probe' or plan.get('sampling_profile')!='agreed-v1':p.error('Wrong gate stage/profile')
        for task in tasks:
            rows=gate['tasks'].get(task,[])
            if len(rows)<30 or sum(x['quality_passed'] for x in rows)/len(rows)<.9:p.error('Probe gate not passed for '+task)
            if plan['config_sha256'][task]!=hashlib.sha256((ROOT/'configs/sim'/TASKS[task]).read_bytes()).hexdigest():p.error('Gate config changed')
        hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'scripts/data').glob('*.py')}
        if plan['source_sha256']!=hashes:p.error('Gate source changed; rerun probe on final code')
    a.root.mkdir(parents=True,exist_ok=True)
    configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    configuration['config_sha256']={t:hashlib.sha256((ROOT/'configs/sim'/TASKS[t]).read_bytes()).hexdigest() for t in tasks}
    configuration['source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'scripts/data').glob('*.py')}
    plan_path=a.root/'generation_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=configuration:p.error('Existing plan/code/config differs; use a new root to preserve provenance')
    plan_path.write_text(json.dumps(configuration,indent=2))
    frozen=a.root/'source_snapshot';frozen.mkdir(exist_ok=True)
    for file in (ROOT/'scripts/data').glob('*.py'):
        dest=frozen/file.name
        if not dest.exists():shutil.copy2(file,dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=configuration['source_sha256'][file.name]:p.error('Frozen source hash mismatch')
    status_path=a.root/'generation_status.json';status=json.loads(status_path.read_text()) if status_path.exists() else {'stage':a.stage,'tasks':{},'training_approved':False}
    recorded=a.stage in ('review','collect') or a.record_validation
    all_passed=True
    for task in tasks:
        entries=status['tasks'].setdefault(task,[])
        limit=5 if a.stage=='validate' else (a.count if a.stage=='probe' else (a.max_attempts or a.count*3))
        for i in range(limit):
            if a.stage in ('review','collect') and sum(e['quality_passed'] for e in entries)>=a.count:break
            seed=a.seed_start+i;episode=f'{task}_s{seed:08d}';directory=a.root/episode
            if any(e['episode']==episode for e in entries):continue
            if a.stage=='validate':
                offset=np.array([(0,0),(-1,-1),(-1,1),(1,-1),(1,1)][i])*a.assembly_mm
            else:offset=np.random.default_rng(np.random.SeedSequence([seed,list(TASKS).index(task)])).uniform(-a.assembly_mm,a.assembly_mm,2)
            offset_arg='--object-offset-mm' if a.object_only else '--assembly-offset-mm'
            command=[sys.executable,str(frozen/'preview_univtac.py'),'--task',task,'--config',str(ROOT/'configs/sim'/TASKS[task]),'--grasp-probe','--full-task','--seed',str(seed),'--output',str(directory),offset_arg,*map(str,offset)]
            sampled={'assembly_offset_mm':[0.,0.] if a.object_only else offset.tolist(),'object_offset_mm':offset.tolist() if a.object_only else [0.,0.],'fixture_offset_mm':[0.,0.],'fixture_yaw_deg':0.,'key_relative_yaw_deg':-60.}
            if a.sampling_profile=='agreed-v1':
                rng=np.random.default_rng(np.random.SeedSequence([seed,list(TASKS).index(task)]))
                u=rng.uniform(-1.,1.,4)
                if a.stage=='validate':u=np.array([(0,0,0,0),(-1,-1,-1,-1),(-1,1,-1,1),(1,-1,1,-1),(1,1,1,1)][i],dtype=float)
                sampled['assembly_offset_mm']=[0.,0.];sampled['object_offset_mm']=[0.,0.]
                command=command[:-3]
                if task=='put_bottle_in_shelf':
                    sampled['object_offset_mm']=[0.,float(u[0]*30)];sampled['fixture_offset_mm']=[float(u[1]*50),0.]
                    command+=['--object-offset-mm',*map(str,sampled['object_offset_mm']),'--fixture-offset-mm',*map(str,sampled['fixture_offset_mm'])]
                else:
                    sampled['assembly_offset_mm']=(u[:2]*5).tolist();sampled['fixture_yaw_deg']=float(u[2]*15);sampled['key_relative_yaw_deg']=float(-67.5+u[3]*22.5)
                    command+=['--assembly-offset-mm',*map(str,sampled['assembly_offset_mm']),'--fixture-yaw-deg',str(sampled['fixture_yaw_deg']),'--key-relative-yaw-deg',str(sampled['key_relative_yaw_deg'])]
            if a.sampling_profile=='key-position-only':
                sampled['key_relative_yaw_deg']=-67.5
                command+=['--fixture-yaw-deg','0','--key-relative-yaw-deg','-67.5']
            if recorded:command+=['--record']
            # 重启时若已存在未登记目录，保留为中断尝试，不覆盖 HDF5 或代码快照。
            if directory.exists():
                ok,reasons=quality(directory,recorded);code=None
                if not ok:reasons.append('existing interrupted attempt retained; not overwritten')
            else:
                # 不自动删除失败轨迹；空间不足时在新回合开始前停止，可清理/扩容后原命令续跑。
                if recorded and shutil.disk_usage(a.root).free<a.min_free_gb*1e9:
                    status['stop_reason']='free disk space below configured reserve'
                    status_path.write_text(json.dumps(status,indent=2))
                    raise SystemExit('Insufficient disk reserve; existing attempts preserved. Free space and rerun the same command.')
                status.pop('stop_reason',None)
                directory.mkdir()
                print('GENERATE_ATTEMPT',episode,'sampling',sampled,flush=True)
                with (directory/'process.log').open('w') as log:
                    try:code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout_s,env={**os.environ,'UNIVTAC_PROJECT_ROOT':str(ROOT)}).returncode
                    except subprocess.TimeoutExpired:code=124
                ok,reasons=quality(directory,recorded)
                if code!=0:ok=False;reasons.append(f'process exit {code}')
            video=None
            if ok and a.review_videos:
                from export_review_video import export_video
                # 失败时不登记成功配额；原始回合保留，下次相同命令重新审计并导出。
                video=export_video(directory/'episode.h5')['video']
            entry={'episode':episode,'seed':seed,**sampled,'quality_passed':ok,'training_approved':False,'reject_reasons':reasons,'directory':str(directory),'recorded':recorded,'returncode':code,'review_video':video}
            entries.append(entry);status_path.write_text(json.dumps(status,indent=2))
            if a.review_videos:
                import html
                items=[]
                for group in status['tasks'].values():
                    for e in group:
                        if e.get('review_video'):
                            relative=Path(e['review_video']).relative_to(a.root).as_posix()
                            items.append(f'<p><a href="{html.escape(relative)}">{html.escape(e["episode"])}</a> | assembly XY mm: {e["assembly_offset_mm"]} | object XY mm: {e.get("object_offset_mm",[0,0])}</p>')
                (a.root/'review_index.html').write_text('<!doctype html><meta charset="utf-8"><title>轨迹审核视频</title><h1>合格候选轨迹，等待人工审核</h1>'+''.join(items))
            print('GENERATE_RESULT',json.dumps(entry),flush=True)
        successes=sum(e['quality_passed'] for e in entries)
        all_passed &= successes>= (a.count*.9 if a.stage=='probe' else a.count)
        print('GENERATE_TASK_SUMMARY',task,successes,'passed /',len(entries),'attempts',flush=True)
    status['requested_quality_quota_reached']=bool(all_passed);status_path.write_text(json.dumps(status,indent=2))
    return 0 if all_passed else 1


if __name__=='__main__':raise SystemExit(main())
