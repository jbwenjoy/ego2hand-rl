from pathlib import Path
import json
root=Path('runs')
def groups(names):
 out={}
 for name in names:
  p=root/name/'jobs.json'
  if not p.exists():continue
  rows=json.loads(p.read_bytes());out[name]=dict(jobs=len(rows),wall_seconds=sum(r.get('wall_s',0.) or 0. for r in rows),aborted_or_failed=sum(r.get('wall_s',0.) or 0. for r in rows if r['status']=='failed'),all_terminal=all(r['status']!='running' for r in rows))
 return out
ledgers=list(root.glob('multiskill_independent_pick_extra_*/jobs.json'))+list(root.glob('multiskill_independent_pick_extra_*/*/jobs.json'))+list(root.glob('multiskill_independent_spoon_v1/specialists/*/jobs.json'))
scope=['multiskill_channel_factorial_v1','multiskill_three_development_v1','multiskill_cold_matched_v1','multiskill_spoon_adaptation_v1','multiskill_pick_adaptation_v1','multiskill_oakink_wipe_adaptation_v1','multiskill_oakink_wipe_adaptation_16_v1','multiskill_oakink_wipe_adaptation_compact_v1','multiskill_shared_leave_one_out_v1','multiskill_independent_pick_v1','multiskill_independent_pick_v2','multiskill_independent_spoon_v1','multiskill_oakink_whiteboard_eval_v1','multiskill_oakink_compact_v1','multiskill_independent_wipe_v1','multiskill_independent_wipe_v2','multiskill_wipe_sliding_20230927_025','multiskill_wipe_sliding_20230929_039','multiskill_relation_training_v1']
scope+=[str(p.parent.relative_to(root)) for p in ledgers]
cost=groups(sorted(set(scope)));fac=json.loads((root/'multiskill_channel_factorial_v1/factorial.json').read_bytes())
res=dict(ledgers=cost,measured_job_seconds=sum(r['wall_seconds'] for r in cost.values()),failed_or_aborted_job_seconds=sum(r['aborted_or_failed'] for r in cost.values()),factorial_batch_elapsed_seconds=fac['elapsed_s'],scope='Sum of named research job ledgers (parallel jobs can overlap); add factorial batch separately. Includes source training, experiments, target training, evaluations and failed setups. Excludes unscheduled source search and unlogged human/debug time. Not a cost per successful example.')
(root/'multiskill_stage_final_v1/cost_ledger.json').write_text(json.dumps(res,indent=2)+'\n')
print(len(cost),res['measured_job_seconds'],res['failed_or_aborted_job_seconds'],res['factorial_batch_elapsed_seconds'])
