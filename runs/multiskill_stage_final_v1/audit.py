"""Audit receipts, replay shapes, split identities, coverage denominators and incurred costs."""
from pathlib import Path
import hashlib,itertools,json,sys
import numpy as np
from flash_chord.training.checkpoint import read_checkpoint_metadata
from supermimic_research.strict_json import write_json
root=Path.cwd();runs=root/'runs';out=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def path(s):
 s=str(s).replace(chr(92),'/')
 return Path('/mnt/d/'+s[3:] if s[:3].lower()=='d:/' else s)
checked={}
def pin(q):
 p=path(q['path']);assert p.is_file() and p.stat().st_size==q['bytes'],p
 if p not in checked:checked[p]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 assert checked[p]==q['sha256'],p
 return p
def job_receipt(j):
 assert j['exit_code']==0 and j['status']=='completed'
 return pin(j['receipt'])
def verify_eval(p):
 r=read(p);a=pin(r['actor']);ref=pin(r['reference']);assert r['repeat_exact']
 meta=read_checkpoint_metadata(a);assert int(meta['environment_steps'])==r['training_steps']
 ph=r['physics'];n=ph['executed']
 with np.load(p.with_name('trace.npz')) as t:
  assert len(t['body_q'])==n+1 and len(t['substep_contacts'])==n*40 and len(t['actor_residual_executed'])==n
  assert all(np.isfinite(t[k]).all() for k in ('body_q','joint_q','substep_contacts','actor_residual_executed'))
  if r['zero_residual']:assert not t['actor_residual_executed'].any()
 return r
# Local causal test: all 16 intervention starts are byte-identical to their source prefix.
fac=read(runs/'multiskill_channel_factorial_v1/factorial.json');proto=read(pin(fac['protocol']));group={}
for pref in (837120,920832):
 expected=set(itertools.product([837120,920832],repeat=3));actual=set()
 base=runs/f's9_torque_slip_recovery_v1/{pref}_{pref}_at0_xy0_0/actor.npz'
 with np.load(base) as old:
  for row in [x for x in fac['rows'] if x['prefix']==pref]:
   f=pin(row['receipt']);v=read(f);actual.add(tuple(v['channel_sources']))
   assert (v['first'],v['last'],v['switch'],v['window_end'],v['independent_replays'])==(pref,920832,85,90,2)
   with np.load(f.with_name('actor.npz')) as t:
    for k in ('joint_q','joint_qd','body_q','body_qd','observations'):np.testing.assert_array_equal(t[k][:86],old[k][:86])
    for k in ('command_joint_target_pos','command_joint_target_vel','command_joint_f','substep_contacts'):np.testing.assert_array_equal(t[k][:85*40],old[k][:85*40])
    np.testing.assert_array_equal(t['actor_residual_executed'][:85],old['actor_residual_executed'][:85])
 assert actual==expected
 group[str(pref)]={k:[min(x[k] for x in fac['rows'] if x['prefix']==pref),max(x[k] for x in fac['rows'] if x['prefix']==pref)] for k in ('observed_dz_mm','supported','position_rms_mm')}
dev=runs/'multiskill_three_development_v1';dp=read(dev/'protocol.json');dseq={}
for k,v in dp['refs'].items():
 e=read(pin(v['source']));pin(v['parquet']);pin(v['relations']);dseq[k]=e['original_sequence']
 assert e['phase_scope']=='training/development'
hl={'pick':runs/'multiskill_independent_pick_extra_2','spoon':runs/'multiskill_independent_spoon_v1','wipe':runs/'multiskill_oakink_whiteboard_eval_v1'}
targets={}
for k,folder in hl.items():
 r=read(folder/'eligibility.json');assert r['eligible'];rule=pin(r['rule']);assert rule.samefile(folder/'frozen_recipe.json')
 if k=='spoon':parquet,=(folder/'compound').rglob('data.parquet')
 elif k=='pick':parquet,=(folder/'prepared').rglob('data.parquet')
 else:parquet,=(folder/'physical').rglob('data.parquet')
 e=read(parquet.with_name('export.json'));assert e['phase_scope']=='frozen_heldout_evaluation' and e['original_sequence'] not in set(dseq.values())
 assert pin(e['frozen_recipe']).samefile(rule);targets[k]=dict(sequence=e['original_sequence'],frames=e['frame_range'],path=str(parquet),rule=str(rule))
source_checks={}
def check_source(file):
 e=read(file);s=read(pin(e['raw_source']));direct=read(pin(e['direct_ik']))
 assert e['finger_retargeter']=='wuji_sdk' and s['sequence']==e['original_sequence']
 pin(direct['sdk_receipt']);pin(s['geometry']['source']);pin(s['geometry']['hull'])
 for entry in e['asset_pins']:pin(entry)
 pin(e['support'])
 with np.load(pin(s['source_poses'])) as original,np.load(pin(e['arrays'])) as kin:
  n=len(original['frames'])
  assert kin['robot_joint_positions'].shape==(n,20) and original['world_right_hand21'].shape==(n,21,3)
  np.testing.assert_array_equal(kin['frames'],original['frames'])
  np.testing.assert_allclose(kin['object_body_position'][:,0],original['world_from_carton'][:,:3,3],atol=1e-7,rtol=0)
 if 'input_frames' in s:
  frames=read(pin(s['input_frames']))
  assert len(frames)==n
  for frame in frames:pin(frame['ego_rgb']);pin(frame['camera_label'])
 for key in ('source_annotations','raw_mesh','board_mesh'):
  if key in s:pin(s[key])
 for entry in s.get('source_archives',[]):pin(entry)
 return dict(sequence=s['sequence'],frames=n,side=e['side'],model=e['robot_name'],retargeter=e['finger_retargeter'])
for k,s in dp['refs'].items():source_checks['development_'+k]=check_source(pin(s['source']))
for k,t in targets.items():source_checks['independent_'+k]=check_source(Path(t['path']).with_name('export.json'))
for skill,group_rows in read(dev/'complete.json')['scores'].items():
 assert len(group_rows)==4
 for q in group_rows:
  r=verify_eval(pin(q));assert r['physics']['executed']<r['physics']['source_intervals']
cold=read(runs/'multiskill_cold_matched_v1/outcomes.json');assert not cold['failures']
for k,group_rows in cold['scores'].items():
 assert len(group_rows)==3
 for q in group_rows:
  r=verify_eval(pin(q));assert r['physics']['executed']<r['physics']['source_intervals']
cases={};costs={};ncheck=0
for k,foldername in [('pick','multiskill_pick_adaptation_v1'),('spoon','multiskill_spoon_adaptation_v1'),('wipe','multiskill_oakink_wipe_adaptation_compact_v1')]:
 folder=runs/foldername; plan=read(folder/'protocol.json');c=read(folder/'qualification_cost.json')['arms'];done=read(folder/'outcomes.json');ledger=read(folder/'jobs.json')
 assert not done['failures'] and set(done['scores'])==set(plan['commands'])
 cases[k]={};costs[k]={};ids={}
 for a,rows in done['scores'].items():
  arm=a+('_paired' if k=='spoon' and a in ('within_209280','cross_209280') else '')
  train=job_receipt(next(j for j in ledger if j['job']==arm+'_train' and j['status']=='completed'))
  receipt=read(train);assert receipt['learner_steps']==279040 and len(receipt['shards'])==1 and receipt['shards'][0]['worlds']==64
  config=read(train.parent/'environment.json');assert config['reference_role']=='heldout_adaptation'
  which=path(config['reference_shards'][0]['parquet']);assert read(which.with_name('export.json'))['original_sequence']==targets[k]['sequence']
  initial=read(train.parent/'initial_learner.json');trans=read(train.parent/'adaptation_start.json')
  assert trans['target_replay_size']==trans['target_native_steps']==0 and initial['actor_schedule']==initial['critic_schedule']==0 and trans['source_training_steps']==(0 if a=='cold' else int(a.split('_')[1]))
  ids[a]=initial['critic_sha256'];sr=[]
  assert c[a]['complete'] and [v['target_steps'] for v in c[a]['scored']]==[0,69760,139520,209280,279040]
  for q,st in zip(rows,[0,69760,139520,209280,279040],strict=True):
   f=pin(q);qual=read(f);r=verify_eval(pin(qual['report']) if 'report' in qual else pin(qual['replay_report']))
   assert r['training_steps']==st and r['reference']['sha256']==plan['target']['sha256']
   assert bool(qual['qualified'])==all(qual['gates'].values())
   ph=r['physics'];sr.append(dict(step=st,qualified=qual['qualified'],coverage=ph['executed'],total=ph['source_intervals'],lift_mm=ph['peak_lift_mm'],
      high_supported=qual.get('supported_airborne'),released=qual['gates'].get('released'),source_work=ph.get('intended_work_intervals'),seen_work=ph.get('observed_work_intervals'),loaded_work=ph.get('loaded_work_intervals'),
      seen_exchange=qual.get('observed_intervals'),supported_exchange=qual.get('supported_intervals'),failed_gates=[g for g,v in qual['gates'].items() if not v]))
  assert c[a]['first_checked_qualification'] is None and not any(q['qualified'] for q in sr)
  costs[k][a]={kk:c[a][kk] for kk in ['source_training_to_actor_seconds','target_training_seconds','excluded_unmatched_target_training_seconds','target_evaluation_seconds','first_checked_qualification']}
  cases[k][a]=sr;ncheck+=len(sr)
 assert ids['cold']==ids['within_837120']
 if k=='spoon':assert ids['cross_209280']==ids['within_209280']
parity=read(runs/'multiskill_oakink_compact_v1/parity.json');assert parity['geometry']['same_collision'] and all(v['same'] for v in parity['diff'].values())
shapes=read(runs/'multiskill_oakink_whiteboard_eval_v1/native_work_surface.json');assert shapes['compiled_parts']==48 and shapes['p95_within_two_mm']
coverage={}
for k,files in [('pick',[p/'eligibility.json' for p in [runs/'multiskill_independent_pick_v1',runs/'multiskill_independent_pick_v2',*[runs/f'multiskill_independent_pick_extra_{i}' for i in (2,3,4,5)]]]),('spoon',[hl['spoon']/'eligibility.json']),('wipe',[p/'eligibility.json' for p in [runs/'multiskill_independent_wipe_v1',runs/'multiskill_independent_wipe_v2',runs/'multiskill_wipe_sliding_20230927_025',runs/'multiskill_wipe_sliding_20230929_039',hl['wipe']]])]:
 coverage[k]=dict(preflighted=len(files),eligible=sum(read(p)['eligible'] for p in files));assert coverage[k]['eligible']==1
# Direct, zero-update shared and the individual source actors on each untouched target.
zero={}
for k,folder in hl.items():
 paths={'pick':{'direct':'direct_a1','shared':'shared_837120/target_a1',**{s:f'{s}_only_279040/target_a1' for s in ('brush','pick','spoon')}},
        'spoon':{'direct':'direct_a1','shared':'within_skill_837120_a1',**{s:f'specialists/{s}/target_a1' for s in ('brush','pick','spoon')}},
        'wipe':{'direct':'sized_direct_a1','shared':'three_skill_837120_a2',**{s:f'{s}_only_279040_a1' for s in ('brush','pick','spoon')}}}[k]
 zero[k]={}
 for role,where in paths.items():
  p=folder/where/'result.json';r=verify_eval(p);q=read(p.with_name('qualification.json'))
  assert not q['qualified'];assert r['zero_residual']==(role=='direct')
  zero[k][role]=dict(qualified=q['qualified'],executed=r['physics']['executed'],source_intervals=r['physics']['source_intervals'],source_steps=None if role=='direct' else r['training_steps'])
# The controlled leave-one-skill-out shared fits are additional rows at common 209280 total source transitions.
logroup=runs/'multiskill_shared_leave_one_out_v1';folds={}
if (logroup/'outcomes.json').exists():
 f=read(logroup/'outcomes.json');li=read(logroup/'jobs.json')
 assert f['initial_learner']['without_pick']==f['initial_learner']['without_brush']==f['initial_learner']['full_control']
 old_lo=next(j for j in read(runs/'multiskill_relation_training_v1/jobs.json') if j['job']=='relation_reward_matched_train' and j['status']=='completed')
 old_pair=read(job_receipt(old_lo));assert old_pair['learner_steps']==209280
 assert {read(path(v['parquet']).with_name('export.json'))['original_sequence'] for v in old_pair['shards']}=={dseq['brush'],dseq['pick']}

 for k,excluded,full,missing in [('pick','without_pick_transfer','full_control_pick','pick'),('wipe','without_brush_transfer','full_control_brush','brush')]:
  tr=read(job_receipt(next(v for v in li if v['job']==excluded.replace('transfer','train') and v['status']=='completed')))
  sourceids=[read(path(x['parquet']).with_name('export.json'))['original_sequence'] for x in tr['shards']]
  assert set(sourceids)=={v for key,v in dseq.items() if key!=missing} and sum(s['worlds'] for s in tr['shards'])==192 and tr['learner_steps']==209280
  scores=[]
  for key in (excluded,full):
   fp=pin(f['scores'][key]);q=read(fp);r=verify_eval(fp.with_name('result.json'));assert r['training_steps']==209280
   scores.append(dict(coverage=r['physics']['executed'],total=r['physics']['source_intervals'],qualified=q['qualified'],checkpoint=r['actor']['sha256']))
  folds[k]=dict(excluded=missing,sources=sourceids,without_skill=scores[0],with_skill=scores[1])
 pair=[]
 for name in ('leave_skill_out_209280_a1','within_skill_209280_a1'):
  fp=hl['spoon']/name/'result.json';r=verify_eval(fp);assert r['training_steps']==209280
  pair.append(dict(coverage=r['physics']['executed'],total=r['physics']['source_intervals'],qualified=read(fp.with_name('qualification.json'))['qualified'],checkpoint=r['actor']['sha256']))
 folds['spoon']=dict(excluded='spoon',without_skill=pair[0],with_skill=pair[1])
elif '--core-only' not in sys.argv:raise RuntimeError('Incomplete shared leave-out ledger')
else:print('Dedicated leave-out ledger still in progress.')
setup_cost=sum(x['wall_s'] for name in ('multiskill_oakink_wipe_adaptation_v1','multiskill_oakink_wipe_adaptation_16_v1') for x in read(runs/name/'jobs.json'))
write_json(out/('core_audit.json' if '--core-only' in sys.argv else 'final_audit.json'),dict(factorial_prefixes=group,verified_factorial_branches=16,independent_replays=32,development_sources=dseq,independent_targets=targets,
   source_geometry_and_sdk=source_checks,coverage=coverage,development_checkpoint_evaluations=21,independent_adaptation_checkpoint_evaluations=ncheck,zero_target=zero,source_skill_exclusion=folds,adaptation=cases,costs=costs,
   prior_whiteboard_setup_seconds_upper_bound=setup_cost,unique_artifacts_hash_verified=len(checked),scope='One physically eligible independent target per class. Censored first success. One development source per class, not a large-sample generalization result.'))
print('verified',len(checked),'distinct pinned files',ncheck,'target endpoints',len(folds),'leave-out classes')
