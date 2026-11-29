"""Check scene exclusions, evidence, exact lock identity, disjointness and ordering."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation as R
root=Path('runs/critical_enriched_v1');read=lambda p:json.loads(p.read_bytes())
used=read(root/'reserve/protocol.json')['excluded_intervals']
coverage=[]
for folder in (root,root/'reserve'):
 rows=read(folder/'outcomes.json');seen=defaultdict(list);loading=[]
 for r in rows:
  seq=r['sequence'];a,b=r['episode'];f=r['first'];l=r['last'];assert l==f+6
  if folder==root:assert seq not in used
  else:assert all(b+90<x or a-90>y for x,y in used[seq])
  assert r['witnesses']>=3 and r['min_tip_mm']>=30 and max(r['source_peak_mm_deg'])<=5
  assert (a-90<=f and l<a) if r['phase']=='before' else (b<f<=b+90)
  k=seq,r['object']
  assert all(l<x or y<f for x,y in seen[k]);seen[k].append((f,l))
  poses=np.load(root/'source'/seq/'poses_o.npy');p=poses[r['j'],f]
  np.testing.assert_allclose(np.r_[p[4:],p[:4]],r['source_pose'],rtol=0,atol=1e-8)
  g=np.load(root/'assets'/r['object']/'grid.npz');cf=np.array(r['coeff'])
  n=np.r_[-cf[:2],1.];n/=np.linalg.norm(n);near=int(np.argmax(g['directions']@R.from_quat(p[:4]).inv().apply(-n)))
  assert r['index']==near;np.testing.assert_array_equal(g['values'][near],r['first_stage'])
  assert 4<=max(r['first_stage'])<=5
  loading.append(r['exact']['run_seconds']*1000)
 coverage.append(dict(layer=folder.name,episodes=len(set((r['sequence'],r['object'],*r['episode']) for r in rows)),windows=len(rows),median_sim_ms=float(np.median(loading)) if loading else None))
(root/'verification.json').write_text(json.dumps(coverage,indent=2))
print(coverage)
