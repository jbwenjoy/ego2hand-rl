"""Supplementary band-enriched cohort: different genuine recordings of the four blind assets."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,"tools")
from validate_pose_retest import *
from supermimic_research.runtime.compiled_support_geometry import object_support_parts
from compare_deodorant_depth_table import estimate,passive
import compare_deodorant_depth_table as dt
from scipy.spatial import cKDTree
from select_scan_minimax import sample,model_for
from screen_scan_coverage import RADII,N_DIRECTIONS,rollout
from probe_flash_wuji_replay import rebuilt

S=ROOT/"supplement"
def go():
    S.mkdir(exist_ok=True)
    cases=read(ROOT/"source_selection.json")["cases"]
    rule=dict(order="four blind objects in their enrolled order, other recordings sorted cached first then source ID, only distinct episodes disjoint from previous dynamics; identical source and depth eligibility. Up to six qualified additional recordings or two triggered windows, whichever first; no reliance on backend scores for stopping. Report separately.",band_hash=sha(ROOT/"band_lock.json"))
    write(S/"protocol.json",rule)
    fetch.DATA=DATA;fetch.configure();prior.DATA=DATA;reserve.get=get
    import replay_scan_blind as build
    import compare_deodorant_depth_table as dt
    wp.set_device("cpu")
    cat=read(Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    spans=defaultdict(list)
    for p in entries:
        if p.name=="export.json":
            try:e=read(p);spans[e["original_sequence"]].append(e["frame_range"])
            except (KeyError,ValueError):continue
    cached={p.parent.parent.name+"/"+p.parent.name for p in entries if p.name=="poses_o.npy"}
    allrows=[];audit=[];seen=0
    for case in cases:
        oid=case["object"];h=trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True);hull=h.convex_hull
        saved=read(OUT/oid/"prediction.json");source=read(ROOT/(oid+"_prediction.json"));files=[OUT/oid/k for k in saved["files"]]
        assert all(sha(f)==saved["files"][f.name] for f in files)
        pq,=(ROOT/oid/"flash").rglob("data.parquet")
        env=rebuilt(pq,Path("runs/sdk_shared_recovery_v1/train/checkpoints/policy_1255680.safetensors"),True,sim_profile="supermimic_research.runtime.phase2_contact.Hand12Carton6Config")
        cloud=np.concatenate(object_support_parts(env));m=model_for(files,hull);directions=[];values=[]
        for base in sample(hull,hull.center_mass)[::5]:
            for off in [[0.,0.,0.]]+[[r*np.cos(a),r*np.sin(a),0.] for r in RADII for a in np.arange(N_DIRECTIONS)*2*np.pi/N_DIRECTIONS]:
                rot=R.from_rotvec(np.deg2rad(off))*base
                directions.append(rot.inv().apply([0,0,-1]));values.append(rollout(m,rot,cloud)[:2])
        for scene in sorted(cat,key=lambda s:(s["sequence"] not in cached,s["sequence"])):
            seq=scene["sequence"]
            if oid not in scene["objects"] or seq==case["sequence"]:continue
            meta=yaml.safe_load(get(seq.split("/")[0],[seq+"/meta.yaml"])[0].read_bytes())
            poses=np.load(get("poses",[seq+"/poses_o.npy"])[0]);j=meta["object_ids"].index(oid)
            c=reserve.eligible(seq,oid,j,poses,h,meta["mano_sides"])
            if not c or any(c["frames"][0]<=b and c["frames"][1]>=a for a,b in spans[seq]):
                audit.append([oid,seq,"no new isolated source action"]);continue
            try:prior.table(c)
            except ValueError as e:audit.append([oid,seq,str(e)]);continue
            a,b=c["frames"]
            with patch.object(dt,"DATA",DATA):coef,_=estimate(seq,[a,(a+b)//2,b])
            n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n);seen+=1
            cr=S/seq.replace("/","_"); cr.mkdir(parents=True,exist_ok=True);assetsrc=cr/oid/source["selected"];assetsrc.mkdir(parents=True,exist_ok=True)
            for name,digest in source["files"].items():
                shutil.copyfile(ROOT/oid/source["selected"]/name,assetsrc/name);assert sha(assetsrc/name)==digest
            build.ROOT=cr;build.DATA=DATA;meta=dict(source,coeff=coef.tolist())
            q=build.prepare(c,meta)
            pre={}
            for ph,w in c["windows"].items():
                p=np.array(w["pose"]);rot=R.from_quat(p[3:]);idx=np.argmax(np.array(directions)@rot.inv().apply(-n))
                mm,deg=values[idx];score=max(mm,deg);trigger=4<=score<=5
                dz=-((rot.apply(cloud)+p[:3]-[0,0,coef[2]])@n).min()/n[2]
                e=None;cost=0.
                if trigger:
                    t=time.perf_counter();p[2]+=dz;e=exact(compile_table(files,hull,coef),p.astype(np.float32).astype(float));cost=time.perf_counter()-t
                pre[ph]=dict(mm=mm,deg=deg,trigger=trigger,exact=e,cost_seconds=cost,final=e["stable"] if e else score<=5)
            fp=cr/"decision.json";write(fp,pre);allrows.append(dict(case=c,path=str(q),coeff=coef.tolist(),file=str(fp),hash=sha(fp)))
            print("committed",seq,oid,pre,flush=True)
            write(S/"progress.json",dict(cases=allrows,audit=audit))
            if seen>=6 or sum(r["trigger"] for row in allrows for r in read(Path(row["file"])).values())>=2:break
        if seen>=6 or sum(r["trigger"] for row in allrows for r in read(Path(row["file"])).values())>=2:break
    write(S/"lock.json",dict(cases=allrows,audit=audit));out=[]
    for row in allrows:
        assert sha(Path(row["file"]))==row["hash"];c=row["case"];pre=read(Path(row["file"]))
        for phase,w in c["windows"].items():
            a=passive(Path(row["path"]),np.array(row["coeff"]),6,pose=np.array(w["pose"]),align=True,verify_support="box",compiled_support=True)
            out.append(dict(object=c["object"],sequence=c["sequence"],phase=phase,decision=pre[phase],actual=[a["peak_drift_mm"],a["peak_rotation_deg"]]))
    write(S/"outcomes.json",out)

if __name__=="__main__":go()
