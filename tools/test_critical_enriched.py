"""Build the unchanged asset screen, choose real borderline source windows and lock both decisions."""
from collections import Counter
from pathlib import Path
import sys,time,shutil
import numpy as np
import trimesh,yaml,warp as wp
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
from select_scan_minimax import candidates,sample,model_for,sha,write
from screen_scan_coverage import RADII,N_DIRECTIONS,rollout
from validate_pose_retest import exact
from match_cards_backends import compile_table
from compare_deodorant_depth_table import passive, CAMERAS
from supermimic_research.assets.proximity import SurfaceQuery
from supermimic_research.runtime.compiled_support_geometry import object_support_parts,mesh_support_vertices
from probe_flash_wuji_replay import rebuilt
from choose_hocap_source_window import runs
from stage_critical_enriched import ROOT,DATA,get,read,fetch
import replay_scan_blind as build

def template(seq,oid,j,interval,coef,base):
    store=ROOT/"assets"/oid;asset=read(store/"asset.json");folder=base/oid/asset["selected"];folder.mkdir(exist_ok=True,parents=True)
    for k,digest in asset["files"].items():
        src=store/asset["selected"]/k;dest=folder/k
        if src.resolve()!=dest.resolve():shutil.copyfile(src,dest)
        assert sha(dest)==digest
    build.ROOT=base;build.DATA=DATA
    return build.prepare(dict(object=oid,index=j,sequence=seq,frames=interval),dict(asset,coeff=list(coef)))


def grid(oid,seq,j,scan,mesh,coef):
    store=ROOT/"assets"/oid;store.mkdir(parents=True,exist_ok=True);gp=store/"grid.npz";ap=store/"asset.json"
    if gp.exists():
        a=np.load(gp);return a["directions"],a["values"],a["cloud"]
    h=mesh.convex_hull;poses=sample(h,h.center_mass)
    prev=next((p for name in ("critical_pose_blind_v1","nonbottle_compiled_blind_v1","compiled_geometry_stress_v1","compiled_new_objects_v1","scan_ring_blind_v1") if (p:=Path("runs")/name/(oid+"_prediction.json")).exists()),None)
    if prev:
        s=read(prev);choice=s["selected"];hashes=s["files"];target=store/choice;target.mkdir(exist_ok=True)
        for name,digest in hashes.items():
            dst=target/name;shutil.copyfile(prev.parent/oid/choice/name,dst);assert sha(dst)==digest
    else:
        scores={};paths={}
        for kind,parts in candidates(mesh).items():
            dest=store/kind;dest.mkdir(exist_ok=True);files=[]
            for i,part in enumerate(parts):
                p=dest/f"p{i}.obj";part.export(p);files.append(p)
            m=model_for(files,h)
            scores[kind]=max(max(rollout(m,r,h.vertices)[2:]) for r in poses)/5
            paths[kind]=files
        choice=min(scores,key=lambda k:(scores[k],len(paths[k])))
        hashes={p.name:sha(p) for p in paths[choice]}
    write(ap,dict(scan_sha256=sha(scan),selected=choice,files=hashes))
    pq=template(seq,oid,j,[0,8],coef,store/"fixture")
    env=rebuilt(pq,Path("runs/sdk_shared_recovery_v1/train/checkpoints/policy_1255680.safetensors"),True,sim_profile="supermimic_research.runtime.phase2_contact.Hand12Carton6Config")
    parts=object_support_parts(env);files=[];assert len(parts)==len(hashes)
    for i,v in enumerate(parts):
        f=store/f"compiled_{i}.obj";trimesh.convex.convex_hull(v).export(f,digits=12);files.append(f)
    m=model_for(files,h);cloud=np.concatenate(parts)
    for i,v in enumerate(parts):
        u=mesh_support_vertices(m,i+1)
        assert max(cKDTree(v).query(u)[0].max(),cKDTree(u).query(v)[0].max())<1e-6
    dirs=[];results=[]
    for base in poses[::5]:
        for off in [[0,0,0]]+[[r*np.cos(a),r*np.sin(a),0] for r in RADII for a in np.arange(N_DIRECTIONS)*2*np.pi/N_DIRECTIONS]:
            rotation=R.from_rotvec(np.deg2rad(off))*base;dirs.append(rotation.inv().apply([0,0,-1]));results.append(rollout(m,rotation,cloud)[:2])
    np.savez_compressed(gp,directions=dirs,values=results,cloud=cloud)
    write(store/"compiled.json",{p.name:sha(p) for p in files})
    return np.array(dirs),np.array(results),cloud


def choose(s,oid,j,x,coef,selected,counts):
    seq=s["sequence"];n=np.r_[-coef[:2],1.];n/=np.linalg.norm(n);r=R.from_quat(x[:,:4]);pos=x[:,4:]
    if np.linalg.norm(np.ptp(pos,axis=0))<.05:return []
    scan,=get("models",[f"models/{oid}/cleaned_mesh_10000.obj"])
    mesh=trimesh.load_mesh(scan,process=True);h=mesh.convex_hull
    normals=r.inv().apply(n);gap=(pos-[0,0,coef[2]])@n+np.concatenate([(normals[i:i+120]@h.vertices.T).min(1) for i in range(0,len(x),120)])
    events=[(int(a),int(b)) for a,b in runs(gap>.020) if b-a>=3 and gap[a:b+1].max()>=.040]
    if not events:return []
    dirs,vals,cloud=grid(oid,seq,j,scan,mesh,coef);idx=np.argmax((-normals)@dirs.T,axis=1);score=np.max(vals[idx],axis=1)
    windows={}
    for i in np.flatnonzero((score>=4)&(score<=5)&(np.abs(gap)<=.015)):
        i=int(i)
        if i+7>len(x):continue
        mm=1000*np.linalg.norm(pos[i:i+7]-pos[i],axis=1).max();ang=np.rad2deg((r[i].inv()*r[i:i+7]).magnitude()).max()
        if max(mm,ang)<=5:windows[i]=(float(mm),float(ang))
    if not windows:return []
    checks=[];ids=set()
    for k,(a,b) in enumerate(events):
        pre=[i for i in sorted(windows,reverse=True) if max(0,a-90)<=i<=a-7 and np.all(gap[i:a]<=.020)]
        post=[i for i in sorted(windows) if b+1<=i<=b+90 and np.all(gap[b+1:i+7]<=.020)]
        pre=[i for i in pre if np.linalg.norm(pos[a:b+1]-pos[i],axis=1).max()>=.05]
        post=[i for i in post if np.linalg.norm(pos[a:b+1]-pos[i],axis=1).max()>=.05]
        if not pre and not post:continue
        witness=np.unique(np.linspace(a,b,min(40,b-a+1)).astype(int))
        ids.update(witness)
        for i in pre+post:ids.update(range(i,i+7))
        checks.append((a,b,pre,post,witness))
    if not checks:return []
    ids=sorted(ids);cam=CAMERAS[0];paths=get("labels",[f"{seq}/{cam}/label_{i:06d}.npz" for i in ids])
    tips=[];valid=[]
    for i,p in zip(ids,paths):
        with np.load(p) as ann:
            hands=[a for a in ann["hand_joints_3d"] if np.isfinite(a).all() and np.all(a[:,2]>0)]
            if len(hands)!=len(s["sides"]):continue
            mat=ann["obj_poses"][j];tips.append((np.concatenate([hand[[4,8,12,16,20]] for hand in hands])-mat[:3,3])@mat[:3,:3]);valid.append(i)
    ds=np.full(len(x),np.nan)
    if tips:
        arr=np.array(tips);ds[valid]=SurfaceQuery(mesh.vertices,mesh.faces).nearest(arr.reshape(-1,3))[1].reshape(len(valid),-1).min(axis=1)*1000
    rows=[]
    for a,b,pre,post,wi in checks:
        near=int(sum(ds[wi]<=10))
        if near<3:continue
        for phase,pool in [("before",pre),("after",post)]:
            if counts[oid,phase]>=4 or counts["all",phase]>=20 or sum(row["phase"]==phase for row in rows)>=2:continue
            i=next((i for i in pool if np.min(ds[i:i+7])>=30 and all(i+6<row["first"] or i>row["first"]+6 for row in rows)),None)
            if i is None:continue
            pose=np.r_[pos[i],x[i,:4]].astype(float)
            dz=-((r[i].apply(cloud)+pos[i]-[0,0,coef[2]])@n).min()/n[2]
            pose[2]+=dz;pose=pose.astype(np.float32).astype(float)
            rows.append(dict(sequence=seq,object=oid,j=j,phase=phase,first=i,last=i+6,episode=[a,b],witnesses=near,
                min_tip_mm=float(ds[i:i+7].min()),source_peak_mm_deg=windows[i],pose=pose.tolist(),source_pose=np.r_[pos[i],x[i,:4]].tolist(),reset_dz_mm=dz*1000,
                coeff=coef.tolist(),first_stage=vals[idx[i]].tolist(),index=int(idx[i])))
            counts[oid,phase]+=1;counts["all",phase]+=1
    return rows


def select():
    wp.set_device("cpu");fetch.configure();dt=read(ROOT/"frozen.json")
    assert sha(Path("runs/critical_pose_blind_v1/band_lock.json"))==dt["band_hash"]
    assert all(sha(Path(k))==v for k,v in dt["hashes"].items())
    records=[];audit=[];counts=Counter()
    for s in dt["sequences"]:
        seq=s["sequence"];folder=ROOT/"scenes"/seq.replace("/","_");p=folder/"selected.json"
        if p.exists():
            rows=read(p)["rows"]
            for w in rows:counts[w["object"],w["phase"]]+=1;counts["all",w["phase"]]+=1
            records.extend(rows);continue
        deadline=time.monotonic()+900
        while not (folder/"table.json").exists():
            if time.monotonic()>deadline:raise TimeoutError("awaiting source depth: "+seq)
            time.sleep(3)
        table=read(folder/"table.json")
        rows=[];errors=[]
        if table["ok"]:
            poses=np.load(DATA/seq/"poses_o.npy")
            for j,oid in enumerate(s["objects"]):
                rows.extend(choose(s,oid,j,poses[j],np.array(table["coeff"]),records+rows,counts))
        write(p,dict(rows=rows,table_ok=table["ok"]));records.extend(rows)
        print(seq,len(rows),"total",len(records),flush=True)
    write(ROOT/"screen_lock.json",dict(rows=records,protocol_sha=sha(ROOT/"frozen.json")))
    print("LOCKED FIRST STAGE",len(records),flush=True)


def retest():
    locked=read(ROOT/"screen_lock.json");records=locked["rows"];res=[]
    models={};cost={}
    for i,row in enumerate(records):
        oid=row["object"];seq=row["sequence"];key=oid,seq
        if key not in models:
            t=time.perf_counter();store=ROOT/"assets"/oid;hashes=read(store/"compiled.json")
            paths=[store/k for k in hashes];assert all(sha(p)==hashes[p.name] for p in paths)
            hull=trimesh.load_mesh(DATA/"models"/oid/"cleaned_mesh_10000.obj",process=True).convex_hull
            models[key]=compile_table(paths,hull,np.array(row["coeff"]));cost["|".join(key)]=time.perf_counter()-t
        e=exact(models[key],np.array(row["pose"]))
        res.append(dict(row=i,exact=e,admit=e["stable"]))
    write(ROOT/"two_stage_lock.json",dict(screen_sha=sha(ROOT/"screen_lock.json"),decisions=res,compile_seconds=cost))


def verify():
    wp.set_device("cpu")
    lock=read(ROOT/"two_stage_lock.json");assert lock["screen_sha"]==sha(ROOT/"screen_lock.json");rows=read(ROOT/"screen_lock.json")["rows"]
    allres=[];parquets={}
    for r,d in zip(rows,lock["decisions"],strict=True):
        seq=r["sequence"];oid=r["object"];key=seq,oid;coef=np.array(r["coeff"])
        if key not in parquets:
            matches=[p for p in rows if (p["sequence"],p["object"])==key]
            interval=[min(p["first"] for p in matches),max(p["last"] for p in matches)]
            parquets[key]=template(seq,oid,r["j"],interval,coef,ROOT/"replay"/seq.replace("/","_"))
        a=passive(parquets[key],coef,6,pose=np.array(r["source_pose"]),align=True,verify_support="box",compiled_support=True)
        assert abs(a["reset_dz_mm"]-r["reset_dz_mm"])<.001 and abs(a["initial_signed_gap_mm"])<.001
        allres.append(dict(**r,exact=d["exact"],admit=d["admit"],actual=[a["peak_drift_mm"],a["peak_rotation_deg"]],stable=max(a["peak_drift_mm"],a["peak_rotation_deg"])<=5))
    write(ROOT/"outcomes.json",allres)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        deadline=time.monotonic()+3600
        while not (ROOT/"reserve"/"two_stage_lock.json").exists():
            if time.monotonic()>deadline:raise TimeoutError("waiting for secondary predictions")
            time.sleep(2)
    {"select":select,"retest":retest,"verify":verify}[sys.argv[1]]()


