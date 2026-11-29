"""Source-only reserve for long interactions extending beyond the original short crop."""
import json,shutil
import numpy as np
import trimesh,yaml
from scipy.spatial.transform import Rotation as R
from validate_compiled_new_objects import ROOT,DATA,CACHED,PREVIOUS,read,stage
from select_scan_minimax import write
from supermimic_research.assets.proximity import SurfaceQuery
from choose_hocap_source_window import runs

fetch=stage.fetch
def get(key,names):
    names=list(names)
    for name in names:
        dest=DATA/name
        if not dest.exists():
            for root in [CACHED,PREVIOUS/"source"]:
                if (root/name).is_file():
                    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,dest);break
    return fetch.get(key,names)


def eligible(seq,oid,j,poses,mesh,hands):
    x=poses[j];r=R.from_quat(x[:,:4]);pos=x[:,4:];hull=mesh.convex_hull.vertices
    z=(hull@r.as_matrix().transpose(0,2,1))[:,:,2].min(1)+pos[:,2]
    mask=z>.035
    events=[(a,b) for a,b in runs(mask) if b-a>=4]
    pairs=[]
    for a,b in events:
        def wins(start,stop):
            candidates=[]
            for i in range(max(0,start),min(len(x)-6,stop)):
                sl=slice(i,i+7);mm=float(1000*np.linalg.norm(pos[sl]-pos[i],axis=1).max());deg=float(np.rad2deg((r[i].inv()*r[sl]).magnitude()).max())
                if max(mm,deg)<=5 and np.max(np.abs(z[sl]))<.020:candidates.append((i,mm,deg))
            return candidates
        bef=wins(a-180,a-6);aft=wins(b+1,b+181)
        if bef and aft:pairs.append((a,b,bef[::-1],aft))
    if not pairs:return None
    idx=set()
    for a,b,bef,aft in pairs:
        for i,_,_ in bef+aft:idx.update(range(i,i+7))
        idx.update(np.linspace(a,b,min(40,b-a+1)).astype(int))
    ids=sorted(idx);camera=stage.CAMERAS[0]
    paths=get("labels",[f"{seq}/{camera}/label_{i:06d}.npz" for i in ids])
    tips=[];valid=[]
    for i,p in zip(ids,paths):
        with np.load(p) as ann:
            active=[h for h in ann["hand_joints_3d"] if np.isfinite(h).all() and np.all(h[:,2]>0)]
            if len(active)!=len(hands):continue
            obj=ann["obj_poses"][j];tips.append((np.concatenate([h[[4,8,12,16,20]] for h in active])-obj[:3,3])@obj[:3,:3]);valid.append(i)
    if not tips:return None
    arr=np.array(tips);dist=np.full(len(x),np.nan)
    dist[valid]=SurfaceQuery(mesh.vertices,mesh.faces).nearest(arr.reshape(-1,3))[1].reshape(len(valid),-1).min(axis=1)*1000
    def window(choices):
        for i,mm,deg in choices:
            tip=float(dist[i:i+7].min())
            if tip>=30:return dict(first=i,last=i+6,mm=mm,deg=deg,tip_mm=tip,pose=np.r_[pos[i],x[i,:4]].tolist())
    for a,b,bef,aft in pairs:
        before=window(bef);after=window(aft)
        if not before or not after:continue
        l,u=before["first"],after["last"]
        disp=np.linalg.norm(poses[:,l:u+1,4:]-poses[:,l:l+1,4:],axis=2).max(axis=1)
        if disp[j]<.1 or np.delete(disp,j).max()>.025 or np.sum(dist[a:b+1]<=10)<8:continue
        return dict(sequence=seq,object=oid,index=j,side=hands,windows=dict(before=before,after=after),frames=[l,u],source_selection="long-window reserve")
    return None


def reserve():
    f=read(ROOT/"frozen.json");cat=read(stage.Path("runs/sdk_hand12_data_audit_v1/report.json"))["sequences"]
    preferred=[s for s in f["sequences"] if (CACHED/s/"poses_o.npy").exists()]
    order=preferred+[s["sequence"] for s in cat if s["sequence"] not in preferred+f["excluded_recordings"]]
    protocol=dict(order=order,method="full source trajectory: first excursion with hull bottom >35 mm tag-world Z for >=5 frames, endpoints within ±20 mm tag-world Z, up to 180 frames each side; unchanged detachment, stillness, isolation and displacement; all annotated hands required; >=8 near-contact samples over up to 40 equally spaced airborne frames. Only if primary pool insufficient; no prediction or simulator outcomes used.")
    pf=ROOT/"reserve_protocol.json"
    if not pf.exists():write(pf,protocol)
    else:assert read(pf)==protocol
    if __import__("sys").argv[-1]=="register":return
    fetch.DATA=DATA;fetch.configure()
    primary=read(ROOT/"source_selection.json");cases=primary["cases"];audit=[]
    for seq in order:
        if len(cases)>=3:break
        if seq in [c["sequence"] for c in cases]:continue
        subj=seq.split("/")[0];meta=yaml.safe_load(get(subj,[seq+"/meta.yaml"])[0].read_bytes())
        poses=np.load(get("poses",[seq+"/poses_o.npy"])[0])
        for j,oid in enumerate(meta["object_ids"]):
            if oid in f["excluded_assets"]+[c["object"] for c in cases]:continue
            mesh=trimesh.load_mesh(get("models",[f"models/{oid}/cleaned_mesh_10000.obj"])[0],process=True)
            c=eligible(seq,oid,j,poses,mesh,meta["mano_sides"])
            audit.append([seq,oid,bool(c)])
            if c:
                cases.append(c);print("SOURCE",seq,oid,flush=True);break
        write(ROOT/"reserve_progress.json",dict(cases=cases,checked=audit))
    assert len(cases)==3
    write(ROOT/"source_selection.json",dict(cases=cases,primary_exclusions=primary["excluded"],reserve_audit=audit))

if __name__=="__main__":reserve()
