"""Export a matched training/development pick and brush with a common source relation schema."""
from pathlib import Path
import json
from time import monotonic
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from fit_hocap_wrist_table_clearance import desired_gaps
from prepare_hocap_flashchord import prepare
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.ego import hocap_carton_control as control
from supermimic_research.ego.contact_relations import FIELDS,SLOTS,source_relations,tangent_path_metrics,plane_coordinates
from supermimic_research.ego.wuji_sdk_retarget import apply_hand2_reference
from supermimic_research.strict_json import write_json


def read(path): return json.loads(path.read_bytes())


def run(root,kind,*,spoon_receipt=None,destination=None):
    start=monotonic()
    dest=destination or root/"runs/multiskill_relation_pilot_v1"/kind
    dest.mkdir(exist_ok=True,parents=True)
    point=None; n=np.array([0.,0.,1.])
    if kind=="brush":
        folder=root/"runs/multiskill_intake_v1/brush_development_full"
        dev=read(folder/"development.json")
        source_path=verify_file_pin(dev["source"])
        with np.load(verify_file_pin(dev["angles"])) as f: angles=f["finger_q"]
        with np.load(folder.parent/"brush_subject_4/source.npz") as f:
            slopes=f["table_coeff"][:2]; n=np.r_[-slopes,1.]; n/=np.linalg.norm(n)
            point=f["brush_point_local"];work=f["frames"]
    elif kind=="spoon" or (kind=="source_bundle" and spoon_receipt is not None):
        spoon_receipt=spoon_receipt or root/"runs/multiskill_intake_v1/spoon_development_prefix/development.json"
        folder=spoon_receipt.parent
        dev=read(spoon_receipt)
        source_path=verify_file_pin(dev["source"])
        with np.load(verify_file_pin(dev["angles"])) as f: angles=f["finger_q"]
    elif kind=="pick":
        folder=root/"runs/sdk_shared_cohort_table_v2/training/subject_2_20231022_202617"
        source_path=folder/"source.json"
        with np.load(folder/"reference.npz") as f: angles=f["target_finger_q"]
    else:
        raise ValueError(f"Unknown development reference: {kind}")
    source=read(source_path)
    mesh=trimesh.load_mesh(verify_file_pin(source["geometry"]["source"]),process=False)
    with np.load(verify_file_pin(source["source_poses"])) as a:
        poses=a["world_from_carton"]; hand=a["world_right_hand21"]; frames=a["frames"]
    hull=mesh.convex_hull
    xyz=hull.vertices@poses[0,:3,:3].T+poses[0,:3,3]
    h=float(np.min(xyz@n)/n[2])
    model,wrist=control.create_scene(hand,poses[0],hull,.15,.7,n,h,1/1200)
    fingers,tips,clips=apply_hand2_reference(model,wrist,angles)
    gaps,up=desired_gaps(model,wrist,fingers)
    shift=np.maximum(.0005-gaps,0.)
    for i in range(1,len(shift)): shift[i]=max(shift[i],shift[i-1]-.005)
    for i in range(len(shift)-2,-1,-1):shift[i]=max(shift[i],shift[i+1]-.005)
    wrist[:,:3,3]+=shift[:,None]*up
    fingers,tips,clips=apply_hand2_reference(model,wrist,angles)
    mjb=dest/"kinematics.mjb";mujoco.mj_saveModel(model,str(mjb),None)
    trace=dest/"kinematics.npz"
    np.savez_compressed(trace,target_wrist=wrist,target_finger_q=fingers,ik_tip_targets=hand[:,control.TIPS],ik_tips=tips)
    direct=dest/"direct.json"
    write_json(direct,dict(source_report=file_pin(source_path),mjb=file_pin(mjb),trace=file_pin(trace),
               sdk_receipt=file_pin(spoon_receipt or folder/("prepared.json" if kind=="pick" else "development.json")),
               gravity_m_s2=model.opt.gravity.tolist(),table=dict(unit_normal=n.tolist(),z_intercept_m=h),
               object_hypotheses=dict(mass_kg=.15,measured=False,uniform_convex_solid=True)))
    motion=prepare(source_path,direct,dest/"flash")
    t=(frames-frames[0])/30
    base=poses[0,:3,3]; anchor=base-n*((base-np.array([0.,0.,h]))@n)
    kwargs=dict(working_point=point,support_normal=n,support_point=anchor) if kind=="brush" else {}
    feat,projection,basis=source_relations(poses,hand[:,control.TIPS],mesh,t,near_m=.010,far_m=.025,**kwargs)
    with np.load(motion/"reference_inputs.npz") as old:
        np.testing.assert_allclose(feat[:,:5,2],old["tip_to_scan_m"],atol=1e-6,rtol=0)
    relations=motion/"source_relations.npz"
    np.savez_compressed(relations,features=feat,frames=frames,field_names=FIELDS,slot_names=SLOTS,
                        projected_tip_local=projection,surface_basis=basis,support_origin=anchor)
    audit={}
    if kind=="brush":
        direct_run=root/"runs/multiskill_brush_direct_v1"
        with np.load(direct_run/"trace.npz") as f:actual=f["world_from_carton_sim"]
        actual_work=actual[:,:3,:3]@point+actual[:,:3,3]
        measured,_=plane_coordinates(actual_work,n,anchor,poses[0,:3,:3])
        src=feat[:,5,3:5].astype(float)
        mask=np.isin(frames[:-1],work[:-1])
        for name,path in (("perfect_reference",src),("stationary",np.repeat(src[:1],len(src),0)),
                          ("reversed_direction",-src),("actual_direct_replay",measured[:,:2])):
            audit[name]=tangent_path_metrics(src,path,mask)
        assert audit["stationary"]["directional_progress"]==0 and abs(audit["perfect_reference"]["directional_progress"]-1)<1e-12
        assert abs(audit["reversed_direction"]["directional_progress"]+1)<1e-12
        np.testing.assert_allclose(audit["actual_direct_replay"]["actual_travel_m"]*1000,read(direct_run/"result.json")["simulated_brush_path_mm"],atol=1e-4)
    write_json(dest/"prepared.json",dict(kind=kind,sequence=source["sequence"],manifest=file_pin(motion/"export.json"),
               relation=file_pin(relations),shape=list(feat.shape),work_relation_applicable=bool(feat[:,5,0].all()),
               max_wrist_clearance_correction_mm=float(1000*shift.max()),table_normal=n.tolist(),table_intercept_m=h,
               direction_controls=audit,wall_seconds=monotonic()-start))
    print(kind,feat.shape,audit,flush=True)


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    for kind in ("pick","brush"):
        if not (root/"runs/multiskill_relation_pilot_v1"/kind/"prepared.json").exists():run(root,kind)
