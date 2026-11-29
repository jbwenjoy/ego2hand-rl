"""Export official SDK angles and compare with direct IK using identical wrists and native physics."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.strict_json import write_json


ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
SOURCES={
    "blue_carton": (RUNS/"ego_retarget_goal_review_v1/carton/report.json",RUNS/"hocap_carton_baseline_v1/report.json"),
    "dvd": (RUNS/"phase2_final_comparison_v1/subject_8/input/source/source.json",RUNS/"phase2_final_comparison_v1/subject_8/input/source/direct_ik.json"),
    "cocoa": (RUNS/"phase2_final_comparison_v1/subject_9/input/source/source.json",RUNS/"phase2_final_comparison_v1/subject_9/input/source/direct_ik.json"),
}


def read(path):
    return json.loads(path.read_bytes())


def pinned(pin):
    raw=pin["path"]
    if raw.startswith("D:") and not Path(raw).is_file():
        pin=dict(pin,path="/mnt/d/"+raw[3:].replace("\\","/"))
    return verify_file_pin(pin)


def export(out):
    from supermimic_research.ego.wuji_sdk_retarget import right_hand_angles
    import wuji_sdk

    out.mkdir(parents=True,exist_ok=False)
    metadata=dict(distribution=version("wuji-sdk"),sdk_files=[file_pin(p) for p in Path(wuji_sdk.__file__).parent.glob("*.so")],
        hand_model="WujiHand2",side="Right",units="m to rad",source_files={})
    for name,(source,_) in SOURCES.items():
        src=pinned(read(source)["source_poses"])
        with np.load(src) as z:
            pts,frames=z["world_right_hand21"],z["frames"]
        start=perf_counter()
        q=right_hand_angles(pts)
        seconds=perf_counter()-start
        np.testing.assert_array_equal(q,right_hand_angles(pts))
        rotated=pts@Rotation.from_rotvec([.4,-.5,.8]).as_matrix().T+np.array([.5,-.3,.8])
        delta=abs(right_hand_angles(rotated)-q)
        np.savez_compressed(out/(name+".npz"),frames=frames,finger_q=q)
        metadata["source_files"][name]=dict(source=file_pin(src),angles=file_pin(out/(name+".npz")),wall_s=seconds,
            frame_count=len(q),rigid_transform_rms_rad=float(np.sqrt(np.mean(delta**2))),rigid_transform_max_rad=float(delta.max()))
    write_json(out/"sdk.json",metadata)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def compare(exported,out,calibration=None):
    import mujoco
    from supermimic_research.ego import hocap_carton_control as control
    from evaluate_hocap_carton import evaluate
    from supermimic_research.ego.source_stage_contract import score_frozen_source_stages

    meta=read(exported/"sdk.json")
    offsets=read(calibration)["offset_m_in_wrist"] if calibration else {}
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for name,(src,ik) in SOURCES.items():
        desc=read(ik)
        mjb=pinned(desc["mjb"])
        handfile=pinned(read(src)["source_poses"])
        assert file_pin(handfile)["sha256"]==meta["source_files"][name]["source"]["sha256"]
        with np.load(handfile) as z:
            hand,frames,obj=z["world_right_hand21"],z["frames"],z["world_from_carton"]
        with np.load(pinned(desc["trace"])) as z:
            wrist,ours,ref_tips=z["target_wrist"],z["target_finger_q"],z["ik_tips"]
        saved=exported/(name+".npz")
        assert file_pin(saved)["sha256"]==meta["source_files"][name]["angles"]["sha256"]
        with np.load(saved) as z:
            np.testing.assert_array_equal(z["frames"],frames)
            sdk=z["finger_q"].astype(float)
        times=(frames-frames[0])/30.
        limits=read(SOURCES["blue_carton"][1])["wrist"]
        for method,q in (("local_ik",ours),("wuji_sdk",sdk)):
            folder=out/name/method
            folder.mkdir(parents=True)
            model=mujoco.MjModel.from_binary_path(str(mjb))
            targets=wrist.copy()
            active_mjb=mjb
            if calibration:
                shift=wrist[:,:3,:3]@np.asarray(offsets[method])
                targets[:,:3,3]+=shift
                model.qpos0[:3]+=shift[0]
                active_mjb=folder/"scene.mjb"
                mujoco.mj_saveModel(model,str(active_mjb),None)
                model=mujoco.MjModel.from_binary_path(str(active_mjb))
            ids=model.actuator_trnid[:,0]
            names=[model.joint(j).name for j in ids]
            expected=[f"right_finger{f}_joint{j}" for f in range(1,6) for j in range(1,5)]
            if names!=expected:raise ValueError("Hand2 actuator layout differs from expected finger-major order")
            lo=np.maximum(model.jnt_range[ids,0],model.actuator_ctrlrange[:,0])
            hi=np.minimum(model.jnt_range[ids,1],model.actuator_ctrlrange[:,1])
            clipped=np.clip(q,lo,hi)
            data=mujoco.MjData(model)
            tips=[model.site(f"right_finger{f}_tip").id for f in range(1,6)]
            actual=[]
            for w,angles in zip(targets,clipped,strict=True):
                data.qpos[:3]=w[:3,3]
                data.qpos[3:7]=Rotation.from_matrix(w[:3,:3]).as_quat(scalar_first=True)
                data.qpos[model.jnt_qposadr[ids]]=angles
                mujoco.mj_kinematics(model,data)
                actual.append(data.site_xpos[tips].copy())
            actual=np.stack(actual)
            if method=="local_ik" and calibration is None:
                np.testing.assert_allclose(actual,ref_tips,rtol=0,atol=1e-7)
            target=hand[:,control.TIPS]
            geom=np.linalg.norm(actual-target,axis=2)*1000
            tr=control.replay(model,targets,clipped,times,limits)
            tr.update(target_wrist=targets,target_finger_q=clipped,ik_tip_targets=target,ik_tips=actual,
                world_from_carton_source=obj,source_right_hand21=hand,source_nominal_time_s=times,source_frame_ids=frames)
            np.savez_compressed(folder/"trace.npz",**tr)
            write_json(folder/"report.json",dict(source_report=file_pin(src),mjb=file_pin(active_mjb),trace=file_pin(folder/"trace.npz"),
                nominal_fps=30,physics_dt_s=model.opt.timestep,table=desc["table"],wrist=limits,method=method,
                gravity_m_s2=model.opt.gravity.tolist(),object_hypotheses=desc["object_hypotheses"],
                angle_source=file_pin(saved) if method=="wuji_sdk" else desc["trace"],
                sdk_receipt=file_pin(exported/"sdk.json") if method=="wuji_sdk" else None))
            evaluate(folder/"report.json",src,ROOT/"configs/hocap_carton_evaluation.json",folder/"evaluation.json")
            ev=read(folder/"evaluation.json")
            metrics=ev["metrics"]
            stage_path=(RUNS/"hocap_heldout_driver_fixture_v1/contract/contract.json" if name=="blue_carton" else
                        src.parents[2]/"stages/contract.json")
            st=read(stage_path)
            masks=stage_path.with_name(st["intervals_file"])
            assert file_pin(masks)["sha256"]==st["intervals_sha256"]
            with np.load(masks) as z:
                stages=dict(z)
            np.testing.assert_array_equal(stages["source_poses"],obj)
            weight=model.body_mass[model.body("carton").id]*np.linalg.norm(model.opt.gravity)
            gates,stage_metrics=score_frozen_source_stages(stages,st,st["config"],tr["world_from_carton_sim"],
                tr["interval_hand_carton_normal_impulse_Ns"][1:]/np.diff(times)/weight,
                tr["interval_table_carton_normal_impulse_Ns"][1:]/np.diff(times)/weight,tr["interval_max_hand_contacts"][1:])
            results.append(dict(sequence=name,method=method,frames=len(frames),geometry_rms_mm=rms(geom),
                per_finger_rms_mm=[rms(x) for x in geom.T],peak_joint_command_speed_rad_s=float(abs(np.diff(clipped,axis=0)/np.diff(times)[:,None]).max()),
                clipped_entries=int(np.count_nonzero(clipped!=q)),max_clip_rad=float(abs(clipped-q).max()),
                metrics=metrics,gates=ev["gates"],stage_gates=gates,stage_metrics=stage_metrics,
                qualified=bool(ev["passed_numeric_development_gates"] and all(gates.values())),evaluation=file_pin(folder/"evaluation.json")))
            print(name,method,round(rms(geom),2),round(metrics["peak_lift_mm"],2),flush=True)
    write_json(out/"comparison.json",dict(sdk=file_pin(exported/"sdk.json"),script=file_pin(__file__),rows=results,
        wrist_calibration=file_pin(calibration) if calibration else None,
        scope="Direct finger references only. Same bounded feedback, mass, materials, table and reference timing. Initial hand tracks each method's own first frame. No residual actor, contact preload or object assistance."))


def calibrate(paired,out):
    offsets={}
    pins={}
    for method in ("local_ik","wuji_sdk"):
        path=paired/"blue_carton"/method/"trace.npz"
        pins[method]=file_pin(path)
        with np.load(path) as a:
            error_world=(a["ik_tip_targets"]-a["ik_tips"]).mean(axis=1)
            error_local=np.einsum("ti,tij->tj",error_world,a["target_wrist"][:,:3,:3])
        offsets[method]=error_local.mean(axis=0).tolist()
    write_json(out,dict(offset_m_in_wrist=offsets,training_source="blue_carton",traces=pins,
        rule="One constant translation per method in wrist coordinates; least-squares finger-centroid alignment on blue carton only. No target object poses, physics scores, time shifts, rotations or test-fitted parameters."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    s=sub.add_parser("export-sdk")
    s.add_argument("out",type=Path)
    s=sub.add_parser("compare")
    s.add_argument("exported",type=Path)
    s.add_argument("out",type=Path)
    s.add_argument("--calibration",type=Path)
    s=sub.add_parser("calibrate-wrist")
    s.add_argument("paired",type=Path)
    s.add_argument("out",type=Path)
    a=p.parse_args()
    if a.mode=="export-sdk":export(a.out)
    elif a.mode=="calibrate-wrist":calibrate(a.paired,a.out)
    else:compare(a.exported,a.out,a.calibration)
