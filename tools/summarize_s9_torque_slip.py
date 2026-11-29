"""Summarize measured slip contributions and matched crossover/perturbation outcomes."""
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_bytes())


def summarize(root):
    plan=read(root/"configs/s9_torque_slip_recovery.json")
    out=root/plan["out"]
    done=read(out/"completed.json")
    rows=[];detail=[]
    for pin in done["results"]:
        dest=out/Path(pin["path"]).parent.name
        assert hashlib.sha256((dest/"result.json").read_bytes()).hexdigest()==pin["sha256"]
        result=read(dest/"result.json")
        assert result["independent_replays"]==2
        fields=("first","last","switch","offset_mm","executed","grasp","release","strict","air_supported","air_slip_mm_s","seconds")
        rows.append({**{k:result[k] for k in fields},"position_rms_mm":result["metrics"]["prefix_position_rms_mm"],
                     "object_penetration_mm":result["metrics"]["max_carton_penetration_mm"],
                     "self_penetration_mm":result["metrics"]["max_self_penetration_mm"],"failed_gates":[k for k,v in result["gates"].items() if not v]})
        if result["offset_mm"]!=[0,0]:
            first=result["first"]
            with np.load(dest/"actor.npz") as shifted,np.load(out/f"{first}_{first}_at0_xy0_0/actor.npz") as base:
                delta=shifted["body_q"][0]-base["body_q"][0]
                moving,=np.flatnonzero(np.linalg.norm(delta[:,:3],axis=1)>1e-6)
                initial=read(root/"runs/phase2_final_comparison_v1/subject_9/stages/contract.json")
                with np.load(root/"runs/phase2_final_comparison_v1/subject_9/stages"/initial["intervals_file"]) as source:
                    np.testing.assert_allclose(base["body_q"][0,moving,:3],source["source_poses"][0,:3,3],rtol=0,atol=5e-7)
                np.testing.assert_allclose(delta[moving,:3],np.r_[result["offset_mm"],0]/1000,rtol=0,atol=5e-7)
                np.testing.assert_array_equal(delta[:,3:],0)
                np.testing.assert_array_equal(shifted["body_qd"][0],base["body_qd"][0])
        if result["offset_mm"]!=[0,0] or result["first"]!=result["last"]:
            continue
        ref=next((root/"runs/wuji_sdk_default_v1/flash").rglob("reference_inputs.npz"))
        with np.load(ref) as f:
            source=f["object_body_position"][:,0]
        with np.load(dest/"actor.npz") as f:
            air=np.flatnonzero(f["source_air"])
            groups=f["grouped_slip"]
            overall=groups[air].sum(axis=(0,1))
            objidx,=np.flatnonzero(np.linalg.norm(f["body_q"][0,:,:3]-source[0],axis=1)<2e-6)
            obj=f["body_q"][:,objidx,:3]
            wrist=f["joint_q"][:,:7]
            rel=Rotation.from_quat(wrist[:,3:]).inv().apply(obj-wrist[:,:3])
            attached_end=wrist[90,:3]+Rotation.from_quat(wrist[90,3:]).apply(rel[85])
            dz_wrist=float(wrist[90,2]-wrist[85,2])
            late=groups[90:93].sum(axis=0)
            carrying=air[f["supported"][air]]
            sums=groups[carrying].sum(axis=(0,1))
            fingers=[]
            for name,(imp,en),(late_imp,late_en) in zip(plan["finger_order"],groups[air].sum(axis=0),late):
                fingers.append(dict(name=name,impulse_Ns=float(imp),slip_energy_fraction=float(en/overall[1]),
                               slip_rms_mm_s=float(1000*np.sqrt(en/imp)) if imp else None,
                               interval_90_92_fraction=float(late_en/late[:,1].sum()) if late[:,1].sum() else None))
            table=f["substep_contacts"].reshape(-1,40,6).mean(axis=1)[:,1]/(.15*9.81)
            detail.append(dict(checkpoint=result["first"],fingers=fingers,
                supported_only_slip_mm_s=float(1000*np.sqrt(sums[1]/sums[0])) if sums[0] else None,
                unsupported_share_of_weighted_speed2=float(1-sums[1]/overall[1]),
                interval_90_92_total_share=float(late[:,1].sum()/overall[1]),
                interval_90_92_mean_table_load_bw=table[90:93].tolist(),
                wrist_z_change_85_to_90_mm=float(1000*(wrist[90,2]-wrist[85,2])),
                wrist_rotation_contribution_z_mm=float(1000*(attached_end[2]-obj[85,2]-dz_wrist)),
                relative_motion_contribution_z_mm=float(1000*(obj[90,2]-attached_end[2])),
                object_z_change_85_to_90_mm=float(1000*(obj[90,2]-obj[85,2])),
                object_in_wrist_displacement_85_to_90_mm=float(1000*np.linalg.norm(rel[90]-rel[85])),
                source_z_change_85_to_90_mm=float(1000*(source[90,2]-source[85,2]))))
    assert len(rows)==18 and len(detail)==2
    stability=[]
    for method in [[k,k,0] for k in plan["checkpoints"]]+[done["selection"]["policy"]]:
        group=[r for r in rows if [r["first"],r["last"],r["switch"]]==method and r["offset_mm"]!=[0,0]]
        assert len(group)==4
        stability.append(dict(method=method,full_carry_release=sum(r["executed"]==154 and r["air_supported"]==43 and r["release"] for r in group),
                              strict=sum(r["strict"] for r in group),worst_support=min(r["air_supported"] for r in group)))
    (out/"summary.json").write_text(json.dumps(dict(choice=done["selection"]["policy"],rows=rows,nominal_slip=detail,offset_summary=stability,
        successful_case_seconds=sum(r["seconds"] for r in rows),driver_wall_s=done["wall_s"]),indent=2,allow_nan=False)+"\n")
    return rows


if __name__=="__main__":
    summarize(Path(__file__).resolve().parents[1])
