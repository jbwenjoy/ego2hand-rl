"""Compare actual loaded contact-point slip in the three paired S1 grasp-timing replays."""
import json
from pathlib import Path

import mujoco
import numpy as np

from supermimic_research.artifacts import verify_file_pin,file_pin
from supermimic_research.strict_json import write_json


ROOT=Path(__file__).resolve().parents[1]


def measure(folder):
    report=json.loads((folder/"report.json").read_bytes())
    model=mujoco.MjModel.from_binary_path(str(verify_file_pin(report["mjb"])))
    with np.load(verify_file_pin(report["trace"])) as z:
        trace=dict(z)
    data=mujoco.MjData(model)
    data.qpos[:]=trace["sim_qpos"][0]
    data.qvel[:]=trace["sim_qvel"][0]
    data.ctrl[:]=trace["finger_ctrl"][0]
    mujoco.mj_forward(model,data)
    mujoco.mj_forward(model,data)
    box=model.geom("carton_collision").id
    table=model.geom("table").id
    # Both Jacobians use the integrated step's contact locations and the
    # matching pre-integration kinematics/velocity at the solver evaluation.
    J1,J2=np.zeros((3,model.nv)),np.zeros((3,model.nv))
    wrench=np.zeros(6)
    totals=np.zeros((len(trace["frame_end_substep"])-1,3))
    for interval,(lo,hi) in enumerate(zip(trace["frame_end_substep"][:-1],trace["frame_end_substep"][1:])):
        for tick in range(lo,hi):
            data.ctrl[:]=trace["substep_finger_ctrl"][tick]
            data.qfrc_applied[:6]=trace["substep_wrist_generalized_wrench"][tick]
            velocity=data.qvel.copy()
            mujoco.mj_step(model,data)
            for i,contact in enumerate(data.contact):
                if box not in contact.geom or table in contact.geom:
                    continue
                mujoco.mj_contactForce(model,data,i,wrench)
                if wrench[0]<=.01:
                    continue
                mujoco.mj_jac(model,data,J1,None,contact.pos,model.geom_bodyid[contact.geom1])
                mujoco.mj_jac(model,data,J2,None,contact.pos,model.geom_bodyid[contact.geom2])
                relative=(J1-J2)@velocity
                normal=contact.frame[:3]
                slip=np.linalg.norm(relative-(relative@normal)*normal)
                impulse=wrench[0]*model.opt.timestep
                totals[interval]+=np.array([impulse,impulse*slip,impulse*slip**2])
        mujoco.mj_forward(model,data)
        np.testing.assert_array_equal(data.qpos,trace["sim_qpos"][interval+1])
        np.testing.assert_array_equal(data.qvel,trace["sim_qvel"][interval+1])
    result={}
    for key,begin,end in (("acquisition",20,40),("lift",40,55),("hold",55,81),("lower",81,112),("place_release",112,140)):
        force,linear,squared=totals[begin:end].sum(0)
        result[key]=dict(intervals=[begin,end],summed_normal_impulse_Ns=force,loaded_slip_mean_mm_s=1000*linear/force if force else None,
                         loaded_slip_rms_mm_s=1000*np.sqrt(squared/force) if force else None)
    return trace,result


if __name__=="__main__":
    d=ROOT/"runs/hocap_contact_study_s1_v2"
    summary=json.loads((d/"results.json").read_bytes())
    base=None
    rows=[]
    for i,r in enumerate(summary["rows"]):
        c=r["condition"]
        if (c["hand_mu"],c["table_mu"],c["time_constant_ms"],c["damping_ratio"],c["mass_kg"])!=(.7,.6,6,1,.15):
            continue
        tr,stages=measure(d/f"case_{i:02d}")
        if base is None:
            assert c["grasp_shift_frames"]==0
            base=tr
        for k in ("sim_qpos","sim_qvel","target_wrist","target_finger_q"):
            np.testing.assert_allclose(tr[k][:21],base[k][:21],atol=1e-12,rtol=0)
        rows.append(dict(shift_frames=c["grasp_shift_frames"],stages=stages,metrics=r["metrics"],passed=r["passed"],
                         source=file_pin(d/f"case_{i:02d}"/"report.json")))
    assert len(rows)==3
    write_json(ROOT/"runs/phase2_final_comparison_v1/development_timing_slip.json",
               dict(tool=file_pin(__file__),scope="S1 native MuJoCo development controller. Pre-intervention common prefix verified through frame 20. Normal-impulse weighted relative tangential speed at loaded hand-box contacts, excluding table.",rows=rows))
