"""Local equal-state solver-step and finger-command contrasts around the two S9 peaks."""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import mujoco
import newton
import numpy as np
from omegaconf import OmegaConf
import warp as wp

from flash_chord.configuration import instantiate_typed
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import checkpoint_config
from flash_chord.training.environment import WarpRLEnv
from flash_chord.training.flash_sac.config import TrainingConfig
from probe_flash_wuji_replay import rebuilt
from supermimic_research.runtime.phase2_contact import configure_carton_contacts
from supermimic_research.runtime.flash_quality import COMMANDS,STATES,SolverRecorder
from supermimic_research.artifacts import file_pin,verify_file_pin
from supermimic_research.strict_json import write_json


def pair_at_peak(trace,column):
    peak=int(trace["substep_contacts"][:,column].argmax())
    rows=trace["contact_rows"];offset=trace["contact_offsets"]
    distance=trace["substep_contacts"][peak,column]
    section=rows[offset[peak]:offset[peak+1]]
    chosen=section[np.isclose(-section[:,2],distance,rtol=0,atol=1e-10)][0]
    pair=chosen[:2].astype(int)
    which=(np.sort(rows[:,:2],axis=1)==np.sort(pair)).all(1)
    ticks=np.repeat(np.arange(len(offset)-1),np.diff(offset))
    depth=np.zeros(len(offset)-1)
    np.maximum.at(depth,ticks[which],-rows[which,2])
    begin=peak
    while begin and depth[begin-1]>0:begin-=1
    return peak,pair,begin


def run(out):
    wp.set_device("cpu")
    folder=Path("runs/s9_sdk_convergence_v1/cold_920832_eval_a1")
    inputs=json.loads((folder/"inputs.json").read_bytes())
    ck,parquet=[verify_file_pin(inputs[k]) for k in ("actor","reference")]
    meta=read_checkpoint_metadata(ck)
    tc=instantiate_typed(OmegaConf.create(checkpoint_config(meta)["training"]),TrainingConfig)
    with np.load(folder/"actor.npz") as f:tr=dict(f)
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for category,col in [("box",3),("self",4)]:
        peak,pair,onset=pair_at_peak(tr,col)
        begin=onset-4
        for label,divisor in [("recorded",1),("half_dt",2),("hold_fingers",1),("both_geoms_6ms",1)]:
            env=rebuilt(parquet,ck,True)
            configure_carton_contacts(env,6)
            WarpRLEnv(env).set_curriculum(replace(tc.curriculum.stages[int(meta["curriculum_stage"])],voc_scale=0.))
            env.reset(frame_id=0)
            recorder=SolverRecorder(env)
            m=env.solver.mj_model; mapping=env.solver.mjc_geom_to_newton_shape.numpy()[0]
            geoms=[int(np.flatnonzero(mapping==i)[0]) for i in pair]
            finger=env.scene.layout.hand("right")
            rows=[]
            for tick in range(peak+5):
                if tick%40==0:
                    frame=tick//40
                    env.timestep.assign(np.array([frame],np.int32));env.episode_step.assign(np.array([frame],np.int32))
                    env.command.gather(env.timestep)
                if tick==begin:
                    witness={k:getattr(env.state_0,k).numpy().copy() for k in STATES}
                    witness["warmstart"]=env.solver.mjw_data.qacc_warmstart.numpy().copy()
                    pin=out/f"{category}_start.npz"
                    if label=="recorded":np.savez_compressed(pin,**witness)
                    else:
                        with np.load(pin) as f:
                            for k,v in witness.items():np.testing.assert_array_equal(v,f[k])
                    hold=witness["joint_q"][list(finger.finger_q_ids)]
                    if label=="both_geoms_6ms":
                        values=env.solver.mjw_model.geom_solref.numpy().copy()
                        values[:,geoms]=[.006,1.]
                        env.solver.mjw_model.geom_solref.assign(values)
                        m.geom_solref[geoms]=[.006,1.]
                repeat=divisor if tick>=begin else 1
                for sub in range(repeat):
                    s0,s1=env.state_0,env.state_1;s0.clear_forces()
                    for k in COMMANDS:
                        cmd=tr["command_"+k][tick].copy()
                        if label=="hold_fingers" and tick>=begin:
                            cmd[list(finger.finger_dof_ids)]=hold if k=="joint_target_pos" else 0.
                        getattr(env.control,k).assign(cmd)
                    if tick>=begin:
                        observer=mujoco.MjData(m)
                        env.solver._update_mjc_data(observer,env.model,s0)
                        mujoco.mj_forward(m,observer)
                        contacts=[c for c in observer.contact if set(c.geom)==set(geoms)]
                        native_min=min((float(c.dist) for c in contacts),default=None)
                    env.solver.step(s0,s1,env.control,env.contacts,env.sim_dt/repeat)
                    if env.joint_actuator_limits is not None:
                        env.joint_actuator_limits.enforce_velocity(s1)
                        newton.eval_fk(env.model,s1.joint_q,s1.joint_qd,s1)
                    env.state_0,env.state_1=s1,s0
                    if label=="recorded" or tick<begin:
                        np.testing.assert_allclose(recorder.samples[-1],tr["substep_contacts"][tick],rtol=0,atol=0)
                    if tick>=begin:
                        observed=recorder.contact_rows[-1]
                        matching=observed[(np.sort(observed[:,:2],axis=1)==np.sort(pair)).all(1)]
                        rows.append(dict(tick=tick,sub=sub,n=len(matching),depth_mm=float(max(0.,-matching[:,2].min(initial=0.))*1000),
                            normal_N=float(matching[:,9].sum()),cpu_geometry_depth_mm=max(0.,-native_min)*1000 if native_min is not None else 0.,
                            cpu_mixed_solref=contacts[0].solref.tolist() if contacts else None))
            recorder.close()
            results.append(dict(category=category,variant=label,peak_tick=peak,source_interval=811+peak//40,peak_substep=peak%40,
                contact_onset=onset,shared_start=begin,dt_ms=env.sim_dt*1000/divisor,shape_ids=pair.tolist(),
                shape_names=[env.model.shape_label[i] for i in pair],geom_solref=m.geom_solref[geoms].tolist(),
                geom_priorities=m.geom_priority[geoms].tolist(),geom_solmix=m.geom_solmix[geoms].tolist(),
                max_depth_mm=max(x["depth_mm"] for x in rows),rows=rows))
            write_json(out/"results.json",dict(original=file_pin(folder/"actor.npz"),tool=file_pin(__file__),runs=results))
            print(category,label,results[-1]["shape_names"],results[-1]["max_depth_mm"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
